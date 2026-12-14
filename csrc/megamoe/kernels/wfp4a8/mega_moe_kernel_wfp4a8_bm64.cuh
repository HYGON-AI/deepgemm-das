// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// BM64 WFP4A8 fused kernel. The scheduler uses physical M64 blocks for the
// workspace and may group their GEMM work in eight-wave CTAs.
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>

#include "buffer_layout_wfp4a8.cuh"
#include "comm_wfp4a8.cuh"
#include "gemm_device_wfp4a8_w8.cuh"
#include "scheduler_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8 {

// KA-PROF-SNOP: one failed global acquire poll emits a fixed run of s_nop 0.
// xprof counts retired s_nop. The run length identifies the waiter and the
// work that follows a successful poll:
//   2 → L1wait,  then L1 GEMM
//   4 → L2wait,  then SiLU CAS (mask means all L1 N tiles of this M block)
//   8 → SiLUwait, then L2 GEMM (loser of the SiLU CAS)
// A poll that already sees the expected value does not execute these.
template <int kNops>
__device__ __forceinline__ void prof_snop_run() {
    static_assert(kNops == 2 || kNops == 4 || kNops == 8, "prof snop run");
    if constexpr (kNops == 2) {
        asm volatile("s_nop 0\n\ts_nop 0\n\t" ::: "memory");
    } else if constexpr (kNops == 4) {
        asm volatile(
            "s_nop 0\n\ts_nop 0\n\ts_nop 0\n\ts_nop 0\n\t" ::: "memory");
    } else {
        asm volatile(
            "s_nop 0\n\ts_nop 0\n\ts_nop 0\n\ts_nop 0\n\t"
            "s_nop 0\n\ts_nop 0\n\ts_nop 0\n\ts_nop 0\n\t" ::: "memory");
    }
}

constexpr uint32_t kSplitDispatchGridSyncIndex   = 0;  // dispatch blocks only
constexpr uint32_t kSplitCrossRoleGridSyncIndex  = 1;  // all blocks (cross-role)
constexpr uint32_t kSplitCombineGridSyncIndex    = 2;  // all blocks (pre-rank_barrier)

// Cross-rank barrier tags
constexpr uint32_t kSplitBeforePullBarrierTag    = 1;
// SM90 kAfterWorkspaceCleanBarrierTag：cleanup 后的跨 rank 屏障。
// 没有它，下一 launch 的 dispatch 广播（远程写 recv_count/recv_count_sum）
// 会与本 launch 结尾的 cleanup 清零竞态。KA-W4A8-AFTER-CLEAN-BAR
constexpr uint32_t kSplitAfterWorkspaceCleanBarrierTag = 3;

struct W4A8GemmTimeRec {
    uint32_t phase;       // 1 = L1, 2 = L2. 0 = empty slot
    uint32_t expert;
    uint32_t m_blk;
    uint32_t n_blk;
    uint32_t valid_m;
    uint32_t reserved;
    uint64_t wait_cycles;
    uint64_t gemm_cycles;
};

// Absolute clock64 stamps taken on thread 0 of each block. Subtract on the
// host. Do not compare the raw stamps across blocks.
struct W4A8BlockSpan {
    uint64_t t_enter;
    uint64_t t_pull_go;
    uint64_t t_l1_enter;
    uint64_t t_l1_exit;
    uint64_t t_l2_exit;
};

// Write one clock64 stamp immediately. Keeping t_enter / t_pull_go /
// t_l1_enter in locals lets them cross both GEMMs and spill.
// KA-W4A8-BM64-SPILL23
__device__ __forceinline__ void w4a8_stamp_span(
    W4A8BlockSpan* block_span, bool time_on, uint32_t thread_idx, uint32_t sm_idx,
    uint64_t W4A8BlockSpan::*field) {
    if (!(time_on && block_span != nullptr && thread_idx == 0)) return;
    block_span[sm_idx].*field = clock64();
}

__device__ __forceinline__ void w4a8_store_gemm_time(
    W4A8GemmTimeRec* buf, uint32_t cap, uint32_t sm, uint32_t slot,
    uint32_t phase, uint32_t expert, uint32_t m_blk, uint32_t n_blk,
    uint32_t valid_m, uint64_t wait_cycles, uint64_t gemm_cycles) {
    if (buf == nullptr || slot >= cap) return;
    W4A8GemmTimeRec& rec = buf[static_cast<uint64_t>(sm) * cap + slot];
    rec.phase = phase;
    rec.expert = expert;
    rec.m_blk = m_blk;
    rec.n_blk = n_blk;
    rec.valid_m = valid_m;
    rec.reserved = 0;
    rec.wait_cycles = wait_cycles;
    rec.gemm_cycles = gemm_cycles;
}

template <uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          uint32_t kBlockMTile = kBlockM,
          uint32_t kNumTotalWarps = 16,
          uint32_t kNumMathWarps = 8,
          uint32_t kL1PipeStage = 2,
          uint32_t kL2PipeStage = 3,
          uint32_t kBlockNTile = 512,
          uint32_t kNWavesPin = 8,
          uint32_t kL2PreemptTail = 0,
          uint32_t kSpinTrap = 0,
          uint32_t kL1NGroup = 1, bool kWatchdog = true,
          bool kFastFp4Activation = false, bool kBf8Weights = false>
__global__ __launch_bounds__(kNumTotalWarps * kWarpSize, kNumTotalWarps == 8 ? 4 : 1)
void mega_moe_wfp4a8_kernel_bm64(
    hip_bfloat16* y,
    const uint8_t* l1_weights,
    const uint8_t* l2_weights,
    const float* l1_weights_scale,
    const float* l2_weights_scale,
    uint8_t* sym_buffer,                // IPC sym_buffer base (uncached)
    uint8_t* local_buffer,              // Local buffer base (regular hipMalloc, with L2 cache)
    int** signal_buffers,
    int rank_idx,
    int num_experts_per_rank,
    int num_ranks,
    int num_tokens,
    int num_max_tokens_per_rank,
    float activation_clamp,
    bool fast_math,
    W4A8GemmTimeRec* gemm_time,
    uint32_t gemm_time_cap,
    W4A8BlockSpan* block_span,
    uint32_t* expert_tokens,
    int prepull_experts,   // E: experts pulled by all CTAs before the split
    int pull_ctas,        // P: CTAs that keep pulling after the split
    uint32_t num_dispatch_ctas,
    bool use_cached_local_control)
{
    // =====================================================================
    // Constants & identification
    // =====================================================================
    constexpr uint32_t kNumThreads       = kNumTotalWarps * kWarpSize;
    constexpr uint32_t kWarpSizeLocal    = kWarpSize;

    static_assert(kNumMathWarps <= kNumTotalWarps, "kNumMathWarps must be <= kNumTotalWarps");
    static_assert(kNumTotalWarps == kNumMathWarps,
                  "W4A8 HIPC s_barrier requires all warps to enter GEMM");
    // KA-W4A8-BM64-FUSED-PHASE: this kernel is only the BM=64 W4 tile.
    // 4 N-waves, 256 threads, BN=512 (HIP_BLOCK_N=128, N_LOOP=4).
    // Grid comes from gridDim.x; the host checks scratch capacity and occupancy.
    constexpr bool kPairM = kNumMathWarps == 8;
    static_assert(kBlockMTile == 64 && kBlockNTile == 512 &&
                  kNWavesPin == kNumMathWarps && (kNumMathWarps == 4 || kPairM),
                  "Expected a supported W4A8 workgroup geometry");
    static_assert(!kPairM || (DG_W4A8_SCHED_OPT && kBf8Weights &&
                  kNumTopk == 6 && kHidden == 5120 && kIntermediateHidden == 2304 && kL1NGroup == 1),
                  "Eight-wave pairing requires the Packed8 V4.1 TopK6 NG1 path");
    static_assert(kL1PipeStage == 2 && kL2PipeStage == 2,
                  "W4A8 HIPC production path is PIPE_STAGE=2");
    // KA-W4A8-L1-PREPULL: E/P are runtime args. The host guarantees
    // (E == 0) == (P == 0), 0 < P < num_ctas and 0 < E <= experts_per_rank;
    // P == 0 is the legacy full pull. No template instantiation is needed.
    // KA-W4A8-SPIN-TRAP-TMPL: 0 removes clock checks and mega_spin_trap.
    static_assert(kSpinTrap == 0, "BM64 builds without spin-trap diagnostics");

    const uint32_t num_ctas   = gridDim.x;
    const uint32_t sm_idx     = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const bool time_on = gemm_time != nullptr;
    w4a8_stamp_span(block_span, time_on, thread_idx, sm_idx, &W4A8BlockSpan::t_enter);
    const uint32_t warp_idx   = thread_idx / kWarpSizeLocal;
    const uint32_t lane       = thread_idx % kWarpSizeLocal;

    const bool is_dispatch_block = sm_idx < num_dispatch_ctas;
    const uint32_t dispatch_sm_idx = sm_idx;                          // 0..num_dispatch_ctas-1

    const uint32_t epilogue_warp_idx = warp_idx;  // 0..15

    // GEMM tile constants
    constexpr uint32_t BLOCK_M = kBlockMTile;
    constexpr uint32_t BLOCK_N = kBlockNTile;  // 512
    constexpr uint32_t BLOCK_K = kBlockK;      // 64
    constexpr uint32_t L1_SHAPE_N = 2 * kIntermediateHidden;
    constexpr uint32_t L1_SHAPE_K = kHidden;
    constexpr uint32_t L2_SHAPE_N = kHidden;
    constexpr uint32_t L2_SHAPE_K = kIntermediateHidden;
    constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    constexpr uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;
    // KA-W4A8-L1-NGROUP: kL1NGroup == 1 是现状（每 256 列一个 FP8 组）；
    // == 3 时一个 CTA 连做同一 (专家, m) 的 3 个 n_blk，合成一个 768 列的组，
    // L2 的 GROUP_SIZE 同步变成 768。kL1GroupOutCols 是每组输出的列数。
    constexpr uint32_t kNumL1Groups = kNumL1BlockNs / kL1NGroup;
    constexpr uint32_t kL1GroupOutCols = (BLOCK_N / 2) * kL1NGroup;
    static_assert(kNumL1BlockNs % kL1NGroup == 0,
                  "KA-W4A8-L1-NGROUP: L1 N tiles must split into whole groups");
    static_assert(kL1NGroup >= 1 && kL1NGroup <= 4,
                  "KA-W4A8-L1-NGROUP: the L1 quant group is 1, 2, 3 or 4 n_blk");

    // Token topology
    constexpr uint32_t kNumTokensPerWarp = BLOCK_M / kNumTopk;
    constexpr uint32_t kNumActivateLanes = kNumTokensPerWarp * kNumTopk;

    // =====================================================================
    // Workspace & sym buffer (same pattern as original kernel)
    // =====================================================================
    uint8_t* workspace_base = get_workspace_base(sym_buffer, num_ranks);
    uint32_t* watchdog = nullptr;
    if constexpr (kWatchdog) {
        HCUMegaMoeWorkspace wd_layout(workspace_base, num_ranks,
            num_experts_per_rank * num_ranks, num_max_tokens_per_rank, kNumTopk);
        watchdog = wd_layout.get_watchdog_ptr();
    }
    watchdog_mark<kWatchdog>(watchdog, 1, kBlockMTile);

    __shared__ __align__(16) uint8_t smem_workspace_storage[sizeof(HCUMegaMoeWorkspace)];
    HCUMegaMoeWorkspace& workspace = *reinterpret_cast<HCUMegaMoeWorkspace*>(smem_workspace_storage);
    __shared__ __align__(16) struct {
        uint32_t num_experts;
        uint32_t kNumPoolBlocks;
        uint32_t kNumExpertsPerLane;
        uint32_t kNumRanksPerLane;
    } smem_uniform;
    if (thread_idx == 0) {
        new (&workspace) HCUMegaMoeWorkspace(workspace_base, num_ranks,
                                              static_cast<uint32_t>(num_experts_per_rank) * num_ranks,
                                              num_max_tokens_per_rank, kNumTopk);
        smem_uniform.num_experts = static_cast<uint32_t>(num_experts_per_rank) * static_cast<uint32_t>(num_ranks);
        smem_uniform.kNumPoolBlocks = workspace.num_max_pool_blocks;
        smem_uniform.kNumExpertsPerLane = (static_cast<uint32_t>(num_experts_per_rank) + 63) / 64;
        smem_uniform.kNumRanksPerLane = (static_cast<uint32_t>(num_ranks) + 63) / 64;
    }

    __shared__ __align__(16) uint8_t smem_slices_storage[sizeof(BufferSlices)];
    __shared__ __align__(16) uint8_t smem_sym_storage[sizeof(SymBuffer)];
    // KA-W4A8-PEER-DELTA-LDS: peer_buffer_ptrs[] lives in the uncached IPC
    // header, and SymBuffer::map() dereferences it twice per call (self base +
    // dst rank). The L2 scatter calls map() once per 16-byte row, so those two
    // dereferences are two full uncached round trips per row (SQTT: 837 + 672
    // clk/row at buffer_layout_w4a8.cuh:61 / :398). Both are kernel constants;
    // keep the deltas in LDS and turn map() into a single ds_read_b64.
    __shared__ __align__(8) int64_t smem_peer_delta[kMaxRanks];
    BufferSlices& slices = *reinterpret_cast<BufferSlices*>(smem_slices_storage);
    SymBuffer& sym = *reinterpret_cast<SymBuffer*>(smem_sym_storage);
    if (thread_idx == 0) {
        slices = slice_sym_buffers(workspace_base, local_buffer, num_ranks,
                                    static_cast<uint32_t>(num_experts_per_rank) * num_ranks,
                                    num_max_tokens_per_rank, kNumTopk,
                                    kHidden, kIntermediateHidden);
        sym.peer_buffer_ptrs = get_peer_buffer_ptrs(sym_buffer);
        sym.rank_idx = rank_idx;
        sym.num_ranks = num_ranks;
    }
    __syncthreads();  // ensure workspace/slices/sym/smem_uniform init visible

    // KA-W4A8-PEER-DELTA-LDS: pay one uncached round trip per rank here
    // instead of two per scattered row. dst_rank is per-lane at the scatter,
    // so an LDS gather is the right shape (the pull's readlane trick only
    // works when the rank is wave-uniform).
    if (thread_idx < static_cast<uint32_t>(num_ranks)) {
        smem_peer_delta[thread_idx] =
            static_cast<int64_t>(reinterpret_cast<uintptr_t>(sym.peer_buffer_ptrs[thread_idx])) -
            static_cast<int64_t>(reinterpret_cast<uintptr_t>(sym.peer_buffer_ptrs[rank_idx]));
    }
    __syncthreads();
    // Same result as SymBuffer::map(), without touching the uncached header.
    auto sym_map = [&](void* local_ptr, uint32_t dst_rank) -> void* {
        return static_cast<uint8_t*>(local_ptr) + smem_peer_delta[dst_rank];
    };

    // KA-W4A8-BM64-L2TILE / KA-W4A8-BM64-W4-GRID: CTA sm_idx owns one [64, 512]
    // bf16 tile. Reused across n_blk; scatter runs before the next GEMM
    // overwrites it.
    const auto* l2_out_end = reinterpret_cast<const uint8_t*>(slices.l2_output_buffer.get_end_ptr());
    const uint64_t tile_off = w4a8_bm64_l2_tile_offset(
        static_cast<uint64_t>(l2_out_end - local_buffer));
    hip_bfloat16* w4a8_l2_cta_tile = reinterpret_cast<hip_bfloat16*>(
        local_buffer + tile_off + static_cast<uint64_t>(sm_idx) * w4a8_bm64_l2_tile_bytes());

    // KA-W4A8-G768-PARK: 本 CTA 的 L1 中转区（前两个 sub-tile 的 bf16 SwiGLU）。
    // 只有 kL1NGroup == 3 的实例会读写它；256 列路径不使用这块内存。
    const uint64_t l1_park_off = w4a8_bm64_l1_park_offset(
        tile_off + w4a8_bm64_l2_tiles_bytes());
    // 注意：g768 epilogue 的 tmp 形参是 __hip_bfloat16*，与 hip_bfloat16 不是同一
    // 类型（HIP 里前者是 clang 内建、后者是 hip_bfloat16.h 的结构体），必须显式取
    // __hip_bfloat16*。
    __hip_bfloat16* w4a8_l1_cta_park = reinterpret_cast<__hip_bfloat16*>(
        local_buffer + l1_park_off + static_cast<uint64_t>(sm_idx) * w4a8_bm64_l1_park_bytes());

    // =====================================================================
    // Shared memory layout
    //   dynamic: expert_count only. L2 C is the global per-CTA tile.
    //   static: one align(256) object. A LDS occupies the first 8192 bytes.
    //           The groupwise ratio table sits immediately after it.
    // =====================================================================
    extern __shared__ __align__(1024) uint8_t smem_buffer_bm64[];
    uint32_t* smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer_bm64);

#if DG_W4A8_SCHED_OPT && defined(__gfx938__)
    constexpr bool kShareSchedulerTables = kL1NGroup == 1 && kNumTopk == 6
        && kHidden == 5120 && kIntermediateHidden == 2304;
#else
    constexpr bool kShareSchedulerTables = kPairM;
#endif
    constexpr uint32_t kSchedulerTableCopies = kShareSchedulerTables ? 1 : kNumTotalWarps;
    __shared__ uint32_t smem_expert_counts[kSchedulerTableCopies * kWarpSizeLocal * kW4A8ExpertsPerLaneCap];

    // These four fields have only local GPU producers/consumers. Keep
    // peer-visible workspace state in IPC; choose the control allocation
    // through uniform shared pointers so both A/B modes run one kernel.
    struct ControlPointers {
        uint32_t* l1_arrival;
        uint64_t* l2_mask;
        uint32_t* l1_ticket;
        uint32_t* l2_ticket;
        uint32_t* dispatch_grid_sync;
        uint32_t* cross_role_grid_sync;
        uint32_t* combine_grid_sync;
    };
    __shared__ ControlPointers control;
    if (thread_idx==0) {
        const auto control_off=w4a8_bm64_control_offset(static_cast<uint64_t>(l2_out_end-local_buffer));
        W4A8LocalControl cached(local_buffer+control_off,workspace.num_max_pool_blocks);
        control.l1_arrival=use_cached_local_control?cached.l1_arrival():workspace.get_l1_arrival_count_ptr();
        control.l2_mask=use_cached_local_control?cached.l2_mask():workspace.get_l2_arrival_mask_ptr();
        control.l1_ticket=use_cached_local_control?cached.l1_ticket():workspace.get_l1_preempt_ticket_ptr();
        control.l2_ticket=use_cached_local_control?cached.l2_ticket():workspace.get_l2_preempt_ticket_ptr();
        const bool local_grid_sync = kPairM && use_cached_local_control;
        control.dispatch_grid_sync = local_grid_sync ? cached.grid_sync(0)
            : workspace.get_grid_sync_count_ptr<kSplitDispatchGridSyncIndex>();
        control.cross_role_grid_sync = local_grid_sync ? cached.grid_sync(1)
            : workspace.get_grid_sync_count_ptr<kSplitCrossRoleGridSyncIndex>();
        control.combine_grid_sync = local_grid_sync ? cached.grid_sync(2)
            : workspace.get_grid_sync_count_ptr<kSplitCombineGridSyncIndex>();
    }
    __syncthreads();

    // KA-W4A8-BM64-FUSED-PHASE: A LDS and the 64*13 ratio table share one
    // align(256) object so A stays at LDS offset 0. The ratio table is live
    // during the L2 K-group loop, so it cannot overlay the 8192-byte A LDS.
    constexpr uint32_t kPairedTailRows = kW8MergedTailRows;
    constexpr uint32_t kAStageRows = kPairM ? 2 * BLOCK_M : BLOCK_M;
    constexpr uint32_t kMathRows = kAStageRows + (kPairM ? kPairedTailRows : 0);
    // The additional M16 A fragment is loaded into registers, outside these two banks.
    constexpr uint32_t kALdsBytes = kAStageRows * BLOCK_K * 2;
    static_assert(!kPairM || kMathRows * kNumMathWarps * sizeof(float) <= kALdsBytes,
                  "the L1 epilogue's row maxima overlay the released A banks");
    // KA-W4A8-L1-NGROUP: 组宽必须等于 L1 一个组产出的列数，否则 L2 读 A scale 的行距错。
    constexpr uint32_t kGroupK = kL1GroupOutCols;
    constexpr uint32_t kScaleStride = (L2_SHAPE_K / kGroupK) + 1;
    constexpr uint32_t kScaleBytes = kPairM
        ? ((kMathRows * (L2_SHAPE_K / kGroupK) * sizeof(float) + 255u) / 256u) * 256u
        : BLOCK_M * kScaleStride * sizeof(float);
    static_assert(L2_SHAPE_K % kGroupK == 0, "L2 K must split into equal quant groups");
    static_assert((kPairM || kScaleBytes <= 3328) && kScaleBytes % 256 == 0,
                  "ratio table must not exceed the 256-column layout, 256-aligned");
    // KA-W4A8-SCATTER-DESC-LDS: one 64-bit destination address per math row.
    // Written before the L2 GEMM, consumed after it,
    // so the GEMM K loop hides the metadata fetch that the scatter used to pay
    // per row (SQTT: 1046 + 859 clk/row at the two vmcnt(0) drains).
    constexpr uint32_t kL2DescRows = kMathRows;
    constexpr uint32_t kL2DescBytes = kL2DescRows * sizeof(uint64_t);
    __shared__ __align__(256) char smem_gemm[kALdsBytes + kScaleBytes + kL2DescBytes];
    char* smem_w4a8_a_lds = smem_gemm;
    float* smem_group_scale = reinterpret_cast<float*>(smem_gemm + kALdsBytes);
    uint64_t* smem_l2_desc = reinterpret_cast<uint64_t*>(smem_gemm + kALdsBytes + kScaleBytes);
    static_assert((kALdsBytes + kScaleBytes) % 8 == 0,
                  "scatter descriptor area must stay 8-byte aligned");

    // =====================================================================
    // Zero SMEM and workspace
    // =====================================================================
    for (uint32_t i = thread_idx; i < smem_uniform.num_experts; i += kNumThreads)
        smem_expert_count[i] = 0;

    // Zero the L1 arrival mask. This kernel does not use l2_quant_done.
    if (!is_dispatch_block) {
        for (uint32_t i = thread_idx; i < smem_uniform.kNumPoolBlocks; i += kNumThreads) {
            *(control.l2_mask + i) = 0ull;
        }
    }
    // KA-W4A8-FULL-PREEMPT: the two ticket counters are left at 0 by the
    // previous launch's tail (see the combine section); the host allocation
    // memset covers the first launch, so no per-launch reset is needed here.
    __syncthreads();

    // =====================================================================
    // BM64 uses receiver-local count reconstruction: one marker per source
    // rank, independently of the dispatch CTA count and the E/P pull split.
    // =====================================================================
    using Scheduler = MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        0, 0,  // Runtime grid/dispatch counts, supplied to the scheduler below.
        kW4A8ExpertsPerLaneCap,
        kL2PreemptTail,
        kSpinTrap,
        kL1NGroup, true, kShareSchedulerTables, kPairM,
        /*kL2LargeMFirst=*/kPairM && kBf8Weights>;
    watchdog_mark<kWatchdog>(watchdog, 4);
    const uint32_t scheduler_table_idx = kShareSchedulerTables ? 0 : warp_idx;
    Scheduler scheduler(workspace, num_experts_per_rank, num_ranks,
                        smem_expert_counts + scheduler_table_idx * kWarpSizeLocal * kW4A8ExpertsPerLaneCap,
                        num_ctas, num_dispatch_ctas);

    // =====================================================================
    // DISPATCH BLOCKS: all four warps do dispatch work
    // =====================================================================
    if (is_dispatch_block) {
        DG_DBUG_PRINTF_IF(thread_idx == 0 && dispatch_sm_idx == 0,
                          "[DBUG] DSP-SPLIT r=%d entered dispatch, dsms=%u\n",
                          rank_idx, num_dispatch_ctas);

        auto read_topk_idx = [&](auto process) {
            #pragma unroll
            for (uint32_t i = (dispatch_sm_idx * kNumTotalWarps + warp_idx) * kNumTokensPerWarp;
                 i < static_cast<uint32_t>(num_tokens);
                 i += num_dispatch_ctas * kNumTotalWarps * kNumTokensPerWarp) {
                int expert_idx = -1;
                if (i + (lane / kNumTopk) < static_cast<uint32_t>(num_tokens) && lane < kNumActivateLanes) {
                    expert_idx = static_cast<int>(
                        *(slices.input_topk_idx_buffer.get_data_buffer<int64_t>(i) + lane));
                    if (expert_idx >= 0)
                        process(i * kNumTopk + lane, expert_idx);
                }
                // __syncwarp();
            }
        };

        // ① Count tokens per expert
        read_topk_idx([&](uint32_t token_topk_idx, int expert_idx) {
            __hip_atomic_fetch_add(smem_expert_count + expert_idx, 1u,
                                   __ATOMIC_RELAXED, __memory_scope_work_group);
        });
        // __syncwarp();
        __syncthreads();  // replaced sync_dispatch("D#1")

        // ② Stake out per-expert SM offsets
        for (uint32_t i = thread_idx; i < smem_uniform.num_experts; i += kNumThreads) {
            const uint64_t send_value = (1ull << 32) | static_cast<uint64_t>(smem_expert_count[i]);
            smem_expert_count[i] = static_cast<uint32_t>(
                atomicAdd_system(reinterpret_cast<unsigned long long*>(
                    workspace.get_expert_send_count_ptr(i)), send_value));
        }
        __syncthreads();  // replaced sync_dispatch("D#2")

        // ③ Write source token-topk indices to remote ranks
        read_topk_idx([&](uint32_t token_topk_idx, int expert_idx) {
            const auto dst_rank_idx = expert_idx / num_experts_per_rank;
            const auto dst_local_expert_idx = expert_idx % num_experts_per_rank;
            const auto dst_slot = __hip_atomic_fetch_add(smem_expert_count + expert_idx, 1u,
                                   __ATOMIC_RELAXED, __memory_scope_work_group);
            const auto dst_ptr = workspace.get_src_token_topk_idx_ptr(
                dst_local_expert_idx, sym.rank_idx, dst_slot);
            *static_cast<uint32_t*>(sym_map(const_cast<uint32_t*>(dst_ptr), dst_rank_idx)) = token_topk_idx;
        });

        // Publish every writer's send_count / remote source-index stores
        // before the local join and the single-CTA cross-rank barrier.
        __threadfence_system();
        __syncthreads();
        grid_sync<kSpinTrap, kWatchdog>(control.dispatch_grid_sync,
                  num_dispatch_ctas, watchdog);
        __syncthreads();

        // One rank-barrier participant per rank. The following local join
        // holds every other dispatch CTA until CTA0 has crossed tag1.
        if (dispatch_sm_idx == 0)
            rank_barrier<kSpinTrap, kWatchdog>(signal_buffers, rank_idx, num_ranks,
                                    kSplitBeforePullBarrierTag, watchdog);
        grid_sync<kSpinTrap, kWatchdog>(control.dispatch_grid_sync,
                  num_dispatch_ctas, watchdog);
        __syncthreads();

        // Pull source send_count rows and rebuild receive counts locally.
        // Tag1 guarantees completeness; hi32 != 0 only detects a stale zero.
        // Exactly one thread owns each (source, local expert), even for zero
        // token counts. Source dispatch counts are not copied into recv_sum.
        watchdog_mark<kWatchdog>(watchdog, 4);
        for (uint32_t src = dispatch_sm_idx;
             src < static_cast<uint32_t>(num_ranks); src += num_dispatch_ctas) {
            const auto* src_send = reinterpret_cast<volatile const uint64_t*>(
                sym_map(workspace.get_expert_send_count_ptr(
                            static_cast<uint32_t>(rank_idx) * num_experts_per_rank), src));
            for (uint32_t e = thread_idx;
                 e < static_cast<uint32_t>(num_experts_per_rank); e += kNumThreads) {
                uint64_t status = 0;
                long long start_time = 0;
                if constexpr (kSpinTrap != 0)
                    start_time = clock64();
                do {
                    status = __hip_atomic_load(src_send + e, __ATOMIC_ACQUIRE,
                                               __HIP_MEMORY_SCOPE_SYSTEM);
                    if (static_cast<uint32_t>(status >> 32) != 0)
                        break;
                    if constexpr (kSpinTrap != 0) {
                        if (clock64() - start_time > kSpinTrapCycles)
                            mega_spin_trap("pull_send_count", src, e,
                                           static_cast<uint32_t>(rank_idx),
                                           static_cast<uint32_t>(status >> 32), status, 0);
                    }
                    __builtin_amdgcn_s_sleep(1);
                } while (true);
                __hip_atomic_store(workspace.get_expert_recv_count_ptr(src, e),
                                   status & 0xffffffffull, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_AGENT);
                atomicAdd_system(reinterpret_cast<unsigned long long*>(
                                     workspace.get_expert_recv_count_sum_ptr(e)),
                                 (1ull << 32) | (status & 0xffffffffull));
            }
        }
        __syncthreads();
    }

    // Receive counts are rebuilt. Every CTA follows the original E/P pull.
    grid_sync<kSpinTrap, kWatchdog>(control.cross_role_grid_sync, num_ctas, watchdog);
    __syncthreads();
    w4a8_stamp_span(block_span, time_on, thread_idx, sm_idx, &W4A8BlockSpan::t_pull_go);
    watchdog_mark<kWatchdog>(watchdog, 10);

    // ⑦ Token / SF pull. One wave owns token_idx, token_idx+stride, ...
    scheduler.fetch_expert_recv_count();
    if (time_on && sm_idx == 0 && expert_tokens != nullptr) {
        for (uint32_t e = warp_idx; e < static_cast<uint32_t>(num_experts_per_rank);
             e += kNumTotalWarps) {
            const uint32_t ntok = scheduler.get_num_tokens(e);
            if (lane == 0) expert_tokens[e] = ntok;
        }
    }

    // KA-W4A8-PULL-LDS-RECV: recv_count[rank][local expert] goes into LDS once.
    // A wave's tokens are 864 apart and an expert has ~T*6/epr tokens, so the
    // per-expert cache in the callback misses on almost every token and used
    // to reload global memory each time. smem_expert_count is dead here: only
    // ①–③ use it, ④ ends with __syncthreads, and the other blocks only zero
    // it. It holds num_experts = num_ranks * epr entries, the table's size.
    // recv_count is visible after S3 for the same reason the old per-token
    // load was: every rank's ⑤ is fenced by its rank_barrier(1).
    uint32_t* smem_recv_count = smem_expert_count;
    for (uint32_t i = thread_idx; i < smem_uniform.num_experts; i += kNumThreads)
        smem_recv_count[i] = static_cast<uint32_t>(workspace.get_expert_recv_count_ptr()[i]);
    __syncthreads();

    // KA-W4A8-PULL-PEER-REG: SymBuffer::map loads peer_buffer_ptrs[] from the
    // sym_buffer header (uncached global) on every call, one round trip
    // per map. Lane j keeps peer[j] - peer[me] for rank j (and j + 64 in the
    // second slot). The callback takes it with readlane on a uniform rank.
    int64_t peer_delta[kMaxRanksPerLane];
    {
        const uint8_t* self_base = sym.peer_buffer_ptrs[sym.rank_idx];
        #pragma unroll
        for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
            const uint32_t j = i * 64 + lane;
            peer_delta[i] = (i < smem_uniform.kNumRanksPerLane &&
                             j < static_cast<uint32_t>(num_ranks))
                ? static_cast<int64_t>(reinterpret_cast<uintptr_t>(sym.peer_buffer_ptrs[j]) -
                                       reinterpret_cast<uintptr_t>(self_base))
                : 0;
        }
    }
    auto peer_delta_of = [&](uint32_t rank) -> int64_t {
        const uint32_t r = __builtin_amdgcn_readfirstlane(rank);
        uint64_t sel = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kMaxRanksPerLane; ++i)
            if (r / 64 == i) sel = static_cast<uint64_t>(peer_delta[i]);
        const uint32_t lo = __builtin_amdgcn_readlane(static_cast<uint32_t>(sel), r % 64);
        const uint32_t hi = __builtin_amdgcn_readlane(static_cast<uint32_t>(sel >> 32), r % 64);
        return static_cast<int64_t>((static_cast<uint64_t>(hi) << 32) | lo);
    };

    // KA-W4A8-L1-PREPULL: the token walk lives in the scheduler
    // (for_each_pulled_token). The callback body is the old pull loop body:
    // per-expert rank-count cache (now from LDS), round-robin rank selection,
    // P2P / SF / weight copies, metadata + l1_arrival_count publish.
    const uint32_t wave_token0 = sm_idx * kNumTotalWarps + warp_idx;
    // P2P copy: nontemporal load/store to bypass L1 cache
    // Use vec<int32_t, 4> (GCC vector type) instead of int4 (HIP_vector_type)
    // because __builtin_nontemporal_load/store only supports integer/float/vector types.
    using vec4i = __attribute__((__vector_size__(16))) int32_t;
    constexpr uint32_t kNumInt4 = kHidden / 16;
    constexpr uint32_t kPullIters = kNumInt4 / kWarpSizeLocal;
    static_assert(kNumInt4 % kWarpSizeLocal == 0,
                  "token pull iters must cover kHidden");
    auto run_pull = [&](uint32_t expert_begin, uint32_t expert_end, uint32_t wave_stride) {
        int      cached_expert_idx = -1;
        uint32_t stored_rank_count[kMaxRanksPerLane] = {};
        // KA-W4A8-PULL-DEFER: token i's stores and its l1_arrival_count
        // release move into token i+1's callback. Its payload stays in
        // registers until token i+1's src index load is issued. The stores
        // then drain under that load's wait, and the release atomic drains
        // under token i+1's payload wait. Each token waits twice (index,
        // payload) instead of four times (WAR on the previous store's
        // registers at the loop head, index, payload, stores before the
        // release). The release still follows all of token i's stores: the
        // index wait is vmcnt(0), and the RELEASE atomic orders them again.
        // The last token is flushed after the walk. Everything pending is
        // wave-uniform except the payload, which is per lane.
        bool     has_pending = false;
        uint32_t pend_block = 0, pend_pool_token = 0;
        uint32_t pend_rank = 0, pend_src_token = 0, pend_topk = 0;
        float    pend_sf = 0.0f, pend_w = 0.0f;
        vec4i    pend_buf[kPullIters];
        vec4i*   pend_dst[kPullIters];
        struct PullToken { uint32_t rank, src, topk, pool, block; };
        PullToken first_token{};
        bool has_first_token=false;
        auto pull_pair = [&](PullToken a,PullToken b,bool second) {
            if constexpr ((DG_W4A8_RUNTIME_OPT & 2)!=0) {
                const int64_t da=peer_delta_of(a.rank), db=peer_delta_of(b.rank);
                const auto* pa=reinterpret_cast<const vec4i*>(
                    reinterpret_cast<const uint8_t*>(slices.input_token_buffer.get_data_buffer(a.src))+da);
                const auto* pb=reinterpret_cast<const vec4i*>(
                    reinterpret_cast<const uint8_t*>(slices.input_token_buffer.get_data_buffer(b.src))+db);
                vec4i va[kPullIters],vb[kPullIters];
                #pragma unroll
                for (uint32_t k=0;k<kPullIters;++k) {
                    const uint32_t j=lane+k*kWarpSizeLocal;
                    va[k]=__builtin_nontemporal_load(pa+j);
                    if (second) vb[k]=__builtin_nontemporal_load(pb+j);
                }
                float sa=0,sb=0,wa=0,wb=0;
                if (lane==0) {
                    sa=__builtin_nontemporal_load(reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(slices.input_sf_buffer.get_data_buffer<float>(a.src))+da));
                    if (second) sb=__builtin_nontemporal_load(reinterpret_cast<const float*>(
                        reinterpret_cast<const uint8_t*>(slices.input_sf_buffer.get_data_buffer<float>(b.src))+db));
                    if constexpr ((DG_W4A8_RUNTIME_OPT & 4)==0) {
                        wa=__builtin_nontemporal_load(reinterpret_cast<const float*>(
                            reinterpret_cast<const uint8_t*>(slices.input_topk_weights_buffer.get_data_buffer<float>(a.src*kNumTopk+a.topk))+da));
                        if (second) wb=__builtin_nontemporal_load(reinterpret_cast<const float*>(
                            reinterpret_cast<const uint8_t*>(slices.input_topk_weights_buffer.get_data_buffer<float>(b.src*kNumTopk+b.topk))+db));
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                auto* qa=reinterpret_cast<vec4i*>(slices.l1_token_buffer.get_data_buffer<uint8_t>(a.pool));
                auto* qb=reinterpret_cast<vec4i*>(slices.l1_token_buffer.get_data_buffer<uint8_t>(b.pool));
                #pragma unroll
                for (uint32_t k=0;k<kPullIters;++k) {
                    const uint32_t j=lane+k*kWarpSizeLocal;
                    __builtin_nontemporal_store(va[k],qa+j);
                    if (second) __builtin_nontemporal_store(vb[k],qb+j);
                }
                if (lane==0) {
                    __builtin_nontemporal_store(sa,slices.l1_sf_buffer.get_data_buffer<float>(a.pool));
                    if constexpr ((DG_W4A8_RUNTIME_OPT & 4)==0)
                        __builtin_nontemporal_store(wa,slices.l1_topk_weights_buffer.get_data_buffer<float>(a.pool));
                    auto* ma=workspace.get_token_src_metadata_ptr(a.pool);
                    ma->rank_idx=a.rank;ma->token_idx=a.src;ma->topk_idx=a.topk;
                    if (second) {
                        __builtin_nontemporal_store(sb,slices.l1_sf_buffer.get_data_buffer<float>(b.pool));
                        if constexpr ((DG_W4A8_RUNTIME_OPT & 4)==0)
                            __builtin_nontemporal_store(wb,slices.l1_topk_weights_buffer.get_data_buffer<float>(b.pool));
                        auto* mb=workspace.get_token_src_metadata_ptr(b.pool);
                        mb->rank_idx=b.rank;mb->token_idx=b.src;mb->topk_idx=b.topk;
                    }
                }
                // All lanes finish their stores before either ready release.
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                if (lane==0) {
                    __hip_atomic_fetch_add((control.l1_arrival + a.block),1,
                                           __ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
                    if (second) __hip_atomic_fetch_add((control.l1_arrival + b.block),1,
                                           __ATOMIC_RELEASE,__HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        };
        auto store_pending = [&]() {
            if (!has_pending) return;
            #pragma unroll
            for (uint32_t k = 0; k < kPullIters; ++k)
                __builtin_nontemporal_store(pend_buf[k], pend_dst[k]);
            if (lane == 0) {
                __builtin_nontemporal_store(pend_sf, slices.l1_sf_buffer.get_data_buffer<float>(pend_pool_token));
                if constexpr ((DG_W4A8_RUNTIME_OPT & 4)==0)
                    __builtin_nontemporal_store(pend_w, slices.l1_topk_weights_buffer.get_data_buffer<float>(pend_pool_token));
                auto* meta = workspace.get_token_src_metadata_ptr(pend_pool_token);
                meta->rank_idx = pend_rank;
                meta->token_idx = pend_src_token;
                meta->topk_idx = pend_topk;
            }
        };
        auto release_pending = [&]() {
            if (has_pending && lane == 0)
                __hip_atomic_fetch_add(
                    (control.l1_arrival + pend_block), 1,
                    __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            has_pending = false;
        };
        scheduler.for_each_pulled_token(
            expert_begin, expert_end, wave_token0, wave_stride,
            [&](uint32_t cur_expert, uint32_t token_idx_in_expert,
                uint32_t pool_token_idx, uint32_t pool_block_idx) {
            const int current_expert_idx = static_cast<int>(cur_expert);
            if (cached_expert_idx != current_expert_idx) {
                cached_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                    if (i >= smem_uniform.kNumRanksPerLane) break;
                    const uint32_t j = i * 64 + lane;
                    stored_rank_count[i] = j < static_cast<uint32_t>(num_ranks) ?
                        smem_recv_count[j * static_cast<uint32_t>(num_experts_per_rank) +
                                        static_cast<uint32_t>(current_expert_idx)] : 0;
                }
            }

            // Round-robin rank selection
            uint32_t current_rank_in_expert_idx = 0;
            uint32_t remaining[kMaxRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kMaxRanksPerLane; ++i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank = 0;
            long long rank_sel_t0 = 0;
            if constexpr (kSpinTrap != 0)
                rank_sel_t0 = clock64();

            while (true) {
                uint32_t num_actives_in_lane = 0;
                uint32_t min_in_lane = 0xffffffff;
                #pragma unroll
                for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                    if (i >= smem_uniform.kNumRanksPerLane) break;
                    num_actives_in_lane += (remaining[i] > 0);
                    if (remaining[i] > 0)
                        min_in_lane = constexpr_min(min_in_lane, remaining[i]);
                }
                const uint32_t num_active_ranks = warp_reduce_sum(num_actives_in_lane);
                const uint32_t length = warp_reduce_min(min_in_lane);
                const uint32_t num_round_tokens = length * num_active_ranks;
                if constexpr (kSpinTrap != 0) {
                    if (clock64() - rank_sel_t0 > kSpinTrapCycles) {
                        // a=expert b=token_in_expert c=slot d=num_active_ranks
                        if (lane == 0)
                            mega_spin_trap("pull_rank_select", cur_expert, token_idx_in_expert,
                                           slot_idx, num_active_ranks, 0, 0);
                        else
                            while (true) __builtin_amdgcn_s_sleep(127);
                    }
                } else {
                    (void)rank_sel_t0;
                }
                if (slot_idx < num_round_tokens) {
                    const uint32_t slot_idx_in_round = slot_idx % num_active_ranks;
                    uint32_t num_seen = 0;
                    current_rank_in_expert_idx = 0;
                    #pragma unroll
                    for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                        if (i >= smem_uniform.kNumRanksPerLane) break;
                        const uint64_t mask = __ballot(remaining[i] > 0);
                        const uint32_t mask32 = static_cast<uint32_t>(mask >> (i * 64));
                        const uint32_t num_active_lanes = __popc(mask32);
                        if (slot_idx_in_round >= num_seen && slot_idx_in_round < num_seen + num_active_lanes) {
                            uint32_t m = mask32;
                            for (uint32_t s = 0; s < slot_idx_in_round - num_seen; ++s)
                                m &= ~(1u << (__ffs(m) - 1));
                            current_rank_in_expert_idx = i * 64 + (__ffs(m) - 1);
                        }
                        num_seen += num_active_lanes;
                    }
                    token_idx_in_rank = offset + (slot_idx / num_active_ranks);
                    break;
                }
                slot_idx -= num_round_tokens;
                offset += length;
                #pragma unroll
                for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                    if (i >= smem_uniform.kNumRanksPerLane) break;
                    remaining[i] -= constexpr_min(remaining[i], length);
                }
            }

            const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                current_expert_idx, current_rank_in_expert_idx, token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx  = src_token_topk_idx % kNumTopk;

            if constexpr ((DG_W4A8_RUNTIME_OPT & 2)!=0) {
                PullToken current{current_rank_in_expert_idx,src_token_idx,src_topk_idx,pool_token_idx,pool_block_idx};
                if (!has_first_token) { first_token=current;has_first_token=true; }
                else { pull_pair(first_token,current,true);has_first_token=false; }
                return;
            }

            // KA-W4A8-PULL-DEFER: the previous token's stores issue behind this
            // token's index load.
            store_pending();

            // KA-W4A8-PULL-PEER-REG: same address as sym.map(ptr, rank), without
            // reloading peer_buffer_ptrs[]. The rank is wave-uniform.
            const int64_t src_delta = peer_delta_of(current_rank_in_expert_idx);
            auto remote_of = [&](const void* p) -> const uint8_t* {
                return static_cast<const uint8_t*>(p) + src_delta;
            };
            const uint8_t* remote_token_ptr =
                remote_of(slices.input_token_buffer.get_data_buffer(src_token_idx));
            uint8_t* local_l1_ptr = slices.l1_token_buffer.get_data_buffer<uint8_t>(pool_token_idx);
            // KA-W4A8-PULL-BURST: one tmp lets RA reuse one vec4 and emit
            // load/wait/store. Keep the token results and dst pointers live
            // across the barrier so the flat_loads issue before one vmcnt(0).
            // The SF and topk weight loads join the same burst (lane 0 loads,
            // lane 0 stores after the wait).
            vec4i buf[kPullIters];
            vec4i* dst[kPullIters];
            const float* remote_sf_ptr = reinterpret_cast<const float*>(
                remote_of(slices.input_sf_buffer.get_data_buffer<float>(src_token_idx)));
            const float* remote_weight_ptr = reinterpret_cast<const float*>(
                remote_of(slices.input_topk_weights_buffer.get_data_buffer<float>(0) + src_token_topk_idx));
            // KA-W4A8-PULL-DEFER: the previous token's release goes here. The
            // empty asm consumes the index first, so its wait (which also
            // drains the previous token's stores) lands before the atomic.
            // Without it the compiler sinks the index use past the lane-0
            // branch and waits there with vmcnt(0), which also pays the
            // atomic's round trip before the payload loads issue.
            asm volatile("" ::"v"(src_token_topk_idx));
            release_pending();
            #pragma unroll
            for (uint32_t k = 0; k < kPullIters; ++k) {
                const uint32_t i = lane + k * kWarpSizeLocal;
                dst[k] = reinterpret_cast<vec4i*>(local_l1_ptr) + i;
                buf[k] = __builtin_nontemporal_load(
                    reinterpret_cast<const vec4i*>(remote_token_ptr) + i);
            }
            // Lane 0 only: an all-lane load of one uncached remote address
            // is not merged into one request.
            float sf_val = 0.0f;
            float w_val = 0.0f;
            if (lane == 0) {
                sf_val = __builtin_nontemporal_load(remote_sf_ptr);
                if constexpr ((DG_W4A8_RUNTIME_OPT & 4)==0)
                    w_val = __builtin_nontemporal_load(remote_weight_ptr);
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            __builtin_amdgcn_sched_barrier(0);
            // KA-W4A8-PULL-DEFER: hold this token; the next callback (or the
            // flush below) stores and releases it.
            #pragma unroll
            for (uint32_t k = 0; k < kPullIters; ++k) {
                pend_buf[k] = buf[k];
                pend_dst[k] = dst[k];
            }
            pend_sf = sf_val;
            pend_w = w_val;
            pend_block = pool_block_idx;
            pend_pool_token = pool_token_idx;
            pend_rank = current_rank_in_expert_idx;
            pend_src_token = src_token_idx;
            pend_topk = src_topk_idx;
            has_pending = true;
            });
        if constexpr ((DG_W4A8_RUNTIME_OPT & 2)!=0) {
            if (has_first_token) pull_pair(first_token,first_token,false);
        } else {
            store_pending();
            release_pending();
        }
    };

    // E/P are runtime knobs: one kernel instance covers every split.
    const uint32_t epr_u = static_cast<uint32_t>(num_experts_per_rank);
    const uint32_t pull_ctas_u = static_cast<uint32_t>(pull_ctas);
    if (pull_ctas_u == 0) {
        // Legacy full pull: every wave walks the whole expert range.
        run_pull(0, epr_u, num_ctas * kNumTotalWarps);
    } else {
        // Pre-pull: every wave pulls experts [0, min(E, epr)). The pull group
        // (sm_idx < P) then continues with [min(E, epr), epr) at stride 4P.
        const uint32_t e_u = static_cast<uint32_t>(prepull_experts);
        const uint32_t seg1_end = (e_u < epr_u) ? e_u : epr_u;
        run_pull(0, seg1_end, num_ctas * kNumTotalWarps);
        if (sm_idx < pull_ctas_u)
            run_pull(seg1_end, epr_u, pull_ctas_u * kNumTotalWarps);
    }

    // This block's pull is done. Other blocks may still be pulling.
    // l1_arrival_count is the per-tile wait; there is no grid_sync here.
    __syncthreads();

    // KA-W4A8-L1-PREPULL: pull-group CTAs (sm_idx < P) skip L1 and go straight
    // to L2. All other CTAs claim L1 tiles from the global ticket; L1 and L2
    // are fully preemptive, so there is no static sm_idx - P stride partition.
    const bool is_pull_block = (pull_ctas_u > 0) && (sm_idx < pull_ctas_u);
    uint32_t gemm_slot = 0;
    w4a8_stamp_span(block_span, time_on, thread_idx, sm_idx, &W4A8BlockSpan::t_l1_enter);
    // KA-W4A8-FULL-PREEMPT: L1 work units are claimed from a global ticket
    // (not a static `block_idx += kL1Stride` walk); the same applies to L2.
    auto run_l1_tile = [&](uint32_t expert_idx,
                           uint32_t num_k_blocks,
                           uint32_t m_blk, uint32_t n_grp) {
            (void)num_k_blocks;
            // KA-W4A8-L1-NGROUP: n_grp 是 L1 工作单元号（kL1NGroup 个 n_blk）。
            // kL1NGroup == 1 时它就是 n_blk，路径与改前逐条相同。
            const uint32_t n_blk = n_grp * kL1NGroup;
            const uint32_t valid_m = [&] {
                if constexpr (kPairM)
                    return __builtin_amdgcn_readfirstlane(
                        scheduler.template get_valid_paired_m<kPairedTailRows>());
                else
                    return scheduler.get_valid_m();
            }();
            if constexpr (kPairM) {
                if (valid_m == 0) return;
            }
            const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_blk;
            const uint32_t m_idx = pool_block_idx * BLOCK_M;

            // KA-W4A8-BLOCK-TIMER: t_sched is when this block takes the tile.
            const uint64_t t_sched = time_on ? clock64() : 0;
            watchdog_mark<kWatchdog>(watchdog, 20, expert_idx, m_blk, n_blk);
            // ============ L1 GEMM ============
            if (epilogue_warp_idx == 0 && lane == 0) {
                volatile const uint32_t* vptr = (control.l1_arrival + pool_block_idx);
                const uint32_t expected = valid_m < BLOCK_M ? valid_m : BLOCK_M;
                watchdog_mark<kWatchdog>(watchdog, 5, expert_idx, m_blk, pool_block_idx, vptr, expected);
                long long t0 = 0;
                if constexpr (kSpinTrap != 0)
                    t0 = clock64();
                while (__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                          __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
                    if constexpr (kSpinTrap != 0) {
                        if (clock64() - t0 > kSpinTrapCycles) {
                            // a=expert b=m c=n d=pool e=expected f=got
                            mega_spin_trap("L1wait", expert_idx, m_blk, n_blk, pool_block_idx,
                                           expected, __hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                                                       __HIP_MEMORY_SCOPE_SYSTEM));
                        }
                    } else {
                        (void)t0;
                    }
                    __builtin_amdgcn_s_sleep(0);
                    prof_snop_run<2>();  // KA-PROF-SNOP L1wait
                }
                if constexpr (kPairM) {
                    if (valid_m > BLOCK_M) {
                        const uint32_t expected_second = constexpr_min(valid_m - BLOCK_M, BLOCK_M);
                        watchdog_mark<kWatchdog>(watchdog, 5, expert_idx, m_blk,
                            pool_block_idx + 1, vptr + 1, expected_second);
                        while (__hip_atomic_load(vptr + 1, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_SYSTEM) != expected_second) {
                            __builtin_amdgcn_s_sleep(0);
                        }
                    }
                    if (valid_m > 2 * BLOCK_M) {
                        const uint32_t expected_third = valid_m - 2 * BLOCK_M;
                        watchdog_mark<kWatchdog>(watchdog, 5, expert_idx, m_blk,
                            pool_block_idx + 2, vptr + 2, expected_third);
                        while (__hip_atomic_load(vptr + 2, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_SYSTEM) != expected_third) {
                            __builtin_amdgcn_s_sleep(0);
                        }
                    }
                }
                watchdog_mark<kWatchdog>(watchdog, 20, expert_idx, m_blk, n_blk);
            }
            __syncthreads();
            const uint64_t t_ready = time_on ? clock64() : 0;

            if (valid_m == 0) {
                __syncthreads();
                if (time_on && thread_idx == 0) {
                    w4a8_store_gemm_time(
                        gemm_time, gemm_time_cap, sm_idx, gemm_slot,
                        1u, expert_idx, m_blk, n_blk, 0,
                        t_ready - t_sched, 0);
                }
                gemm_slot += 1;
                return;
            }

            // L1 GEMM setup
            const char* matrixA = reinterpret_cast<const char*>(
                slices.l1_token_buffer.get_data_buffer(m_idx));
            // HIPC N32 packed B: expert = N*K/2 bytes; n_blk = 32*BLOCK_N bytes.
            constexpr uint32_t kPackedBytesPerNBlockL1 = 32u * BLOCK_N;
            const char* matrixB = reinterpret_cast<const char*>(
                l1_weights
                + static_cast<uint64_t>(expert_idx) * (static_cast<uint64_t>(L1_SHAPE_N) * L1_SHAPE_K / 2)
                + static_cast<uint64_t>(n_blk) * kPackedBytesPerNBlockL1);
            const float* matrixA_scale = slices.l1_sf_buffer.get_data_buffer<float>(m_idx);
            const float* matrixB_scale = l1_weights_scale + expert_idx * L1_SHAPE_N
                + n_blk * BLOCK_N;
            // KA-W4A8-BM64-FUSED-PHASE: SiLU and the 256-column group quant
            // run on C_reg. The arrival bit means this tile's int8 and scale
            // are visible, not that l1_output bf16 was stored.
            int8_t* y_i8 = slices.l2_token_buffer.get_data_buffer<int8_t>(m_idx);
            float* y_sf = slices.l2_sf_buffer.get_data_buffer<float>(m_idx);
            constexpr int32_t kOutColsPerNBlk = BLOCK_N / 2;
            // KA-W4A8-L1-NGROUP: sf 每行 kNumL1Groups 个（每 768 列一个），必须等于
            // L2 groupwise 的 K_GROUPS，否则 L2 读 A scale 的行距错。256 路径下
            // kNumL1Groups == kIntermediateHidden / (BLOCK_N/2)，与改前同值。
            constexpr int32_t kSfStride = static_cast<int32_t>(kNumL1Groups);
            // asm volatile("s_setprio 3");

            if constexpr (kPairM) {
                wfp4a8::w8::l1<kFastFp4Activation>(
                    reinterpret_cast<const int8_t*>(matrixA), reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale, valid_m, y_i8, y_sf, n_blk, smem_w4a8_a_lds,
                    activation_clamp, fast_math);
            } else {
                if constexpr (kL1NGroup == 1) {
                    gemm_wfp4a8_bm64_oneshot_silu_quant<BLOCK_M, BLOCK_N, BLOCK_K,
                                                        32, kNumMathWarps, kL1PipeStage, kNWavesPin,
                                                        kBf8Weights>(
                        reinterpret_cast<const int8_t*>(matrixA),
                        reinterpret_cast<const int8_t*>(matrixB),
                        matrixA_scale, matrixB_scale,
                        static_cast<int32_t>(valid_m),
                        static_cast<int>(L1_SHAPE_N),
                        static_cast<int>(L1_SHAPE_K),
                        y_i8, y_sf,
                        static_cast<int32_t>(n_blk) * kOutColsPerNBlk,
                        static_cast<int32_t>(n_blk),
                        static_cast<int32_t>(kIntermediateHidden),
                        kSfStride,
                        smem_w4a8_a_lds,
                        activation_clamp, kFastFp4Activation || fast_math);
                } else {
                    gemm_wfp4a8_bm64_silu_quant_g768<BLOCK_M, BLOCK_N, BLOCK_K,
                                                     32, kNumMathWarps, kL1PipeStage, kNWavesPin,
                                                     static_cast<int>(kL1NGroup), kBf8Weights>(
                        reinterpret_cast<const int8_t*>(matrixA),
                        reinterpret_cast<const int8_t*>(matrixB),
                        matrixA_scale, matrixB_scale,
                        static_cast<int32_t>(valid_m),
                        static_cast<int>(L1_SHAPE_N),
                        static_cast<int>(L1_SHAPE_K),
                        y_i8, y_sf,
                        static_cast<int32_t>(n_grp) * (kOutColsPerNBlk * kL1NGroup),
                        static_cast<int32_t>(n_grp),
                        static_cast<int32_t>(kIntermediateHidden),
                        kSfStride,
                        smem_w4a8_a_lds,
                        w4a8_l1_cta_park,
                        activation_clamp, fast_math);
                }
            }

            // Signal L1 arrival (store-release, system scope)
            // asm volatile("s_setprio 1");
            __syncthreads();
            const uint64_t t_gemm = time_on ? clock64() : 0;
            if (time_on && thread_idx == 0) {
                w4a8_store_gemm_time(
                    gemm_time, gemm_time_cap, sm_idx, gemm_slot,
                    1u, expert_idx, m_blk, n_blk, valid_m,
                    t_ready - t_sched, t_gemm - t_ready);
            }
            gemm_slot += 1;
            if (epilogue_warp_idx == 0 && lane == 0) {
                // KA-W4A8-L1-NGROUP: 一次 OR 上本组覆盖的 kL1NGroup 位，读方永远
                // 看不到「组内只写了一半」的中间态，所以 L2 的「等 kNumL1BlockNs 位
                // 全齐」条件不用改。
                // kL1NGroup consecutive n_blk bits are published in one
                // atomic_or; the group always covers N bits (8/NG groups x NG
                // bits = 8 bits), so the L2 wait condition is unchanged.
                constexpr uint64_t kMaskBits = (1ull << kL1NGroup) - 1ull;
                __hip_atomic_fetch_or(
                    reinterpret_cast<uint64_t*>((control.l2_mask + pool_block_idx)),
                    (kMaskBits << n_blk), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                if constexpr (kPairM) {
                    if (valid_m > BLOCK_M)
                        __hip_atomic_fetch_or(control.l2_mask + pool_block_idx + 1,
                            (kMaskBits << n_blk), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    if (valid_m > 2 * BLOCK_M)
                        __hip_atomic_fetch_or(control.l2_mask + pool_block_idx + 2,
                            (kMaskBits << n_blk), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
    };
    if (!is_pull_block) {
        __shared__ uint32_t smem_l1_total;
        __shared__ uint32_t smem_l1_ticket;
        __shared__ uint32_t smem_l1_take;
        if (warp_idx == 0) {
            const uint32_t total = scheduler.l1_preempt_tile_count();
            if (lane == 0) smem_l1_total = total;
        }
        __syncthreads();
        uint32_t* l1_ticket_ptr = control.l1_ticket;
        while (true) {
            if (warp_idx == 0 && lane == 0) {
                const uint32_t ticket = __hip_atomic_fetch_add(
                    l1_ticket_ptr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                smem_l1_ticket = ticket;
                smem_l1_take = ticket < smem_l1_total ? 1u : 0u;
            }
            __syncthreads();
            if (smem_l1_take == 0u) break;
            uint32_t expert_idx = 0, m_blk = 0, n_grp = 0;
            const bool got = scheduler.claim_l1_preempt_tile(
                smem_l1_ticket, expert_idx, m_blk, n_grp);
            if (got) {
                if constexpr (kPairM)
                    run_l1_tile(__builtin_amdgcn_readfirstlane(expert_idx), 0u,
                        __builtin_amdgcn_readfirstlane(m_blk), __builtin_amdgcn_readfirstlane(n_grp));
                else
                    run_l1_tile(expert_idx, 0u, m_blk, n_grp);
            }
            __syncthreads();
        }
    }  // !is_pull_block
    __syncthreads();
    w4a8_stamp_span(block_span, time_on, thread_idx, sm_idx, &W4A8BlockSpan::t_l1_exit);

    // KA-W4A8-FULL-PREEMPT: this block has taken all L1 tickets. Enter L2
    // without waiting for other blocks. The 12-bit mask is the data wait.
    // =====================================================================
    // ALL BLOCKS: L2 GEMM. Every L2 tile comes from the global L2 ticket.
    // =====================================================================
    {
        // KA-W4A8-L2-PREEMPT: the legacy static walk and the "static head +
        // preemptive tail" split are replaced by one ticket walk covering
        // all experts (preempt_from = 0).
        auto run_l2_tile = [&](uint32_t expert_idx,
                               uint32_t num_k_blocks,
                               uint32_t m_blk, uint32_t n_blk) {
            const uint32_t valid_m = [&] {
                if constexpr (kPairM)
                    return __builtin_amdgcn_readfirstlane(
                        scheduler.template get_valid_paired_m<kPairedTailRows>());
                else
                    return scheduler.get_valid_m();
            }();
            if constexpr (kPairM) {
                if (valid_m == 0) return;
            }
            const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_blk;
            const uint32_t m_idx = pool_block_idx * BLOCK_M;
            (void)num_k_blocks;

            // KA-W4A8-BLOCK-TIMER: same split as L1. Signal is the 12-bit mask.
            const uint64_t t_sched = time_on ? clock64() : 0;
            watchdog_mark<kWatchdog>(watchdog, 30, expert_idx, m_blk, n_blk);
            // Wait until every L1 N tile of this M block has published its group.
            if (epilogue_warp_idx == 0 && lane == 0) {
                volatile const uint64_t* vptr = (control.l2_mask + pool_block_idx);
                const uint64_t expected = (kNumL1BlockNs >= 64) ?
                    ~0ull : ((1ull << kNumL1BlockNs) - 1ull);
                watchdog_mark<kWatchdog>(watchdog, 6, expert_idx, m_blk, pool_block_idx, vptr, expected);
                long long t0 = 0;
                if constexpr (kSpinTrap != 0)
                    t0 = clock64();
                while (__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                          __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
                    if constexpr (kSpinTrap != 0) {
                        if (clock64() - t0 > kSpinTrapCycles) {
                            // a=expert b=m c=n d=pool e=expected mask f=got mask
                            mega_spin_trap("L2wait", expert_idx, m_blk, n_blk, pool_block_idx,
                                           expected, __hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                                                       __HIP_MEMORY_SCOPE_SYSTEM));
                        }
                    } else {
                        (void)t0;
                    }
                    __builtin_amdgcn_s_sleep(0);
                    prof_snop_run<4>();  // KA-PROF-SNOP L2wait
                }
                if constexpr (kPairM) {
                    if (valid_m > BLOCK_M) {
                        watchdog_mark<kWatchdog>(watchdog, 6, expert_idx, m_blk,
                            pool_block_idx + 1, vptr + 1, expected);
                        while (__hip_atomic_load(vptr + 1, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
                            __builtin_amdgcn_s_sleep(0);
                        }
                    }
                    if (valid_m > 2 * BLOCK_M) {
                        watchdog_mark<kWatchdog>(watchdog, 6, expert_idx, m_blk,
                            pool_block_idx + 2, vptr + 2, expected);
                        while (__hip_atomic_load(vptr + 2, __ATOMIC_ACQUIRE,
                                                 __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
                            __builtin_amdgcn_s_sleep(0);
                        }
                    }
                }
                watchdog_mark<kWatchdog>(watchdog, 30, expert_idx, m_blk, n_blk);
            }
            __syncthreads();
            const uint64_t t_ready = time_on ? clock64() : 0;

            if (valid_m == 0) {
                __syncthreads();
                if (time_on && thread_idx == 0) {
                    w4a8_store_gemm_time(
                        gemm_time, gemm_time_cap, sm_idx, gemm_slot,
                        2u, expert_idx, m_blk, n_blk, 0,
                        t_ready - t_sched, 0);
                }
                gemm_slot += 1;
                return;
            }

            // KA-W4A8-SCATTER-DESC-LDS: resolve the per-row scatter target now,
            // one lane per row (one coalesced 12 B metadata load per row), and
            // park the 64-bit destination in LDS. The GEMM below runs for the
            // whole K loop (~thousands of cycles), which covers the uncached
            // metadata latency; the scatter afterwards is a pure LDS read plus
            // the 16 B P2P store. Descriptors carry the n_blk segment offset so
            // the scatter loop needs no per-row address math at all.
            if (thread_idx < valid_m) {
                const auto& meta = *workspace.get_token_src_metadata_ptr(m_idx + thread_idx);
                uint8_t* dst = static_cast<uint8_t*>(
                    sym_map(slices.combine_token_buffer.get_data_buffer(meta.token_idx, meta.topk_idx),
                            meta.rank_idx));
                smem_l2_desc[thread_idx] = reinterpret_cast<uint64_t>(
                    dst + static_cast<uint64_t>(n_blk) * (BLOCK_N * sizeof(hip_bfloat16)));
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            // B and B scale are already this n_blk. tile_n stays 0 so the
            // device function does not add another 512-column offset onto
            // the per-CTA [64, 512] tile.
            constexpr uint32_t kPackedBytesPerNBlockL2 = 32u * BLOCK_N;
            const char* matrixA = reinterpret_cast<const char*>(
                slices.l2_token_buffer.get_data_buffer(m_idx));
            const char* matrixB = reinterpret_cast<const char*>(
                l2_weights
                + static_cast<uint64_t>(expert_idx) * (static_cast<uint64_t>(L2_SHAPE_N) * L2_SHAPE_K / 2)
                + static_cast<uint64_t>(n_blk) * kPackedBytesPerNBlockL2);
            const float* matrixA_scale = slices.l2_sf_buffer.get_data_buffer<float>(m_idx);
            const float* matrixB_scale = l2_weights_scale + expert_idx * L2_SHAPE_N
                + n_blk * BLOCK_N;
            hip_bfloat16* l2_tile = w4a8_l2_cta_tile;
            constexpr bool kScatterToCombine = kBf8Weights;
            // asm volatile("s_setprio 3");

            // KA-W4A8-L1-NGROUP: GROUP_SIZE 必须等于 L1 的量化组宽 kGroupK。
            if constexpr (kPairM) {
                wfp4a8::w8::l2(
                    reinterpret_cast<const int8_t*>(matrixA), reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale, valid_m, smem_w4a8_a_lds, smem_group_scale,
                    smem_l2_desc);
            } else {
                gemm_wfp4a8_bm64_groupwise_tile<L2_SHAPE_N, L2_SHAPE_K,
                                                BLOCK_M, BLOCK_N, BLOCK_K,
                                                32, kNumMathWarps, kL2PipeStage, kNWavesPin,
                                                static_cast<int>(kGroupK), /*UseSlcStore=*/false,
                                                kScatterToCombine, kBf8Weights>(
                    reinterpret_cast<const int8_t*>(matrixA),
                    reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale,
                    /*tile_m=*/0, /*tile_n=*/0,
                    static_cast<int32_t>(valid_m), l2_tile,
                    static_cast<int32_t>(BLOCK_N),
                    smem_w4a8_a_lds, smem_group_scale, smem_l2_desc);
            }

            // asm volatile("s_setprio 1");
            __syncthreads();
            const uint64_t t_gemm = time_on ? clock64() : 0;
            if (time_on && thread_idx == 0) {
                w4a8_store_gemm_time(
                    gemm_time, gemm_time_cap, sm_idx, gemm_slot,
                    2u, expert_idx, m_blk, n_blk, valid_m,
                    t_ready - t_sched, t_gemm - t_ready);
            }
            gemm_slot += 1;

            if constexpr (kScatterToCombine)
                return;

            // KA-W4A8-BN512-SCATTER / KA-W4A8-BM64-W4-GRID: one int4 is 8 bf16.
            // BN=512: 64 lanes × 1 int4, dst index n_blk*64+lane.
            // L1 has 12 n_blk, L2 has 14. 14 × 64 = 896 int4 = 7168 columns.
            // Combine still walks the full H=7168 row as j*64+lane.
            constexpr uint32_t kBf16PerInt4 = 8;
            constexpr uint32_t kInt4PerRow = BLOCK_N / kBf16PerInt4;
            static_assert(kInt4PerRow % kWarpSizeLocal == 0,
                          "scatter int4 count must be a multiple of the lanes");
            constexpr uint32_t kScatterPasses = kInt4PerRow / kWarpSizeLocal;

            if constexpr ((DG_W4A8_RUNTIME_OPT & 1) != 0) {
                static_assert(kScatterPasses==1,"scatter experiment expects BN512");
                for (uint32_t r=epilogue_warp_idx;r<valid_m;r+=2*kNumTotalWarps) {
                    const uint32_t r1=r+kNumTotalWarps;
                    vec4i v0=*reinterpret_cast<const vec4i*>(l2_tile+r*BLOCK_N+lane*8);
                    vec4i v1={};
                    if (r1<valid_m) v1=*reinterpret_cast<const vec4i*>(l2_tile+r1*BLOCK_N+lane*8);
                    // Keep both row loads live before either store; otherwise
                    // RA can turn an unrolled loop back into load/wait/store.
                    asm volatile("" : "+v"(v0),"+v"(v1) : : "memory");
                    *reinterpret_cast<vec4i*>(smem_l2_desc[r]+lane*16)=v0;
                    if (r1<valid_m) *reinterpret_cast<vec4i*>(smem_l2_desc[r1]+lane*16)=v1;
                }
            } else {
            for (uint32_t row_in_block = epilogue_warp_idx;
                 row_in_block < valid_m;
                 row_in_block += kNumTotalWarps) {
                // KA-W4A8-SCATTER-DESC-LDS: warp-uniform 8 B LDS read, the
                // destination already carries the n_blk segment offset.
                auto* dst = reinterpret_cast<int4*>(smem_l2_desc[row_in_block]);
                const auto* row_ptr = reinterpret_cast<const int4*>(
                    l2_tile + row_in_block * BLOCK_N);
                #pragma unroll
                for (uint32_t pass = 0; pass < kScatterPasses; ++pass) {
                    const uint32_t vec = pass * kWarpSizeLocal + lane;
                    dst[vec] = row_ptr[vec];
                }
            }
            }
            // __syncwarp();  -- redundant, __syncthreads below covers
        };
        // CTAs claim all L2 tiles from the global ticket.
        __shared__ uint32_t smem_tail_total;
        __shared__ uint32_t smem_ticket;
        __shared__ uint32_t smem_take;
        if (warp_idx == 0) {
            const uint32_t total = scheduler.l2_preempt_tile_count(0);
            if (lane == 0) smem_tail_total = total;
        }
        __syncthreads();
        const uint32_t l2_total = smem_tail_total;
        uint32_t* ticket_ptr = control.l2_ticket;
        while (true) {
            // One ticket per CTA; only warp 0 lane 0 may atomicAdd.
            if (warp_idx == 0 && lane == 0) {
                const uint32_t ticket = __hip_atomic_fetch_add(
                    ticket_ptr, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                smem_ticket = ticket;
                smem_take = ticket < l2_total ? 1u : 0u;
            }
            __syncthreads();
            if (smem_take == 0u) break;
            uint32_t expert_idx = 0, m_blk = 0, n_blk = 0;
            const bool got = scheduler.claim_l2_preempt_tile(
                smem_ticket, 0, expert_idx, m_blk, n_blk);
            if (got) {
                if constexpr (kPairM)
                    run_l2_tile(__builtin_amdgcn_readfirstlane(expert_idx), 0u,
                        __builtin_amdgcn_readfirstlane(m_blk), __builtin_amdgcn_readfirstlane(n_blk));
                else
                    run_l2_tile(expert_idx, 0u, m_blk, n_blk);
            }
            __syncthreads();
        }
        __syncthreads();  // all blocks done with L2
    }
    w4a8_stamp_span(block_span, time_on, thread_idx, sm_idx, &W4A8BlockSpan::t_l2_exit);

    // =====================================================================
    // ALL BLOCKS: publish scatter -> cleanup -> CTA0 tag3 -> combine
    // =====================================================================
    // Every scatter writer publishes before joining CTA0. Tag3 below orders
    // all peer scatter writes before local combine, so tag2 is unnecessary.
    __threadfence_system();
    __syncthreads();
    grid_sync<kSpinTrap, kWatchdog>(
        control.combine_grid_sync, num_ctas, watchdog);
    __syncthreads();
    // All local L1/L2 ticket consumers have exited. Initial allocation is zero.
    if (sm_idx == 0 && thread_idx == 0) {
        __hip_atomic_store(control.l1_ticket, 0u,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(control.l2_ticket, 0u,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    // The first local join completes all scatter publication before tag3.
    // On W8, overlap the peer rendezvous with cleanup of receiver-local fields.
    // Neither tag3 nor its peer scatter readers depend on those fields.
    if constexpr (kPairM) {
        if (sm_idx == 0)
            rank_barrier<kSpinTrap, kWatchdog>(signal_buffers, rank_idx, num_ranks,
                                               kSplitAfterWorkspaceCleanBarrierTag, watchdog);
    }

    // Cleanup workspace
    {
        const uint32_t max_cleanup_iters = ceil_div_u32(
            static_cast<uint32_t>(num_experts_per_rank), num_ctas);
        uint32_t cleanup_pool_block_offset = 0;
        // Pass 1: every wave must consume recv_sum before any wave clears it.
        // Otherwise a late wave can see zero and skip its arrival/mask rows.
        {
            for (uint32_t iter = 0, i = sm_idx; iter < max_cleanup_iters; ++iter, i += num_ctas) {
                if (i < static_cast<uint32_t>(num_experts_per_rank)) {
                    const auto num_recv_tokens = static_cast<uint32_t>(
                        *workspace.get_expert_recv_count_sum_ptr(i));
                    const auto num_recv_m_blocks = ceil_div_u32(num_recv_tokens, BLOCK_M);
                    cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);

                    for (uint32_t j = thread_idx; j < static_cast<uint32_t>(num_ranks); j += kNumThreads)
                        *workspace.get_expert_recv_count_ptr(j, i) = 0;

                    for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumThreads) {
                        const uint32_t pb = cleanup_pool_block_offset + j;
                        *(control.l1_arrival + pb) = 0;
                        *(control.l2_mask + pb) = 0;
                    }
                }
            }
        }
        __syncthreads();
        // Pass 2: clearing recv_sum cannot race any remaining per-wave read.
        for (uint32_t iter = 0, i = sm_idx; iter < max_cleanup_iters; ++iter, i += num_ctas) {
            if (i < static_cast<uint32_t>(num_experts_per_rank) && thread_idx == 0)
                *workspace.get_expert_recv_count_sum_ptr(i) = 0;
        }
    }
    __threadfence_system();
    __syncthreads();
    if constexpr (!kPairM) {
        // The legacy path joins cleanup before its peer rendezvous.
        grid_sync<kSpinTrap, kWatchdog>(
            control.combine_grid_sync, num_ctas, watchdog);
        __syncthreads();
        if (sm_idx == 0)
            rank_barrier<kSpinTrap, kWatchdog>(signal_buffers, rank_idx, num_ranks,
                                               kSplitAfterWorkspaceCleanBarrierTag, watchdog);
    }
    // All local cleanup and the peer rendezvous are complete after this join.
    grid_sync<kSpinTrap, kWatchdog>(
        control.combine_grid_sync, num_ctas, watchdog);
    watchdog_mark<kWatchdog>(watchdog, 40);
    __syncthreads();
    // Peers may remote-read send_count until tag3. Never clear it in pass 1.
    if (sm_idx == 0) {
        for (uint32_t i = thread_idx; i < workspace.num_experts; i += kNumThreads)
            *workspace.get_expert_send_count_ptr(i) = 0;
        __syncthreads();
    }

    // Combine: y[token] = sum_k(topk_weights[k] * combine[k, token, :])
    {
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(hip_bfloat16);
        constexpr uint32_t kNumChunkUint4 = kNumHiddenBytes / 16;
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / kWarpSizeLocal;
        constexpr uint32_t kNumBF16PerUint4 = 16 / sizeof(hip_bfloat16);

        for (int token_idx = sm_idx * kNumTotalWarps + static_cast<int>(warp_idx);
             token_idx < num_tokens;
             token_idx += num_ctas * static_cast<int>(kNumTotalWarps)) {

            float weights[kNumTopk];
            #pragma unroll
            for (uint32_t k = 0; k < kNumTopk; ++k) {
                weights[k] = slices.input_topk_weights_buffer.get_data_buffer<float>(token_idx)[k];
            }

            auto* dst_base = reinterpret_cast<int4*>(y + token_idx * kHidden);

            if constexpr ((DG_W4A8_RUNTIME_OPT & 64)!=0) {
                static_assert(kNumUint4PerLane%2==0,"topk2 expects an even chunk count");
                for (uint32_t j=0;j<kNumUint4PerLane;j+=2) {
                    vec4i rows0[kNumTopk],rows1[kNumTopk];
                    #pragma unroll
                    for (uint32_t k=0;k<kNumTopk;++k) {
                        const auto* src=reinterpret_cast<const vec4i*>(slices.combine_token_buffer.get_data_buffer(token_idx,k));
                        rows0[k]=src[j*kWarpSizeLocal+lane];
                        rows1[k]=src[(j+1)*kWarpSizeLocal+lane];
                    }
                    #pragma unroll
                    for (uint32_t k=0;k<kNumTopk;++k)
                        asm volatile("" : "+v"(rows0[k]),"+v"(rows1[k]) : : "memory");
                    auto consume = [&]<bool Second>() {
                        auto* rows=Second?rows1:rows0;
                        float acc[kNumBF16PerUint4]={};
                        #pragma unroll
                        for (uint32_t k=0;k<kNumTopk;++k) {
                            auto* vals=reinterpret_cast<const hip_bfloat16*>(&rows[k]);
                            #pragma unroll
                            for (uint32_t l=0;l<kNumBF16PerUint4;++l)
                                acc[l]+=weights[k]*static_cast<float>(vals[l]);
                        }
                        int4 out;
                        auto* out_bf16=reinterpret_cast<hip_bfloat16*>(&out);
                        #pragma unroll
                        for (uint32_t l=0;l<kNumBF16PerUint4;++l) out_bf16[l]=hip_bfloat16(acc[l]);
                        dst_base[(j+uint32_t(Second))*kWarpSizeLocal+lane]=out;
                    };
                    consume.template operator()<false>();consume.template operator()<true>();
                }
            } else {
            for (uint32_t j = 0; j < kNumUint4PerLane; ++j) {
                float acc[kNumBF16PerUint4] = {};

                #pragma unroll
                for (uint32_t k = 0; k < kNumTopk; ++k) {
                    const auto* src = reinterpret_cast<const int4*>(
                        slices.combine_token_buffer.get_data_buffer(token_idx, k));
                    int4 val = src[j * kWarpSizeLocal + lane];
                    auto* bf16_vals = reinterpret_cast<const hip_bfloat16*>(&val);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumBF16PerUint4; ++l) {
                        acc[l] += weights[k] * static_cast<float>(bf16_vals[l]);
                    }
                }

                int4 out;
                auto* out_bf16 = reinterpret_cast<hip_bfloat16*>(&out);
                #pragma unroll
                for (uint32_t l = 0; l < kNumBF16PerUint4; ++l) {
                    out_bf16[l] = hip_bfloat16(acc[l]);
                }
                dst_base[j * kWarpSizeLocal + lane] = out;
            }
            }
        }
    }
    watchdog_mark<kWatchdog>(watchdog, 50);
}

} // namespace deep_gemm::mega::wfp4a8
