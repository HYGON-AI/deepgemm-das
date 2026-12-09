// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// W4A8 twin of mega_moe_kernel_split.cuh. Original FP8 split kernel is unchanged.
// First fused config (4-rank x 8-token): 8 total warps == 8 math warps so
// HIPC s_barrier in vmcnt_wait cannot deadlock with leftover epilogue warps.
//
// Fused MegaMoE kernel for HCU gfx938 — SPLIT-BLOCK architecture.
// Evolution of mega_moe_kernel.cuh where blocks are split by role:
//   - Blocks 0..kNumDispatchSMs-1:  DISPATCH blocks (all warps do dispatch)
//   - Blocks kNumDispatchSMs..kNumSMs-1: EPILOGUE blocks (GEMM/SiLU/scatter)
//   KA-W4A8-GRID-TMPL: L1 stride is kNumEpilogueSMs, L2 stride and grid_sync
//   count are kNumSMs. Both come from the template, so grid=64 is the same
//   instantiation as before when the host passes <64, 2>.
//
// Dispatch publishes counts/indices, joins locally, and uses CTA0 for rank
// barrier tag1. Each receiver reconstructs counts locally before the
// cross-role join, token pull, and static L1/L2 schedule.
// All blocks publish scatter writes, join, clean local workspace in two
// passes, and join CTA0's rank barrier tag3 before combine. This protocol
// matches BM64 so ranks may choose different BMs and switch between calls.

#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>
#include "params_w4a8.h"
#include "workspace_w4a8.cuh"
#include "buffer_layout_w4a8.cuh"
#include "comm_w4a8.cuh"
#include "warp_reduce_w4a8.cuh"
#include "scheduler_w4a8.cuh"
#include "gemm_device_w4a8.cuh"
#include "../activation_device.cuh"

namespace deep_gemm::mega::w4a8 {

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

// Grid sync counter indices for split-block architecture
#ifndef DG_MEGA_SPLIT_GRID_SYNC_DEFINED
#define DG_MEGA_SPLIT_GRID_SYNC_DEFINED
constexpr uint32_t kSplitDispatchGridSyncIndex   = 0;  // dispatch blocks only
constexpr uint32_t kSplitCrossRoleGridSyncIndex  = 1;  // all blocks (cross-role)
constexpr uint32_t kSplitCombineGridSyncIndex    = 2;  // all blocks (pre-rank_barrier)

// Cross-rank barrier tags
constexpr uint32_t kSplitBeforePullBarrierTag    = 1;
constexpr uint32_t kSplitBeforeCombineBarrierTag = 2;
// SM90 kAfterWorkspaceCleanBarrierTag：cleanup 后的跨 rank 屏障。
// 没有它，下一 launch 的 dispatch 广播（远程写 recv_count/recv_count_sum）
// 会与本 launch 结尾的 cleanup 清零竞态。KA-W4A8-AFTER-CLEAN-BAR
constexpr uint32_t kSplitAfterWorkspaceCleanBarrierTag = 3;
#endif

template <uint32_t kNumTopk, uint32_t kHidden, uint32_t kIntermediateHidden,
          uint32_t kBlockMTile = kBlockM,
          uint32_t kNumSMs = 64,
          uint32_t kNumDispatchSMs = 8,
          uint32_t kNumTotalWarps = 16,
          uint32_t kNumMathWarps = 8,
          uint32_t kL1PipeStage = 2,
          uint32_t kL2PipeStage = 3,
          uint32_t kBlockNTile = 512,
          uint32_t kNWavesPin = 8,
          bool kL1Tile256 = false, bool kWatchdog = true>
__global__ __launch_bounds__(kNumTotalWarps * kWarpSize, 1)
void mega_moe_w4a8_kernel_split(
    hip_bfloat16* y,
    const uint8_t* l1_weights,
    const uint8_t* l2_weights,
    const float* l1_weights_scale,
    const float* l2_weights_scale,
    uint8_t* sym_buffer,                // IPC sym_buffer base (fine-grained, no L2 cache)
    uint8_t* local_buffer,              // Local buffer base (regular hipMalloc, with L2 cache)
    int** signal_buffers,
    int rank_idx,
    int num_experts_per_rank,
    int num_ranks,
    int num_tokens,
    int num_max_tokens_per_rank,
    float activation_clamp,
    bool fast_math)
{
    // =====================================================================
    // Constants & identification
    // =====================================================================
    static_assert(!kL1Tile256 || kIntermediateHidden % 256 == 0,
                  "TILE256 gate/up requires IH divisible by 256");
    constexpr uint32_t kNumThreads       = kNumTotalWarps * kWarpSize;
    constexpr uint32_t kNumEpilogueSMs   = kNumSMs - kNumDispatchSMs;
    constexpr uint32_t kWarpSizeLocal    = kWarpSize;

    static_assert(kNumMathWarps <= kNumTotalWarps, "kNumMathWarps must be <= kNumTotalWarps");
    static_assert(kNumTotalWarps == kNumMathWarps,
                  "W4A8 HIPC s_barrier requires all warps to enter GEMM");
    // KA-W4A8-BN512-PROD: BM=16/32 keep 8 N-waves, 512 threads, BN=512
    // (HIP_BLOCK_N=256, N_LOOP=2). PIN=8 gates A G2S to warps 0-3.
    // KA-W4A8-BM64-W4-GRID: BM=64 is the UT W4 tile. 4 N-waves, 256 threads,
    // BN=512 (HIP_BLOCK_N=128, N_LOOP=4). Grid is 96, 128, 192, or 216.
    // 216 is 72 CU × 3 blocks. Dispatch on 216 is 4, 8, 16, 32, 48, or 64.
    // KA-W4A8-DISP-48-64: 48 and 64 stay on grid 216. L1 stride is 168 or 152.
    // Older grids keep dispatch 2, 4, or 8. L1 stride is grid - dispatch.
    // L1 still stores straight into l1_output. L2 stores a [64, 512] global
    // tile, then scatter writes one int4 per lane. BM=16/32 keep smem_l2_out.
    static_assert(kBlockMTile == 16 || kBlockMTile == 32 || kBlockMTile == 64,
                  "W4A8: BLOCK_M is 16, 32, or 64");
    static_assert(
        (kBlockMTile == 64 && kBlockNTile == 512 && kNWavesPin == 4 &&
         kNumTotalWarps == 4 &&
         (((kNumSMs == 96 || kNumSMs == 128 || kNumSMs == 192) &&
           (kNumDispatchSMs == 2 || kNumDispatchSMs == 4 || kNumDispatchSMs == 8)) ||
          (kNumSMs == 216 &&
           (kNumDispatchSMs == 4 || kNumDispatchSMs == 8 ||
            kNumDispatchSMs == 16 || kNumDispatchSMs == 32 ||
            kNumDispatchSMs == 48 || kNumDispatchSMs == 64)))) ||
            ((kBlockMTile == 16 || kBlockMTile == 32) && kBlockNTile == 512 &&
             kNWavesPin == 8 && kNumTotalWarps == 8 && kNumSMs == 64 &&
             kNumDispatchSMs == 2),
        "KA-W4A8-BM64-W4-GRID: BM=64 is W4 on grid 96/128/192/216; BM=16/32 stay 8-wave grid=64");
    static_assert(kNumSMs <= kW4A8Bm64L2TileCtas,
                  "BM=64 L2 tiles are allocated for the largest W4 grid");
    static_assert(kL1PipeStage == 2 && kL2PipeStage == 2,
                  "W4A8 HIPC production path is PIPE_STAGE=2");
    static_assert(kNumDispatchSMs < kNumSMs, "kNumDispatchSMs must be < kNumSMs");

    const uint32_t sm_idx     = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx   = thread_idx / kWarpSizeLocal;
    const uint32_t lane       = thread_idx % kWarpSizeLocal;

    const bool is_dispatch_block = sm_idx < kNumDispatchSMs;
    const uint32_t dispatch_sm_idx = sm_idx;                          // 0..kNumDispatchSMs-1
    const uint32_t epilogue_sm_idx = sm_idx - kNumDispatchSMs;        // 0..kNumEpilogueSMs-1

    // In epilogue blocks, all warps participate in GEMM (math_warp_offset=0)
    const uint32_t math_warp_offset = 0;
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

    // KA-W4A8-BM64-L2TILE / KA-W4A8-BM64-W4-GRID: CTA sm_idx owns one [64, 512]
    // bf16 tile. Reused across n_blk; scatter runs before the next GEMM
    // overwrites it.
    hip_bfloat16* w4a8_l2_cta_tile = nullptr;
    if constexpr (kBlockMTile == 64) {
        const auto* l2_out_end = static_cast<const uint8_t*>(slices.l2_output_buffer.get_end_ptr());
        const uint64_t tile_off = w4a8_bm64_l2_tile_offset(
            static_cast<uint64_t>(l2_out_end - local_buffer));
        w4a8_l2_cta_tile = reinterpret_cast<hip_bfloat16*>(
            local_buffer + tile_off + static_cast<uint64_t>(sm_idx) * w4a8_bm64_l2_tile_bytes());
    }

    // =====================================================================
    // Shared memory layout (no SubsetBarrier needed — using __syncthreads)
    //   dynamic: [expert_count] [L2 tile BM*512 bf16, omitted when BLOCK_M==64]
    //   static: SwiGLU and A LDS share smem_phase. See KA-W4A8-LDS-PHASE.
    // =====================================================================
    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    uint32_t* smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
    const uint32_t smem_expert_count_bytes = workspace.num_experts * sizeof(uint32_t);
    const uint32_t smem_expert_count_aligned = align_u32(smem_expert_count_bytes, 256);
    // L2 GEMM output staging: [BLOCK_M, BLOCK_N] BF16
    hip_bfloat16* smem_l2_out = reinterpret_cast<hip_bfloat16*>(
        smem_buffer + smem_expert_count_aligned);

    // Per-warp expert counts for scheduler (static SMEM).
    // KA-W4A8-LDS-EPL: capped at kW4A8ExpertsPerLaneCap=1 slot/lane (<=64 experts/rank,
    // V4 has 48/rank) instead of kMaxExpertsPerLane=4. Saves 6 KB @8w / 12 KB @16w.
    // Host w4a8_mega_moe_launch TORCH_CHECKs num_experts_per_rank <= 64.
    __shared__ uint32_t smem_expert_counts[kNumTotalWarps * kWarpSizeLocal * kW4A8ExpertsPerLaneCap];

    // KA-W4A8-LDS-PHASE: SwiGLU [2, IH] bf16 and GEMM A LDS share one buffer.
    // SwiGLU stores, quantizes into global int8, then __syncthreads (winner
    // ~793, loser ~815) before L1/L2 GEMM write A. GEMM uses the first
    // BLOCK_M*BLOCK_K*2 bytes. This is the only __align__(256) static object,
    // so the base stays at LDS offset 0 (G2S m0 window [0, 8192) at BM=64).
    // IH=3072 is 12288 B and covers BM=64 A LDS (8192 B). Static LDS
    // 22528 → 14336, so 3×256-thread blocks fit in 64 KB.
    // Allocated on every block (dispatch also runs L2/SiLU). Not FP8: W4A8
    // quant is per-token INT8 (qmax=127), see KA-W4A8-SILU-COMPUTE.
    static_assert(sizeof(hip_bfloat16) == 2, "SwiGLU LDS element is bf16");
    constexpr uint32_t kSiluBytes = 2 * kIntermediateHidden * sizeof(hip_bfloat16);
    constexpr uint32_t kALdsBytes = BLOCK_M * BLOCK_K * 2;
    static_assert(kSiluBytes >= kALdsBytes, "phase buffer must cover A LDS");
    static_assert(kSiluBytes % 256 == 0, "phase size keeps the 256 B alignment");
    __shared__ __align__(256) char smem_phase[kSiluBytes];
    hip_bfloat16 (*smem_silu_result)[kIntermediateHidden] =
        reinterpret_cast<hip_bfloat16 (*)[kIntermediateHidden]>(smem_phase);
    char* smem_w4a8_a_lds = smem_phase;
    __shared__ float smem_warp_amax[2 * kNumTotalWarps];

    // =====================================================================
    // Zero SMEM and workspace
    // =====================================================================
    for (uint32_t i = thread_idx; i < smem_uniform.num_experts; i += kNumThreads)
        smem_expert_count[i] = 0;

    // Zero workspace fields (only epilogue blocks need l2_arrival_mask/quant_done)
    if (!is_dispatch_block) {
        for (uint32_t i = thread_idx; i < smem_uniform.kNumPoolBlocks; i += kNumThreads) {
            *workspace.get_l2_arrival_mask_ptr(i) = 0ull;
            *workspace.get_l2_quant_done_ptr(i) = 0;
        }
    }
    __syncthreads();

    // =====================================================================
    // Scheduler — static L1 stride, receive counts reconstructed locally
    // =====================================================================
    using Scheduler = MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumEpilogueSMs,    // kNumSMs: epilogue block stride
        kNumDispatchSMs,    // local dispatch stride; readiness counts source ranks
        kW4A8ExpertsPerLaneCap, 0, 0, 1, true>;
    watchdog_mark<kWatchdog>(watchdog, 4);
    Scheduler scheduler(workspace, num_experts_per_rank, num_ranks,
                        smem_expert_counts + warp_idx * kWarpSizeLocal * kW4A8ExpertsPerLaneCap);
    if (!is_dispatch_block) {
        scheduler.block_idx = epilogue_sm_idx;
    }

    // L2 scheduler: ALL blocks participate (kNumSMs stride)
    // Dispatch blocks join L2 after completing dispatch.
    using L2Scheduler = MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        L1_SHAPE_N, L1_SHAPE_K,
        L2_SHAPE_N, L2_SHAPE_K,
        kNumSMs,            // kNumSMs: ALL blocks for L2
        kNumDispatchSMs,
        kW4A8ExpertsPerLaneCap, 0, 0, 1, true>;
    L2Scheduler l2_scheduler(workspace, num_experts_per_rank, num_ranks,
                             smem_expert_counts + warp_idx * kWarpSizeLocal * kW4A8ExpertsPerLaneCap);
    l2_scheduler.block_idx = sm_idx;  // all blocks use their global SM index

    // =====================================================================
    // DISPATCH BLOCKS: all 16 warps do dispatch work
    // =====================================================================
    if (is_dispatch_block) {
        DG_DBUG_PRINTF_IF(thread_idx == 0 && dispatch_sm_idx == 0,
                          "[DBUG] DSP-SPLIT r=%d entered dispatch, dsms=%u\n",
                          rank_idx, kNumDispatchSMs);

        auto read_topk_idx = [&](auto process) {
            #pragma unroll
            for (uint32_t i = (dispatch_sm_idx * kNumTotalWarps + warp_idx) * kNumTokensPerWarp;
                 i < static_cast<uint32_t>(num_tokens);
                 i += kNumDispatchSMs * kNumTotalWarps * kNumTokensPerWarp) {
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
            *static_cast<uint32_t*>(sym.map(const_cast<uint32_t*>(dst_ptr), dst_rank_idx)) = token_topk_idx;
        });

        // Publish every writer's send_count / remote source-index stores
        // before the local join and the single-CTA cross-rank barrier.
        __threadfence_system();
        __syncthreads();
        grid_sync<0, kWatchdog>(workspace.get_grid_sync_count_ptr<kSplitDispatchGridSyncIndex>(),
                  kNumDispatchSMs, watchdog);
        __syncthreads();

        // One rank-barrier participant per rank. The following local join
        // holds every other dispatch CTA until CTA0 has crossed tag1.
        if (dispatch_sm_idx == 0)
            rank_barrier<0, kWatchdog>(signal_buffers, rank_idx, num_ranks,
                                    kSplitBeforePullBarrierTag, watchdog);
        grid_sync<0, kWatchdog>(workspace.get_grid_sync_count_ptr<kSplitDispatchGridSyncIndex>(),
                  kNumDispatchSMs, watchdog);
        __syncthreads();

        // Pull source send_count rows and rebuild receive counts locally.
        // Tag1 guarantees completeness; hi32 != 0 only detects a stale zero.
        // Exactly one thread owns each (source, local expert), even for zero
        // token counts. Source dispatch counts are not copied into recv_sum.
        watchdog_mark<kWatchdog>(watchdog, 4);
        for (uint32_t src = dispatch_sm_idx;
             src < static_cast<uint32_t>(num_ranks); src += kNumDispatchSMs) {
            const auto* src_send = reinterpret_cast<volatile const uint64_t*>(
                sym.map(workspace.get_expert_send_count_ptr(
                            static_cast<uint32_t>(rank_idx) * num_experts_per_rank), src));
            for (uint32_t e = thread_idx;
                 e < static_cast<uint32_t>(num_experts_per_rank); e += kNumThreads) {
                uint64_t status = 0;
                do {
                    status = __hip_atomic_load(src_send + e, __ATOMIC_ACQUIRE,
                                               __HIP_MEMORY_SCOPE_SYSTEM);
                    if (static_cast<uint32_t>(status >> 32) != 0)
                        break;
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
        // Hold the L1 consumers until all local receive counts are rebuilt.
        grid_sync<0, kWatchdog>(workspace.get_grid_sync_count_ptr<kSplitCrossRoleGridSyncIndex>(), kNumSMs, watchdog);
        __syncthreads();
        watchdog_mark<kWatchdog>(watchdog, 10);

        // ⑦ Token / SF pull loop
        scheduler.fetch_expert_recv_count();

        int      current_expert_idx = -1;
        uint32_t stored_rank_count[kMaxRanksPerLane] = {};
        uint32_t expert_start_idx = 0, expert_end_idx = 0;
        uint32_t expert_pool_block_offset = 0;

        constexpr uint32_t kNumGlobalWarps = kNumDispatchSMs * kNumTotalWarps;
        for (uint32_t token_idx = dispatch_sm_idx * kNumTotalWarps + warp_idx; ;
             token_idx += kNumGlobalWarps) {
            int old_expert_idx = current_expert_idx;
            while (token_idx >= expert_end_idx) {
                if (++current_expert_idx >= static_cast<int>(num_experts_per_rank))
                    break;
                expert_pool_block_offset += ceil_div_u32(expert_end_idx - expert_start_idx, BLOCK_M);
                expert_start_idx = expert_end_idx;
                expert_end_idx += scheduler.get_num_tokens(current_expert_idx);
            }
            if (current_expert_idx >= static_cast<int>(num_experts_per_rank))
                break;

            if (old_expert_idx != current_expert_idx) {
                old_expert_idx = current_expert_idx;
                #pragma unroll
                for (uint32_t i = 0; i < kMaxRanksPerLane; ++i) {
                    if (i >= smem_uniform.kNumRanksPerLane) break;
                    const uint32_t j = i * 64 + lane;
                    stored_rank_count[i] = j < static_cast<uint32_t>(num_ranks) ?
                        static_cast<uint32_t>(*workspace.get_expert_recv_count_ptr(j, current_expert_idx)) : 0;
                }
            }

            // Round-robin rank selection
            uint32_t current_rank_in_expert_idx = 0;
            uint32_t remaining[kMaxRanksPerLane];
            #pragma unroll
            for (uint32_t i = 0; i < kMaxRanksPerLane; ++i)
                remaining[i] = stored_rank_count[i];
            uint32_t offset = 0;
            uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            uint32_t slot_idx = token_idx_in_expert;
            uint32_t token_idx_in_rank = 0;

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
            const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            const uint32_t pool_block_idx = expert_pool_block_offset + token_idx_in_expert / BLOCK_M;

            // P2P copy: nontemporal load/store to bypass L1 cache
            // Use vec<int32_t, 4> (GCC vector type) instead of int4 (HIP_vector_type)
            // because __builtin_nontemporal_load/store only supports integer/float/vector types.
            using vec4i = __attribute__((__vector_size__(16))) int32_t;
            const uint8_t* remote_token_ptr = static_cast<const uint8_t*>(
                sym.map(slices.input_token_buffer.get_data_buffer(src_token_idx), current_rank_in_expert_idx));
            uint8_t* local_l1_ptr = slices.l1_token_buffer.get_data_buffer<uint8_t>(pool_token_idx);
            constexpr uint32_t kNumInt4 = kHidden / 16;
            for (uint32_t i = lane; i < kNumInt4; i += kWarpSizeLocal) {
                const auto* src = reinterpret_cast<const vec4i*>(remote_token_ptr) + i;
                auto* dst = reinterpret_cast<vec4i*>(local_l1_ptr) + i;
                vec4i tmp = __builtin_nontemporal_load(src);
                __builtin_nontemporal_store(tmp, dst);
            }
            // __syncwarp();

            // SF copy (nontemporal)
            const float* remote_sf_ptr = static_cast<const float*>(
                sym.map(slices.input_sf_buffer.get_data_buffer<float>(src_token_idx), current_rank_in_expert_idx));
            if (lane == 0) {
                float sf_val = __builtin_nontemporal_load(remote_sf_ptr);
                __builtin_nontemporal_store(sf_val, slices.l1_sf_buffer.get_data_buffer<float>(pool_token_idx));
            }
            // __syncwarp();

            // topk_weight copy (nontemporal)
            const float* remote_weight_ptr = static_cast<const float*>(
                sym.map(slices.input_topk_weights_buffer.get_data_buffer<float>(0) + src_token_topk_idx,
                        current_rank_in_expert_idx));
            if (lane == 0) {
                float w_val = __builtin_nontemporal_load(remote_weight_ptr);
                __builtin_nontemporal_store(w_val, slices.l1_topk_weights_buffer.get_data_buffer<float>(pool_token_idx));
            }
            // __syncwarp();

            // Write token_src_metadata + l1_arrival_count (store-release, system scope)
            if (lane == 0) {
                auto* meta = workspace.get_token_src_metadata_ptr(pool_token_idx);
                meta->rank_idx = current_rank_in_expert_idx;
                meta->token_idx = src_token_idx;
                meta->topk_idx = src_topk_idx;
                __hip_atomic_fetch_add(
                    workspace.get_l1_arrival_count_ptr(pool_block_idx), 1,
                    __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            // __syncwarp();
        }

        // __syncthreads();  // all dispatch warps done -- redundant, later sync covers
        // Dispatch blocks fall through to L2 section
    }
    // =====================================================================
    // EPILOGUE BLOCKS: wait for dispatch, then do L1 GEMM
    // =====================================================================
    if (!is_dispatch_block) {
        // Cross-role sync: wait for dispatch blocks to finish broadcast + rank_barrier
        grid_sync<0, kWatchdog>(workspace.get_grid_sync_count_ptr<kSplitCrossRoleGridSyncIndex>(), kNumSMs, watchdog);

        // L1 GEMM only (epilogue blocks). L2 will be done by ALL blocks.
        scheduler.for_each_l1_block([&](uint32_t expert_idx,
                                         uint32_t num_k_blocks,
                                         uint32_t m_blk, uint32_t n_blk) {
            const uint32_t valid_m = scheduler.get_valid_m();
            const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_blk;
            const uint32_t m_idx = pool_block_idx * BLOCK_M;
            const uint32_t n_idx = n_blk * BLOCK_N;

            watchdog_mark<kWatchdog>(watchdog, 20, expert_idx, m_blk, n_blk);
            // ============ L1 GEMM ============
            if (epilogue_warp_idx == 0 && lane == 0) {
                volatile const uint32_t* vptr = workspace.get_l1_arrival_count_ptr(pool_block_idx);
                const uint32_t expected = valid_m;
                watchdog_mark<kWatchdog>(watchdog, 5, expert_idx, m_blk, pool_block_idx, vptr, expected);
                const auto t0 = clock64();
                bool printed = false;
                while (__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                          __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
                    if (!printed && clock64() - t0 > kBarrierTimeoutCycles) {
                        DG_DBUG_PRINTF("MegaMoE spin timeout [L1wait]: exp=%u got=%u blk=%d pb=%u\n",
                               expected, *vptr, (int)blockIdx.x, pool_block_idx);
                        printed = true;
                    }
                    __builtin_amdgcn_s_sleep(0);
                    prof_snop_run<2>();  // KA-PROF-SNOP L1wait
                }
                watchdog_mark<kWatchdog>(watchdog, 20, expert_idx, m_blk, n_blk);
            }
            __syncthreads();

            if (valid_m == 0) {
                __syncthreads();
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
            hip_bfloat16* matrixC = reinterpret_cast<hip_bfloat16*>(
                slices.l1_output_buffer.get_data_buffer(m_idx));

            if (epilogue_warp_idx < kNumMathWarps) {
            // KA-W4A8-BN512-NOINLINE: BM=16/32 loop n_blk through isolated so
            // the compiler cannot drop vmcnt_wait across tiles.
            // KA-W4A8-BM64-W4-GRID: BM=64 calls the UT W4 oneshot (N_LOOP=4, inline).
            // DIV_ACC16 is false: w4a8_mega_moe_launch passes B_scale/16.
            // L1 writes l1_output directly (stride = full N). tile_n stays 0.
            if constexpr (BLOCK_M == 64) {
                gemm_w4a8_channelwise_tile_oneshot<L1_SHAPE_N, L1_SHAPE_K,
                                       BLOCK_M, BLOCK_N, BLOCK_K,
                                       32, kNumMathWarps, kL1PipeStage, kNWavesPin,
                                       /*DIV_ACC16=*/false>(
                    reinterpret_cast<const int8_t*>(matrixA),
                    reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale,
                    0, 0, valid_m,
                    matrixC + static_cast<uint64_t>(n_blk) * BLOCK_N,
                    scheduler.get_num_tokens(expert_idx),
                    math_warp_offset,
                    L1_SHAPE_N, reinterpret_cast<char*>(smem_w4a8_a_lds));
            } else {
                gemm_w4a8_channelwise_tile_isolated<L1_SHAPE_N, L1_SHAPE_K,
                                       BLOCK_M, BLOCK_N, BLOCK_K,
                                       32, kNumMathWarps, kL1PipeStage, kNWavesPin,
                                       /*DIV_ACC16=*/false>(
                    reinterpret_cast<const int8_t*>(matrixA),
                    reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale,
                    0, 0, valid_m, smem_l2_out,
                    scheduler.get_num_tokens(expert_idx),
                    math_warp_offset,
                    BLOCK_N, reinterpret_cast<char*>(smem_w4a8_a_lds));
            }
            }

            // BM=16/32: copy smem_l2_out → l1_output. BM=64 already stored there.
            __syncthreads();
            if constexpr (BLOCK_M != 64) {
                for (uint32_t row = epilogue_warp_idx; row < valid_m; row += kNumTotalWarps) {
                    const auto* src = reinterpret_cast<const int2*>(
                        smem_l2_out + row * BLOCK_N);
                    auto* dst = reinterpret_cast<int2*>(
                        matrixC + row * L1_SHAPE_N + n_blk * BLOCK_N);
                    #pragma unroll
                    for (uint32_t i = lane; i < BLOCK_N * 2 / 8; i += kWarpSizeLocal) {
                        dst[i] = src[i];
                    }
                }
            }

            // Signal L1 arrival (store-release, system scope)
            __syncthreads();
            if (epilogue_warp_idx == 0 && lane == 0) {
                __hip_atomic_fetch_or(
                    reinterpret_cast<uint64_t*>(workspace.get_l2_arrival_mask_ptr(pool_block_idx)),
                    (1ull << n_blk), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        });
        __syncthreads();  // L1 done for this epilogue block
    }

    // =====================================================================
    // ALL BLOCKS: L2 GEMM (epilogue + dispatch blocks)
    // Epilogue blocks finished L1, dispatch blocks finished dispatch.
    // Both participate in L2 using kNumSMs stride.
    // =====================================================================
    {
        // Dispatch blocks need to fetch expert recv counts for L2 scheduling.
        // Epilogue blocks already did this in for_each_l1_block.
        if (is_dispatch_block) {
            l2_scheduler.fetch_expert_recv_count();
        }

        // L2 GEMM: SiLU+quant + L2 GEMM + scatter
        l2_scheduler.for_each_l2_block([&](uint32_t expert_idx,
                                            uint32_t num_k_blocks,
                                            uint32_t m_blk, uint32_t n_blk) {
            const uint32_t valid_m = l2_scheduler.get_valid_m();
            const uint32_t pool_block_idx = l2_scheduler.get_current_pool_block_offset() + m_blk;
            const uint32_t m_idx = pool_block_idx * BLOCK_M;
            const uint32_t n_idx = n_blk * BLOCK_N;

            watchdog_mark<kWatchdog>(watchdog, 30, expert_idx, m_blk, n_blk);
            // ============ L2 GEMM ============
            // Wait for L2 pool tokens (SwiGLU+quant output) to be ready
            // KA-W4A8-SILU-OWN: one owner per pool M-block. L2 n_blk tiles of
            // the same m_blk race; CAS 0→1 wins SiLU, losers spin until 2.
            __shared__ uint32_t s_silu_won;
            if (epilogue_warp_idx == 0 && lane == 0) {
                // Step 1: wait for all L1 N-blocks to arrive
                volatile const uint64_t* vptr = workspace.get_l2_arrival_mask_ptr(pool_block_idx);
                const uint64_t expected = (kNumL1BlockNs >= 64) ?
                    ~0ull : ((1ull << kNumL1BlockNs) - 1ull);
                watchdog_mark<kWatchdog>(watchdog, 6, expert_idx, m_blk, pool_block_idx, vptr, expected);
                const auto t0 = clock64();
                bool printed = false;
                while (__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                          __HIP_MEMORY_SCOPE_SYSTEM) != expected) {
                    if (!printed && clock64() - t0 > kBarrierTimeoutCycles) {
                        DG_DBUG_PRINTF("MegaMoE spin timeout [L2wait]: exp=%llu got=%llu blk=%d pb=%u\n",
                               (unsigned long long)expected, (unsigned long long)*vptr,
                               (int)blockIdx.x, pool_block_idx);
                        printed = true;
                    }
                    __builtin_amdgcn_s_sleep(0);
                    prof_snop_run<4>();  // KA-PROF-SNOP L2wait
                }
                watchdog_mark<kWatchdog>(watchdog, 30, expert_idx, m_blk, n_blk);
                // Step 2: CAS to win SiLU ownership
                int32_t cas_expected = 0;
                int32_t old_val = atomicCAS_system(
                    workspace.get_l2_quant_done_ptr(pool_block_idx),
                    cas_expected, 1);
                s_silu_won = (old_val == 0) ? 1 : 0;
            }
            __syncthreads();

            if (valid_m == 0) {
                __syncthreads();
                return;
            }

            // ============ SwiGLU + per-token quant ============
            // KA-W4A8-SILU-COMPUTE: result = SiLU(gate)*up, then per-token
            // INT8: scale = max(amax, 1e-4)/127, q = round(result/scale)∈[-127,127].
            // Matches tests/test_mega_moe_w4a8_ep.py silu_and_mul_quant_int8_*.
            if (s_silu_won) {
                hip_bfloat16* l1_out = reinterpret_cast<hip_bfloat16*>(
                    slices.l1_output_buffer.get_data_buffer(m_idx));
                uint8_t* l2_out = slices.l2_token_buffer.get_data_buffer<uint8_t>(m_idx);
                float* l2_sf = slices.l2_sf_buffer.get_data_buffer<float>(m_idx);

                const uint32_t epi_tid = epilogue_warp_idx * kWarpSizeLocal + lane;
                for (uint32_t t = 0; t < valid_m; t += 2) {
                    float local_amax[2] = {0.0f, 0.0f};

                    if (t < valid_m) {
                        const hip_bfloat16* l1_row = l1_out + t * L1_SHAPE_N;
                        for (uint32_t i = epi_tid; i < kIntermediateHidden; i += kNumThreads) {
                            // Match the L1 weight AND scale ordering. Public launches
                            // share BM64's [gate256 | up256] tiles; the legacy
                            // plain layout remains available to internal callers.
                            const uint32_t gate_col = kL1Tile256 ? (i / 256) * 512 + i % 256 : i;
                            const uint32_t up_col = kL1Tile256 ? gate_col + 256 : kIntermediateHidden + i;
                            float gate_val = static_cast<float>(l1_row[gate_col]);
                            float up_val = static_cast<float>(l1_row[up_col]);
                            float result = deep_gemm::mega::hcu::swiglu_nv(
                                gate_val, up_val, activation_clamp, fast_math);
                            smem_silu_result[0][i] = hip_bfloat16(result);
                            local_amax[0] = fmaxf(local_amax[0], fabsf(result));
                        }
                    }
                    if (t + 1 < valid_m) {
                        const hip_bfloat16* l1_row = l1_out + (t + 1) * L1_SHAPE_N;
                        for (uint32_t i = epi_tid; i < kIntermediateHidden; i += kNumThreads) {
                            // Match the L1 weight AND scale ordering. Public launches
                            // share BM64's [gate256 | up256] tiles; the legacy
                            // plain layout remains available to internal callers.
                            const uint32_t gate_col = kL1Tile256 ? (i / 256) * 512 + i % 256 : i;
                            const uint32_t up_col = kL1Tile256 ? gate_col + 256 : kIntermediateHidden + i;
                            float gate_val = static_cast<float>(l1_row[gate_col]);
                            float up_val = static_cast<float>(l1_row[up_col]);
                            float result = deep_gemm::mega::hcu::swiglu_nv(
                                gate_val, up_val, activation_clamp, fast_math);
                            smem_silu_result[1][i] = hip_bfloat16(result);
                            local_amax[1] = fmaxf(local_amax[1], fabsf(result));
                        }
                    }

                    local_amax[0] = warp_reduce_max(local_amax[0]);
                    local_amax[1] = warp_reduce_max(local_amax[1]);
                    if (lane == 0) {
                        smem_warp_amax[epilogue_warp_idx] = local_amax[0];
                        smem_warp_amax[kNumTotalWarps + epilogue_warp_idx] = local_amax[1];
                    }
                    __syncthreads();

                    float amax0 = 0.0f, amax1 = 0.0f;
                    #pragma unroll
                    for (uint32_t w = 0; w < kNumTotalWarps; ++w) {
                        amax0 = fmaxf(amax0, smem_warp_amax[w]);
                        amax1 = fmaxf(amax1, smem_warp_amax[kNumTotalWarps + w]);
                    }
                    float scale0 = fmaxf(amax0, 1.0e-4f) / 127.0f;
                    float scale1 = fmaxf(amax1, 1.0e-4f) / 127.0f;
                    if (epilogue_warp_idx == 0 && lane == 0) {
                        l2_sf[t] = scale0;
                        if (t + 1 < valid_m) l2_sf[t + 1] = scale1;
                    }

                    float inv_scale0 = __frcp_rn(scale0);
                    float inv_scale1 = __frcp_rn(scale1);
                    if (t < valid_m) {
                        auto* out_u64 = reinterpret_cast<uint64_t*>(
                            l2_out + t * kIntermediateHidden);
                        const uint32_t num_u64 = kIntermediateHidden / 8;
                        for (uint32_t vi = epi_tid; vi < num_u64; vi += kNumThreads) {
                            uint64_t packed = 0;
                            #pragma unroll
                            for (uint32_t j = 0; j < 8; ++j) {
                                float result = static_cast<float>(smem_silu_result[0][vi * 8 + j]);
                                float quant_val = nearbyintf(result * inv_scale0);
                                quant_val = fminf(fmaxf(quant_val, -127.0f), 127.0f);
                                packed |= (static_cast<uint64_t>(static_cast<uint8_t>(
                                    static_cast<int8_t>(quant_val))) << (j * 8));
                            }
                            out_u64[vi] = packed;
                        }
                    }
                    if (t + 1 < valid_m) {
                        auto* out_u64 = reinterpret_cast<uint64_t*>(
                            l2_out + (t + 1) * kIntermediateHidden);
                        const uint32_t num_u64 = kIntermediateHidden / 8;
                        for (uint32_t vi = epi_tid; vi < num_u64; vi += kNumThreads) {
                            uint64_t packed = 0;
                            #pragma unroll
                            for (uint32_t j = 0; j < 8; ++j) {
                                float result = static_cast<float>(smem_silu_result[1][vi * 8 + j]);
                                float quant_val = nearbyintf(result * inv_scale1);
                                quant_val = fminf(fmaxf(quant_val, -127.0f), 127.0f);
                                packed |= (static_cast<uint64_t>(static_cast<uint8_t>(
                                    static_cast<int8_t>(quant_val))) << (j * 8));
                            }
                            out_u64[vi] = packed;
                        }
                    }
                    // Every wave must finish reading this row pair and its amax
                    // before any wave overwrites the shared arrays.
                    __syncthreads();
                }

                __syncthreads();
                if (epilogue_warp_idx == 0 && lane == 0) {
                    __hip_atomic_exchange(
                        workspace.get_l2_quant_done_ptr(pool_block_idx), 2,
                        __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            } else {
                // Lost — wait for SiLU to complete
                if (epilogue_warp_idx == 0 && lane == 0) {
                    volatile const int32_t* vptr = workspace.get_l2_quant_done_ptr(pool_block_idx);
                    watchdog_mark<kWatchdog>(watchdog, 7, expert_idx, m_blk, pool_block_idx, vptr, 2);
                    const auto t0 = clock64();
                    bool printed = false;
                    while (__hip_atomic_load(vptr, __ATOMIC_ACQUIRE,
                                              __HIP_MEMORY_SCOPE_SYSTEM) != 2) {
                        if (!printed && clock64() - t0 > kBarrierTimeoutCycles) {
                            DG_DBUG_PRINTF("MegaMoE spin timeout [SiLUwait]: blk=%d pb=%u\n",
                                   (int)blockIdx.x, pool_block_idx);
                            printed = true;
                        }
                        __builtin_amdgcn_s_sleep(0);
                        prof_snop_run<8>();  // KA-PROF-SNOP SiLUwait
                    }
                    watchdog_mark<kWatchdog>(watchdog, 30, expert_idx, m_blk, n_blk);
                }
                __syncthreads();
            }

            // L2 GEMM setup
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

            // BM=64: GEMM writes the per-CTA global tile [64, 512].
            // BM=16/32: smem tile [BM, 512]. Scatter stride is BLOCK_N either way.
            hip_bfloat16* l2_tile = smem_l2_out;
            if constexpr (BLOCK_M == 64) {
                l2_tile = w4a8_l2_cta_tile;
            }
            if (epilogue_warp_idx < kNumMathWarps) {
            // KA-W4A8-BM64-W4-GRID: BM=64 L2 is the same W4 oneshot as L1. BM=16/32
            // stay on isolated.
            if constexpr (BLOCK_M == 64) {
                gemm_w4a8_channelwise_tile_oneshot<L2_SHAPE_N, L2_SHAPE_K,
                                       BLOCK_M, BLOCK_N, BLOCK_K,
                                       32, kNumMathWarps, kL2PipeStage, kNWavesPin,
                                       /*DIV_ACC16=*/false>(
                    reinterpret_cast<const int8_t*>(matrixA),
                    reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale,
                    0, 0, valid_m, l2_tile,
                    l2_scheduler.get_num_tokens(expert_idx),
                    math_warp_offset,
                    BLOCK_N, reinterpret_cast<char*>(smem_w4a8_a_lds));
            } else {
                gemm_w4a8_channelwise_tile_isolated<L2_SHAPE_N, L2_SHAPE_K,
                                       BLOCK_M, BLOCK_N, BLOCK_K,
                                       32, kNumMathWarps, kL2PipeStage, kNWavesPin,
                                       /*DIV_ACC16=*/false>(
                    reinterpret_cast<const int8_t*>(matrixA),
                    reinterpret_cast<const int8_t*>(matrixB),
                    matrixA_scale, matrixB_scale,
                    0, 0, valid_m, l2_tile,
                    l2_scheduler.get_num_tokens(expert_idx),
                    math_warp_offset,
                    BLOCK_N, reinterpret_cast<char*>(smem_w4a8_a_lds));
            }
            }

            __syncthreads();

            // KA-W4A8-BN512-SCATTER / KA-W4A8-BM64-W4-GRID: one int4 is 8 bf16.
            // BN=512: 64 lanes × 1 int4, dst index n_blk*64+lane.
            // L1 has 12 n_blk, L2 has 14. 14 × 64 = 896 int4 = 7168 columns.
            // Combine still walks the full H=7168 row as j*64+lane.
            constexpr uint32_t kBf16PerInt4 = 8;
            constexpr uint32_t kInt4PerRow = BLOCK_N / kBf16PerInt4;
            static_assert(kInt4PerRow % kWarpSizeLocal == 0,
                          "scatter int4 count must be a multiple of the lanes");
            constexpr uint32_t kScatterPasses = kInt4PerRow / kWarpSizeLocal;

            for (uint32_t row_in_block = epilogue_warp_idx;
                 row_in_block < valid_m;
                 row_in_block += kNumTotalWarps) {
                const auto& meta = *workspace.get_token_src_metadata_ptr(m_idx + row_in_block);
                const uint32_t dst_rank_idx = meta.rank_idx;
                const uint32_t dst_token_idx = meta.token_idx;
                const uint32_t dst_topk_idx = meta.topk_idx;

                void* dst_ptr = slices.combine_token_buffer.get_data_buffer(dst_token_idx, dst_topk_idx);
                auto* dst = reinterpret_cast<int4*>(sym.map(dst_ptr, dst_rank_idx));
                const auto* row_ptr = reinterpret_cast<const int4*>(
                    l2_tile + row_in_block * BLOCK_N);
                #pragma unroll
                for (uint32_t pass = 0; pass < kScatterPasses; ++pass) {
                    const uint32_t vec = pass * kWarpSizeLocal + lane;
                    dst[n_blk * kInt4PerRow + vec] = row_ptr[vec];
                }
            }
            // __syncwarp();  -- redundant, __syncthreads below covers
        });
        __syncthreads();  // all blocks done with L2
    }

    // =====================================================================
    // ALL BLOCKS: publish scatter -> cleanup -> CTA0 tag3 -> combine
    // =====================================================================
    // Every scatter writer publishes before joining CTA0. Tag3 below orders
    // all peer scatter writes before local combine, so tag2 is unnecessary.
    __threadfence_system();
    __syncthreads();
    grid_sync<0, kWatchdog>(
        workspace.get_grid_sync_count_ptr<kSplitCombineGridSyncIndex>(), kNumSMs, watchdog);
    __syncthreads();
    // The split schedule does not consume tickets. Keep them zero when
    // this shared workspace transitions back to the BM64 ticket schedule.
    if (sm_idx == 0 && thread_idx == 0) {
        __hip_atomic_store(workspace.get_l1_preempt_ticket_ptr(), 0u,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(workspace.get_l2_preempt_ticket_ptr(), 0u,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    // Cleanup workspace
    {
        const uint32_t max_cleanup_iters = ceil_div_u32(
            static_cast<uint32_t>(num_experts_per_rank), kNumSMs);
        uint32_t cleanup_pool_block_offset = 0;
        // Pass 1: every wave must consume recv_sum before any wave clears it.
        // Otherwise a late wave can see zero and skip its arrival/mask rows.
        {
            for (uint32_t iter = 0, i = sm_idx; iter < max_cleanup_iters; ++iter, i += kNumSMs) {
                if (i < static_cast<uint32_t>(num_experts_per_rank)) {
                    const auto num_recv_tokens = static_cast<uint32_t>(
                        *workspace.get_expert_recv_count_sum_ptr(i));
                    const auto num_recv_m_blocks = ceil_div_u32(num_recv_tokens, BLOCK_M);
                    cleanup_pool_block_offset = scheduler.get_pool_block_offset(i);

                    for (uint32_t j = thread_idx; j < static_cast<uint32_t>(num_ranks); j += kNumThreads)
                        *workspace.get_expert_recv_count_ptr(j, i) = 0;

                    for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumThreads) {
                        const uint32_t pb = cleanup_pool_block_offset + j;
                        *workspace.get_l1_arrival_count_ptr(pb) = 0;
                        *workspace.get_l2_arrival_mask_ptr(pb) = 0;
                        *workspace.get_l2_quant_done_ptr(pb) = 0;
                    }
                }
            }
        }
        __syncthreads();
        // Pass 2: clearing recv_sum cannot race any remaining per-wave read.
        for (uint32_t iter = 0, i = sm_idx; iter < max_cleanup_iters; ++iter, i += kNumSMs) {
            if (i < static_cast<uint32_t>(num_experts_per_rank) && thread_idx == 0)
                *workspace.get_expert_recv_count_sum_ptr(i) = 0;
        }
    }
    __threadfence_system();
    __syncthreads();
    // Join cleanup before the single cross-rank participant announces it.
    grid_sync<0, kWatchdog>(
        workspace.get_grid_sync_count_ptr<kSplitCombineGridSyncIndex>(), kNumSMs, watchdog);
    __syncthreads();
    if (sm_idx == 0)
        rank_barrier<0, kWatchdog>(signal_buffers, rank_idx, num_ranks,
                                kSplitAfterWorkspaceCleanBarrierTag, watchdog);
    grid_sync<0, kWatchdog>(
        workspace.get_grid_sync_count_ptr<kSplitCombineGridSyncIndex>(), kNumSMs, watchdog);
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
             token_idx += kNumSMs * static_cast<int>(kNumTotalWarps)) {

            float weights[kNumTopk];
            #pragma unroll
            for (uint32_t k = 0; k < kNumTopk; ++k) {
                weights[k] = slices.input_topk_weights_buffer.get_data_buffer<float>(token_idx)[k];
            }

            auto* dst_base = reinterpret_cast<int4*>(y + token_idx * kHidden);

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
    watchdog_mark<kWatchdog>(watchdog, 50);
}

} // namespace deep_gemm::mega::w4a8
