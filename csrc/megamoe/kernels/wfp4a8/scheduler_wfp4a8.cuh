// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// MegaMoE scheduler for HCU gfx938 (64-lane wavefront).
// Ported from SM90 scheduler/mega_moe.cuh, with 32-lane intrinsics
// replaced by DeepEP-style 64-lane warp_reduce.

#include <cstdint>
#include <hip/hip_runtime.h>
#include "params_wfp4a8.h"
#include "workspace_wfp4a8.cuh"
#include "warp_reduce_wfp4a8.cuh"
#include "comm_wfp4a8.cuh"
#include "runtime_experiment_flags.cuh"

namespace deep_gemm::mega::wfp4a8 {

inline constexpr uint32_t kW8MergedTailRows = 16;

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kNumSMs,
          uint32_t kNumDispatchSMs = kNumSMs,
          uint32_t kExpertsPerLaneCap = kMaxExpertsPerLane,
          uint32_t kL2PreemptTail = 0,
          uint32_t kSpinTrap = 1,
          uint32_t kL1NGroup = 1,
          bool kPullRecvCounts = false, bool kShareSchedulerTables = false,
          bool kPairPreemptM = false, bool kL2LargeMFirst = false>
struct MegaMoEScheduler {
    // Compile-time constants from shapes
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N;
    // KA-W4A8-L1-NGROUP: L1 的 N 方向工作单元数。kL1NGroup = 3 时一个单元是
    // 同一 (专家, m) 的连续 3 个 n_blk（一个 768 列量化组），L2 仍是 kNumL2BlockNs。
    static constexpr uint32_t kNumL1TileNs = kNumL1BlockNs / kL1NGroup;

    static_assert(L1_SHAPE_N % BLOCK_N == 0, "Invalid shape");
    static_assert(L2_SHAPE_N % BLOCK_N == 0, "Invalid shape");
    static_assert(L1_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    static_assert(L2_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    // Pre-pull split (E/P) is a runtime kernel argument; the host checks
    // 0 < P < launch grid, so no compile-time bound is needed here.
    static_assert(kNumL1BlockNs % kL1NGroup == 0,
                  "KA-W4A8-L1-NGROUP: L1 N tiles must split into whole groups");

    const uint32_t launch_num_dispatch_sms;

    __device__ uint32_t num_dispatch_sms() const {
        return kNumDispatchSMs ? kNumDispatchSMs : launch_num_dispatch_sms;
    }

    // Runtime topology — read from workspace reference to avoid redundant SGPR copies.
    // num_experts_per_rank, num_ranks: read from workspace.num_experts_per_rank / .num_ranks
    // num_experts_per_lane: computed on-the-fly from num_experts_per_rank

    const HCUMegaMoeWorkspace& workspace;

    // Per-lane cached token counts stored in shared memory to reduce VGPR pressure.
    // smem_expert_counts[lane_id * kExpertsPerLaneCap + i] holds
    // expert (i * 64 + lane_id)'s count.
    uint32_t* smem_expert_counts;  // [kWarpSize * kExpertsPerLaneCap] in shared memory
#if DG_W4A8_SCHED_OPT
    // Prefix tables are only valid for the four-wave BM64 kernel. BM16/32
    // use eight waves and separate L1/L2 schedulers, so keep their original
    // count-based walks for both initialization and every lookup.
    static constexpr bool kUsePrefixScheduler =
        BLOCK_M == 64 && kExpertsPerLaneCap >= 1 && kExpertsPerLaneCap <= 2 && kPullRecvCounts;
    static_assert(!kShareSchedulerTables || kUsePrefixScheduler,
                  "CTA-shared scheduler tables require the BM64 prefix scheduler");
    static_assert(!kPairPreemptM || (kUsePrefixScheduler && kShareSchedulerTables),
                  "paired M tickets require the CTA-shared BM64 prefix scheduler");
    static_assert(!kL2LargeMFirst || kPairPreemptM, "large-M L2 ordering uses paired M tickets");
    static constexpr uint32_t kPrefixEntries = 64 * kExpertsPerLaneCap + 1;
    static constexpr uint32_t kL2LargePrefix = 2 * kPrefixEntries;
    static constexpr uint32_t kL2SmallPrefix = 3 * kPrefixEntries;

    __device__ uint32_t l2_prefix_value(uint32_t base, uint32_t expert) const {
        return __builtin_amdgcn_readfirstlane(smem_m_prefix[base + expert]);
    }

    static __host__ __device__ constexpr bool small_last_m(uint32_t rows, uint32_t pairs) {
        return pairs != 0 && rows - (pairs - 1) * 2 * BLOCK_M <= BLOCK_M + 16;
    }
    uint32_t* smem_m_prefix = nullptr;

    __device__ uint32_t prefix_value(uint32_t i) const {
        return __builtin_amdgcn_readfirstlane(smem_m_prefix[i]);
    }

    __device__ uint32_t ticket_prefix_value(uint32_t i) const {
        if constexpr (kPairPreemptM)
            return __builtin_amdgcn_readfirstlane(smem_m_prefix[kPrefixEntries + i]);
        return prefix_value(i);
    }

    // Upper bound skips empty experts even when adjacent prefixes coincide.
    // The ticket prefix counts paired units only when enabled. All workspace
    // offsets still come from the original physical M64 prefix.
    template <bool kUseL2Order = false>
    __device__ bool claim_prefix(uint32_t ticket, uint32_t begin, uint32_t ns,
                                 uint32_t& expert, uint32_t& m, uint32_t& n,
                                 uint32_t l2_prefix = 0, bool last_m_only = false) {
        auto work_prefix = [&](uint32_t e) {
            if constexpr (kUseL2Order)
                return l2_prefix_value(l2_prefix, e);
            else
                return ticket_prefix_value(e);
        };
        const uint32_t epr = get_num_experts_per_rank();
        const uint32_t start = work_prefix(begin);
        if (ticket >= (work_prefix(epr)-start)*ns) return false;
        const uint32_t target = __builtin_amdgcn_readfirstlane(ticket/ns + start);
        uint32_t lo=begin, hi=epr;
        while (lo<hi) {
            const uint32_t mid=(lo+hi)/2;
            if (work_prefix(mid+1)<=target) lo=mid+1;
            else hi=mid;
        }
        expert=lo;
        const uint32_t base=work_prefix(expert);
        const uint32_t num_m=work_prefix(expert+1)-base;
        const uint32_t local=ticket-(base-start)*ns;
        n=local/num_m;
        uint32_t unit_m = local - n * num_m;
        if constexpr (kUseL2Order) {
            if (last_m_only)
                unit_m = ticket_prefix_value(expert + 1) - ticket_prefix_value(expert) - 1;
        }
        m = kPairPreemptM ? unit_m * 2 : unit_m;
        current_local_expert_idx=expert;
        current_num_tokens=get_num_tokens(expert);
        current_pool_block_offset = kPairPreemptM ? prefix_value(expert) : base;
        m_block_idx=m;n_block_idx=n;
        return true;
    }
#else
    static_assert(!kPairPreemptM, "paired M tickets require DG_W4A8_SCHED_OPT=1");
#endif

    uint32_t current_local_expert_idx = 0;
    uint32_t current_num_tokens = 0;
    uint32_t current_pool_block_offset = 0;
    uint32_t m_block_idx = 0;
    uint32_t n_block_idx = 0;

    __device__ MegaMoEScheduler(const HCUMegaMoeWorkspace& ws,
                                 uint32_t experts_per_rank,
                                 uint32_t ranks,
                                 uint32_t* smem_expert_counts_ptr,
                                 uint32_t /*grid_ctas*/ = kNumSMs,
                                 uint32_t dispatch_ctas = kNumDispatchSMs)
        : launch_num_dispatch_sms(dispatch_ctas),
          workspace(ws), smem_expert_counts(smem_expert_counts_ptr) {}

    // Accessor for per-lane expert count 鈥?replaces stored_num_tokens_per_expert[i]
    __device__ uint32_t get_stored_expert_count(uint32_t i) const {
        return smem_expert_counts[lane_id() * kExpertsPerLaneCap + i];
    }
    __device__ void set_stored_expert_count(uint32_t i, uint32_t val) {
        smem_expert_counts[lane_id() * kExpertsPerLaneCap + i] = val;
    }

    // Accessors for uniform values read from workspace
    __device__ uint32_t get_num_experts_per_rank() const { return workspace.num_experts_per_rank; }
    __device__ uint32_t get_num_ranks() const { return workspace.num_ranks; }
    __device__ uint32_t get_num_experts_per_lane() const {
        return (workspace.num_experts_per_rank + 63) / 64;
    }

    __device__ uint32_t get_num_tokens(const uint32_t expert_idx) const {
        uint32_t valid_value = 0;
        const uint32_t epl = get_num_experts_per_lane();
        #pragma unroll
        for (uint32_t i = 0; i < kExpertsPerLaneCap; ++i) {
            if (i >= epl) break;
            if (expert_idx == i * 64 + lane_id())
                valid_value = get_stored_expert_count(i);
        }
        // Broadcast from the lane that holds the value
        return shfl_sync(valid_value, expert_idx % 64);
    }

    __device__ uint32_t get_pool_block_offset(const uint32_t expert_idx) {
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler)
            return prefix_value(expert_idx);
#endif
        uint32_t num_blocks = 0;
        const uint32_t epl = get_num_experts_per_lane();
        #pragma unroll
        for (uint32_t i = 0; i < kExpertsPerLaneCap; ++i) {
            if (i >= epl) break;
            if (i * 64 + lane_id() < expert_idx)
                num_blocks += ceil_div_u32(get_stored_expert_count(i), BLOCK_M);
        }
        return warp_reduce_sum(num_blocks);
    }

    __device__ void set_expert_idx(const uint32_t expert_idx) {
        current_local_expert_idx = expert_idx;
        current_num_tokens = get_num_tokens(expert_idx);
        current_pool_block_offset = get_pool_block_offset(expert_idx);
    }

    __device__ uint32_t get_current_pool_block_offset() const {
        return current_pool_block_offset;
    }

    __device__ uint32_t get_valid_m() const {
        return constexpr_min(current_num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
    }

    template <uint32_t TailRows = 0>
    __device__ uint32_t get_valid_paired_m() const {
        static_assert(kPairPreemptM, "valid paired rows require a paired ticket");
        static_assert(TailRows <= BLOCK_M, "a paired tile can merge at most one physical tail");
        constexpr uint32_t kPairRows = 2 * BLOCK_M;
        const uint32_t remaining = current_num_tokens - m_block_idx * BLOCK_M;
        if constexpr (TailRows != 0) {
            // The preceding full pair covers this final short ticket.
            if (m_block_idx >= 2 && remaining <= TailRows)
                return 0;
            if (remaining <= kPairRows + TailRows)
                return remaining;
        }
        return constexpr_min(remaining, kPairRows);
    }

    __device__ __forceinline__ void build_expert_recv_count() {
        const uint32_t epr = get_num_experts_per_rank();
        const uint32_t epl = get_num_experts_per_lane();
        const uint32_t nr = get_num_ranks();
        // Each lane caches experts at indices (i * 64 + lane_id)
        #pragma unroll
        for (uint32_t i = 0; i < kExpertsPerLaneCap; ++i) {
            if (i >= epl) break;
            const auto expert_idx = i * 64 + lane_id();
            uint64_t value = 0;
            if (expert_idx < epr) {
                // KA-W4A8-SPIN-TRAP-TMPL: kSpinTrap=0 keeps the quorum spin only.
                long long t0 = 0;
                if constexpr (kSpinTrap != 0)
                    t0 = clock64();
                // BM64 rebuilds one marker per source rank. Keep the old
                // default for the uninstantiated BM16/32 push-protocol caller.
                const uint32_t quorum = kPullRecvCounts ? nr : num_dispatch_sms() * nr;
                do {
                    value = __hip_atomic_load(
                        workspace.get_expert_recv_count_sum_ptr(expert_idx),
                        __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    if constexpr (kSpinTrap != 0) {
                        if (clock64() - t0 > kSpinTrapCycles) {
                            // a=expert b=quorum(hi32) e=got hi32 f=low32 token count
                            mega_spin_trap("fetch_recv", expert_idx, quorum, 0, 0,
                                           static_cast<unsigned long long>(value >> 32),
                                           static_cast<unsigned long long>(static_cast<uint32_t>(value)));
                        }
                    } else {
                        (void)t0;
                    }
                } while (static_cast<uint32_t>(value >> 32) != quorum);
            }
            set_stored_expert_count(i, static_cast<uint32_t>(value));
        }
        syncwarp();
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler) {
            const uint32_t lane = lane_id();
            if (lane == 0) {
                smem_m_prefix[0] = 0;
                if constexpr (kPairPreemptM)
                    smem_m_prefix[kPrefixEntries] = 0;
                if constexpr (kL2LargeMFirst) {
                    smem_m_prefix[kL2LargePrefix] = 0;
                    smem_m_prefix[kL2SmallPrefix] = 0;
                }
            }
            uint32_t carry = 0;
            uint32_t pair_carry = 0;
            uint32_t large_carry = 0;
            uint32_t small_carry = 0;
            #pragma unroll
            for (uint32_t i = 0; i < kExpertsPerLaneCap; ++i) {
                const uint32_t e = i * 64 + lane;
                const uint32_t rows = e < epr ? get_stored_expert_count(i) : 0;
                uint32_t inclusive = ceil_div_u32(rows, BLOCK_M);
                uint32_t pair_inclusive = ceil_div_u32(inclusive, 2);
                if constexpr (kPairPreemptM) {
                    constexpr uint32_t kPairRows = 2 * BLOCK_M;
                    const uint32_t remainder = rows % kPairRows;
                    const bool merged_tail = rows > kPairRows && remainder > 0 &&
                                             remainder <= kW8MergedTailRows;
                    pair_inclusive -= static_cast<uint32_t>(merged_tail);
                }
                uint32_t small_inclusive = 0;
                uint32_t large_inclusive = 0;
                if constexpr (kL2LargeMFirst) {
                    small_inclusive = small_last_m(rows, pair_inclusive) ? 1u : 0u;
                    large_inclusive = pair_inclusive - small_inclusive;
                }
                #pragma unroll
                for (uint32_t delta = 1; delta < 64; delta <<= 1) {
                    const uint32_t prev = __shfl_up(inclusive, delta, 64);
                    if (lane >= delta) inclusive += prev;
                    if constexpr (kPairPreemptM) {
                        const uint32_t prev_pair = __shfl_up(pair_inclusive, delta, 64);
                        if (lane >= delta) pair_inclusive += prev_pair;
                    }
                    if constexpr (kL2LargeMFirst) {
                        const uint32_t prev_large = __shfl_up(large_inclusive, delta, 64);
                        const uint32_t prev_small = __shfl_up(small_inclusive, delta, 64);
                        if (lane >= delta) {
                            large_inclusive += prev_large;
                            small_inclusive += prev_small;
                        }
                    }
                }
                smem_m_prefix[e + 1] = carry + inclusive;
                carry += shfl_sync(inclusive, 63);
                if constexpr (kPairPreemptM) {
                    smem_m_prefix[kPrefixEntries + e + 1] = pair_carry + pair_inclusive;
                    pair_carry += shfl_sync(pair_inclusive, 63);
                }
                if constexpr (kL2LargeMFirst) {
                    smem_m_prefix[kL2LargePrefix + e + 1] = large_carry + large_inclusive;
                    smem_m_prefix[kL2SmallPrefix + e + 1] = small_carry + small_inclusive;
                    large_carry += shfl_sync(large_inclusive, 63);
                    small_carry += shfl_sync(small_inclusive, 63);
                }
            }
            syncwarp();
        }
#endif
    }

    // CTA collective when the count and prefix tables are shared by all waves.
    __device__ void fetch_expert_recv_count() {
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler) {
            constexpr uint32_t kTableRows = kL2LargeMFirst ? 4 : (kPairPreemptM ? 2 : 1);
            constexpr uint32_t kTableEntries = kPrefixEntries * kTableRows;
            __shared__ uint32_t m_prefix[kShareSchedulerTables ? 1 : 4][kTableEntries];
            smem_m_prefix = m_prefix[kShareSchedulerTables ? 0 : threadIdx.x / kWarpSize];
        }
#endif
        if (!kShareSchedulerTables || threadIdx.x < kWarpSize) {
            build_expert_recv_count();
        }
        if constexpr (kShareSchedulerTables) {
            __syncthreads();
        }

        // Only the printing lane participates here, so use a direct lookup
        // for the CTA-shared table instead of a wave shuffle.
#if DG_MEGAMOE_DBUG
        if (lane_id() == 0 && blockIdx.x == 0 && (!kShareSchedulerTables || threadIdx.x == 0)) {
            for (uint32_t e = 0; e < get_num_experts_per_rank(); ++e) {
                const uint32_t cnt = kShareSchedulerTables
                    ? smem_expert_counts[(e % kWarpSize) * kExpertsPerLaneCap + e / kWarpSize]
                    : get_num_tokens(e);
                DG_DBUG_PRINTF("[DBUG] SCHED blk=%d expert[%u] recv_count=%u\n",
                       blockIdx.x, e, cnt);
            }
        }
#endif
    }

    // Token pull walk over experts [expert_begin, expert_end). Extracted from
    // the fused kernel's pull loop so the two-phase pull is UT-reachable.
    // The segment's flattened token sequence is the experts concatenated in
    // index order. The calling wave owns tokens wave_token0, wave_token0 +
    // wave_stride, ... of the segment (wave_token0 = global wave index,
    // wave_stride = total waves pulling this segment). pool offsets keep
    // accumulating across [0, expert_begin): the continuation segment
    // continues where the pre-pull segment stopped, it does not restart at
    // pool block 0. Caller must have run fetch_expert_recv_count().
    // func(expert_idx, token_idx_in_expert, pool_token_idx, pool_block_idx)
    // is warp-uniform. KA-W4A8-L1-PREPULL
    template <typename Func>
    __device__ void for_each_pulled_token(uint32_t expert_begin, uint32_t expert_end,
                                          uint32_t wave_token0, uint32_t wave_stride,
                                          Func&& func) {
        uint32_t expert_pool_block_offset = 0;
        uint32_t seg_token_base = 0;
        for (uint32_t e = 0; e < expert_begin; ++e) {
            const uint32_t tok = get_num_tokens(e);
            expert_pool_block_offset += ceil_div_u32(tok, BLOCK_M);
            seg_token_base += tok;
        }
        int current_expert_idx = static_cast<int>(expert_begin) - 1;
        uint32_t expert_start_idx = seg_token_base;
        uint32_t expert_end_idx = seg_token_base;
        for (uint32_t token_idx = seg_token_base + wave_token0; ; token_idx += wave_stride) {
            while (token_idx >= expert_end_idx) {
                if (++current_expert_idx >= static_cast<int>(expert_end))
                    return;
                expert_pool_block_offset += ceil_div_u32(expert_end_idx - expert_start_idx, BLOCK_M);
                expert_start_idx = expert_end_idx;
                expert_end_idx += get_num_tokens(current_expert_idx);
            }
            const uint32_t token_idx_in_expert = token_idx - expert_start_idx;
            const uint32_t pool_token_idx = expert_pool_block_offset * BLOCK_M + token_idx_in_expert;
            const uint32_t pool_block_idx = expert_pool_block_offset + token_idx_in_expert / BLOCK_M;
            func(static_cast<uint32_t>(current_expert_idx), token_idx_in_expert,
                 pool_token_idx, pool_block_idx);
        }
    }

    // Total L1 work units over every expert, each worth kNumL1TileNs tiles
    // (kL1NGroup n_blk collapsed into one 256/768-column quant group).
    // All lanes of the calling wave must enter. KA-W4A8-FULL-PREEMPT
    __device__ uint32_t l1_preempt_tile_count() {
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler)
            return ticket_prefix_value(get_num_experts_per_rank()) * kNumL1TileNs;
#endif
        uint32_t total = 0;
        const uint32_t epr = get_num_experts_per_rank();
        for (uint32_t e = 0; e < epr; ++e) {
            const uint32_t num_m = ceil_div_u32(get_num_tokens(e), BLOCK_M);
            total += num_m * kNumL1TileNs;
        }
        return total;
    }

    // Map a global L1 ticket onto (expert, m, n_grp) and point this scheduler
    // at it. Ticket 0 is the first work unit of expert 0. Same (n, m) order
    // as the static L1 walk, so the GEMM/body caller is unchanged.
    __device__ bool claim_l1_preempt_tile(uint32_t ticket,
                                          uint32_t& expert, uint32_t& m, uint32_t& n) {
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler)
            return claim_prefix(ticket,0,kNumL1TileNs,expert,m,n);
#endif
        uint32_t left = ticket;
        const uint32_t epr = get_num_experts_per_rank();
        for (uint32_t e = 0; e < epr; ++e) {
            const uint32_t num_m = ceil_div_u32(get_num_tokens(e), BLOCK_M);
            const uint32_t tiles = num_m * kNumL1TileNs;
            if (left < tiles) {
                n = left / num_m;
                m = left - n * num_m;
                expert = e;
                set_expert_idx(e);
                m_block_idx = m;
                n_block_idx = n;
                return true;
            }
            left -= tiles;
        }
        return false;
    }

    // Tile count of experts [preempt_from, epr). All lanes of the calling
    // wave must enter. KA-W4A8-L2-PREEMPT
    __device__ uint32_t l2_preempt_tile_count(uint32_t preempt_from) {
#if DG_W4A8_SCHED_OPT
        if constexpr (kUsePrefixScheduler)
            return (ticket_prefix_value(get_num_experts_per_rank()) -
                    ticket_prefix_value(preempt_from)) * kNumL2BlockNs;
#endif
        uint32_t total = 0;
        const uint32_t epr = get_num_experts_per_rank();
        for (uint32_t e = preempt_from; e < epr; ++e) {
            const uint32_t num_m = ceil_div_u32(get_num_tokens(e), BLOCK_M);
            total += num_m * kNumL2BlockNs;
        }
        return total;
    }

    // Map a tail ticket onto (expert, m, n) and point this scheduler at it.
    // Ticket 0 is the first tile of preempt_from. Same (n, m) order as the
    // static walk. Returns false when the ticket is past the tail.
    __device__ bool claim_l2_preempt_tile(uint32_t ticket, uint32_t preempt_from,
                                          uint32_t& expert, uint32_t& m, uint32_t& n) {
#if DG_W4A8_SCHED_OPT
        if constexpr (kL2LargeMFirst) {
            const uint32_t epr = get_num_experts_per_rank();
            if (preempt_from >= epr) return false;
            const uint32_t large_tickets = (l2_prefix_value(kL2LargePrefix, epr) -
                l2_prefix_value(kL2LargePrefix, preempt_from)) * kNumL2BlockNs;
            const bool small = ticket >= large_tickets;
            return claim_prefix<true>(small ? ticket - large_tickets : ticket,
                preempt_from, kNumL2BlockNs, expert, m, n,
                small ? kL2SmallPrefix : kL2LargePrefix, small);
        }
        if constexpr (kUsePrefixScheduler)
            return claim_prefix(ticket,preempt_from,kNumL2BlockNs,expert,m,n);
#endif
        uint32_t left = ticket;
        const uint32_t epr = get_num_experts_per_rank();
        for (uint32_t e = preempt_from; e < epr; ++e) {
            const uint32_t tok = get_num_tokens(e);
            const uint32_t num_m = ceil_div_u32(tok, BLOCK_M);
            const uint32_t tiles = num_m * kNumL2BlockNs;
            if (left < tiles) {
                n = left / num_m;
                m = left - n * num_m;
                expert = e;
                set_expert_idx(e);
                m_block_idx = m;
                n_block_idx = n;
                return true;
            }
            left -= tiles;
        }
        return false;
    }
};

} // namespace deep_gemm::mega::wfp4a8
