// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Workspace metadata layout for HCU MegaMoE.
// Ported from SM90 layout/mega_moe.cuh:SM90Workspace (lines 210-318).
//
// Rank barriers use a separate uncached IPC signal buffer. Grid barriers
// use packed arrival/epoch words, with the historical 24-byte reservation
// retained so the following IPC fields keep their existing aligned offsets.

#include <cstdint>
#include <hip/hip_runtime.h>
#include "params_wfp4a8.h"
#include "watchdog_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8 {

struct HCUMegaMoeWorkspace {
    void* base;
    uint32_t num_ranks, num_experts;
    uint32_t num_experts_per_rank;
    uint32_t num_max_tokens_per_rank;
    uint32_t num_max_recv_tokens_per_expert;
    // num_max_pool_tokens removed 鈥?only used during construction, compute on-the-fly
    uint32_t num_max_pool_blocks;

    // Three packed u32 counters; retain 24 bytes for buffer ABI compatibility.
    static constexpr uint64_t kNumGridSyncBytes = 24;
    static constexpr uint32_t kNumMaxGridSyncCounters = 3;

    __host__ __device__
    HCUMegaMoeWorkspace(void* base,
                        const uint32_t num_ranks,
                        const uint32_t num_experts,
                        const uint32_t num_max_tokens_per_rank,
                        const uint32_t num_topk)
        : base(base),
          num_ranks(num_ranks), num_experts(num_experts),
          num_max_tokens_per_rank(num_max_tokens_per_rank) {
        num_experts_per_rank = num_experts / num_ranks;
        num_max_recv_tokens_per_expert = num_ranks * num_max_tokens_per_rank;
        const uint32_t num_max_pool_tokens = get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts_per_rank);
        num_max_pool_blocks = num_max_pool_tokens / kMinCandidateBlockM;
    }

    __host__ __device__
    uint64_t get_num_bytes() const {
        const uint32_t num_max_pool_tokens = num_max_pool_blocks * kMinCandidateBlockM;
        uint64_t n = 0;
        n += kNumGridSyncBytes;                                                // grid sync counters
        n += static_cast<uint64_t>(num_experts) * sizeof(uint64_t) * 2;        // expert send/recv count
        n += static_cast<uint64_t>(num_experts_per_rank) * sizeof(uint64_t);   // expert recv count sum
        n += align_u64(align_u32(num_max_pool_blocks, 2u), 4) * sizeof(uint32_t); // l1_arrival_count (aligned)
        n += static_cast<uint64_t>(num_max_pool_blocks) * sizeof(uint64_t);    // l2_arrival_mask
        n += static_cast<uint64_t>(num_max_pool_blocks) * sizeof(int32_t);     // l2_quant_done
        n += static_cast<uint64_t>(num_experts_per_rank) * num_ranks *
             num_max_recv_tokens_per_expert * sizeof(int);                      // src_token_topk_idx
        n += static_cast<uint64_t>(num_max_pool_tokens) * sizeof(TokenSrcMetadata); // token_src_metadata
        n = align_u64(n, 16);
        n += kWatchdogBytes; // host-readable progress records
        n += 16;  // L2 preempt ticket (uint32) + pad. KA-W4A8-L2-PREEMPT
        return n;
    }

    __host__ __device__
    void* get_end_ptr() const {
        return static_cast<uint8_t*>(base) + get_num_bytes();
    }

    // Each grid barrier uses one packed u32 (low16 count / high16 epoch).
    template <uint32_t kIndex = 0>
    __device__ uint32_t* get_grid_sync_count_ptr() const {
        static_assert(kIndex < kNumMaxGridSyncCounters, "Grid sync index out of bounds");
        return static_cast<uint32_t*>(base) + kIndex;
    }

    // Expert send count: [num_experts] uint64_t
    __device__ uint64_t* get_expert_send_count_ptr(const uint32_t expert_idx = 0) const {
        return reinterpret_cast<uint64_t*>(static_cast<uint8_t*>(base) + kNumGridSyncBytes) + expert_idx;
    }

    // Expert recv count: [num_ranks, num_experts_per_rank] uint64_t
    __device__ uint64_t* get_expert_recv_count_ptr(
        const uint32_t rank_idx = 0, const uint32_t expert_idx = 0) const {
        return get_expert_send_count_ptr(num_experts) + rank_idx * num_experts_per_rank + expert_idx;
    }

    // Expert recv count sum: [num_experts_per_rank] uint64_t
    __device__ uint64_t* get_expert_recv_count_sum_ptr(const uint32_t expert_idx = 0) const {
        return get_expert_send_count_ptr(num_experts * 2) + expert_idx;
    }

    // L1 arrival count: [align(num_max_pool_blocks, 2)] uint32_t
    __device__ uint32_t* get_l1_arrival_count_ptr(const uint32_t pool_block_idx = 0) const {
        const auto base_ptr = get_expert_recv_count_sum_ptr(num_experts_per_rank);
        return reinterpret_cast<uint32_t*>(base_ptr) + pool_block_idx;
    }

    // L2 arrival mask: [num_max_pool_blocks] uint64_t
    __device__ uint64_t* get_l2_arrival_mask_ptr(const uint32_t pool_block_idx = 0) const {
        const auto base_ptr = get_l1_arrival_count_ptr(align_u32(num_max_pool_blocks, 2u));
        return reinterpret_cast<uint64_t*>(base_ptr) + pool_block_idx;
    }

    // L2 quant done flag: [num_max_pool_blocks] int32_t
    // Used to coordinate SwiGLU+quant: 0=not started, 1=in progress, 2=done
    __device__ int32_t* get_l2_quant_done_ptr(const uint32_t pool_block_idx = 0) const {
        const auto base_ptr = get_l2_arrival_mask_ptr(num_max_pool_blocks);
        return reinterpret_cast<int32_t*>(base_ptr) + pool_block_idx;
    }

    // Source token topk idx: [num_experts_per_rank, num_ranks, num_max_recv_tokens_per_expert] int
    __device__ uint32_t* get_src_token_topk_idx_ptr(
        const uint32_t expert_idx = 0, const uint32_t rank_idx = 0, const uint32_t token_idx = 0) const {
        const auto base_ptr = reinterpret_cast<uint32_t*>(get_l2_quant_done_ptr(num_max_pool_blocks));
        return base_ptr +
            expert_idx * (num_ranks * num_max_recv_tokens_per_expert) +
            rank_idx * num_max_recv_tokens_per_expert + token_idx;
    }

    __host__ __device__ uint32_t* get_watchdog_ptr() const {
        return reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(base) +
                                           get_num_bytes() - 16 - kWatchdogBytes);
    }

    // Two independent uint32 ticket counters live in the last 16 bytes of the
    // workspace: [0] = L2 ticket, [2] = L1 ticket (the odd slots stay pad).
    // Host allocation is zero, so the first launch starts at 0; block 0 clears
    // both again after all local L1/L2 consumers exit. Kernel entry does not
    // reset them. KA-W4A8-L2-PREEMPT / KA-W4A8-FULL-PREEMPT
    __device__ uint32_t* get_l2_preempt_ticket_ptr() const {
        return reinterpret_cast<uint32_t*>(
            static_cast<uint8_t*>(base) + get_num_bytes() - 16);
    }

    // Separate L1 ticket: no cross-CTA reset is needed between the L1 and L2
    // ticket walks when each phase owns its own counter.
    __device__ uint32_t* get_l1_preempt_ticket_ptr() const {
        return get_l2_preempt_ticket_ptr() + 2;
    }

    // Token source metadata: [num_max_pool_tokens] TokenSrcMetadata
    __device__ TokenSrcMetadata* get_token_src_metadata_ptr(const uint32_t pool_token_idx = 0) const {
        const auto base_ptr = reinterpret_cast<TokenSrcMetadata*>(
            get_src_token_topk_idx_ptr(num_experts_per_rank));
        return base_ptr + pool_token_idx;
    }
};

} // namespace deep_gemm::mega::wfp4a8
