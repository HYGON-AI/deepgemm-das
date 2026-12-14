// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#include "params_wfp4a8.h"
#include "hipc/fp4_decode.cuh"

namespace deep_gemm::mega::wfp4a8 {

__device__ static inline float bf16_bits_to_float(const uint16_t x) {
#if defined(__gfx938__)
    return __builtin_hcu_cvt_f32_bf16(x, false, 0, false);
#else
    return __uint_as_float(static_cast<uint32_t>(x) << 16);
#endif
}

__device__ static inline float wave_shuffle_down_float(const float value, const int lane_delta) {
    const int32_t remote = __builtin_amdgcn_ds_bpermute(
        (__lane_id() + lane_delta) << 2,
        __builtin_bit_cast(int32_t, value));
    return __builtin_bit_cast(float, remote);
}

__device__ static inline float wave_broadcast_lane0_float(const float value) {
    const int32_t lane0 = __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int32_t, value));
    return __builtin_bit_cast(float, lane0);
}

__device__ static inline float wave_reduce_max_64(float value) {
#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1)
        value = fmaxf(value, wave_shuffle_down_float(value, offset));
    return wave_broadcast_lane0_float(value);
}

template <bool TopkIdxI64, bool TopkWeightsBf16>
__device__ static inline void stage_topk_route(
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    int64_t* __restrict__ out_topk_idx,
    float* __restrict__ out_topk_weights,
    const int64_t route_offset) {
    if constexpr (TopkIdxI64) {
        out_topk_idx[route_offset] = static_cast<const int64_t*>(topk_idx)[route_offset];
    } else {
        out_topk_idx[route_offset] =
            static_cast<int64_t>(static_cast<const int32_t*>(topk_idx)[route_offset]);
    }
    if constexpr (TopkWeightsBf16) {
        out_topk_weights[route_offset] =
            bf16_bits_to_float(static_cast<const uint16_t*>(topk_weights)[route_offset]);
    } else {
        out_topk_weights[route_offset] = static_cast<const float*>(topk_weights)[route_offset];
    }
}

// ============================================================================
// FP8 E4M3 preprocess for WFP4A8 MegaMoE: bf16 -> fp8 E4M3 per-token quant +
// topk copy directly into the W4A8/WFP4A8 symmetric buffer.
// ============================================================================
template <int Threads, bool TopkIdxI64, bool TopkWeightsBf16, bool kFixedHidden = false>
__global__ __launch_bounds__(Threads)
void mega_moe_preprocess_fp8_kernel(
    const uint16_t* __restrict__ x_bf16,
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    int64_t* __restrict__ out_topk_idx,
    float* __restrict__ out_topk_weights,
    const int rows,
    const int hidden,
    const int topk) {
    __shared__ float wave_maxes[Threads / 64];
    __shared__ float row_scale;

    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows)
        return;

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t x_row_offset = static_cast<int64_t>(row) * (kFixedHidden ? 5120 : hidden);
    const int64_t topk_row_offset = static_cast<int64_t>(row) * topk;

    if (tid < topk) {
        const int64_t route_offset = topk_row_offset + tid;
        stage_topk_route<TopkIdxI64, TopkWeightsBf16>(
            topk_idx, topk_weights, out_topk_idx, out_topk_weights, route_offset);
    }

    float local_max = 0.0f;
    auto include_amax = [&](uint64_t packed, uint64_t packed_hi) {
        const float x0 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed)));
        const float x1 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed >> 16)));
        const float x2 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed >> 32)));
        const float x3 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed >> 48)));
        const float x4 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed_hi)));
        const float x5 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 16)));
        const float x6 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 32)));
        const float x7 = fabsf(bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 48)));
        local_max = fmaxf(local_max,
                          fmaxf(fmaxf(fmaxf(x0, x1), fmaxf(x2, x3)),
                                fmaxf(fmaxf(x4, x5), fmaxf(x6, x7))));
    };

    struct alignas(16) Bf16Vector {
        uint64_t lo, hi;
    };
    Bf16Vector saved[2];
    if constexpr (kFixedHidden) {
        static_assert(Threads * 2 * 8 == 5120, "Fixed preprocess must tile the row");
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int col = (tid + step * Threads) * 8;
            saved[step] = *reinterpret_cast<const Bf16Vector*>(x_bf16 + x_row_offset + col);
        }
        asm volatile("" : "+v"(saved[0].lo), "+v"(saved[0].hi),
                           "+v"(saved[1].lo), "+v"(saved[1].hi) :: "memory");
        #pragma unroll
        for (int step = 0; step < 2; ++step)
            include_amax(saved[step].lo, saved[step].hi);
    } else {
        for (int col = tid * 8; col < hidden; col += Threads * 8) {
            const auto* input = reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
            include_amax(input[0], input[1]);
        }
    }

    const float wave_max = wave_reduce_max_64(local_max);
    if ((tid & 63) == 0)
        wave_maxes[tid >> 6] = wave_max;
    __syncthreads();

    float block_max = tid < (Threads / 64) ? wave_maxes[tid] : 0.0f;
    if (tid < 64)
        block_max = wave_reduce_max_64(block_max);
    if (tid == 0) {
        row_scale = fmaxf(block_max, 1.0e-4f) / 448.0f;
        out_scale[row] = row_scale;
    }
    __syncthreads();

    const float inv_scale = 1.0f / row_scale;
    auto write_fp8 = [&](int col, uint64_t packed, uint64_t packed_hi) {
        const float x0 = bf16_bits_to_float(static_cast<uint16_t>(packed)) * inv_scale;
        const float x1 = bf16_bits_to_float(static_cast<uint16_t>(packed >> 16)) * inv_scale;
        const float x2 = bf16_bits_to_float(static_cast<uint16_t>(packed >> 32)) * inv_scale;
        const float x3 = bf16_bits_to_float(static_cast<uint16_t>(packed >> 48)) * inv_scale;
        const float x4 = bf16_bits_to_float(static_cast<uint16_t>(packed_hi)) * inv_scale;
        const float x5 = bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 16)) * inv_scale;
        const float x6 = bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 32)) * inv_scale;
        const float x7 = bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 48)) * inv_scale;
        uint32_t* out_vec = reinterpret_cast<uint32_t*>(out_fp8 + x_row_offset + col);
        out_vec[0] = wfp4a8::wfp4a8_pack4_fp8(x0, x1, x2, x3);
        out_vec[1] = wfp4a8::wfp4a8_pack4_fp8(x4, x5, x6, x7);
    };
    if constexpr (kFixedHidden) {
        #pragma unroll
        for (int step = 0; step < 2; ++step)
            write_fp8((tid + step * Threads) * 8, saved[step].lo, saved[step].hi);
    } else {
        for (int col = tid * 8; col < hidden; col += Threads * 8) {
            const auto* input = reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
            write_fp8(col, input[0], input[1]);
        }
    }
}

static inline void launch_mega_moe_preprocess_fp8(
    const void* x_bf16,
    const void* topk_idx,
    const void* topk_weights,
    void* out_fp8,
    float* out_scale,
    int64_t* out_topk_idx,
    float* out_topk_weights,
    const int rows,
    const int hidden,
    const int topk,
    const bool topk_idx_i64,
    const bool topk_weights_bf16) {
    constexpr int kThreads = 256;
    constexpr int kFixedThreads = 320;
    const bool use_fixed = hidden == 5120 && (reinterpret_cast<uintptr_t>(x_bf16) % 16 == 0);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(std::max(1, rows));
    const dim3 block(use_fixed ? kFixedThreads : kThreads);

#define LAUNCH_PREPROCESS_FP8(THREADS, FIXED_HIDDEN, TOPK_I64, TOPK_W_BF16) \
    do { \
        hipLaunchKernelGGL( \
            (mega_moe_preprocess_fp8_kernel<THREADS, TOPK_I64, TOPK_W_BF16, FIXED_HIDDEN>), \
            grid, block, 0, stream, \
            static_cast<const uint16_t*>(x_bf16), \
            topk_idx, topk_weights, \
            static_cast<uint8_t*>(out_fp8), \
            out_scale, out_topk_idx, out_topk_weights, \
            rows, hidden, topk); \
    } while (0)

#define LAUNCH_PREPROCESS_FP8_TOPK(TOPK_I64, TOPK_W_BF16) \
    do { \
        if (use_fixed) { \
            LAUNCH_PREPROCESS_FP8(kFixedThreads, true, TOPK_I64, TOPK_W_BF16); \
        } else { \
            LAUNCH_PREPROCESS_FP8(kThreads, false, TOPK_I64, TOPK_W_BF16); \
        } \
    } while (0)

    if (topk_idx_i64) {
        if (topk_weights_bf16) {
            LAUNCH_PREPROCESS_FP8_TOPK(true, true);
        } else {
            LAUNCH_PREPROCESS_FP8_TOPK(true, false);
        }
    } else {
        if (topk_weights_bf16) {
            LAUNCH_PREPROCESS_FP8_TOPK(false, true);
        } else {
            LAUNCH_PREPROCESS_FP8_TOPK(false, false);
        }
    }
#undef LAUNCH_PREPROCESS_FP8_TOPK
#undef LAUNCH_PREPROCESS_FP8
}

}  // namespace deep_gemm::mega::wfp4a8
