// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// INT8 twin of mega_moe_preprocess: bf16 -> INT8 per-token quant + topk copy.
// Does not replace mega_moe_preprocess (FP8).
//
// 与 mega-moe 版本的唯一差别：不再 include ../mega_moe_preprocess.cuh，而是把
// 用到的三个设备端帮助函数（bf16_bits_to_float / wave_reduce_max_64 /
// stage_topk_route）在本命名空间内自带一份。原因是 W8A8 的
// kernels/params.h 里定义了 __device__ dg_hang_records 等全局变量，
// 只允许被一个 TU 包含；W4A8 作为第二个 TU 不能间接引入它。
// 三份帮助函数的实现与 ../mega_moe_preprocess.cuh 完全一致。

#include <algorithm>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <ATen/cuda/CUDAContext.h>

#include "params_w4a8.h"

namespace deep_gemm::mega::w4a8 {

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

__device__ static inline int8_t quantize_int8_from_scaled(float x) {
    float q = nearbyintf(x);
    q = fminf(127.0f, fmaxf(-127.0f, q));
    return static_cast<int8_t>(q);
}

template <int Threads, bool TopkIdxI64, bool TopkWeightsBf16>
__global__ __launch_bounds__(Threads)
void mega_moe_preprocess_int8_kernel(
    const uint16_t* __restrict__ x_bf16,
    const void* __restrict__ topk_idx,
    const void* __restrict__ topk_weights,
    int8_t* __restrict__ out_int8,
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
    const int64_t x_row_offset = static_cast<int64_t>(row) * hidden;
    const int64_t topk_row_offset = static_cast<int64_t>(row) * topk;

    if (tid < topk) {
        const int64_t route_offset = topk_row_offset + tid;
        stage_topk_route<TopkIdxI64, TopkWeightsBf16>(
            topk_idx, topk_weights, out_topk_idx, out_topk_weights, route_offset);
    }

    float local_max = 0.0f;
    for (int col = tid * 8; col < hidden; col += Threads * 8) {
        const uint64_t packed =
            *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
        const uint64_t packed_hi =
            *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col + 4);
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
    }

    const float wave_max = wave_reduce_max_64(local_max);
    if ((tid & 63) == 0)
        wave_maxes[tid >> 6] = wave_max;
    __syncthreads();

    float block_max = tid < (Threads / 64) ? wave_maxes[tid] : 0.0f;
    if (tid < 64)
        block_max = wave_reduce_max_64(block_max);
    if (tid == 0) {
        row_scale = fmaxf(block_max, 1.0e-4f) / 127.0f;
        out_scale[row] = row_scale;
    }
    __syncthreads();

    const float inv_scale = 1.0f / row_scale;
    for (int col = tid * 8; col < hidden; col += Threads * 8) {
        const uint64_t packed =
            *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col);
        const uint64_t packed_hi =
            *reinterpret_cast<const uint64_t*>(x_bf16 + x_row_offset + col + 4);
        int8_t* out_vec = out_int8 + x_row_offset + col;
        out_vec[0] = quantize_int8_from_scaled(
            bf16_bits_to_float(static_cast<uint16_t>(packed)) * inv_scale);
        out_vec[1] = quantize_int8_from_scaled(
            bf16_bits_to_float(static_cast<uint16_t>(packed >> 16)) * inv_scale);
        out_vec[2] = quantize_int8_from_scaled(
            bf16_bits_to_float(static_cast<uint16_t>(packed >> 32)) * inv_scale);
        out_vec[3] = quantize_int8_from_scaled(
            bf16_bits_to_float(static_cast<uint16_t>(packed >> 48)) * inv_scale);
        out_vec[4] = quantize_int8_from_scaled(
            bf16_bits_to_float(static_cast<uint16_t>(packed_hi)) * inv_scale);
        out_vec[5] = quantize_int8_from_scaled(
            bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 16)) * inv_scale);
        out_vec[6] = quantize_int8_from_scaled(
            bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 32)) * inv_scale);
        out_vec[7] = quantize_int8_from_scaled(
            bf16_bits_to_float(static_cast<uint16_t>(packed_hi >> 48)) * inv_scale);
    }
}

static inline void launch_mega_moe_preprocess_int8(
    const void* x_bf16,
    const void* topk_idx,
    const void* topk_weights,
    void* out_int8,
    float* out_scale,
    int64_t* out_topk_idx,
    float* out_topk_weights,
    const int rows,
    const int hidden,
    const int topk,
    const bool topk_idx_i64,
    const bool topk_weights_bf16) {
    constexpr int kThreads = 256;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(std::max(1, rows));
    const dim3 block(kThreads);

#define LAUNCH_PREPROCESS_INT8(TOPK_I64, TOPK_W_BF16) \
    do { \
        hipLaunchKernelGGL( \
            (mega_moe_preprocess_int8_kernel<kThreads, TOPK_I64, TOPK_W_BF16>), \
            grid, block, 0, stream, \
            static_cast<const uint16_t*>(x_bf16), \
            topk_idx, topk_weights, \
            static_cast<int8_t*>(out_int8), \
            out_scale, out_topk_idx, out_topk_weights, \
            rows, hidden, topk); \
    } while (0)

    if (topk_idx_i64) {
        if (topk_weights_bf16) {
            LAUNCH_PREPROCESS_INT8(true, true);
        } else {
            LAUNCH_PREPROCESS_INT8(true, false);
        }
    } else {
        if (topk_weights_bf16) {
            LAUNCH_PREPROCESS_INT8(false, true);
        } else {
            LAUNCH_PREPROCESS_INT8(false, false);
        }
    }
#undef LAUNCH_PREPROCESS_INT8
}

}  // namespace deep_gemm::mega::w4a8
