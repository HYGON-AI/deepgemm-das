// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <hip/hip_runtime.h>

namespace deep_gemm::mega::wfp4a8 {

// Wave geometry for the N32-packed weights used by the four-wave GEMMs.
template <int BLOCK_M, int BLOCK_N, int WARP_N, int NUM_WARPS, int N_WAVES_PIN = 0>
struct W4A8WaveGeom {
    static_assert(N_WAVES_PIN == 0 || N_WAVES_PIN == 4 || N_WAVES_PIN == 8 ||
                      N_WAVES_PIN == 12,
                  "N_WAVES_PIN must be 0 (fill N), 4 (DeepGEMM M-extend), "
                  "8 (BN=512), or 12 (BM=64 BN=1536)");
    static constexpr bool kSplitM = (NUM_WARPS * WARP_N > BLOCK_N);
    static constexpr int N_WAVES = (N_WAVES_PIN > 0)
        ? N_WAVES_PIN
        : (kSplitM ? (BLOCK_N / WARP_N) : NUM_WARPS);
    static constexpr int M_WAVES = NUM_WARPS / N_WAVES;
    static constexpr int HIP_BLOCK_N = N_WAVES * WARP_N;
    static constexpr int N_LOOP_NUM = BLOCK_N / HIP_BLOCK_N;
    static constexpr int WARP_M = BLOCK_M / M_WAVES;
};

// bf16 -> fp32 is exact: bf16 is the top half of an fp32.
__device__ __forceinline__ float w4a8_bf16_bits_to_f32(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = (bits & 0xffffu) << 16;
    return v.f;
}

// Receive a CTA-uniform pointer in scalar registers before the K loop.
template <typename T>
__device__ __forceinline__ T* w4a8_uniform_ptr(T* p) {
    const uint64_t v = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return reinterpret_cast<T*>((static_cast<uint64_t>(hi) << 32) | lo);
}

}  // namespace deep_gemm::mega::wfp4a8
