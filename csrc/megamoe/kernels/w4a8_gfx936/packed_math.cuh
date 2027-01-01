// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <hip/hip_runtime.h>

namespace deep_gemm::mega::w4a8_gfx936 {

__device__ __forceinline__ float2 gfx936_pk_mul_f32(float2 a, float2 b) {
    asm volatile("v_pk_mul_f32 %0, %0, %1" : "+v"(a) : "v"(b));
    return a;
}

}  // namespace deep_gemm::mega::w4a8_gfx936
