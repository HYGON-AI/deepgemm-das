// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once
#include <hip/hip_runtime.h>
#include <cmath>

namespace gfx938::actop {
enum class Type : int64_t {
    None = 0, Silu = 1, Gelu = 2, GeluTanh = 3,
    SwiGLU = 4, GeGLU = 5, SwiGLUStep = 6, SwiGLUGptOss = 7
};
struct Params { float alpha; float limit; };
extern "C" __device__ float fast_div(float, float) __asm("llvm.amdgcn.fdiv.fast");
extern "C" __device__ float exp2_f32(float) __asm("llvm.exp2.f32");
__device__ __forceinline__ float silu(float x, float alpha = 1.0f) {
    return fast_div(x, 1.0f + exp2_f32(-alpha * x * 0x1.715476p0f));
}
__device__ __forceinline__ float gelu(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}
struct Identity {
    static constexpr bool kGated = false;
    static constexpr bool kIdentity = true;
    __device__ static __forceinline__ float apply(float x, float, Params) { return x; }
};
struct Silu {
    static constexpr bool kGated = false, kIdentity = false;
    __device__ static __forceinline__ float apply(float x, float, Params) { return silu(x); }
};
struct Gelu {
    static constexpr bool kGated = false, kIdentity = false;
    __device__ static __forceinline__ float apply(float x, float, Params) { return gelu(x); }
};
struct GeluTanh {
    static constexpr bool kGated = false, kIdentity = false;
    __device__ static __forceinline__ float apply(float x, float, Params) {
        return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f*x*x*x)));
    }
};
struct SwiGLU {
    static constexpr bool kGated = true, kIdentity = false;
    __device__ static __forceinline__ float apply(float g, float u, Params) { return silu(g)*u; }
};
struct GeGLU {
    static constexpr bool kGated = true, kIdentity = false;
    __device__ static __forceinline__ float apply(float g, float u, Params) { return gelu(g)*u; }
};
struct SwiGLUStep {
    static constexpr bool kGated = true, kIdentity = false;
    __device__ static __forceinline__ float apply(float g, float u, Params p) {
        return fminf(silu(g), p.limit)*fminf(fmaxf(u,-p.limit),p.limit);
    }
};
struct SwiGLUGptOss {
    static constexpr bool kGated = true, kIdentity = false;
    __device__ static __forceinline__ float apply(float g, float u, Params p) {
        return silu(fminf(g,p.limit),p.alpha)*(fminf(fmaxf(u,-p.limit),p.limit)+1.0f);
    }
};
} // namespace gfx938::actop
