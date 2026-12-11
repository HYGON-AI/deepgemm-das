// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的数学与打包：Sinkhorn、SF 行置换、Z 布局映射、Fn 打包与发射。
#pragma once

#include <cstdint>

#include "mega_mhc_common.cuh"

namespace deepgemm::mega_mhc
{
  // 共享专家 SF 布局的行置换（对应官方的 `extra_sf_rows`）。
  __device__ __forceinline__ int extra_sf_row(int token, int block_m)
  {
    const int in_block = token % block_m;
    const int block = token / block_m;
    const int align_block = ((block_m + 127) / 128) * 128;
    return block * align_block + (in_block / 128) * 128 + (in_block % 32) * 4 +
           ((in_block % 128) / 32);
  }

  // ---- 门控与 Sinkhorn ----

  __device__ __forceinline__ float sigmoidf_exact(float x)
  {
    return 1.0f / (1.0f + expf(-x));
  }

  // ---------------------------------------------------------------------------
  // Lane 并行的 Sinkhorn（16 个 lane，元素下标 = row * 4 + col）。
  //
  // 与参考实现同样的算术顺序（`softmax(-1)`、`+eps`、`/(列和+eps)`，然后
  // `(iters-1)` 轮 `[/(行和+eps), /(列和+eps)]`），但 16 个元素分散在 16 个 lane 上，
  // 于是行/列求和变成 2 次 shuffle 归约，而且不同元素的除法可以并行。
  // ---------------------------------------------------------------------------
  __device__ __forceinline__ float quad_xor1(float value)
  {
#if defined(__gfx938__) || defined(__gfx936__)
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, value), 0xb1, 0xf, 0xf, true));
#else
    return __shfl_xor(value, 1);
#endif
  }

  __device__ __forceinline__ float quad_xor2(float value)
  {
#if defined(__gfx938__) || defined(__gfx936__)
    return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, value), 0x4e, 0xf, 0xf, true));
#else
    return __shfl_xor(value, 2);
#endif
  }

  // 只有 lane 0 使用归约结果。
  // 在 16-lane 行内按 8 和 4 移位，保留 XOR 归约各级的下半部分。
  template <bool kUseDpp>
  __device__ __forceinline__ float wave_rms_sum_lane0(float v)
  {
#if defined(__gfx938__) || defined(__gfx936__)
    if constexpr (kUseDpp)
    {
      v += __shfl_xor(v, 32, 64);
      v += __shfl_xor(v, 16, 64);
      v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
          __builtin_bit_cast(int, v), 0x108, 0xf, 0xf, true));  // row_shl:8
      v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
          __builtin_bit_cast(int, v), 0x104, 0xf, 0xf, true));  // row_shl:4
      v += quad_xor2(v);
      v += quad_xor1(v);
      return v;
    }
#endif
#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1)
      v += __shfl_xor(v, offset, 64);
    return v;
  }

  __device__ __forceinline__ float shfl_sum_row4(float v)
  {
    v += quad_xor1(v);
    return v + quad_xor2(v);
  }

  __device__ __forceinline__ float shfl_sum_col4(float v)
  {
#if defined(__gfx938__) || defined(__gfx936__)
    // 先配对相隔半组的两行，再加上另一对。
    // 这一顺序与 shuffle 回退路径的浮点求和顺序不同。
    v += __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, v), 0x128, 0xf, 0xf, true));
    return v + __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, v), 0x124, 0xf, 0xf, true));
#else
    v += __shfl_xor(v, 4);
    return v + __shfl_xor(v, 8);
#endif
  }

  template <bool kFast>
  __device__ __forceinline__ float sinkhorn_div(float a, float b)
  {
#if defined(__gfx938__) || defined(__gfx936__)
    if constexpr (kFast)
    {
      const float r = __builtin_amdgcn_rcpf(b);
      return a * fmaf(fmaf(-b, r, 1.0f), r, r);
    }
#endif
    return a / b;
  }

  // kIters > 0 时迭代次数在编译期固定，重复的 19 轮完全展开（初始化仍然只执行一次）；
  // kIters = 0 保持运行期循环，每轮仍依次执行行、列归一化。
  template <int kIters, bool kFast>
  __device__ __forceinline__ float sinkhorn_normalize(float e, int iters, float eps)
  {
    float v = sinkhorn_div<kFast>(e, shfl_sum_row4(e)) + eps;
    v = sinkhorn_div<kFast>(v, shfl_sum_col4(v) + eps);
    if constexpr (kIters > 0)
    {
#pragma unroll
      for (int it = 1; it < kIters; ++it)
      {
        v = sinkhorn_div<kFast>(v, shfl_sum_row4(v) + eps);
        v = sinkhorn_div<kFast>(v, shfl_sum_col4(v) + eps);
      }
    }
    else
    {
      for (int it = 1; it < iters; ++it)
      {
        v = sinkhorn_div<kFast>(v, shfl_sum_row4(v) + eps);
        v = sinkhorn_div<kFast>(v, shfl_sum_col4(v) + eps);
      }
    }
    return v;
  }

  template <int kIters = 0, bool kFourTokens = false>
  __device__ __forceinline__ float sinkhorn_wave_value(float v, int iters, float eps)
  {
    float mx = v;
    mx = fmaxf(mx, quad_xor1(mx));
    mx = fmaxf(mx, quad_xor2(mx));
    const float e = expf(v - mx);
#if defined(__gfx938__) || defined(__gfx936__)
    // logits 有限时，各 softmax 行的最大值经平移和指数变换后为 1。
    // 随后 eps 保证分母处于正规数范围，归一化结果也有界。
    // 统一检查参与运算的 lane，条件不满足时沿用 IEEE 除法。
    if (eps >= 0x1p-24f && eps <= 1.0f)
    {
      if constexpr (kFourTokens)
      {
        // 每组 16 个 lane 独立判断是否回退。
        const uint64_t invalid = __ballot(!isfinite(v));
        const unsigned row_start = threadIdx.x & 48;
        if ((invalid & (uint64_t{0xffff} << row_start)) == 0)
          return sinkhorn_normalize<kIters, true>(e, iters, eps);
      }
      else if (!__any(!isfinite(v)))
        return sinkhorn_normalize<kIters, true>(e, iters, eps);
    }
#endif
    return sinkhorn_normalize<kIters, false>(e, iters, eps);
  }

  template <int kIters = 0>
  __device__ __forceinline__ void sinkhorn_lanes(float *m, int iters, float eps, int lane)
  {
    m[lane] = sinkhorn_wave_value<kIters>(m[lane], iters, eps);
  }

  // ---- Fn 打包与投影 ----

}  // namespace deepgemm::mega_mhc
