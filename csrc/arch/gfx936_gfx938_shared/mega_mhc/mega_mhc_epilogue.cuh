// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Reduce 阶段公共实现：FP8 量化/SF 写回、单 token 通用主干 epilogue_one_token，
// 以及 4 条 reduce kernel（通用 256 线程 CTA、小批量 Normal 512 线程 Wide、
// 大批量 Shifted Wave4、小批量 Shifted Split-H）。
#pragma once

#include "mega_mhc_common.cuh"
#include "mega_mhc_math.cuh"

namespace deepgemm::mega_mhc
{
  // ---- 默认 reduce 路径的输出收尾 ----

#if defined(__gfx938__)
  __device__ __forceinline__ uint32_t pack_scaled_fp8(const uint16_t *bf16_y, float inv)
  {
    const float a = bf16_bits_to_f32(bf16_y[0]) * inv;
    const float b = bf16_bits_to_f32(bf16_y[1]) * inv;
    const float c = bf16_bits_to_f32(bf16_y[2]) * inv;
    const float d = bf16_bits_to_f32(bf16_y[3]) * inv;
    // 缩放因子向上取整，使缩放后的有限值不超过 448。
    // 非有限 BF16 值使用软件转换，保留 NaN 的符号位。
    if (((bf16_y[0] & 0x7f80u) != 0x7f80u) &&
        ((bf16_y[1] & 0x7f80u) != 0x7f80u) &&
        ((bf16_y[2] & 0x7f80u) != 0x7f80u) &&
        ((bf16_y[3] & 0x7f80u) != 0x7f80u))
    {
      const int lo = __builtin_hcu_cvt_pk_fp8_f32(a, b, 0, false);
      return __builtin_bit_cast(uint32_t, __builtin_hcu_cvt_pk_fp8_f32(c, d, lo, true));
    }
    return static_cast<uint32_t>(f32_to_e4m3fn(a)) |
           (static_cast<uint32_t>(f32_to_e4m3fn(b)) << 8) |
           (static_cast<uint32_t>(f32_to_e4m3fn(c)) << 16) |
           (static_cast<uint32_t>(f32_to_e4m3fn(d)) << 24);
  }
#endif

  // 将每个 lane 的 8 个 BF16 舍入值量化，并汇集 4 个缩放字节。
  // 公式（每 32 元素 = 4 lane × 8 elem 一组）：
  //   amax = max(max(|y|), 1e-4)，scale = ceil_ue8m0(amax / 448)，y_fp8 = e4m3fn(y / scale)
  //   每 128 元素（16 lane）将 4 个 UE8M0 指数打包为 1 个 uint32_t SF。
  __device__ __forceinline__ uint32_t quantize_fp8_word(
      uint8_t *dest, const uint16_t *out, int lane)
  {
    float amax = fabsf(bf16_bits_to_f32(out[0]));
#pragma unroll
    for (int e = 1; e < 8; ++e)
      amax = fmaxf(amax, fabsf(bf16_bits_to_f32(out[e])));
#if defined(__gfx938__) || defined(__gfx936__)
    // 四路置换交换的 lane 与 XOR-1、XOR-2 相同。
    amax = fmaxf(amax, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, amax), 0xb1, 0xf, 0xf, true)));
    amax = fmaxf(amax, __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, amax), 0x4e, 0xf, 0xf, true)));
#else
    amax = fmaxf(amax, __shfl_xor(amax, 1));
    amax = fmaxf(amax, __shfl_xor(amax, 2));
#endif
    amax = fmaxf(amax, 1e-4f);
    const uint8_t exp = bf16_amax_to_ue8m0_exponent(amax);
    const float inv = ue8m0_inverse_scale(exp);
#if defined(__gfx938__)
    const uint2 v8 = make_uint2(pack_scaled_fp8(out, inv), pack_scaled_fp8(out + 4, inv));
#else
    uint32_t q0 = 0;
    uint32_t q1 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e)
    {
      q0 |= static_cast<uint32_t>(f32_to_e4m3fn(bf16_bits_to_f32(out[e]) * inv)) << (8 * e);
      q1 |= static_cast<uint32_t>(f32_to_e4m3fn(bf16_bits_to_f32(out[e + 4]) * inv)) << (8 * e);
    }
    const uint2 v8 = make_uint2(q0, q1);
#endif
    *reinterpret_cast<uint2 *>(dest) = v8;
    uint32_t word = static_cast<uint32_t>(exp) << (8 * ((lane & 15) / 4));
#if defined(__gfx938__) || defined(__gfx936__)
    // 先合并相隔 8 个 lane 的分组，再按 4 个 lane 轮转，汇集 4 个指数字节。
    word |= __builtin_bit_cast(uint32_t, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, word), 0x128, 0xf, 0xf, true));
    word |= __builtin_bit_cast(uint32_t, __builtin_amdgcn_mov_dpp(
        __builtin_bit_cast(int, word), 0x124, 0xf, 0xf, true));
#else
    word |= __shfl_xor(word, 4);
    word |= __shfl_xor(word, 8);
#endif
    return word;
  }

  // 仅输出 FP8 和双输出共用缩放因子布局。
  __device__ __forceinline__ void store_sf_word(const ReduceParams &p, int token, int sf_col,
                                                uint32_t packed)
  {
    if (p.y_gemm_sf != nullptr)
    {
      p.y_gemm_sf[static_cast<int64_t>(sf_col) * p.gemm_sf_stride1 + token] =
          static_cast<int>(packed);
    }
    if (p.y_routed_sf != nullptr)
    {
      p.y_routed_sf[static_cast<int64_t>(token) * (p.hidden / kHiddenPerSF) + sf_col] =
          static_cast<int>(packed);
    }
    if (p.y_shared_sf != nullptr)
    {
      const int row = extra_sf_row(token, p.shared_sf_block_m);
      p.y_shared_sf[static_cast<int64_t>(row) +
                    static_cast<int64_t>(sf_col) * p.shared_sf_stride1] =
          static_cast<int>(packed);
    }
  }

  // ---------------------------------------------------------------------------
  // 每个 lane 处理 8 个元素。轮数为 0 时使用运行时循环。
  // 轮数固定时，
  // 只有最后一轮可能包含不完整的向量块。
  template <int kRounds, int kWorkers = kNumThreads, bool kExactRounds = true, class Body>
  __device__ __forceinline__ void run_hidden_rounds(int tid, int hidden, Body body)
  {
    constexpr int kStride = kWorkers * kReduceVectorWidth;
    const int start = tid * kReduceVectorWidth;
    if constexpr (kRounds > 0)
    {
#pragma unroll
      for (int round = 0; round < kRounds; ++round)
      {
        const int h0 = start + round * kStride;
        if ((kExactRounds && round < kRounds - 1) || h0 < hidden) body(h0);
      }
    }
    else
    {
      for (int h0 = start; h0 < hidden; h0 += kStride)
        body(h0);
    }
  }

  // Direct 实例只用于槽位数不超过 kMaxDirectSlots 的情况。
  // 从零开始，按原槽位顺序执行 FP32 加法。
  __device__ __forceinline__ float sum_direct_partial(
      const ReduceParams &p, int t, int column, int slots)
  {
    const float *base = p.partial + static_cast<int64_t>(t) * slots * kSlotsPerToken + column;
    if (slots == 1)
      return 0.0f + base[0];

    float sum = 0.0f;
    int slot = 0;
    for (; slot + 3 < slots; slot += 4)
    {
      const float v0 = base[(slot + 0) * kSlotsPerToken];
      const float v1 = base[(slot + 1) * kSlotsPerToken];
      const float v2 = base[(slot + 2) * kSlotsPerToken];
      const float v3 = base[(slot + 3) * kSlotsPerToken];
      sum += v0;
      sum += v1;
      sum += v2;
      sum += v3;
    }
    for (; slot < slots; ++slot)
      sum += base[slot * kSlotsPerToken];
    return 0.0f + sum;
  }

  // wave 0 的前 16 个 lane 执行 Sinkhorn，
  // 第 16 到 24 个 lane 处理 pre/post 的 logits 和隐藏维平方和。
  __device__ __forceinline__ int shifted_gate_column(int lane)
  {
    constexpr int kCombLanes = kNumRoutes * kNumRoutes;
    return lane < kCombLanes ? lane + 2 * kNumRoutes :
           lane < kNumHCOutputs ? lane - kCombLanes : lane;
  }

  __device__ __forceinline__ void store_shifted_gates(
      const ReduceParams &p, int t, int lane, float my_sum)
  {
    // 先广播，再屏蔽处理平方和的 lane。
    const float hc_square = __shfl(my_sum, kNumHCOutputs);
    const float gate_scale =
        rsqrtf(hc_square / static_cast<float>(kNumRoutes * p.hidden) + p.hc_norm_eps);
    // Comb 从 lane 0 开始，确保每次 XOR 都在对应的 4×4 组内。
    if (lane < kNumRoutes * kNumRoutes)
    {
      const int o = lane + 2 * kNumRoutes;
      const float logit = my_sum * gate_scale * p.mix_scales[2] + p.mix_bases[o];
      p.new_comb_mix[t * (kNumRoutes * kNumRoutes) + lane] =
          sinkhorn_wave_value<>(logit, p.num_sinkhorn_iters, p.sinkhorn_eps);
    }
    else if (lane < kNumHCOutputs)
    {
      const int o = lane - kNumRoutes * kNumRoutes;
      const int cls = o < kNumRoutes ? 0 : 1;
      const float logit = my_sum * gate_scale * p.mix_scales[cls] + p.mix_bases[o];
      if (o < kNumRoutes)
        p.new_prev_mix[t * kNumRoutes + o] = sigmoidf_exact(logit) + p.hc_pre_eps;
      else
        p.new_post_mix[t * kNumRoutes + o - kNumRoutes] =
            sigmoidf_exact(logit) * p.hc_post_scale;
    }
  }

  // 单 token 通用 epilogue 主干（供 256 线程 CTA、512 线程 Wide 与 Split-H Gate CTA 复用）：
  //   阶段 1：跨 split 归约 partial（得到 mix[0..23]、sq_r 及 Shifted 的 sq_u）
  //   阶段 2：计算门控 pre/post/comb 并执行 Sinkhorn（Shifted BF16-only 在此由 Wave 1..3 并行完成 RMSNorm 并直接返回）
  //   阶段 3：确定 norm_scale（Normal 模式先做残差 collapse 算 U 并归约 sq_u）
  //   阶段 4：执行 RMSNorm，按需写回 y_bf16 及寄存器直连 FP8 量化 / SF 写回
  template <bool kShifted, bool kEmitFp8, PartialMode kPartial, int kRounds, bool kGateOnly = false,
            int kWorkers = kNumThreads>
  __device__ __forceinline__ void epilogue_one_token(const ReduceParams &p, int t, int tid,
                                     float *l_mix, float *l_pre, float *l_sq,
                                     float *l_red, float *l_part, float *l_comb)
  {
    constexpr bool kWideCta = kWorkers == kWideReduceThreads;
    static_assert(kWorkers == kNumThreads ||
                  (kWideCta && ((!kShifted && kRounds > 0) || (kShifted && kGateOnly))));
    constexpr int kWaves = kWorkers / 64;
    constexpr bool kGroupedPartial = kPartial == PartialMode::Grouped;
#if defined(__gfx938__)
    constexpr bool kOverlapShiftedFp8 = kShifted && kEmitFp8;
#elif defined(__gfx936__)
    // 固定 H 的 Grouped CTA 将重叠调度与 LDS 预留配合使用。
    constexpr bool kOverlapShiftedFp8 = kShifted && kEmitFp8 && kGroupedPartial && kRounds > 0;
#else
    constexpr bool kOverlapShiftedFp8 = false;
#endif
    constexpr bool kShiftedWaveInputs = (kShifted && !kEmitFp8) || kOverlapShiftedFp8;
    constexpr bool kNormalWaveInputs = !kShifted && !kEmitFp8 && kGroupedPartial;
    constexpr bool kRegisterU = !kShifted && kRounds > 0;
    const int hidden = p.hidden;
    // ==== 阶段 1：跨 split 归约 partial[t, 0..num_slots-1, 0..25] ====
    // 对应公式：
    //   mix[o] = sum_s partial[t, s, o]  (o = 0..23，即 (Z @ Fn^T)[t, o])
    //   sq_r   = sum_s partial[t, s, 24] (即 sum_{r,h} Z[t, r, h]^2)
    //   sq_u   = sum_s partial[t, s, 25] (仅 Shifted，即 sum_h U[t, h]^2)
    float my_sum = 0.0f;
    if constexpr (kGroupedPartial)
    {
      // 每组 32 个 lane 按步长分担分片槽位。
      // 先合并同一 wave 的两组，再交换各 wave 的和。
      // 每组先按槽位顺序累加，再按固定顺序跨 wave 合并。
      static_assert(kSlotsPerToken == 32);
      constexpr int kGroups = kWorkers / kSlotsPerToken;
      const int col = tid & (kSlotsPerToken - 1);
      const int group = tid / kSlotsPerToken;
      float sum = 0.0f;
      if (col < kNumSlotsUsed)
      {
        const float *base = p.partial + static_cast<int64_t>(t) * p.num_slots * kSlotsPerToken + col;
        int slot = group;
        // 先发射独立加载，再按原槽位顺序相加。
        for (; slot + 3 * kGroups < p.num_slots; slot += 4 * kGroups)
        {
          const float v0 = base[slot * kSlotsPerToken];
          const float v1 = base[(slot + kGroups) * kSlotsPerToken];
          const float v2 = base[(slot + 2 * kGroups) * kSlotsPerToken];
          const float v3 = base[(slot + 3 * kGroups) * kSlotsPerToken];
          sum += v0;
          sum += v1;
          sum += v2;
          sum += v3;
        }
        for (; slot + kGroups < p.num_slots; slot += 2 * kGroups)
        {
          const float first = base[slot * kSlotsPerToken];
          const float second = base[(slot + kGroups) * kSlotsPerToken];
          sum += first;
          sum += second;
        }
        if (slot < p.num_slots)
          sum += base[slot * kSlotsPerToken];
      }
      const float other = __shfl_down(sum, kSlotsPerToken, 64);
      if ((group & 1) == 0 && col < kNumSlotsUsed)
        l_part[(group / 2) * kNumSlotsUsed + col] = sum + other;
      __syncthreads();
      constexpr int kCombLanes = kNumRoutes * kNumRoutes;
      const int lane = tid & 63;
      const bool read_normal_column = lane == kNumHCOutputs ||
          (lane >= kCombLanes && lane < kCombLanes + kNumRoutes);
      if (kShiftedWaveInputs || tid < kNumSlotsUsed ||
          (kNormalWaveInputs && read_normal_column))
      {
        // wave 0 在寄存器中保留门控输入。
        // Normal 模式下，其余 wave 读取 pre 的 logits 和隐藏维平方和。
        // Shifted 模式下，其余 wave 读取 U 的平方和。
        const int column = kNormalWaveInputs ? shifted_gate_column(lane) :
            kShiftedWaveInputs
                ? (tid < kNumSlotsUsed ? shifted_gate_column(tid) : kNumHCOutputs + 1)
                : tid;
        const float a = l_part[column] + l_part[kNumSlotsUsed + column];
        const float b = l_part[2 * kNumSlotsUsed + column] + l_part[3 * kNumSlotsUsed + column];
        my_sum = a + b;
        if constexpr (kWideCta)
        {
          const float c = l_part[4 * kNumSlotsUsed + column] + l_part[5 * kNumSlotsUsed + column];
          const float d = l_part[6 * kNumSlotsUsed + column] + l_part[7 * kNumSlotsUsed + column];
          my_sum += c + d;
        }
      }
    }
    else
    {
      static_assert(kPartial == PartialMode::Direct);
      const int slots = p.num_slots;
      if constexpr (kShiftedWaveInputs)
      {
        if (tid < 64)
        {
          if (tid < kNumSlotsUsed)
          {
            my_sum = sum_direct_partial(p, t, shifted_gate_column(tid), slots);
          }
        }
        else
        {
          // 各归一化 wave 独立读取同一列 U 平方和。
          my_sum = sum_direct_partial(p, t, kNumHCOutputs + 1, slots);
        }
      }
      else if (tid < kNumSlotsUsed)
        my_sum = sum_direct_partial(p, t, tid, slots);
    }
    if constexpr (!kShiftedWaveInputs && !kNormalWaveInputs)
    {
      if (tid < kNumHCOutputs)
        l_mix[tid] = my_sum;
      else if (tid < kNumSlotsUsed)
        l_sq[tid - kNumHCOutputs] = my_sum;
      __syncthreads();
    }

    // ==== 阶段 2：门控生成 + Sinkhorn ====
    // 对应公式：
    //   rstd     = rsqrt(sq_r / (4 * H) + hc_norm_eps)
    //   logit[o] = mix[o] * rstd * mix_scales[cls] + mix_bases[o]
    //   pre[0..3]  = sigmoid(logit[0..3]) + hc_pre_eps   (Shifted 写回 new_prev_mix，Normal 供阶段 3 collapse)
    //   post[0..3] = sigmoid(logit[4..7]) * hc_post_scale -> new_post_mix
    //   comb[4x4]  = Sinkhorn(logit[8..23], num_sinkhorn_iters, sinkhorn_eps) -> new_comb_mix
    if constexpr (kShiftedWaveInputs && !kEmitFp8)
    {
      if (tid < 64)
      {
        store_shifted_gates(p, t, tid, my_sum);
      }
      else if constexpr (!kGateOnly)
      {
        // Shifted BF16-only 捷径：Wave 1..3 与 Wave 0 门控并行，直接完成 RMSNorm 并返回：
        //   norm_scale = rsqrt(sq_u / H + rmsnorm_eps)
        //   y_bf16[t, h] = bf16((U[t, h] * norm_scale) * (rmsnorm_weight[h] * rmsnorm_scale))
        const float norm_scale =
            rsqrtf(my_sum / static_cast<float>(p.hidden) + p.rmsnorm_eps);
        const int64_t y_row = static_cast<int64_t>(t) * hidden;
        // 连续视图也可能有非零的存储偏移。
        // 各行及各线程的偏移均保持基地址的 16 字节对齐。
        if (((reinterpret_cast<uintptr_t>(p.u_io) |
              reinterpret_cast<uintptr_t>(p.rmsnorm_weight)) & 15) == 0)
        {
          run_hidden_rounds<kRounds, kNumThreads - kReduceGateThreads>(tid - kReduceGateThreads, hidden, [&](int h0) {
            bf16 *row = p.u_io + y_row + h0;
            union PackedBf16
            {
              bf16x8 vector;
              uint16_t bits[8];
            };
            PackedBf16 u, w, out;
            u.vector = *reinterpret_cast<const bf16x8 *>(row);
            w.vector = *reinterpret_cast<const bf16x8 *>(p.rmsnorm_weight + h0);
#pragma unroll
            for (int e = 0; e < 8; ++e)
            {
              const float uf = bf16_bits_to_f32(u.bits[e]);
              const float wf = bf16_bits_to_f32(w.bits[e]);
              out.bits[e] = f32_to_bf16_rne_bits((uf * norm_scale) * (wf * p.rmsnorm_scale));
            }
            *reinterpret_cast<bf16x8 *>(row) = out.vector;
          });
        }
        else
        {
          run_hidden_rounds<kRounds, kNumThreads - kReduceGateThreads>(tid - kReduceGateThreads, hidden, [&](int h0) {
            bf16 *row = p.u_io + y_row + h0;
#pragma unroll
            for (int j = 0; j < 2; ++j)
            {
              Bf16x4Bits u, w, out;
              u.v = *reinterpret_cast<const bf16x4 *>(row + j * 4);
              w.v = *reinterpret_cast<const bf16x4 *>(p.rmsnorm_weight + h0 + j * 4);
#pragma unroll
              for (int e = 0; e < 4; ++e)
              {
                const float uf = bf16_bits_to_f32(u.s[e]);
                const float wf = bf16_bits_to_f32(w.s[e]);
                out.s[e] = f32_to_bf16_rne_bits((uf * norm_scale) * (wf * p.rmsnorm_scale));
              }
              *reinterpret_cast<bf16x4 *>(row + j * 4) = out.v;
            }
          });
        }
      }
      return;
    }

    float wave_pre[kNumRoutes];
    if constexpr (kOverlapShiftedFp8)
    {
      if (tid < 64)
        store_shifted_gates(p, t, tid, my_sum);
    }
    else if constexpr (kNormalWaveInputs)
    {
      constexpr int kCombLanes = kNumRoutes * kNumRoutes;
      const int lane = tid & 63;
      const float hc_square = __shfl(my_sum, kNumHCOutputs);
      const float rstd =
          rsqrtf(hc_square / static_cast<float>(kNumRoutes * p.hidden) + p.hc_norm_eps);
      float pre = 0.0f;
      if (lane >= kCombLanes && lane < kCombLanes + kNumRoutes)
      {
        const int o = lane - kCombLanes;
        const float logit = my_sum * rstd * p.mix_scales[0] + p.mix_bases[o];
        pre = sigmoidf_exact(logit) + p.hc_pre_eps;
      }
#pragma unroll
      for (int j = 0; j < kNumRoutes; ++j)
        wave_pre[j] = __shfl(pre, kCombLanes + j);

      if (tid < kCombLanes)
      {
        const int o = tid + 2 * kNumRoutes;
        const float logit = my_sum * rstd * p.mix_scales[2] + p.mix_bases[o];
        p.new_comb_mix[t * kCombLanes + tid] =
            sinkhorn_wave_value<>(logit, p.num_sinkhorn_iters, p.sinkhorn_eps);
      }
      else if (tid >= kCombLanes + kNumRoutes && tid < kNumHCOutputs)
      {
        const int o = tid - kCombLanes;
        const float logit = my_sum * rstd * p.mix_scales[1] + p.mix_bases[o];
        p.new_post_mix[t * kNumRoutes + o - kNumRoutes] = sigmoidf_exact(logit) * p.hc_post_scale;
      }
    }
    else
    {
      const float rstd =
          rsqrtf(l_sq[0] / static_cast<float>(kNumRoutes * p.hidden) + p.hc_norm_eps);
      if (tid < kNumHCOutputs)
      {
        // 官方的角色划分：lane 0-3 是 pre，4-7 是 post，8-23 是 4x4 的 comb logits。
        const int o = tid;
        const int cls = o < kNumRoutes ? 0 : (o < 2 * kNumRoutes ? 1 : 2);
        const float logit = l_mix[o] * rstd * p.mix_scales[cls] + p.mix_bases[o];
        if (o < kNumRoutes)
        {
          const float pre = sigmoidf_exact(logit) + p.hc_pre_eps;
          l_pre[o] = pre;
          if constexpr (kShifted)
            p.new_prev_mix[t * kNumRoutes + o] = pre;
        }
        else if (o < 2 * kNumRoutes)
        {
          p.new_post_mix[t * kNumRoutes + (o - kNumRoutes)] =
              sigmoidf_exact(logit) * p.hc_post_scale;
        }
        else
        {
          l_comb[o - 2 * kNumRoutes] = logit;
        }
      }
      __syncthreads();
      if (tid < kNumRoutes * kNumRoutes)
      {
        // 每个 lane 处理4×4矩阵的一个元素；行内 xor=1/2，列内 xor=4/8。
        sinkhorn_lanes<>(l_comb, p.num_sinkhorn_iters, p.sinkhorn_eps, tid);
        p.new_comb_mix[t * (kNumRoutes * kNumRoutes) + tid] = l_comb[tid];
      }
      // 前一个屏障已发布 l_pre 和 l_comb。
      // Sinkhorn 只访问 l_comb 及其输出，其余 wave 此时可读取 l_pre。
      // wave 0 在 Normal 模式原有的平方和屏障处与其余 wave 会合。
      if constexpr (kShifted)
        __syncthreads();
    }

    // ==== 阶段 3：计算 RMSNorm 缩放因子 norm_scale（Normal 模式先做残差 collapse）====
    // 对应公式：
    //   Normal: U[t, h] = bf16(sum_{r=0..3} Z[t, r, h] * pre[r])，sq_u = sum_h U[t, h]^2
    //   共同:   norm_scale = rsqrt(sq_u / H + rmsnorm_eps)
    // 每个线程处理8个连续BF16元素，使用两组8字节向量读写。
    constexpr int kVec = 8;
    constexpr int kStride = kWorkers * kVec;
    constexpr int kRegisterRounds = kRegisterU ? kRounds : 1;
    // 沿用全局临时缓冲区路径的 BF16 舍入方式。
    bf16x4 cached_u[kRegisterRounds][2];
    auto run_cached_rounds = [&](auto body) {
#pragma unroll
      for (int r = 0; r < kRegisterRounds; ++r)
      {
        const int h0 = r * kStride + tid * kVec;
        if (r < kRegisterRounds - 1 || h0 < hidden) body(h0, r);
      }
    };
    float norm_scale;
    if constexpr (kShifted)
    {
      // main pass 已经产出了按 BF16 舍入的 collapse 及其平方和
      if constexpr (kOverlapShiftedFp8)
      {
        // 每个 wave 的 lane 25 持有 U 的平方和。
        const float square = __shfl(my_sum, kNumHCOutputs + 1);
        norm_scale = rsqrtf(square / static_cast<float>(p.hidden) + p.rmsnorm_eps);
      }
      else
      {
        norm_scale = rsqrtf(l_sq[1] / static_cast<float>(p.hidden) + p.rmsnorm_eps);
      }
    }
    else
    {
      // normal 消费的是**本次**调用生成的 pre 门控，所以这里从按 BF16 舍入的 Z
      // 现场构建 collapse；它经过 shifted 路径用的同一个 BF16 缓冲暂存，
      // 从而保持舍入边界完全一致。
      float local = 0.0f;
      const int64_t z_row = static_cast<int64_t>(t) * kNumRoutes * hidden;
      const int64_t y_row = static_cast<int64_t>(t) * hidden;
      auto collapse_round = [&](int h0, int round = 0)
      {
        Bf16x4Bits z0[kNumRoutes];
        Bf16x4Bits z1[kNumRoutes];
#pragma unroll
        for (int j = 0; j < kNumRoutes; ++j)
        {
          const bf16 *src = p.new_residual + z_row + static_cast<int64_t>(j) * hidden + h0;
          z0[j].v = *reinterpret_cast<const bf16x4 *>(src);
          z1[j].v = *reinterpret_cast<const bf16x4 *>(src + 4);
        }
        uint16_t out[kVec];
#pragma unroll
        for (int e = 0; e < kVec; ++e)
        {
          const int half = e / 4;
          const int idx = e % 4;
          float v = 0.0f;
#pragma unroll
          for (int j = 0; j < kNumRoutes; ++j)
          {
            const float z = bf16_bits_to_f32(half == 0 ? z0[j].s[idx] : z1[j].s[idx]);
            if constexpr (kNormalWaveInputs && kRegisterU)
            {
              // 展开隐藏维循环以在寄存器中保留 U 时，
              // 沿用动态 Grouped 路径的折叠运算。
              if (e == kVec - 1)
              {
#pragma clang fp contract(off)
                v += z * wave_pre[j];
              }
              else
                v = fmaf(z, wave_pre[j], v);
            }
            else
              v += z * (kNormalWaveInputs ? wave_pre[j] : l_pre[j]);
          }
          const uint16_t bits = f32_to_bf16_rne_bits(v);
          out[e] = bits;
          const float ur = bf16_bits_to_f32(bits);
          local += ur * ur;
        }
        Bf16x4Bits lo4;
        Bf16x4Bits hi4;
#pragma unroll
        for (int e = 0; e < 4; ++e)
        {
          lo4.s[e] = out[e];
          hi4.s[e] = out[e + 4];
        }
        if constexpr (kRegisterU)
        {
          cached_u[round][0] = lo4.v;
          cached_u[round][1] = hi4.v;
        }
        else
        {
          bf16 *dst = p.u_io + y_row + h0;
          *reinterpret_cast<bf16x4 *>(dst) = lo4.v;
          *reinterpret_cast<bf16x4 *>(dst + 4) = hi4.v;
        }
      };
      if constexpr (kRegisterU)
        run_cached_rounds(collapse_round);
      else
        run_hidden_rounds<kRounds, kWorkers>(tid, hidden, collapse_round);
      // 阶段 3b：CTA 内归约各线程局部平方和得到 sq_u，再算 norm_scale = rsqrt(sq_u / H + rmsnorm_eps)
      if constexpr (kEmitFp8 || kWideCta || !kRegisterU)
      {
        // 每个 wave 发布一个求和结果。
        // 屏障后各 wave 计算同一个缩放因子，无需额外广播。
        // 动态 H 沿用 shuffle，避免 DPP 在小批量下的性能回退。
        const float wave_sum = wave_rms_sum_lane0<kRegisterU>(local);
        if ((tid & 63) == 0)
          l_red[tid / 64] = wave_sum;
        __syncthreads();
        float sum = (l_red[0] + l_red[2]) + (l_red[1] + l_red[3]);
        if constexpr (kWaves == 8)
          sum += (l_red[4] + l_red[6]) + (l_red[5] + l_red[7]);
        norm_scale = rsqrtf(sum / static_cast<float>(p.hidden) + p.rmsnorm_eps);
      }
      else
      {
        l_red[tid] = local;
        __syncthreads();
        // 保留原有按 128、64、32 等步长归约的顺序。
        // wave 0 先从 LDS 合并跨 wave 配对，再在 wave 内归约。
        static_assert(kNumThreads == 256 && kNumWaves == 4);
        if (tid < 64)
        {
          float sum = (l_red[tid] + l_red[tid + 128]) +
                      (l_red[tid + 64] + l_red[tid + 192]);
          sum = wave_rms_sum_lane0<true>(sum);
          // 该结果单独发布，以免覆盖 wave 0 仍在读取的 l_red。
          if (tid == 0)
            l_sq[1] = rsqrtf(sum / static_cast<float>(p.hidden) + p.rmsnorm_eps);
        }
        __syncthreads();
        norm_scale = l_sq[1];
      }
    }

    // ==== 阶段 4：RMSNorm、写回 y_bf16 与可选 FP8 量化 / SF 写回 ====
    // 对应公式：
    //   y_bf16[t, h] = bf16((U[t, h] * norm_scale) * (rmsnorm_weight[h] * rmsnorm_scale))
    //   若开启 FP8：对寄存器中的 y_bf16 按 32 元素一组量化为 E4M3FN，并按 128 元素打包 UE8M0 SF
    const bool write_y = !kEmitFp8 || (p.flags & kOutputBf16Flag) != 0;
    {
      const int64_t y_row = static_cast<int64_t>(t) * hidden;
      auto norm_round = [&](int h0, int round = 0)
      {
        bf16 *row = nullptr;
        if (!kRegisterU || write_y)
          row = p.u_io + y_row + h0;
        Bf16x4Bits u0;
        Bf16x4Bits u1;
        Bf16x4Bits w0;
        Bf16x4Bits w1;
        if constexpr (kRegisterU)
        {
          u0.v = cached_u[round][0];
          u1.v = cached_u[round][1];
        }
        else
        {
          u0.v = *reinterpret_cast<const bf16x4 *>(row);
          u1.v = *reinterpret_cast<const bf16x4 *>(row + 4);
        }
        w0.v = *reinterpret_cast<const bf16x4 *>(p.rmsnorm_weight + h0);
        w1.v = *reinterpret_cast<const bf16x4 *>(p.rmsnorm_weight + h0 + 4);
        uint16_t out[kVec];
#pragma unroll
        for (int e = 0; e < kVec; ++e)
        {
          const int half = e / 4;
          const int idx = e % 4;
          const float u = bf16_bits_to_f32(half == 0 ? u0.s[idx] : u1.s[idx]);
          const float w = bf16_bits_to_f32(half == 0 ? w0.s[idx] : w1.s[idx]);
          out[e] = f32_to_bf16_rne_bits((u * norm_scale) * (w * p.rmsnorm_scale));
        }
        // Y 的写回只在 y_bf16 被请求时需要。
        if (write_y)
        {
          Bf16x4Bits lo4;
          Bf16x4Bits hi4;
#pragma unroll
          for (int e = 0; e < 4; ++e)
          {
            lo4.s[e] = out[e];
            hi4.s[e] = out[e + 4];
          }
          *reinterpret_cast<bf16x4 *>(row) = lo4.v;
          *reinterpret_cast<bf16x4 *>(row + 4) = hi4.v;
        }

        // ---- FP8 直连：在本趟寄存器里已按 RNE 舍入的 8 个 Y 元素上直接量化 ------
        // 不再写回后从全局重读，也不需要任何 CTA barrier。
        // 4 个连续 tid 覆盖一个 32 元素组（xor 1/2 归约 amax）；
        // 16 个连续 tid 覆盖一个 128 元素组（xor 4/8 的 uint32 OR 蝶形拼 SF 字）。
        if constexpr (kEmitFp8)
        {
          const uint32_t word = quantize_fp8_word(p.y_fp8 + y_row + h0, out, tid);
          const int sf_col = h0 / kHiddenPerSF;
          if ((tid & 15) == 0 && sf_col < p.hidden / kHiddenPerSF)
            store_sf_word(p, t, sf_col, word);
        }
      };
      if constexpr (kRegisterU)
        run_cached_rounds(norm_round);
      else
        run_hidden_rounds<kRounds, kWorkers, !kShifted>(tid, hidden, norm_round);
    }

  }


  template <PartialMode kPartial>
  __device__ __forceinline__ float sum_wave_partial(const ReduceParams &p, int token, int lane)
  {
    const int column = lane & 31;
    float sum = 0.0f;
    if constexpr (kPartial == PartialMode::Direct)
    {
      if (lane < kNumSlotsUsed)
        sum = sum_direct_partial(p, token, lane, p.num_slots);
    }
    else
    {
      if (column < kNumSlotsUsed)
      {
        const float *base = p.partial + (static_cast<int64_t>(token) * p.num_slots) *
            kSlotsPerToken + column;
        const int slot_start = lane >> 5;
        int slot = slot_start;
        for (; slot + 6 < p.num_slots; slot += 8)
        {
          const float v0 = base[slot * kSlotsPerToken];
          const float v1 = base[(slot + 2) * kSlotsPerToken];
          const float v2 = base[(slot + 4) * kSlotsPerToken];
          const float v3 = base[(slot + 6) * kSlotsPerToken];
          sum += v0;
          sum += v1;
          sum += v2;
          sum += v3;
        }
        for (; slot < p.num_slots; slot += 2)
          sum += base[slot * kSlotsPerToken];
      }
      sum += __shfl_down(sum, 32, 64);
    }
    return sum;
  }

  // 大批量 Shifted（T >= 8192）：1 个 wave（64 线程）处理 4 个 token，复用 rmsnorm_weight。
  // DPP 的每行 16 个 lane 各处理一个 Sinkhorn 矩阵。
  // 随后全部 64 个 lane 逐 token 归一化，四行复用同一组 8 个权重。
  template <bool kEmitFp8, PartialMode kPartial>
  static __global__ void __launch_bounds__(64)
      mega_mhc_reduce_shifted_wave4_kernel(const ReduceParams p)
  {
    constexpr int kTokens = 4;
    constexpr int kVec = 8;
    constexpr int kCombLanes = kNumRoutes * kNumRoutes;
    const int lane = threadIdx.x;
    const int token_group = lane / kCombLanes;
    const int element = lane % kCombLanes;
    const int first = blockIdx.x * kTokens;
    const int token = first + token_group;
    const bool full = p.num_tokens - first >= kTokens;
    float scales[kTokens];
    float comb_logit = 0.0f;
    float gate_logit = 0.0f;
    // ==== 阶段 1：逐个归约 4 个 token 的 partial，算 norm_scale 与门控 logit ====
    // scales[k] = rsqrt(sq_u / H + rmsnorm_eps)
    // rstd = rsqrt(sq_r / (4 * H) + hc_norm_eps)，logit = mix * rstd * mix_scales + mix_bases
#pragma unroll
    for (int k = 0; k < kTokens; ++k)
    {
      const int row = min(first + k, p.num_tokens - 1);
      const float partial = sum_wave_partial<kPartial>(p, row, lane);
      const float sr = __shfl(partial, kSqRSlot, 64);
      const float su = __shfl(partial, kSqUSlot, 64);
      scales[k] = rsqrtf(su / static_cast<float>(p.hidden) + p.rmsnorm_eps);
      const float comb = __shfl(partial, element + 2 * kNumRoutes, 64);
      const float gate = __shfl(partial, element & (2 * kNumRoutes - 1), 64);
      if (token_group == k)
      {
        const float rstd = rsqrtf(sr / static_cast<float>(kNumRoutes * p.hidden) + p.hc_norm_eps);
        const int o = element + 2 * kNumRoutes;
        comb_logit = comb * rstd * p.mix_scales[2] + p.mix_bases[o];
        if (element < 2 * kNumRoutes)
          gate_logit = gate * rstd * p.mix_scales[element / kNumRoutes] + p.mix_bases[element];
      }
    }

    // ==== 阶段 2：写回 4 个 token 的 pre/post 门控与 4 组并行 Sinkhorn (new_comb_mix) ====
    if (token < p.num_tokens)
    {
      if (element < kNumRoutes)
        p.new_prev_mix[static_cast<int64_t>(token) * kNumRoutes + element] =
            sigmoidf_exact(gate_logit) + p.hc_pre_eps;
      else if (element < 2 * kNumRoutes)
        p.new_post_mix[static_cast<int64_t>(token) * kNumRoutes + element - kNumRoutes] =
            sigmoidf_exact(gate_logit) * p.hc_post_scale;
      p.new_comb_mix[static_cast<int64_t>(token) * kCombLanes + element] =
          sinkhorn_wave_value<0, true>(comb_logit, p.num_sinkhorn_iters, p.sinkhorn_eps);
    }

    const bool write_y = !kEmitFp8 || (p.flags & kOutputBf16Flag);
    // 列主序 SF 的步长和存储偏移由调用方提供。
    // CTA 有尾块或布局未对齐时，沿用标量写入。
    const bool wide_sf = kEmitFp8 && full && p.y_gemm_sf &&
        (reinterpret_cast<uintptr_t>(p.y_gemm_sf) & 15) == 0 && (p.gemm_sf_stride1 & 3) == 0;
    // ==== 阶段 3：沿 H 做 RMSNorm（4 token 复用同一份权重）、写回 y_bf16 与可选 FP8/SF ====
    // y_bf16[row, h] = bf16((U[row, h] * scales[k]) * (rmsnorm_weight[h] * rmsnorm_scale))
    for (int h0 = lane * kVec; h0 < p.hidden; h0 += 64 * kVec)
    {
      Bf16x8Bits w;
      w.v = *reinterpret_cast<const bf16x8 *>(p.rmsnorm_weight + h0);
      float weights[kVec];
#pragma unroll
      for (int e = 0; e < kVec; ++e)
        weights[e] = bf16_bits_to_f32(w.s[e]) * p.rmsnorm_scale;
      uint32_t words[kTokens];
#pragma unroll
      for (int k = 0; k < kTokens; ++k)
      {
        const int row = first + k;
        if (row >= p.num_tokens) break;
        const int64_t offset = static_cast<int64_t>(row) * p.hidden + h0;
        Bf16x8Bits u, out;
        u.v = *reinterpret_cast<const bf16x8 *>(p.u_io + offset);
#pragma unroll
        for (int e = 0; e < kVec; ++e)
          out.s[e] = f32_to_bf16_rne_bits((bf16_bits_to_f32(u.s[e]) * scales[k]) * weights[e]);
        if (write_y)
          *reinterpret_cast<bf16x8 *>(p.u_io + offset) = out.v;
        if constexpr (kEmitFp8)
        {
          words[k] = quantize_fp8_word(p.y_fp8 + offset, out.s, lane);
          if (!wide_sf && element == 0)
            store_sf_word(p, row, h0 / kHiddenPerSF, words[k]);
        }
      }
      if constexpr (kEmitFp8)
      {
        if (wide_sf && element == 0)
        {
          const int64_t sf_offset = static_cast<int64_t>(h0 / kHiddenPerSF) * p.gemm_sf_stride1 + first;
          *reinterpret_cast<uint4 *>(p.y_gemm_sf + sf_offset) =
              make_uint4(words[0], words[1], words[2], words[3]);
        }
      }
    }
  }

  // 各组沿用 256 线程 Grouped 路径的组内累加顺序。
  // Split-H 内核将这 8 组分配给同一个 wave。
  __device__ __forceinline__ float sum_split_h_group(
      const float *base, int group, int slots)
  {
    constexpr int kGroups = kNumThreads / kSlotsPerToken;
    float sum = 0.0f;
    for (int slot = group; slot < slots; slot += kGroups)
      sum += base[slot * kSlotsPerToken];
    return sum;
  }

  // 小批量 Shifted（Split-H）：每个 token 启动 5 个 CTA（blockIdx.y = 0..4）。
  //   blockIdx.y == 0（Gate CTA）：只算门控和 Sinkhorn。
  //   blockIdx.y == 1..4（Norm CTA）：各负责 H/4 列的 RMSNorm 与可选 FP8 量化。
  template <PartialMode kPartial, bool kEmitFp8 = false>
  static __global__ void __launch_bounds__(kNumThreads)
      mega_mhc_reduce_shifted_split_h_kernel(const ReduceParams p)
  {
    constexpr int kVec = 8;
    constexpr int kWaveSize = 64;
    constexpr int kGroups = kNumThreads / kSlotsPerToken;
    static_assert(kGroups == 8);
    const int tid = threadIdx.x;
    const int lane = tid & (kWaveSize - 1);
    const int t = blockIdx.x;
    const int split = static_cast<int>(blockIdx.y) - 1;
    const float *partial = p.partial + static_cast<int64_t>(t) * p.num_slots * kSlotsPerToken;
    if (split < 0)
    {
      // ==== 阶段 1（Gate CTA）：归约 partial 并写回 new_prev_mix / new_post_mix / new_comb_mix ====
      // 门控 CTA 的关键路径保留四个 wave 的部分和归约。
      constexpr int kParts = kPartial == PartialMode::Grouped ? kNumWaves * kNumSlotsUsed : 1;
      __shared__ float l_part[kParts];
      epilogue_one_token<true, false, kPartial, 0, true>(
          p, t, tid, nullptr, nullptr, nullptr, nullptr, l_part, nullptr);
      return;
    }

    // ==== 阶段 2（Norm CTA）：归约 sq_u = sum_s partial[t, s, 25]，算 norm_scale = rsqrt(sq_u / H + rmsnorm_eps) ====
    float square = 0.0f;
    if constexpr (kPartial == PartialMode::Direct)
    {
      if (lane == 0)
        square = sum_direct_partial(p, t, kSqUSlot, p.num_slots);
      square = __shfl(square, 0, kWaveSize);
    }
    else
    {
      if (lane < kGroups)
        square = sum_split_h_group(partial + kSqUSlot, lane, p.num_slots);
      // 沿用 CTA 路径的相邻配对归约顺序。
      square += __shfl_xor(square, 1, kWaveSize);
      square += __shfl_xor(square, 2, kWaveSize);
      square += __shfl_xor(square, 4, kWaveSize);
      square = __shfl(square, 0, kWaveSize);
    }
    const float norm_scale =
        rsqrtf(square / static_cast<float>(p.hidden) + p.rmsnorm_eps);

    // ==== 阶段 3（Norm CTA）：对本分片 [begin, begin + H/4) 做 RMSNorm 与可选 FP8/SF 写回 ====
    // y_bf16[t, h] = bf16((U[t, h] * norm_scale) * (rmsnorm_weight[h] * rmsnorm_scale))
    // 分派时确保每个 CTA 只需一轮，且分片边界按 128 个元素对齐。
    const int split_width = p.hidden / kShiftedReduceSplits;
    const int begin = split * split_width;
    const int h0 = begin + tid * kVec;
    bf16 *row = p.u_io + static_cast<int64_t>(t) * p.hidden;
    if (h0 < begin + split_width)
    {
      Bf16x8Bits u, w, out;
      u.v = *reinterpret_cast<const bf16x8 *>(row + h0);
      w.v = *reinterpret_cast<const bf16x8 *>(p.rmsnorm_weight + h0);
#pragma unroll
      for (int e = 0; e < kVec; ++e)
      {
        const float uf = bf16_bits_to_f32(u.s[e]);
        const float wf = bf16_bits_to_f32(w.s[e]);
        out.s[e] = f32_to_bf16_rne_bits((uf * norm_scale) * (wf * p.rmsnorm_scale));
      }
      if (!kEmitFp8 || (p.flags & kOutputBf16Flag) != 0)
        *reinterpret_cast<bf16x8 *>(row + h0) = out.v;
      if constexpr (kEmitFp8)
      {
        const int64_t offset = static_cast<int64_t>(t) * p.hidden + h0;
        const uint32_t word = quantize_fp8_word(p.y_fp8 + offset, out.s, lane);
        // 每个分片从完整 SF 字开始，并覆盖若干完整的 16-lane 组。
        if ((lane & 15) == 0)
          store_sf_word(p, t, h0 / kHiddenPerSF, word);
      }
    }
  }

  // 通用 reduce kernel：1 CTA（256 线程）处理 1 个 token，全部 4 个阶段由 epilogue_one_token 完成。
  template <bool kShifted, bool kEmitFp8, PartialMode kPartial, int kRounds>
  static __global__ void __launch_bounds__(kNumThreads)
      mega_mhc_reduce_kernel(const ReduceParams p)
  {
    constexpr int kPartialFloats = kPartial == PartialMode::Grouped
        ? kNumWaves * kNumSlotsUsed : kNumWaves;
    __shared__ float l_mix[kNumHCOutputs];
    __shared__ float l_pre[kNumRoutes];
    __shared__ float l_sq[2];
    __shared__ float l_bf16_rms[!kEmitFp8 && !kShifted ? (kRounds == 0 ? kNumWaves : kNumThreads) : 1];
    __shared__ float l_part[kPartialFloats];
    __shared__ float l_comb[kNumRoutes * kNumRoutes];
    // FP8 门控结果发布时，等待部分和读取完成，Normal 路径随后复用 LDS。
    float *l_red = kEmitFp8 ? l_part : l_bf16_rms;
    epilogue_one_token<kShifted, kEmitFp8, kPartial, kRounds>(
        p, blockIdx.x, threadIdx.x, l_mix, l_pre, l_sq, l_red, l_part, l_comb);
  }

  // 小批量 Normal 宽 CTA reduce kernel：1 CTA（512 线程）处理 1 个 token，全部 4 个阶段由 epilogue_one_token 完成。
  template <bool kEmitFp8, PartialMode kPartial, int kRounds>
  static __global__ void __launch_bounds__(kWideReduceThreads)
      mega_mhc_reduce_normal_wide_kernel(const ReduceParams p)
  {
    constexpr int kWaves = kWideReduceThreads / 64;
    constexpr int kPartialFloats = kPartial == PartialMode::Grouped
        ? kWaves * kNumSlotsUsed : kWaves;
    __shared__ float l_mix[kNumHCOutputs];
    __shared__ float l_pre[kNumRoutes];
    __shared__ float l_sq[2];
    __shared__ float l_part[kPartialFloats];
    __shared__ float l_bf16_rms[kEmitFp8 ? 1 : kWaves];
    __shared__ float l_comb[kNumRoutes * kNumRoutes];
    // Grouped BF16 路径读取门控值时无需发布屏障。
    float *l_red = kEmitFp8 ? l_part : l_bf16_rms;
    epilogue_one_token<false, kEmitFp8, kPartial, kRounds, false, kWideReduceThreads>(
        p, blockIdx.x, threadIdx.x, l_mix, l_pre, l_sq, l_red, l_part, l_comb);
  }

  template <bool kEmitFp8, int kRounds>
  static inline void launch_wide_normal(const ReduceParams &reduce, PartialMode partial,
                                 dim3 grid, hipStream_t stream)
  {
    if (partial == PartialMode::Direct)
      mega_mhc_reduce_normal_wide_kernel<kEmitFp8, PartialMode::Direct, kRounds>
          <<<grid, kWideReduceThreads, 0, stream>>>(reduce);
    else
      mega_mhc_reduce_normal_wide_kernel<kEmitFp8, PartialMode::Grouped, kRounds>
          <<<grid, kWideReduceThreads, 0, stream>>>(reduce);
  }

  template <int kRounds, bool kEmitFp8>
  static __global__ void __launch_bounds__(kWideReduceThreads)
      mega_mhc_reduce_wide_shifted_kernel(const ReduceParams p)
  {
    constexpr int kGateThreads = kReduceGateThreads;
    constexpr int kNormThreads = kWideReduceThreads - kGateThreads;
    __shared__ float parts[(kWideReduceThreads / 64) * kNumSlotsUsed];
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    // 各 wave 都发布部分和，由 wave 0 计算门控和 Sinkhorn。
    epilogue_one_token<true, false, PartialMode::Grouped, 0, true, kWideReduceThreads>(
        p, t, tid, nullptr, nullptr, nullptr, nullptr, parts, nullptr);
    if (tid < kGateThreads)
      return;

    const float *sq = parts + kSqUSlot;
    const float low = (sq[0] + sq[kNumSlotsUsed]) +
                      (sq[2 * kNumSlotsUsed] + sq[3 * kNumSlotsUsed]);
    const float high = (sq[4 * kNumSlotsUsed] + sq[5 * kNumSlotsUsed]) +
                       (sq[6 * kNumSlotsUsed] + sq[7 * kNumSlotsUsed]);
    const float scale = rsqrtf((low + high) / static_cast<float>(p.hidden) + p.rmsnorm_eps);
    const int64_t row = static_cast<int64_t>(t) * p.hidden;
    run_hidden_rounds<kRounds, kNormThreads>(tid - kGateThreads, p.hidden, [&](int h0) {
      Bf16x8Bits u, w, out;
      u.v = *reinterpret_cast<const bf16x8 *>(p.u_io + row + h0);
      w.v = *reinterpret_cast<const bf16x8 *>(p.rmsnorm_weight + h0);
#pragma unroll
      for (int i = 0; i < 8; ++i)
      {
        const float uf = bf16_bits_to_f32(u.s[i]);
        const float wf = bf16_bits_to_f32(w.s[i]);
        out.s[i] = f32_to_bf16_rne_bits((uf * scale) * (wf * p.rmsnorm_scale));
      }
      if (!kEmitFp8 || (p.flags & kOutputBf16Flag) != 0)
        *reinterpret_cast<bf16x8 *>(p.u_io + row + h0) = out.v;
      if constexpr (kEmitFp8)
      {
        const int lane = tid & 63;
        const uint32_t sf = quantize_fp8_word(p.y_fp8 + row + h0, out.s, lane);
        if ((lane & 15) == 0)
          store_sf_word(p, t, h0 / kHiddenPerSF, sf);
      }
    });
  }

}  // namespace deepgemm::mega_mhc
