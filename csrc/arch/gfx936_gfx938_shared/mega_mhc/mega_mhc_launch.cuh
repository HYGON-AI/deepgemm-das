// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的实例选择与发射：32-token tile、M16/H128 与架构共用入口。
#pragma once

#include "mega_mhc_common.cuh"
#include "mega_mhc_math.cuh"
#include "mega_mhc_pack_fn.cuh"
#include "mega_mhc_main.cuh"
#include "mega_mhc_main_m16.cuh"
#include "mega_mhc_main_m16_bw1101.cuh"
#include "mega_mhc_epilogue.cuh"

namespace deepgemm::mega_mhc
{
  // 实现在 gfx936 独立编译的多帧目标文件中。
  void launch_gfx936_multi_frame(const MainParams &main, dim3 grid, hipStream_t stream,
                                 bool shifted, bool full_tokens);

  // ---- 架构共用的 launch ----

  // M16/H128 的 main：几何在编译期固定（每 CTA 16 个 token、128 列），
  // kGrouped 由 host 按 split 数与设备 grid 上限选择，决定 CTA 编号与 Fn 回填排布。
  template <int kShifted, bool kFullTokens, bool kGrouped>
  static inline void launch_m16_main(const MainParams &main, dim3 grid_main, hipStream_t stream)
  {
    mega_mhc_main_m16_kernel<kShifted, kFullTokens, kGrouped>
        <<<grid_main, kNumThreads, 0, stream>>>(main);
  }

  void launch_gfx936_m1_h64(const MainParams &main, dim3 grid, hipStream_t stream,
                            bool shifted);

  // 分配临时工作区前已选定 ReducePlan。
  // 此处根据计划发射对应的内核实例。
  void launch_wide_reduce_gfx936(const ReduceParams &reduce, const ReducePlan &plan,
                                 dim3 grid, hipStream_t stream);

  // 每个分支都必须发射一个 kernel：漏发会让该 token 的输出停在调用方的初值，
  // 而不是报错。计划里出现没有实例的轮数时由 default 落到动态循环。
  template <bool kShifted, bool kEmitFp8, PartialMode kPartial>
  static inline void launch_standard_reduce(const ReduceParams &reduce, const ReducePlan &plan,
                                    dim3 grid, hipStream_t stream)
  {
    switch (plan.rounds)
    {
      case 2:
        mega_mhc_reduce_kernel<kShifted, kEmitFp8, kPartial, 2>
            <<<grid, kNumThreads, plan.lds_bytes, stream>>>(reduce);
        return;
      case 3:
        mega_mhc_reduce_kernel<kShifted, kEmitFp8, kPartial, 3>
            <<<grid, kNumThreads, plan.lds_bytes, stream>>>(reduce);
        return;
      case 4:
        mega_mhc_reduce_kernel<kShifted, kEmitFp8, kPartial, 4>
            <<<grid, kNumThreads, plan.lds_bytes, stream>>>(reduce);
        return;
      case 5:
        mega_mhc_reduce_kernel<kShifted, kEmitFp8, kPartial, 5>
            <<<grid, kNumThreads, plan.lds_bytes, stream>>>(reduce);
        return;
      default:
        mega_mhc_reduce_kernel<kShifted, kEmitFp8, kPartial, 0>
            <<<grid, kNumThreads, 0, stream>>>(reduce);
    }
  }

  template <bool kShifted, bool kEmitFp8, bool kGfx936>
  static inline void launch_reduce(const ReduceParams &reduce, const ReducePlan &plan, hipStream_t stream)
  {
    const dim3 grid(reduce.num_tokens);
    if (plan.tile == ReduceTile::Wide)
    {
      if constexpr (kGfx936)
      {
        launch_wide_reduce_gfx936(reduce, plan, grid, stream);
        return;
      }
      else if constexpr (!kShifted)
      {
        if (plan.rounds == 1)
          launch_wide_normal<kEmitFp8, 1>(reduce, plan.partial, grid, stream);
        else
          launch_wide_normal<kEmitFp8, 2>(reduce, plan.partial, grid, stream);
        return;
      }
    }
    if constexpr (kShifted)
    {
      if (plan.tile == ReduceTile::SplitH)
      {
        const dim3 split_grid(grid.x, kShiftedReduceSplits + 1);
        if (plan.partial == PartialMode::Direct)
          mega_mhc_reduce_shifted_split_h_kernel<PartialMode::Direct, kEmitFp8>
              <<<split_grid, kNumThreads, 0, stream>>>(reduce);
        else
          mega_mhc_reduce_shifted_split_h_kernel<PartialMode::Grouped, kEmitFp8>
              <<<split_grid, kNumThreads, 0, stream>>>(reduce);
        return;
      }
      if (plan.tile == ReduceTile::Wave4)
      {
        const dim3 wave_grid((static_cast<uint64_t>(reduce.num_tokens) + 3) / 4);
        if (plan.partial == PartialMode::Direct)
        {
          mega_mhc_reduce_shifted_wave4_kernel<kEmitFp8, PartialMode::Direct>
              <<<wave_grid, 64, 0, stream>>>(reduce);
          return;
        }
        if constexpr (kEmitFp8)
        {
          mega_mhc_reduce_shifted_wave4_kernel<true, PartialMode::Grouped>
              <<<wave_grid, 64, 0, stream>>>(reduce);
          return;
        }
        // Grouped + BF16-only 没有 Wave4 实例：交给下面的通用 CTA，
        // 不能在这里 return（否则一个 kernel 都不会发射）。
      }
    }
    if (plan.partial == PartialMode::Direct)
      launch_standard_reduce<kShifted, kEmitFp8, PartialMode::Direct>(reduce, plan, grid, stream);
    else
      launch_standard_reduce<kShifted, kEmitFp8, PartialMode::Grouped>(reduce, plan, grid, stream);
  }

  template <int kShifted, bool kFull, bool kSupportM16, bool kGfx938>
  static inline void launch_main(const MainParams &main, const MainPlan &plan,
                                 hipStream_t stream)
  {
    const dim3 grid(plan.grid_x, plan.grid_y, plan.grid_z);
    if constexpr (kGfx938)
    {
      if (plan.tile == MainTile::BW1101M16)
      {
        mega_mhc_main_m16_bw1101_kernel<><<<grid, kNumThreads, 0, stream>>>(main);
        return;
      }
    }
    if constexpr (kSupportM16)
    {
      if (plan.tile == MainTile::M1H64)
      {
        launch_gfx936_m1_h64(main, grid, stream, kShifted != 0);
        return;
      }
      if (plan.tile == MainTile::M16)
      {
        if (plan.grouped)
          launch_m16_main<kShifted, kFull, true>(main, grid, stream);
        else if (plan.frames_per_split > 1)
          launch_gfx936_multi_frame(main, grid, stream, kShifted != 0, kFull);
        else
          launch_m16_main<kShifted, kFull, false>(main, grid, stream);
        return;
      }
    }
    mega_mhc_main_kernel<kShifted, kFull><<<grid, kNumThreads, 0, stream>>>(main);
  }

  template <int kShifted, bool kSupportM16, bool kGfx938>
  static inline void launch_forward(const MainParams &main, const ReduceParams &reduce,
                             const MegaMhcLaunchArgs &args, hipStream_t stream)
  {
    if (args.main.full_tokens)
      launch_main<kShifted, true, kSupportM16, kGfx938>(main, args.main, stream);
    else
      launch_main<kShifted, false, kSupportM16, kGfx938>(main, args.main, stream);
    if (args.flags & kOutputFp8Flag)
      launch_reduce<(kShifted != 0), true, kSupportM16>(reduce, args.reduce, stream);
    else
      launch_reduce<(kShifted != 0), false, kSupportM16>(reduce, args.reduce, stream);
  }

  // gfx936 实例化 M16/H128，gfx938 启用 BW1101 主核与调优策略。
  // 两个架构共享 BF16、FP8 与双输出的 reduce 分发。
  template <bool kSupportM16 = false, bool kGfx938 = false>
  static inline void mega_mhc_launch_common(const MegaMhcLaunchArgs &a)
  {
    hipStream_t stream = reinterpret_cast<hipStream_t>(a.stream);

    MainParams main{};
    main.x = reinterpret_cast<const bf16 *>(a.x);
    main.residual = reinterpret_cast<const bf16 *>(a.residual);
    main.post_mix = reinterpret_cast<const float *>(a.post_mix);
    main.comb_mix = reinterpret_cast<const float *>(a.comb_mix);
    main.prev_mix = reinterpret_cast<const float *>(a.prev_mix);
    main.fn_packed = reinterpret_cast<const bf16 *>(a.fn_packed);
    main.new_residual = reinterpret_cast<bf16 *>(a.new_residual);
    main.u_out = reinterpret_cast<bf16 *>(a.u_io);
    main.partial = reinterpret_cast<float *>(a.partial);
    main.num_tokens = a.num_tokens;
    main.hidden = a.hidden;
    main.num_splits = a.main.num_splits;
    main.num_slots = a.main.num_splits;
    main.frames_per_split = a.main.frames_per_split;

    ReduceParams reduce{};
    reduce.partial = reinterpret_cast<const float *>(a.partial);
    reduce.mix_scales = reinterpret_cast<const float *>(a.mix_scales);
    reduce.mix_bases = reinterpret_cast<const float *>(a.mix_bases);
    reduce.rmsnorm_weight = reinterpret_cast<const bf16 *>(a.rmsnorm_weight);
    reduce.new_residual = reinterpret_cast<const bf16 *>(a.new_residual);
    reduce.u_io = reinterpret_cast<bf16 *>(a.u_io);
    reduce.new_prev_mix = reinterpret_cast<float *>(a.new_prev_mix);
    reduce.new_post_mix = reinterpret_cast<float *>(a.new_post_mix);
    reduce.new_comb_mix = reinterpret_cast<float *>(a.new_comb_mix);
    reduce.y_fp8 = reinterpret_cast<uint8_t *>(a.y_fp8);
    reduce.y_gemm_sf = reinterpret_cast<int *>(a.y_gemm_sf);
    reduce.y_routed_sf = reinterpret_cast<int *>(a.y_routed_sf);
    reduce.y_shared_sf = reinterpret_cast<int *>(a.y_shared_sf);
    reduce.num_tokens = a.num_tokens;
    reduce.hidden = a.hidden;
    reduce.num_slots = a.main.num_splits;
    reduce.gemm_sf_stride1 = a.gemm_sf_stride1;
    reduce.shared_sf_block_m = a.shared_sf_block_m;
    reduce.shared_sf_stride1 = a.shared_sf_stride1;
    reduce.hc_norm_eps = a.hc_norm_eps;
    reduce.hc_pre_eps = a.hc_pre_eps;
    reduce.hc_post_scale = a.hc_post_scale;
    reduce.sinkhorn_eps = a.sinkhorn_eps;
    reduce.num_sinkhorn_iters = a.num_sinkhorn_iters;
    reduce.rmsnorm_eps = a.rmsnorm_eps;
    reduce.rmsnorm_scale = a.rmsnorm_scale;
    reduce.is_shifted = a.is_shifted;
    reduce.flags = a.flags;

    // 把 fn 打包成 packed 布局。已经用 `mega_mhc_prepare_fn` 备好权重的调用方
    // 会把 pack_fn 置 0，于是这一步整个跳过。
    if (a.pack_fn)
      pack_fn_only(a);

    if (a.is_shifted)
      launch_forward<1, kSupportM16, kGfx938>(main, reduce, a, stream);
    else
      launch_forward<0, kSupportM16, kGfx938>(main, reduce, a, stream);
  }
}  // namespace deepgemm::mega_mhc
