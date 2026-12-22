// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#include "../../gfx936_gfx938_shared/mega_mhc/mega_mhc_main_m16.cuh"

namespace deepgemm::mega_mhc
{
  // 每帧发布 Z 和 Shifted 模式的 U，投影和平方和保留到最后一帧。
  // LDS 复用和 VM 等待均以帧为单位。
  template <int kShifted, bool kFullBlock>
  __device__ __forceinline__ void run_m16_multi_frame(
      const MainParams &p, uint8_t (&arena)[kM16ArenaBytes], int cta_m_block, int cta_split)
  {
    constexpr int kGateFnP01 = 4;
    constexpr int kGateFnP2 = 3;
    constexpr int kGateA = 2;
    constexpr int kGateEntry7 = 3;
    constexpr int kGateEntryVM2 = 2;
    constexpr bool kShiftedMode = (kShifted != 0);
    const int split = cta_split;
    const int hidden = p.hidden;
    const M16TokenTile tile = m16_token_tile<kFullBlock>(p, cta_m_block);
    const M16InputBuffers inputs = m16_input_buffers<kShiftedMode>(p, tile.m_base);

    const unsigned arena_lds = static_cast<unsigned>(reinterpret_cast<uint64_t>(&arena[0]));
    const unsigned wave_lds = arena_lds + static_cast<unsigned>(tile.wave) * kM16WaveBytes;
    const unsigned mix_wave_lds = arena_lds + kM16MixBase +
                                  static_cast<unsigned>(tile.wave) * kM16MixWaveBytes;

    fp32x4 acc0 = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
    fp32x4 acc1 = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};

    float sqr = 0.0f;
    float squ = 0.0f;
    // 每个 frame 写回自己的 Z 和 U。投影和平方和累加到 split 结束后一起发布。
    // 完整 token 块沿用固定调度。
    // 尾块按主机预先计算的有效 token 数执行。
    const int frames = kFullBlock ? hidden / (kFrameM16 * p.num_splits) : p.frames_per_split;
#pragma unroll 1
    for (int frame = 0; frame < frames; ++frame)
    {
      const bool last_frame = frame + 1 == frames;
      const int h_begin = (split * frames + frame) * kFrameM16;

      // ---- 地址：soffset 只放 wave 均匀项，voffset 只放 per-lane 项 ---------------
      const unsigned route_bytes = 2u * static_cast<unsigned>(hidden);
      // residual：res_soff(r) = 2*((4w)*4H + rH + h_begin)，res_voff = 2*(u*4H + h0)
      const unsigned res_soff = 2u * static_cast<unsigned>(4 * tile.wave) *
                                    static_cast<unsigned>(kNumRoutes * hidden) +
                                2u * static_cast<unsigned>(h_begin);
      const unsigned x_soff = 2u * static_cast<unsigned>(4 * tile.wave * hidden + h_begin);
      const int res_voff = 2 * (tile.column * kNumRoutes * hidden + tile.h0);
      const int x_voff = 2 * (tile.column * hidden + tile.h0);
      // 每个 wave 读取各 H32 块中属于自己的那一路。
      const unsigned fn_soff_b = static_cast<unsigned>(h_begin >> 5) *
                                 static_cast<unsigned>(kPackedFnChunkBytes);
      const int fn_voff = tile.wave * kPackedFnRouteBytes + tile.lane * kPackedFnLaneBytes;
      // off_b 是相对当前分片首个 H32 块的字节偏移。
      auto fn_load_half01 = [&](u32x4 &p0v, u32x4 &p1v, unsigned off_b) {
        buf_load_fn_half01(p0v, p1v, inputs.fn, fn_soff_b + off_b, fn_voff);
      };
      auto fn_load_p2 = [&](u32x4 &p2v, unsigned off_b) {
        buf_load_fn_p2(p2v, inputs.fn, fn_soff_b + off_b, fn_voff);
      };
      auto fn_load_burst = [&](u32x4 &p0v, u32x4 &p1v, u32x4 &p2v, unsigned off_b) {
        buf_load_fn_p16_burst(p0v, p1v, p2v, inputs.fn, fn_soff_b + off_b, fn_voff);
      };

      // ---- LDS 地址（先只算 wave 均匀部分，per-lane 部分在下面拼）-----------------
      const int z_prod_phase = z_swz_row_phase(tile.producer_row);
      // Z 写侧：本 lane 那一行在 wave 块内的基址
      const unsigned z_row_rel = static_cast<unsigned>(tile.column) * kM16TokenBytes;
      const int z_wr0 = 2 * (tile.h0 ^ z_prod_phase);
      const int z_wr1 = 2 * ((tile.h0 + 4) ^ z_prod_phase);

      // ---- 入口：生产 wave 发五条 RX 直写 + 两/三条 mix 直写 ---------------------
      // comb：lane0..15，每 lane 一个 token 的 float4 片（token = 4w + l/4、片 = l%4）
      const bool comb_lane =
          (tile.lane < 16) && (kFullBlock || (4 * tile.wave + (tile.lane >> 2)) < tile.valid_rows);
      // post/pre：lane0..3，每 lane 一个 token 的整组
      const bool pp_lane = (tile.lane < 4) && (kFullBlock || (4 * tile.wave + tile.lane) < tile.valid_rows);
      u32x4 fn_raw[kFullBlock ? 3 : 2][3];  // [slot][p0/p1/p2]
      u32x4 zval[kNumRoutes];
      u32x4 uval;
      // 入口 relay 交出的 arena 基址，以及由它派生的两块基址
      unsigned head = arena_lds;

      // ===== 入口：分段发射、两段消费、Fn 四点预取 ================================
      // 满块在 R1 前发首帧的 pre，所以入口 VM1 同时交出 pre 和首批 X/R0。
      constexpr unsigned kFnQ1 = static_cast<unsigned>(kPackedFnChunkBytes);
      // ---- 首批：X、R0、comb、post、R1 ------------------------------------------
      if (tile.wave_produces)
      {
        if (tile.producer_valid)
        {
          buf_load_lds_x4(inputs.x, x_soff, x_voff, wave_lds + 4u * kM16StreamBytes);
          buf_load_lds_x4(inputs.residual, res_soff, res_voff, wave_lds);
        }
        if (frame == 0 && comb_lane)
          buf_load_lds_x4(inputs.comb, static_cast<unsigned>(tile.wave) * 256u,
                          (tile.lane >> 2) * 64 + (tile.lane & 3) * 16, mix_wave_lds);
        if (frame == 0 && pp_lane)
          buf_load_lds_x4(inputs.post, static_cast<unsigned>(tile.wave) * 64u, tile.lane * 16,
                          mix_wave_lds + 256u);
        if constexpr (kFullBlock && kShiftedMode)
        {
          if (frame == 0 && pp_lane)
            buf_load_lds_x4(inputs.pre, static_cast<unsigned>(tile.wave) * 64u, tile.lane * 16,
                            mix_wave_lds + 320u);
        }
        if (tile.producer_valid)
          buf_load_lds_x4(inputs.residual, res_soff + route_bytes, res_voff,
                          wave_lds + 1u * kM16StreamBytes);
      }

      // ---- 首段门：vmcnt(1) 交出 X/R0/comb/post 的 LDS 基址（只留 R1）------------
      head = tile.wave_produces ? wait_vm_ready_bank<1>(arena_lds) : arena_lds;
      const unsigned wave_block = head + static_cast<unsigned>(tile.wave) * kM16WaveBytes;
      const unsigned mix_base = head + kM16MixBase + static_cast<unsigned>(tile.wave) * kM16MixWaveBytes;

      // ---- 首批七条 b128：X、R0、comb0、post、comb1..3；lgkmcnt(3) 交前四条 -----
      u32x4 dX = u32x4{0, 0, 0, 0};
      u32x4 dR0 = u32x4{0, 0, 0, 0};
      u32x4 dc0 = u32x4{0, 0, 0, 0};
      u32x4 dpost = u32x4{0, 0, 0, 0};
      u32x4 dc1 = u32x4{0, 0, 0, 0};
      u32x4 dc2 = u32x4{0, 0, 0, 0};
      u32x4 dc3 = u32x4{0, 0, 0, 0};
      const unsigned cbase = mix_base + static_cast<unsigned>(tile.column) * 64u;
      const unsigned post_lds = mix_base + 256u + static_cast<unsigned>(tile.column) * 16u;
      const unsigned pre_lds = mix_base + 320u + static_cast<unsigned>(tile.column) * 16u;
      const unsigned lane16 = static_cast<unsigned>(tile.lane) * 16u;
      const unsigned rx_x = wave_block + 4u * kM16StreamBytes + lane16;
      const unsigned rx_r0 = wave_block + 0u * kM16StreamBytes + lane16;
      const unsigned rx_r1 = wave_block + 1u * kM16StreamBytes + lane16;
      const unsigned rx_r2 = wave_block + 2u * kM16StreamBytes + lane16;
      const unsigned rx_r3 = wave_block + 3u * kM16StreamBytes + lane16;
      if (tile.wave_produces)
      {
        u32x4 rX;
        u32x4 rR0;
        u32x4 rC0;
        u32x4 rP;
        u32x4 rC1;
        u32x4 rC2;
        u32x4 rC3;
        issue_ds_b128_7(rx_x, rx_r0, cbase, post_lds, cbase + 16u, cbase + 32u, cbase + 48u,
                        rX, rR0, rC0, rP, rC1, rC2, rC3);
        if constexpr (kFullBlock)
        {
          buf_load_lds_x4(inputs.residual, res_soff + 2u * route_bytes, res_voff,
                          wave_lds + 2u * kM16StreamBytes);
          buf_load_lds_x4(inputs.residual, res_soff + 3u * route_bytes, res_voff,
                          wave_lds + 3u * kM16StreamBytes);
        }
        u32x2 h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b;
        ready_lgkm_four_of_seven<kGateEntry7>(rX, rR0, rC0, rP, h0a, h0b, h1a, h1b, h2a, h2b,
                                             h3a, h3b);
        dX = u32x4{h0a[0], h0a[1], h0b[0], h0b[1]};
        dR0 = u32x4{h1a[0], h1a[1], h1b[0], h1b[1]};
        dc0 = u32x4{h2a[0], h2a[1], h2b[0], h2b[1]};
        dpost = u32x4{h3a[0], h3a[1], h3b[0], h3b[1]};
        dc1 = rC1;  // 三条 comb 保持 raw，由后段的 lgkmcnt(0) 标记就绪
        dc2 = rC2;
        dc3 = rC3;
      }

      // token 尾块将 R2/R3、pre 与 F0.p0/p1 穿插在首段计算中。
      // 首段（post*X + comb0*R0）的 route 累加初值；后段在此基础上继续累加 R1..R3。
      float mix0[kNumRoutes][8];
      if (tile.producer_valid)
      {
        F32x4Parts kp;
        kp.v = __builtin_bit_cast(fp32x4, dpost);
        F32x4Parts kc0;
        kc0.v = __builtin_bit_cast(fp32x4, dc0);
        const bf16x8 xv = __builtin_bit_cast(bf16x8, dX);
        const bf16x8 r0v = __builtin_bit_cast(bf16x8, dR0);
#pragma unroll
        for (int i = 0; i < 8; ++i) mix0[0][i] = __builtin_fmaf(kp.f[0], bf16_bits_to_f32(xv[i]),
                                                               kc0.f[0] * bf16_bits_to_f32(r0v[i]));
      }
      if (!kFullBlock && tile.producer_valid)
        buf_load_lds_x4(inputs.residual, res_soff + 2u * route_bytes, res_voff,
                        wave_lds + 2u * kM16StreamBytes);
      if (tile.producer_valid)
      {
        F32x4Parts kp;
        kp.v = __builtin_bit_cast(fp32x4, dpost);
        F32x4Parts kc0;
        kc0.v = __builtin_bit_cast(fp32x4, dc0);
        const bf16x8 xv = __builtin_bit_cast(bf16x8, dX);
        const bf16x8 r0v = __builtin_bit_cast(bf16x8, dR0);
#pragma unroll
        for (int i = 0; i < 8; ++i) mix0[1][i] = __builtin_fmaf(kp.f[1], bf16_bits_to_f32(xv[i]),
                                                               kc0.f[1] * bf16_bits_to_f32(r0v[i]));
      }
      if (!kFullBlock && tile.producer_valid)
        buf_load_lds_x4(inputs.residual, res_soff + 3u * route_bytes, res_voff,
                        wave_lds + 3u * kM16StreamBytes);
      if (tile.producer_valid)
      {
        F32x4Parts kp;
        kp.v = __builtin_bit_cast(fp32x4, dpost);
        F32x4Parts kc0;
        kc0.v = __builtin_bit_cast(fp32x4, dc0);
        const bf16x8 xv = __builtin_bit_cast(bf16x8, dX);
        const bf16x8 r0v = __builtin_bit_cast(bf16x8, dR0);
#pragma unroll
        for (int i = 0; i < 8; ++i) mix0[2][i] = __builtin_fmaf(kp.f[2], bf16_bits_to_f32(xv[i]),
                                                               kc0.f[2] * bf16_bits_to_f32(r0v[i]));
      }
      if constexpr (!kFullBlock && kShiftedMode)
      {
        if (frame == 0 && pp_lane)
          buf_load_lds_x4(inputs.pre, static_cast<unsigned>(tile.wave) * 64u, tile.lane * 16,
                          mix_wave_lds + 320u);
      }
      if constexpr (!kFullBlock)
        fn_load_half01(fn_raw[0][0], fn_raw[0][1], 0u);
      if (tile.producer_valid)
      {
        F32x4Parts kp;
        kp.v = __builtin_bit_cast(fp32x4, dpost);
        F32x4Parts kc0;
        kc0.v = __builtin_bit_cast(fp32x4, dc0);
        const bf16x8 xv = __builtin_bit_cast(bf16x8, dX);
        const bf16x8 r0v = __builtin_bit_cast(bf16x8, dR0);
#pragma unroll
        for (int i = 0; i < 8; ++i) mix0[3][i] = __builtin_fmaf(kp.f[3], bf16_bits_to_f32(xv[i]),
                                                               kc0.f[3] * bf16_bits_to_f32(r0v[i]));
      }

      u32x4 dR1 = u32x4{0, 0, 0, 0};
      u32x4 dR2 = u32x4{0, 0, 0, 0};
      u32x4 dR3 = u32x4{0, 0, 0, 0};
      u32x4 dPre = u32x4{0, 0, 0, 0};
      f32x2 mix_pairs[kNumRoutes][4];
      if constexpr (kFullBlock)
      {
        auto read_rx = [&](auto route_tag, auto wait_tag, u32x4 &raw) {
          constexpr unsigned route = decltype(route_tag)::value;
          constexpr int wait = decltype(wait_tag)::value;
          const unsigned ready = wait_vm_ready_bank<wait>(arena_lds);
          issue_ds_b128_1(ready + static_cast<unsigned>(tile.wave) * kM16WaveBytes +
                              route * kM16StreamBytes + lane16, raw);
        };
        auto accumulate_rx = [&](auto first_tag, u32x4 raw, u32x4 coeff) {
          constexpr int first = decltype(first_tag)::value;
          const auto rx = __builtin_bit_cast(bf16x8, raw);
          const auto c = __builtin_bit_cast(fp32x4, coeff);
          f32x2 pairs[4];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            pairs[i] = f32x2{bf16_bits_to_f32(rx[2 * i]), bf16_bits_to_f32(rx[2 * i + 1])};
#pragma unroll
          for (int j = first; j < first + 2; ++j)
            mix_r1_route_m16(f32x2{c[j], c[j]}, pairs[0], pairs[1], pairs[2], pairs[3],
                             mix_pairs[j][0], mix_pairs[j][1], mix_pairs[j][2], mix_pairs[j][3],
                             mix_pairs[j][0], mix_pairs[j][1], mix_pairs[j][2], mix_pairs[j][3]);
        };
        using FirstRoutes = std::integral_constant<int, 0>;
        using LastRoutes = std::integral_constant<int, 2>;
        using Wait2 = std::integral_constant<int, 2>;
        using Wait3 = std::integral_constant<int, 3>;
        u32x4 r1_raw, r2_raw, r3_raw;
        // VM2 允许 R2/R3 尚未完成。等待 R1 的 LDS 读取期间发射 F0。
        read_rx(std::integral_constant<int, 1>{}, Wait2{}, r1_raw);
        fn_load_half01(fn_raw[0][0], fn_raw[0][1], 0u);
#pragma unroll
        for (int j = 0; j < kNumRoutes; ++j)
#pragma unroll
          for (int i = 0; i < 4; ++i)
            mix_pairs[j][i] = f32x2{mix0[j][2 * i], mix0[j][2 * i + 1]};
        u32x2 r1lo, r1hi, c1lo, c1hi, c2lo, c2hi, c3lo, c3hi;
        ready_lgkm4_m16(r1_raw, dc1, dc2, dc3, r1lo, r1hi, c1lo, c1hi, c2lo, c2hi, c3lo, c3hi);
        dR1 = u32x4{r1lo[0], r1lo[1], r1hi[0], r1hi[1]};
        dc1 = u32x4{c1lo[0], c1lo[1], c1hi[0], c1hi[1]};
        dc2 = u32x4{c2lo[0], c2lo[1], c2hi[0], c2hi[1]};
        dc3 = u32x4{c3lo[0], c3lo[1], c3hi[0], c3hi[1]};
        accumulate_rx(FirstRoutes{}, dR1, dc1);
        // VM3 留下 R3 和 F0.p0/p1，随后 VM2 只留下 F0 的两条读取。
        read_rx(std::integral_constant<int, 2>{}, Wait3{}, r2_raw);
        accumulate_rx(LastRoutes{}, dR1, dc1);
        u32x2 lo, hi;
        ready_lgkm_b128_m16(r2_raw, lo, hi);
        dR2 = u32x4{lo[0], lo[1], hi[0], hi[1]};
        accumulate_rx(FirstRoutes{}, dR2, dc2);
        read_rx(std::integral_constant<int, 3>{}, Wait2{}, r3_raw);
        u32x4 pre_raw;
        if constexpr (kShiftedMode) issue_ds_b128_1(pre_lds, pre_raw);
        accumulate_rx(LastRoutes{}, dR2, dc2);
        ready_lgkm_b128_m16(r3_raw, lo, hi);
        dR3 = u32x4{lo[0], lo[1], hi[0], hi[1]};
        if constexpr (kShiftedMode)
        {
          ready_lgkm_b128_m16(pre_raw, lo, hi);
          dPre = u32x4{lo[0], lo[1], hi[0], hi[1]};
        }
      }
      else if (tile.wave_produces)
      {
        const unsigned head2 = wait_vm_ready_bank<kGateEntryVM2>(arena_lds);
        const unsigned wave_block2 = head2 + static_cast<unsigned>(tile.wave) * kM16WaveBytes;
        const unsigned l1 = wave_block2 + 1u * kM16StreamBytes + lane16;
        const unsigned l2 = wave_block2 + 2u * kM16StreamBytes + lane16;
        const unsigned l3 = wave_block2 + 3u * kM16StreamBytes + lane16;
        u32x4 sR1;
        u32x4 sR2;
        u32x4 sR3;
        u32x4 sP;
        issue_ds_b128_4(l1, l2, l3, pre_lds, sR1, sR2, sR3, sP);
        u32x2 q1a, q1b, q2a, q2b, q3a, q3b, qpa, qpb;
        ready_lgkm0_late_rx<0>(sR1, sR2, sR3, sP, dc1, dc2, dc3, q1a, q1b, q2a, q2b, q3a, q3b,
                               qpa, qpb);
        dR1 = u32x4{q1a[0], q1a[1], q1b[0], q1b[1]};
        dR2 = u32x4{q2a[0], q2a[1], q2b[0], q2b[1]};
        dR3 = u32x4{q3a[0], q3a[1], q3b[0], q3b[1]};
        dPre = u32x4{qpa[0], qpa[1], qpb[0], qpb[1]};
      }

      // ---- 后段：逐 route 累加 R1..R3 → BF16 Z → 平方和；夹 F0.p2 / F1 三点 ------
      // 后段顺序：route 0 的 Z 与平方和之后发 F0.p2，route 1 之后发
      // F1.p0/p1，route 2 之后发 F1.p2；四个 Fn 发射点都在 wave 均匀作用域。
      float uacc[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) uacc[i] = 0.0f;
      {
        F32x4Parts kc1;
        kc1.v = __builtin_bit_cast(fp32x4, dc1);
        F32x4Parts kc2;
        kc2.v = __builtin_bit_cast(fp32x4, dc2);
        F32x4Parts kc3;
        kc3.v = __builtin_bit_cast(fp32x4, dc3);
        F32x4Parts kpf;
        kpf.v = __builtin_bit_cast(fp32x4, dPre);
        const bf16x8 r1v = __builtin_bit_cast(bf16x8, dR1);
        const bf16x8 r2v = __builtin_bit_cast(bf16x8, dR2);
        const bf16x8 r3v = __builtin_bit_cast(bf16x8, dR3);
        f32x2 r3_pairs[4];
        if constexpr (kFullBlock)
        {
#pragma unroll
          for (int i = 0; i < 4; ++i)
            r3_pairs[i] = f32x2{bf16_bits_to_f32(r3v[2 * i]), bf16_bits_to_f32(r3v[2 * i + 1])};
        }
        Bf16x8Bits zb[kNumRoutes];
        auto do_route = [&](auto j_tag) {
          constexpr int j = decltype(j_tag)::value;
          if constexpr (kFullBlock)
          {
            auto &mix = mix_pairs[j];
            mix_r1_route_m16(f32x2{kc3.f[j], kc3.f[j]}, r3_pairs[0], r3_pairs[1],
                             r3_pairs[2], r3_pairs[3], mix[0], mix[1], mix[2], mix[3],
                             mix[0], mix[1], mix[2], mix[3]);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i)
          {
            float v;
            if constexpr (kFullBlock)
              v = mix_pairs[j][i >> 1][i & 1];
            else
            {
              v = __builtin_fmaf(kc1.f[j], bf16_bits_to_f32(r1v[i]), mix0[j][i]);
              v = __builtin_fmaf(kc2.f[j], bf16_bits_to_f32(r2v[i]), v);
              v = __builtin_fmaf(kc3.f[j], bf16_bits_to_f32(r3v[i]), v);
            }
            const uint16_t bits = f32_to_bf16_rne_fast(v);
            zb[j].s[i] = bits;
            const float zr = bf16_bits_to_f32(bits);
            sqr += zr * zr;
            if constexpr (kShiftedMode) uacc[i] += kpf.f[j] * zr;
          }
          zval[j] = __builtin_bit_cast(u32x4, zb[j].v);
        };
        if (tile.producer_valid) do_route(std::integral_constant<int, 0>{});
        fn_load_p2(fn_raw[0][2], 0u);                                      // F0.p2
        if (tile.producer_valid) do_route(std::integral_constant<int, 1>{});
        fn_load_half01(fn_raw[1][0], fn_raw[1][1], kFnQ1);                 // F1.p0/p1
        if (tile.producer_valid) do_route(std::integral_constant<int, 2>{});
        fn_load_p2(fn_raw[1][2], kFnQ1);                                   // F1.p2
        if (tile.producer_valid) do_route(std::integral_constant<int, 3>{});
        if (tile.producer_valid)
        {
          if constexpr (kShiftedMode)
          {
            Bf16x8Bits ub;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
              const uint16_t bits = f32_to_bf16_rne_fast(uacc[i]);
              ub.s[i] = bits;
              const float ur = bf16_bits_to_f32(bits);
              squ += ur * ur;
            }
            uval = __builtin_bit_cast(u32x4, ub.v);
          }
          else
          {
            uval = u32x4{0, 0, 0, 0};
          }
        }
      }
      if (!tile.producer_valid)
      {
#pragma unroll
        for (int j = 0; j < kNumRoutes; ++j) zval[j] = u32x4{0, 0, 0, 0};
        uval = u32x4{0, 0, 0, 0};
      }

      // ---- 16-lane 平方和归约（生产映射，XOR1/2/4/8），放在 A 预取之前 ------------
      // 每级一条 shuffle（shifted 每条 lane 两条：先 SQ.R 再 SQ.U）；首级使用前 LGKM0，
      // shifted 一级的两条之后 LGKM1 交 R、LGKM0 交 U。
      if (last_frame && tile.wave_produces)
      {
        if (tile.producer_valid)
        {
          if constexpr (kShiftedMode)
          {
            float sr = sqr;
            float su = squ;
            float ar;
            float au;
            shfl_xor2_lgkm<1>(sr, su, ar, au);
            sr += ar;
            su += au;
            shfl_xor2_lgkm<2>(sr, su, ar, au);
            sr += ar;
            su += au;
            shfl_xor2_lgkm<4>(sr, su, ar, au);
            sr += ar;
            su += au;
            shfl_xor2_lgkm<8>(sr, su, ar, au);
            sr += ar;
            su += au;
            sqr = sr;
            squ = su;
          }
          else
          {
            float sr = sqr;
            sr += shfl_xor_lgkm0<1>(sr);
            sr += shfl_xor_lgkm0<2>(sr);
            sr += shfl_xor_lgkm0<4>(sr);
            sr += shfl_xor_lgkm0<8>(sr);
            sqr = sr;
          }
        }
      }

      // ---- Z 的 LDS 发布：每 lane 八条 b64（四 route × 两半）---------------------
      // 全 16 行都必须显式定义：补齐行在这里写零。
#pragma unroll
      for (int r = 0; r < kNumRoutes; ++r)
      {
        const unsigned plane = wave_block + z_row_rel +
                               static_cast<unsigned>(r) * static_cast<unsigned>(kM16StreamBytes);
        ds_write_b64_asm(plane + static_cast<unsigned>(z_wr0),
                         u32x2{zval[r][0], zval[r][1]});
        ds_write_b64_asm(plane + static_cast<unsigned>(z_wr1),
                         u32x2{zval[r][2], zval[r][3]});
      }

      // 跨 wave 发布 Z 后先发射 F2 的三条读取，再读取 A。
      if constexpr (kFullBlock)
        publish_z_and_load_fn(fn_raw[2][0], fn_raw[2][1], fn_raw[2][2], inputs.fn,
                              fn_soff_b + 2u * kFnQ1, fn_voff);
      else
        sync_lgkm0_pinned();

      // ---- A 预取（bank0 = q0、bank1 = q1）与 ACC 阶段资源 -----------------------
      const unsigned za_row_base = head + static_cast<unsigned>(tile.mma_row >> 2) * kM16WaveBytes +
                                   static_cast<unsigned>(tile.mma_row & 3) * kM16TokenBytes +
                                   static_cast<unsigned>(tile.wave) * kM16StreamBytes;
      const int za_phase = z_swz_row_phase(tile.mma_row);
      auto za_addr = [&](int q, int a) {
        return za_row_base +
               2u * static_cast<unsigned>(((q * 32 + a * 16 + tile.column * 4) ^ za_phase));
      };
      u32x2 a_raw[2][2];  // [bank][lo/hi]
      ds_read_b64_asm(za_addr(0, 0), a_raw[0][0]);
      ds_read_b64_asm(za_addr(0, 1), a_raw[0][1]);
      ds_read_b64_asm(za_addr(1, 0), a_raw[1][0]);
      ds_read_b64_asm(za_addr(1, 1), a_raw[1][1]);

      // 写回描述符与 ACC 地址；它们只在本阶段之后使用，放在这里让创建与 A 的等待重叠。
      const BufRsrc nres_rsrc =
          make_buffer_rsrc(p.new_residual + static_cast<int64_t>(tile.m_base) * kNumRoutes * hidden);
      const BufRsrc u_rsrc = make_buffer_rsrc(
          p.u_out != nullptr ? p.u_out + static_cast<int64_t>(tile.m_base) * hidden : nullptr);
      // ---- 四段 MMA：q0..q3 编译期展开 -------------------------------------------
      auto do_q = [&](auto q_tag) {
        constexpr int Q = decltype(q_tag)::value;
        constexpr int kBank = Q & 1;
        constexpr int kFnSlot = kFullBlock && Q >= 2 ? (Q == 2 ? 2 : 0) : kBank;
        // 发布 Z 后的 F2 和 Q0 之后的 F3 分别给 Q0/Q1 增加三条较晚发射的读取。
        constexpr int kYoungerFn = kFullBlock && Q < 2 ? 3 : 0;
        constexpr int kP01Wait = Q == 3 ? 1 : kGateFnP01 + kYoungerFn;
        constexpr int kP2Wait = Q == 3 ? 0 : kGateFnP2 + kYoungerFn;
        // 1) A：q0..q2 前面还有两个年轻请求（下一段的两条）⇒ LGKM2；q3 是末段 ⇒ LGKM0。
        u32x2 a_lo;
        u32x2 a_hi;
        if constexpr (Q == 0 && kFullBlock)
        {
          mmac_q0_p01_direct<kGateA, kP01Wait>(a_raw[kBank][0], a_raw[kBank][1],
                                              fn_raw[kFnSlot][0], fn_raw[kFnSlot][1], acc0);
          a_lo = a_raw[kBank][0];
          a_hi = a_raw[kBank][1];
        }
        else
        {
          ready_lgkm_a<Q == 3 ? 0 : kGateA>(a_raw[kBank][0], a_raw[kBank][1], a_lo, a_hi);
          u32x2 p0_lo, p0_hi, p1_lo, p1_hi;
          ready_vm_fn2<kP01Wait>(fn_raw[kFnSlot][0], fn_raw[kFnSlot][1],
                                 p0_lo, p0_hi, p1_lo, p1_hi);
          const bf16x4 a0 = __builtin_bit_cast(bf16x4, a_lo);
          const bf16x4 a1 = __builtin_bit_cast(bf16x4, a_hi);
          acc0 = mmac_bf16_16x16x16(a0, __builtin_bit_cast(bf16x4, p0_lo), acc0);
          acc0 = mmac_bf16_16x16x16(a0, __builtin_bit_cast(bf16x4, p1_lo), acc0);
          acc0 = mmac_bf16_16x16x16(a1, __builtin_bit_cast(bf16x4, p0_hi), acc0);
          acc0 = mmac_bf16_16x16x16(a1, __builtin_bit_cast(bf16x4, p1_hi), acc0);
        }
        const bf16x4 a_lo4 = __builtin_bit_cast(bf16x4, a_lo);
        const bf16x4 a_hi4 = __builtin_bit_cast(bf16x4, a_hi);
        u32x2 p2_lo;
        u32x2 p2_hi;
        ready_vm_fn1<kP2Wait>(fn_raw[kFnSlot][2], p2_lo, p2_hi);
        const BF16P16Pair p2 = {__builtin_bit_cast(bf16x4, p2_lo),
                                __builtin_bit_cast(bf16x4, p2_hi)};
        // 4) 末段：p2 的 VM0 之后先发晚写回，再补完 tile1 的两次 MMA。
        if constexpr (Q == 3)
        {
          if (tile.producer_valid)
          {
            buf_store_x4(zval[0], nres_rsrc, res_soff + 0u * route_bytes, res_voff);
            buf_store_x4(zval[1], nres_rsrc, res_soff + 1u * route_bytes, res_voff);
            buf_store_x4(zval[2], nres_rsrc, res_soff + 2u * route_bytes, res_voff);
            buf_store_x4(zval[3], nres_rsrc, res_soff + 3u * route_bytes, res_voff);
            if constexpr (kShiftedMode) buf_store_x4(uval, u_rsrc, x_soff, x_voff);
          }
          // 平方和：每个有效 token 只由 token 组首 lane 用一条 dwordx2 发布。
          if (last_frame && (tile.lane & 15) == 0 && tile.producer_valid)
          {
            float *slot = p.partial +
                          (static_cast<int64_t>(tile.m_base + tile.producer_row) * p.num_slots + split) *
                              kSlotsPerToken;
            gst_sq_x2(slot + kSqRSlot, sqr, squ);
          }
        }
        acc1 = mmac_bf16_16x16x16(a_lo4, p2.half0, acc1);
        acc1 = mmac_bf16_16x16x16(a_hi4, p2.half1, acc1);
        // 完整块在 Q0 释放 F0 的槽位后装入 F3。尾块补充自己的两个槽位。
        if constexpr (Q < 2)
        {
          if constexpr (!kFullBlock)
            fn_load_burst(fn_raw[kBank][0], fn_raw[kBank][1], fn_raw[kBank][2],
                          static_cast<unsigned>(Q + 2) * kFnQ1);
          else if constexpr (Q == 0)
            fn_load_burst(fn_raw[0][0], fn_raw[0][1], fn_raw[0][2], 3u * kFnQ1);
          ds_read_b64_asm(za_addr(Q + 2, 0), a_raw[kBank][0]);
          ds_read_b64_asm(za_addr(Q + 2, 1), a_raw[kBank][1]);
        }
      };
      do_q(std::integral_constant<int, 0>{});
      do_q(std::integral_constant<int, 1>{});
      do_q(std::integral_constant<int, 2>{});
      do_q(std::integral_constant<int, 3>{});
      // Q3 已等待本帧最后一条 VM 读取。
      // 余下的写入面向全局内存。进入下一帧前只需保证 LDS 可安全复用。
      // CTA 退出前仍需等待所有 VM 操作完成。
      if (!last_frame)
        sync_lgkm0_pinned();
    }
    const unsigned acc_wr0 = wave_lds +
                             kM16AccOffset + static_cast<unsigned>(tile.lane) * 16u;
    const unsigned acc_wr1 = mix_wave_lds +
                             static_cast<unsigned>(tile.lane) * 16u;
    const unsigned acc_rd_off = static_cast<unsigned>(tile.lane * 4 + tile.wave) * 4u;

    publish_m16_partial<kFullBlock, false>(p, arena_lds, acc_wr0, acc_wr1, acc_rd_off,
                                              acc0, acc1, tile.m_base, tile.mma_row, tile.valid_rows,
                                              split, tile.wave, tile.column);
  }

  void launch_gfx936_multi_frame(const MainParams &main, dim3 grid, hipStream_t stream,
                                 bool shifted, bool full_tokens)
  {
    if (shifted)
    {
      if (full_tokens)
        mega_mhc_main_m16_kernel<1, true, false, true><<<grid, kNumThreads, 0, stream>>>(main);
      else
        mega_mhc_main_m16_kernel<1, false, false, true><<<grid, kNumThreads, 0, stream>>>(main);
    }
    else if (full_tokens)
      mega_mhc_main_m16_kernel<0, true, false, true><<<grid, kNumThreads, 0, stream>>>(main);
    else
      mega_mhc_main_m16_kernel<0, false, false, true><<<grid, kNumThreads, 0, stream>>>(main);
  }
}  // namespace deepgemm::mega_mhc
