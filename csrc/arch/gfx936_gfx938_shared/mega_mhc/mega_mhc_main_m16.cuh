// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// mega_mhc 的 M16/H128 main kernel：16 token × 128 列的 tile。
#pragma once

#include <type_traits>

#include "mega_mhc_common.cuh"
#include "mega_mhc_intrinsics.cuh"
#include "mega_mhc_m16_intrinsics.cuh"
#include "mega_mhc_math.cuh"

namespace deepgemm::mega_mhc
{
  // ---------------------------------------------------------------------------
  // 主核：M16/H128。
  // ---------------------------------------------------------------------------
  // 几何：一个 CTA 负责 16 个 token（一个原生 MMA M16）× 128 个 hidden 列；
  //       split 数 = H/128，每个 CTA 处理其中一列 frame。
  // 所有权（w = threadIdx.x/64、l = threadIdx.x%64）：
  //   * 生产 / RX：wave w 负责 token 4w..4w+3；l 的 token = 4w + l/16、
  //     hidden = 8*(l%16)..+7。一条 dwordx4 直写搬 4 token × 128 列 = 1024 B。
  //   * 投影 MMA：wave w 只算 route w 对全部 16 行的贡献；row = l%16、
  //     K16 片内起点 = 4*(l/16)。
  //   * partial 发布：C 的分量组 e = w、行 = l%16。
  // 每个等待的立即数由同 wave、同域的请求前缀推导，来源写在门旁边。
  //
  // kGrouped 选择 CTA 编号，并据此固定 Fn 回填、Z/U 写回与 ACC 收尾读的排布：
  //   true ：grid (8, M, S/8)，m_block = blockIdx.y、split = 8*blockIdx.z + blockIdx.x。
  //          下一段 Fn 的 p0/p1 在第四条 MMAC 之后回填、p2 在第六条之后回填；
  //          Z0/Z1 与 Z2/Z3 分列第五、第六条 MMAC 两侧；ACC 收尾读把常量偏移折进立即数。
  //   false：grid (M, S, 1)，m_block = blockIdx.x、split = blockIdx.y；下一段 Fn 在
  //          第六条 MMAC 之后一次回填；四条 Z（与 shifted 的 U）都在末两次 MMAC 之前
  //          写出；ACC 收尾读按 wave/tile 现算八条地址。S 不能八分组时走这一支。
  // 两支只改逻辑任务编号与上述排布，partial 仍按逻辑 split 写 slot。
  //
  // 入口：满块（两种 grid 共用）先把整块 comb/post/pre 收到 arena 的 mix scratch 前
  //   1536 B —— comb 由 wave 0 的 64 lane 搬 1024 B、post 由 wave 1 的 16 lane 搬 256 B、
  //   shifted 的 pre 同形状由 wave 2 搬 —— 各 wave 再发自己的 X/R0，退出 lane 掩码后
  //   只等 VM2（交出本 wave 的系数直写、留 X/R0 在飞）并做一次 CTA 会合；会合后先读
  //   共享的 C0/post、再发 R1，五读块用同一条 asm 的 vmcnt(1) 交出私有 X/R0、只留 R1，
  //   随后在 LGKM3 之前发 R2/R3 直写。尾块仍走逐 wave 私有系数（comb/post/pre 各一份）
  //   与原 VM1 门。
  // 消费阶梯（normal 满块八分组，kStagedRx）：VM2 → DS R1 → F0.p0/p1（F0-late）→
  //   LGKM0 交出 R1 与三路 comb 余项 → 16 条 packed FMA 算 a1 → VM3 → DS R2 → a2 →
  //   VM2 → DS R3 → 按 route 消费 R3 并继续发 F0.p2/F1.p0p1/F1.p2。
  //   F0 的 p2 仍留在 route 0 之后，其他满块保留既有的后批四读与 F0/F1 原位。
  // q0（kStagedRx）：两个等待门与四条 MMAC 收进同一个 asm，直接吃 A/Fn 的 raw 半片。
  // 平方和（满块八分组，kSqDpp）：前两级 DPP 在 Z 写之前出 quad 小计；Z 发布与 F2、四条
  //   A0/A1 读之后再做 row_shr:4/8 两级，归一化到 16-lane 组的 lane 15（shifted 的 R 在
  //   lane 14、U 在 lane 15），不占 LGKM 也不新增 SQ 等待。
  // Fn 满块槽位：0=F0（q0 第 6 条 MMAC 之后改存 F3）、1=F1、2=F2（Z 发布后装载）；
  //   尾块只有 0/1 两槽，按既有布局回填。Fn 合计 12 笔，F2 与 F3 各出现一次。
  struct M16TokenTile
  {
    int m_base, wave, lane, mma_row, column, h0;
    int valid_rows, producer_row;
    bool producer_valid, wave_produces;
  };

  template <bool kFullBlock>
  __device__ __forceinline__ M16TokenTile m16_token_tile(const MainParams &p, int m_block)
  {
    const int m_base = m_block * kBlockM16;
    const int lane = threadIdx.x & 63;
    const int wave = threadIdx.x >> 6;
    const int column = lane >> 4;
    const int producer_row = 4 * wave + column;
    const int valid_rows = kFullBlock ? kBlockM16 : min(kBlockM16, p.num_tokens - m_base);
    return {m_base, wave, lane, lane & 15, column, 8 * (lane & 15), valid_rows, producer_row,
            kFullBlock || producer_row < valid_rows, kFullBlock || 4 * wave < valid_rows};
  }

  struct M16InputBuffers
  {
    BufRsrc residual, x, fn, comb, post, pre;
  };

  template <bool kShifted>
  __device__ __forceinline__ M16InputBuffers m16_input_buffers(const MainParams &p, int m_base)
  {
    const int64_t token = m_base;
    return {
        make_buffer_rsrc(p.residual + token * kNumRoutes * p.hidden),
        make_buffer_rsrc(p.x + token * p.hidden),
        make_buffer_rsrc(p.fn_packed),
        make_buffer_rsrc(p.comb_mix + token * kNumRoutes * kNumRoutes),
        make_buffer_rsrc(p.post_mix + token * kNumRoutes),
        make_buffer_rsrc((kShifted ? p.prev_mix : p.post_mix) + token * kNumRoutes),
    };
  }

  template <int kShifted, bool kFullBlock, bool kGrouped>
  __device__ __forceinline__ void run_m16_single_frame(
      const MainParams &p, uint8_t (&arena)[kM16ArenaBytes], int cta_m_block, int cta_split)
  {
    constexpr int kGateFnP01 = 4;
    constexpr int kGateFnP2 = 3;
    constexpr int kGateA = 2;
    constexpr int kGateEntry7 = 3;
    constexpr int kGateEntryVM2 = 2;
    constexpr bool kShiftedMode = (kShifted != 0);
    // 满块（normal/shifted、G8 与线性）共用一份整块 comb/post/pre；真尾块仍逐 wave 私有。
    constexpr bool kSharedEntry = kFullBlock;
    // normal 满块八分组另把 R1/R2/R3 的消费拆成分段：F0.p0/p1 移到 R1 的 DS 等待窗口内。
    constexpr bool kStagedRx = kSharedEntry && !kShiftedMode && kGrouped;
    // 平方和归约的 DPP 版本只覆盖满块 + 八分组（normal 与 shifted）；尾块与线性 grid 走原路径。
    constexpr bool kSqDpp = kFullBlock && kGrouped;
    const int split = cta_split;
    const int hidden = p.hidden;
    const M16TokenTile tile = m16_token_tile<kFullBlock>(p, cta_m_block);
    const M16InputBuffers inputs = m16_input_buffers<kShiftedMode>(p, tile.m_base);

    const int h_begin = split * kFrameM16;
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
    const unsigned arena_lds = static_cast<unsigned>(reinterpret_cast<uint64_t>(&arena[0]));
    const unsigned wave_lds = arena_lds + static_cast<unsigned>(tile.wave) * kM16WaveBytes;
    const int z_prod_phase = z_swz_row_phase(tile.producer_row);
    // Z 写侧：本 lane 那一行在 wave 块内的基址
    const unsigned z_row_rel = static_cast<unsigned>(tile.column) * kM16TokenBytes;
    const int z_wr0 = 2 * (tile.h0 ^ z_prod_phase);
    const int z_wr1 = 2 * ((tile.h0 + 4) ^ z_prod_phase);

    // SQ gather 的地址（byte）已由 row-shift DPP 取代，不再需要。

    // ---- 入口：生产 wave 发五条 RX 直写 + 两/三条 mix 直写 ---------------------
    // comb：lane0..15，每 lane 一个 token 的 float4 片（token = 4w + l/4、片 = l%4）
    const bool comb_lane =
        (tile.lane < 16) && (kFullBlock || (4 * tile.wave + (tile.lane >> 2)) < tile.valid_rows);
    // post/pre：lane0..3，每 lane 一个 token 的整组
    const bool pp_lane = (tile.lane < 4) && (kFullBlock || (4 * tile.wave + tile.lane) < tile.valid_rows);
    const unsigned mix_wave_lds = arena_lds + kM16MixBase +
                                  static_cast<unsigned>(tile.wave) * kM16MixWaveBytes;

    // Fn 槽位：完整块 0=F0（q0 第 6 条 MMAC 之后改存 F3）、1=F1、2=Z 放行后装载的 F2；
    // 尾块只有 0/1 两槽，沿用既有布局的 Fn 回填序。
    u32x4 fn_raw[kFullBlock ? 3 : 2][3];
    u32x4 zval[kNumRoutes];
    u32x4 uval;
    float sqr = 0.0f;
    float squ = 0.0f;
    // 入口 relay 交出的 arena 基址，以及由它派生的两块基址
    unsigned head = arena_lds;
    unsigned wave_block = wave_lds;
    unsigned mix_base = mix_wave_lds;

    // ===== 入口：共享系数 → 私有 X/R0 → 五读 → R2/R3 → 分段消费 =================
    // 满块请求序（shared）：[comb] [post] [pre] → X → R0 → VM2 → CTA 会合 → C0、post →
    //         R1 → VM1+五读（X、R0、C1..C3）→ R2 → R3 → LGKM3。
    // 真尾块请求序（私有）：X → R0 → comb → post → R1 → VM1 → 七读 → R2 → R3 → LGKM3。
    constexpr unsigned kFnQ1 = static_cast<unsigned>(kPackedFnChunkBytes);
    // 共享系数的落点：arena 的 mix scratch 前 1536 B（comb 1024 B、post 256 B、pre 256 B）。
    const unsigned shared_mix = arena_lds + static_cast<unsigned>(kM16MixBase);
    const int lane16i = tile.lane * 16;
    const unsigned cbase_s = shared_mix + static_cast<unsigned>(64 * tile.producer_row);
    const unsigned post_s = shared_mix + 1024u + static_cast<unsigned>(16 * tile.producer_row);
    const unsigned pre_s = shared_mix + 1280u + static_cast<unsigned>(16 * tile.producer_row);
    const unsigned lane16 = static_cast<unsigned>(tile.lane) * 16u;
    // 五条入口读的地址在 R1 直写返回窗口内按已知基址算出（head == arena_lds）。
    const unsigned pre5_x = wave_lds + 4u * kM16StreamBytes + lane16;
    const unsigned pre5_r0 = wave_lds + 0u * kM16StreamBytes + lane16;

    // ---- 首批：共享整块系数、本 wave 的 X/R0、（shared）VM2 + 会合、（私有）X/R0/comb/post/R1
    if (tile.wave_produces)
    {
      if constexpr (kSharedEntry)
      {
        // 整块系数：comb 由 wave 0 的 64 lane 搬 1024 B，post 由 wave 1 的 16 lane 搬 256 B，
        // shifted 的 pre 同形状由 wave 2 搬。描述符已含 m_base，soffset 取 0。
        if (tile.wave == 0)
          buf_load_lds_x4(inputs.comb, 0u, lane16i, shared_mix);
        if (tile.wave == 1 && tile.lane < 16)
          buf_load_lds_x4(inputs.post, 0u, lane16i, shared_mix + 1024u);
        if constexpr (kShiftedMode)
        {
          if (tile.wave == 2 && tile.lane < 16)
            buf_load_lds_x4(inputs.pre, 0u, lane16i, shared_mix + 1280u);
        }
        if (tile.producer_valid)
        {
          buf_load_lds_x4(inputs.x, x_soff, x_voff, wave_lds + 4u * kM16StreamBytes);
          buf_load_lds_x4(inputs.residual, res_soff, res_voff, wave_lds);
        }
      }
      else
      {
        if (tile.producer_valid)
        {
          buf_load_lds_x4(inputs.x, x_soff, x_voff, wave_lds + 4u * kM16StreamBytes);
          buf_load_lds_x4(inputs.residual, res_soff, res_voff, wave_lds);
        }
        if (comb_lane)
          buf_load_lds_x4(inputs.comb, static_cast<unsigned>(tile.wave) * 256u,
                          (tile.lane >> 2) * 64 + (tile.lane & 3) * 16, mix_wave_lds);
        if (pp_lane)
          buf_load_lds_x4(inputs.post, static_cast<unsigned>(tile.wave) * 64u, tile.lane * 16,
                          mix_wave_lds + 256u);
        if (tile.producer_valid)
          buf_load_lds_x4(inputs.residual, res_soff + route_bytes, res_voff,
                          wave_lds + 1u * kM16StreamBytes);
      }
    }

    // 系数与 X/R0 的 raw 输出：shared 路径由五读块与共享两读交出，私有路径由七读块交出。
    u32x4 rX = u32x4{0, 0, 0, 0};
    u32x4 rR0 = u32x4{0, 0, 0, 0};
    u32x4 rC0 = u32x4{0, 0, 0, 0};
    u32x4 rP = u32x4{0, 0, 0, 0};
    u32x4 rC1 = u32x4{0, 0, 0, 0};
    u32x4 rC2 = u32x4{0, 0, 0, 0};
    u32x4 rC3 = u32x4{0, 0, 0, 0};

    // ---- 入口门：shared 先 VM2 交出本 wave 的整块直写、再全 CTA 会合；私有仍 VM1 -------
    head = tile.wave_produces ? wait_vm_ready_bank<kSharedEntry ? 2 : 1>(arena_lds) : arena_lds;
    wave_block = head + static_cast<unsigned>(tile.wave) * kM16WaveBytes;
    mix_base = head + kM16MixBase + static_cast<unsigned>(tile.wave) * kM16MixWaveBytes;
    if constexpr (kSharedEntry)
    {
      sync_only_pinned();
      // 会合后先读共享系数，再发本 wave 的 R1；五读块内的 VM1 保护私有 X/R0、允许 R1 在飞。
      if (tile.wave_produces)
        issue_ds_b128_2(cbase_s, post_s, rC0, rP);
      if (tile.producer_valid)
        buf_load_lds_x4(inputs.residual, res_soff + route_bytes, res_voff,
                        wave_lds + 1u * kM16StreamBytes);
    }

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
    // 满块的 shifted pre 读共享槽；真尾块仍读本 wave 私有槽。
    const unsigned pre_lds =
        kSharedEntry ? pre_s : (mix_base + 320u + static_cast<unsigned>(tile.column) * 16u);
    const unsigned rx_x = wave_block + 4u * kM16StreamBytes + lane16;
    const unsigned rx_r0 = wave_block + 0u * kM16StreamBytes + lane16;
    const unsigned rx_r1 = wave_block + 1u * kM16StreamBytes + lane16;
    const unsigned rx_r2 = wave_block + 2u * kM16StreamBytes + lane16;
    const unsigned rx_r3 = wave_block + 3u * kM16StreamBytes + lane16;
    if (tile.wave_produces)
    {
      if constexpr (kSharedEntry)
      {
        // 共享满块：五条 LGKM 读（X、R0、C1..C3），VM1 门与首条读同块；C0/post 已在会合后发出。
        wait_vm1_five_b128(pre5_x, pre5_r0, cbase_s + 16u, cbase_s + 32u, cbase_s + 48u, rX,
                           rR0, rC1, rC2, rC3);
        // 满块：R2/R3 的直写落在五读之后、LGKM3 之前，只占 VM。
        if constexpr (kFullBlock)
        {
          buf_load_lds_x4(inputs.residual, res_soff + 2u * route_bytes, res_voff,
                          wave_lds + 2u * kM16StreamBytes);
          buf_load_lds_x4(inputs.residual, res_soff + 3u * route_bytes, res_voff,
                          wave_lds + 3u * kM16StreamBytes);
        }
        u32x2 h0a, h0b, h1a, h1b, h2a, h2b, h3a, h3b;
        ready_lgkm_four_of_seven<kGateEntry7>(rC0, rP, rX, rR0, h0a, h0b, h1a, h1b, h2a, h2b,
                                             h3a, h3b);
        dc0 = u32x4{h0a[0], h0a[1], h0b[0], h0b[1]};
        dpost = u32x4{h1a[0], h1a[1], h1b[0], h1b[1]};
        dX = u32x4{h2a[0], h2a[1], h2b[0], h2b[1]};
        dR0 = u32x4{h3a[0], h3a[1], h3b[0], h3b[1]};
      }
      else
      {
        issue_ds_b128_7(rx_x, rx_r0, cbase, post_lds, cbase + 16u, cbase + 32u, cbase + 48u,
                        rX, rR0, rC0, rP, rC1, rC2, rC3);
        // 满块：R2/R3 的直写挪到首批七读之后，落在 LGKM3 的等待窗口里（VM 域，不占 LGKM）。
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
      }
      dc1 = rC1;  // 三条 comb 保持 raw，由后段的 lgkmcnt(0) 标记就绪
      dc2 = rC2;
      dc3 = rC3;
    }

    // ---- 首段：route 0..3 依次算；中间夹 R2/R3/[pre] 直写与 F0.p0/p1 ----------
    // 首段（post*X + comb0*R0）的 route 累加初值；后段在此基础上继续累加 R1..R3。
    float mix0[kNumRoutes][8];
    f32x2 mix0p[kNumRoutes][4];  // kStagedRx：a1 的按对形式（相邻两个 hidden 一个 f32x2）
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
    if constexpr (kShiftedMode && !kSharedEntry)
    {
      if (pp_lane)
        buf_load_lds_x4(inputs.pre, static_cast<unsigned>(tile.wave) * 64u, tile.lane * 16,
                        mix_wave_lds + 320u);
    }
    // kStagedRx 把 F0.p0/p1 挪到 R1 的 DS 等待窗口内（见下面的衔接门）；其余路径留在原位。
    if constexpr (!kStagedRx)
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

    // ---- 衔接门：共享满块一条 vmcnt(2) 只留 F0.p0/p1；kStagedRx 把它拆成
    //      vmcnt(2)→DS R1 →（F0-late）→ vmcnt(3)→DS R2 → vmcnt(2)→DS R3 -------------
    u32x4 dR1 = u32x4{0, 0, 0, 0};
    u32x4 dR2 = u32x4{0, 0, 0, 0};
    u32x4 dR3 = u32x4{0, 0, 0, 0};
    u32x4 dPre = u32x4{0, 0, 0, 0};
    if (tile.wave_produces)
    {
      u32x4 sR1;
      u32x4 sR2;
      u32x4 sR3;
      u32x4 sP;
      if constexpr (kStagedRx)
      {
        // 第一门：VM2 交出 R1，只留 R2/R3；F0.p0/p1 在 DS R1 之后发，门前无 F0 请求。
        const unsigned r1_head = wait_vm_ready_bank<2>(arena_lds);
        const unsigned r1_block = r1_head + static_cast<unsigned>(tile.wave) * kM16WaveBytes;
        issue_ds_b128_1(r1_block + 1u * kM16StreamBytes + lane16, sR1);
        fn_load_half01(fn_raw[0][0], fn_raw[0][1], 0u);
#pragma unroll
        for (int j = 0; j < kNumRoutes; ++j)
#pragma unroll
          for (int k = 0; k < 4; ++k) mix0p[j][k] = f32x2{mix0[j][2 * k], mix0[j][2 * k + 1]};
        // 早 LGKM 交接：结清 C1/C2/C3 余项与 DS R1，交出 R1 与三路系数。
        u32x2 r1lo, r1hi, c1lo, c1hi, c2lo, c2hi, c3lo, c3hi;
        ready_lgkm4_m16(sR1, dc1, dc2, dc3, r1lo, r1hi, c1lo, c1hi, c2lo, c2hi, c3lo, c3hi);
        dR1 = u32x4{r1lo[0], r1lo[1], r1hi[0], r1hi[1]};
        dc1 = u32x4{c1lo[0], c1lo[1], c1hi[0], c1hi[1]};
        dc2 = u32x4{c2lo[0], c2lo[1], c2hi[0], c2hi[1]};
        dc3 = u32x4{c3lo[0], c3lo[1], c3hi[0], c3hi[1]};
        {
          F32x4Parts kc1e;
          kc1e.v = __builtin_bit_cast(fp32x4, dc1);
          const bf16x8 r1ev = __builtin_bit_cast(bf16x8, dR1);
          f32x2 r1pair[4];
#pragma unroll
          for (int k = 0; k < 4; ++k)
            r1pair[k] =
                f32x2{bf16_bits_to_f32(r1ev[2 * k]), bf16_bits_to_f32(r1ev[2 * k + 1])};
          // a1 = C1*R1 + a0：route 0/1 的 8 条 packed FMA
#pragma unroll
          for (int j = 0; j < 2; ++j)
          {
            const f32x2 cj{kc1e.f[j], kc1e.f[j]};
            mix_r1_route_m16(cj, r1pair[0], r1pair[1], r1pair[2], r1pair[3], mix0p[j][0],
                             mix0p[j][1], mix0p[j][2], mix0p[j][3], mix0p[j][0], mix0p[j][1],
                             mix0p[j][2], mix0p[j][3]);
          }
        }
        // 第二门：VM3 交出 R2，留 R3 与 F0.p0/p1。
        const unsigned r2_head = wait_vm_ready_bank<3>(arena_lds);
        const unsigned r2_block = r2_head + static_cast<unsigned>(tile.wave) * kM16WaveBytes;
        issue_ds_b128_1(r2_block + 2u * kM16StreamBytes + lane16, sR2);
        {
          F32x4Parts kc1g;
          kc1g.v = __builtin_bit_cast(fp32x4, dc1);
          const bf16x8 r1gv = __builtin_bit_cast(bf16x8, dR1);
          f32x2 r1gp[4];
#pragma unroll
          for (int k = 0; k < 4; ++k)
            r1gp[k] =
                f32x2{bf16_bits_to_f32(r1gv[2 * k]), bf16_bits_to_f32(r1gv[2 * k + 1])};
#pragma unroll
          for (int j = 2; j < kNumRoutes; ++j)
          {
            const f32x2 cj{kc1g.f[j], kc1g.f[j]};
            mix_r1_route_m16(cj, r1gp[0], r1gp[1], r1gp[2], r1gp[3], mix0p[j][0], mix0p[j][1],
                             mix0p[j][2], mix0p[j][3], mix0p[j][0], mix0p[j][1], mix0p[j][2],
                             mix0p[j][3]);
          }
        }
        // R2 只有一个真实 b128 读，只交出两个实际使用的半片。
        u32x2 r2lo, r2hi;
        ready_lgkm_b128_m16(sR2, r2lo, r2hi);
        dR2 = u32x4{r2lo[0], r2lo[1], r2hi[0], r2hi[1]};
        {
          F32x4Parts kc2e;
          kc2e.v = __builtin_bit_cast(fp32x4, dc2);
          const bf16x8 r2ev = __builtin_bit_cast(bf16x8, dR2);
          f32x2 r2pair[4];
#pragma unroll
          for (int k = 0; k < 4; ++k)
            r2pair[k] =
                f32x2{bf16_bits_to_f32(r2ev[2 * k]), bf16_bits_to_f32(r2ev[2 * k + 1])};
#pragma unroll
          for (int j = 0; j < 2; ++j)
          {
            const f32x2 cj{kc2e.f[j], kc2e.f[j]};
            mix_r1_route_m16(cj, r2pair[0], r2pair[1], r2pair[2], r2pair[3], mix0p[j][0],
                             mix0p[j][1], mix0p[j][2], mix0p[j][3], mix0p[j][0], mix0p[j][1],
                             mix0p[j][2], mix0p[j][3]);
          }
        }
        // 第三门：VM2 交出 R3，只留 F0.p0/p1（normal 满块没有 pre 真实输入）。
        const unsigned r3_head = wait_vm_ready_bank<2>(arena_lds);
        const unsigned r3_block = r3_head + static_cast<unsigned>(tile.wave) * kM16WaveBytes;
        issue_ds_b128_1(r3_block + 3u * kM16StreamBytes + lane16, sR3);
        {
          F32x4Parts kc2g;
          kc2g.v = __builtin_bit_cast(fp32x4, dc2);
          const bf16x8 r2gv = __builtin_bit_cast(bf16x8, dR2);
          f32x2 r2gp[4];
#pragma unroll
          for (int k = 0; k < 4; ++k)
            r2gp[k] =
                f32x2{bf16_bits_to_f32(r2gv[2 * k]), bf16_bits_to_f32(r2gv[2 * k + 1])};
#pragma unroll
          for (int j = 2; j < kNumRoutes; ++j)
          {
            const f32x2 cj{kc2g.f[j], kc2g.f[j]};
            mix_r1_route_m16(cj, r2gp[0], r2gp[1], r2gp[2], r2gp[3], mix0p[j][0], mix0p[j][1],
                             mix0p[j][2], mix0p[j][3], mix0p[j][0], mix0p[j][1], mix0p[j][2],
                             mix0p[j][3]);
          }
        }
        u32x2 q3a, q3b;
        ready_lgkm_b128_m16(sR3, q3a, q3b);
        dR3 = u32x4{q3a[0], q3a[1], q3b[0], q3b[1]};
      }
      else
      {
        const unsigned head2 =
            tile.wave_produces ? wait_vm_ready_bank<kGateEntryVM2>(arena_lds) : arena_lds;
        const unsigned wave_block2 = head2 + static_cast<unsigned>(tile.wave) * kM16WaveBytes;
        issue_ds_b128_4(wave_block2 + 1u * kM16StreamBytes + lane16,
                        wave_block2 + 2u * kM16StreamBytes + lane16,
                        wave_block2 + 3u * kM16StreamBytes + lane16, pre_lds, sR1, sR2, sR3, sP);
        u32x2 q1a, q1b, q2a, q2b, q3a, q3b, qpa, qpb;
        ready_lgkm0_late_rx<0>(sR1, sR2, sR3, sP, dc1, dc2, dc3, q1a, q1b, q2a, q2b, q3a,
                               q3b, qpa, qpb);
        dR1 = u32x4{q1a[0], q1a[1], q1b[0], q1b[1]};
        dR2 = u32x4{q2a[0], q2a[1], q2b[0], q2b[1]};
        dR3 = u32x4{q3a[0], q3a[1], q3b[0], q3b[1]};
        dPre = u32x4{qpa[0], qpa[1], qpb[0], qpb[1]};
      }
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
      Bf16x8Bits zb[kNumRoutes];
      auto do_route = [&](auto j_tag) {
        constexpr int j = decltype(j_tag)::value;
#pragma unroll
        for (int i = 0; i < 8; ++i)
        {
          float v;
          if constexpr (kStagedRx)
            v = mix0p[j][i >> 1][i & 1];  // a2 已在早门之后算到
          else
            v = mix0[j][i];
          if constexpr (!kStagedRx)
            v = __builtin_fmaf(kc1.f[j], bf16_bits_to_f32(r1v[i]), v);
          if constexpr (!kStagedRx)
            v = __builtin_fmaf(kc2.f[j], bf16_bits_to_f32(r2v[i]), v);
          v = __builtin_fmaf(kc3.f[j], bf16_bits_to_f32(r3v[i]), v);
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

    // ---- 平方和归约：满块八分组用 DPP（XOR1/XOR2 + 一次 gather），其余走原路径 ----
    // DPP 版：两级 DPP 出每个 quad 的小计，一次 ds_bpermute 把四个 quad 代表收进新 quad，
    // 末两级 DPP 在 Z 放行、A0/A1 四读之后消费；gather 只发射不等待，由 Z 发布的
    // lgkmcnt(0) 一并交出，因此这条路径没有独立的 SQ 等待。
    // 原路径：每级一条 shuffle（shifted 每条 lane 两条：先 SQ.R 再 SQ.U），首级使用前
    // LGKM0，shifted 一级的两条之后 LGKM1 交 R、LGKM0 交 U。
    float sq_sub = 0.0f;
    if (tile.wave_produces)
    {
      if (tile.producer_valid)
      {
        if constexpr (kSqDpp)
        {
          // 第一级：相邻 lane。shifted 偶 lane 发 U、奇 lane 发 R，DPP 之后偶 lane 得到
          // R 的 pair 和、奇 lane 得到 U 的 pair 和；normal 直接对 R 做 XOR1。
          float pair;
          if constexpr (kShiftedMode)
          {
            const bool odd = (tile.lane & 1) != 0;
            const float send = odd ? sqr : squ;
            const float peer = dpp_xor1_raw(send);
            const float lhs = odd ? peer : sqr;
            const float rhs = odd ? squ : peer;
            pair = lhs + rhs;
          }
          else
          {
            pair = dpp_sum_xor1(sqr);
          }
          // 第二级：quad 内合两个 pair ⇒ 每个 quad 的规范代表持有小计；小计先以 FP32 保活，
          // 跨 quad 的最后两级由 Z 发布之后的 row-shift DPP 完成。
          sq_sub = dpp_sum_xor2(pair);
        }
        else if constexpr (kShiftedMode)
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

    // ---- Z 的跨 wave 发布：LGKM0 + barrier（完整块把 F2 三笔并进同一 asm 块）-----
    // 八条 Z 写之后没有更年轻的 LGKM 请求；跨 wave 可见性由该等待与 barrier 承担。
    // 完整块的 F2 在 barrier 放行后立刻发射，三项请求的先后由同一个块钉死。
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

    // 满块八分组：Z 发布门与 A0/A1 四读发出后，用两级 row-shift DPP 完成跨 quad 归约，
    // 先覆盖住 A 读的延迟，再进入 q0 的 LDS/Fn 消费门。没有新增 LGKM 访存或独立 SQ 等待。
    if constexpr (kSqDpp)
    {
      if (tile.wave_produces)
      {
        if (tile.producer_valid)
        {
          const float t4 = dpp_row_add<4>(sq_sub);
          sqr = dpp_row_add<8>(t4);
          squ = 0.0f;
        }
      }
    }

    // 写回描述符与 ACC 地址；它们只在本阶段之后使用，放在这里让创建与 A 的等待重叠。
    const BufRsrc nres_rsrc =
        make_buffer_rsrc(p.new_residual + static_cast<int64_t>(tile.m_base) * kNumRoutes * hidden);
    const BufRsrc u_rsrc = make_buffer_rsrc(
        p.u_out != nullptr ? p.u_out + static_cast<int64_t>(tile.m_base) * hidden : nullptr);
    const unsigned acc_wr0 = wave_block + kM16AccOffset + static_cast<unsigned>(tile.lane) * 16u;
    const unsigned acc_wr1 = mix_base + static_cast<unsigned>(tile.lane) * 16u;
    const unsigned acc_rd_off = static_cast<unsigned>(tile.lane * 4 + tile.wave) * 4u;

    // ---- 四段 MMA：q0..q3 编译期展开 -------------------------------------------
    fp32x4 acc0 = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
    fp32x4 acc1 = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};

    auto do_q = [&](auto q_tag) {
      constexpr int Q = decltype(q_tag)::value;
      constexpr int kBank = Q & 1;
      // Fn 槽与门值：完整块 q2 读槽 2（F2）、q3 读槽 0（F3，由 q0 回填写入），其余读 bank；
      // q0/q1 各有三条更年轻的 Fn 请求（F2 在 Z 放行后、F3 在 q0 第 6 条 MMAC 之后）。
      constexpr int kFnBank = (kFullBlock && Q >= 2) ? (Q == 2 ? 2 : 0) : kBank;
      constexpr int kExtraFn = (kFullBlock && Q < 2) ? 3 : 0;
      constexpr bool kSplitRefill = !kFullBlock && kGrouped && Q < 2;
      constexpr int kP01Wait = Q == 3 ? 1 : kGateFnP01 + kExtraFn;
      constexpr int kP2Wait = Q == 3 ? 0 : kGateFnP2 + kExtraFn + (kSplitRefill ? 2 : 0);
      // 1) A：q0..q2 前面还有两个年轻请求（下一段的两条）⇒ LGKM2；q3 是末段 ⇒ LGKM0。
      u32x2 a_lo;
      u32x2 a_hi;
      if constexpr (Q == 0 && kStagedRx)
      {
        // q0 的 4 条 MMAC 直接吃 raw 半片：两个等待门与 MMAC 同一 asm，不生成 relay 搬运。
        mmac_q0_p01_direct<kGateA, kP01Wait>(a_raw[kBank][0], a_raw[kBank][1],
                                            fn_raw[kFnBank][0], fn_raw[kFnBank][1], acc0);
        // 第 5/6 条 MMAC 与 tile1 还要用这两片 A：MMAC 之后再取 raw，不落在等待窗口内。
        a_lo = a_raw[kBank][0];
        a_hi = a_raw[kBank][1];
      }
      else
      {
        if constexpr (Q == 3)
          ready_lgkm_a<0>(a_raw[kBank][0], a_raw[kBank][1], a_lo, a_hi);
        else
          ready_lgkm_a<kGateA>(a_raw[kBank][0], a_raw[kBank][1], a_lo, a_hi);
        // 2) Fn p0/p1：门上立即数是 kP01Wait（满块 q0/q1 各 7、q2 4、q3 1）。
        u32x2 p0_lo;
        u32x2 p0_hi;
        u32x2 p1_lo;
        u32x2 p1_hi;
        ready_vm_fn2<kP01Wait>(fn_raw[kFnBank][0], fn_raw[kFnBank][1], p0_lo, p0_hi, p1_lo,
                               p1_hi);
        const BF16P16Pair p0 = {__builtin_bit_cast(bf16x4, p0_lo),
                                __builtin_bit_cast(bf16x4, p0_hi)};
        const BF16P16Pair p1 = {__builtin_bit_cast(bf16x4, p1_lo),
                                __builtin_bit_cast(bf16x4, p1_hi)};
        const bf16x4 pa_lo4 = __builtin_bit_cast(bf16x4, a_lo);
        const bf16x4 pa_hi4 = __builtin_bit_cast(bf16x4, a_hi);
        acc0 = mmac_bf16_16x16x16(pa_lo4, p0.half0, acc0);
        acc0 = mmac_bf16_16x16x16(pa_lo4, p1.half0, acc0);
        acc0 = mmac_bf16_16x16x16(pa_hi4, p0.half1, acc0);
        acc0 = mmac_bf16_16x16x16(pa_hi4, p1.half1, acc0);
      }
      const bf16x4 a_lo4 = __builtin_bit_cast(bf16x4, a_lo);
      const bf16x4 a_hi4 = __builtin_bit_cast(bf16x4, a_hi);
      // 提前回填（只在八分组尾块）：第四条 MMAC 已消费完本段 p0/p1，当前 bank 的两个
      // p0/p1 槽可以立刻承接下一段的 p0/p1；p2 槽仍持有本段 p2（第五、六条 MMAC 要用）。
      // 满块不再预发 p0/p1：Fn 的槽位寿命改为 F2/F3 两个整组，见下面的回填块。
      if constexpr (kSplitRefill)
      {
        fn_load_half01(fn_raw[kBank][0], fn_raw[kBank][1],
                       static_cast<unsigned>((Q + 2) * kPackedFnChunkBytes));
      }
      // 3) Fn p2：门上立即数是 kP2Wait（满块 q0/q1 各 6、q2 3、q3 0；
      //    八分组尾块的提前 p0/p1 回填再多两条年轻请求 ⇒ 5）。
      u32x2 p2_lo;
      u32x2 p2_hi;
      ready_vm_fn1<kP2Wait>(fn_raw[kFnBank][2], p2_lo, p2_hi);
      const BF16P16Pair p2 = {__builtin_bit_cast(bf16x4, p2_lo),
                              __builtin_bit_cast(bf16x4, p2_hi)};
      // 4) 末段：p2 的 VM0 之后先发晚写回，再补完 tile1 的两次 MMA。
      if constexpr (Q == 3)
      {
        if (tile.producer_valid)
        {
          buf_store_x4(zval[0], nres_rsrc, res_soff + 0u * route_bytes, res_voff);
          buf_store_x4(zval[1], nres_rsrc, res_soff + 1u * route_bytes, res_voff);
          if constexpr (!kGrouped)
          {
            buf_store_x4(zval[2], nres_rsrc, res_soff + 2u * route_bytes, res_voff);
            buf_store_x4(zval[3], nres_rsrc, res_soff + 3u * route_bytes, res_voff);
            if constexpr (kShiftedMode) buf_store_x4(uval, u_rsrc, x_soff, x_voff);
          }
        }
        // 平方和：全 DPP 版由 16-lane 组的 lane 15（normal）与 lane 14/15（shifted 的 R/U）发布；
        // 其余路径仍由组首 lane 用一条 dwordx2 发布 R 与 U。
        if constexpr (kSqDpp)
        {
          const bool sq_prod = kShiftedMode ? ((tile.lane & 15) >= 14) : ((tile.lane & 15) == 15);
          if (sq_prod && tile.producer_valid)
          {
            float *slot = p.partial +
                          (static_cast<int64_t>(tile.m_base + tile.producer_row) * p.num_slots + split) *
                              kSlotsPerToken;
            if constexpr (kShiftedMode)
              // lane&1 选择槽：lane 14 写 R 槽，lane 15 写紧随其后的 U 槽
              gst_sq_dword_masked(slot + kSqRSlot + (tile.lane & 1), sqr,
                                  0xC000C000C000C000ull);
            else
              gst_sq_x2(slot + kSqRSlot, sqr, 0.0f);
          }
        }
        else if ((tile.lane & 15) == 0 && tile.producer_valid)
        {
          float *slot = p.partial +
                        (static_cast<int64_t>(tile.m_base + tile.producer_row) * p.num_slots + split) *
                            kSlotsPerToken;
          gst_sq_x2(slot + kSqRSlot, sqr, squ);
        }
      }
      acc1 = mmac_bf16_16x16x16(a_lo4, p2.half0, acc1);
      // 写回分批（grouped）：第一条 MMAC 之后再放 Z2/Z3，第六条之后再放 shifted 的 U。
      if constexpr (Q == 3 && kGrouped)
      {
        if (tile.producer_valid)
        {
          buf_store_x4(zval[2], nres_rsrc, res_soff + 2u * route_bytes, res_voff);
          buf_store_x4(zval[3], nres_rsrc, res_soff + 3u * route_bytes, res_voff);
        }
      }
      acc1 = mmac_bf16_16x16x16(a_hi4, p2.half1, acc1);
      if constexpr (Q == 3 && kGrouped)
      {
        if constexpr (kShiftedMode)
        {
          if (tile.producer_valid) buf_store_x4(uval, u_rsrc, x_soff, x_voff);
        }
      }
      // 5) 回填：满块在 q0 第 6 条 MMAC 之后发 F3（复用已消费完的槽 0）与 A2；
      //    q1 末尾只补 A3。尾块沿用既有布局的 F2/F3 回填序。
      if constexpr (Q < 2)
      {
        constexpr unsigned kRefill = static_cast<unsigned>(Q + 2) * kFnQ1;
        if constexpr (kFullBlock)
        {
          if constexpr (Q == 0)
            fn_load_burst(fn_raw[0][0], fn_raw[0][1], fn_raw[0][2], 3u * kFnQ1);
        }
        else if constexpr (kGrouped)
        {
          // p0/p1 已在第四条 MMAC 之后发出，这里只补 p2。
          fn_load_p2(fn_raw[kBank][2], kRefill);
        }
        else
        {
          fn_load_burst(fn_raw[kBank][0], fn_raw[kBank][1], fn_raw[kBank][2], kRefill);
        }
        ds_read_b64_asm(za_addr(Q + 2, 0), a_raw[kBank][0]);
        ds_read_b64_asm(za_addr(Q + 2, 1), a_raw[kBank][1]);
      }
    };
    do_q(std::integral_constant<int, 0>{});
    do_q(std::integral_constant<int, 1>{});
    do_q(std::integral_constant<int, 2>{});
    do_q(std::integral_constant<int, 3>{});

    publish_m16_partial<kFullBlock, kGrouped>(p, arena_lds, acc_wr0, acc_wr1, acc_rd_off,
                                              acc0, acc1, tile.m_base, tile.mma_row, tile.valid_rows,
                                              split, tile.wave, tile.column);
  }

  // 仅在多帧编译单元中定义，保持代码对象隔离。
  template <int kShifted, bool kFullBlock>
  __device__ __forceinline__ void run_m16_multi_frame(
      const MainParams &p, uint8_t (&arena)[kM16ArenaBytes], int cta_m_block, int cta_split);

  template <int kShifted, bool kFullTokens, bool kGrouped, bool kMultiFrame = false>
  static __global__ void __launch_bounds__(kNumThreads)
      mega_mhc_main_m16_kernel(const MainParams p)
  {
    static_assert(!kMultiFrame || !kGrouped);
    // 手排 LDS 访问使用固定偏移，要求 arena 从 LDS 地址零开始。
    __shared__ __align__(16) uint8_t arena[kM16ArenaBytes];
    const int m_block = kGrouped ? static_cast<int>(blockIdx.y) : static_cast<int>(blockIdx.x);
    const int split = kGrouped
        ? 8 * static_cast<int>(blockIdx.z) + static_cast<int>(blockIdx.x)
        : static_cast<int>(blockIdx.y);

    auto run = [&](auto full_tag) {
      constexpr bool kFullBlock = decltype(full_tag)::value;
      if constexpr (kMultiFrame)
        run_m16_multi_frame<kShifted, kFullBlock>(p, arena, m_block, split);
      else
        run_m16_single_frame<kShifted, kFullBlock, kGrouped>(p, arena, m_block, split);
    };

    if constexpr (kFullTokens)
      run(std::true_type{});
    else if (m_block < p.num_tokens / kBlockM16)
      run(std::true_type{});
    else
      run(std::false_type{});
  }
}  // namespace deepgemm::mega_mhc
