// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// gfx938 BW1101 的 M16 主核：compact M16 tile、手排 LDS 与分阶段门控。
#pragma once

#include "mega_mhc_intrinsics.cuh"
#include "mega_mhc_math.cuh"

namespace deepgemm::mega_mhc
{
  template <int = 0>
  static __global__ void __launch_bounds__(kNumThreads)
      mega_mhc_main_m16_bw1101_kernel(const MainParams p)
  {
    constexpr bool Compact = true;
    const bool is_shifted = p.prev_mix != nullptr;
    const int hidden = p.hidden;
    // 两个 RX 缓冲放在 Z 之前。下方 LDS 地址以 arena 的零基址计算。
    constexpr int tile_m = Compact ? 16 : kBlockM;
    constexpr int groups = tile_m / 16;
    constexpr int stream_bytes = Compact ? kRxStreamBytes / 2 : kRxStreamBytes;
    constexpr int bank_bytes = stream_bytes * (kNumRoutes + 1);
    constexpr int z_offset = 2 * bank_bytes;
    __shared__ __align__(16) uint8_t arena[z_offset + tile_m * kChunkK * 2];

    const int m_block = blockIdx.x;
    const int split = blockIdx.y;
    const int tid = threadIdx.x;
    const int wave = tid >> 6;
    const int lane = tid & 63;
    const int row = lane & 15;
    const int col = lane >> 4;

    const int m_base = m_block * tile_m;
    const int tokens = min(tile_m, p.num_tokens - m_base);
    const int h_per_split = p.hidden / p.num_splits;
    const int h_begin = split * h_per_split;
    const int chunks = h_per_split / kChunkH;

    // post-mix 的所有权：每个线程负责一个 token 和 4 个连续 hidden 列
    const int own_token = tid / kThreadsPerToken;
    const int own_col = (tid % kThreadsPerToken) * 4;
    const bool own_active = own_token < tokens;

    // ---- wave 均匀项：soffset 侧显式声明均匀性 --------------------------------
    const int wave_u = __builtin_amdgcn_readfirstlane(wave);
    // 本 wave 是否有有效生产 lane。own_token = wave*8 + lane/8 ⇒ 「本 wave 至少有一个
    // 活跃 lane」等价于 wave*kThreadsPerToken < tokens，与 lane 无关（wave 均匀）。
    const bool prod_wave = (wave_u * kThreadsPerToken < tokens);

    // ---- buffer 资源描述符：整块只建一次，常驻 SGPR（每个 4 个 SGPR）------------
    // m_block 的元素偏移并进 64 位基址，32 位 soffset 只承担 wave / chunk 部分。
    const BufRsrc res_rsrc =
        make_buffer_rsrc(p.residual + static_cast<int64_t>(m_base) * kNumRoutes * hidden);
    const BufRsrc nres_rsrc =
        make_buffer_rsrc(p.new_residual + static_cast<int64_t>(m_base) * kNumRoutes * hidden);
    const BufRsrc x_rsrc = make_buffer_rsrc(p.x + static_cast<int64_t>(m_base) * hidden);
    const BufRsrc u_rsrc = make_buffer_rsrc(
        p.u_out != nullptr ? p.u_out + static_cast<int64_t>(m_base) * hidden : nullptr);
    const BufRsrc fn_rsrc = make_buffer_rsrc(p.fn_packed);

    // ---- lane 项（voffset）与 wave 项 -----------------------------------------
    // 本 lane 负责的 token 在 wave 内的序号 u = lane/8；四个连续 bf16 = 8 B。
    const int u_lane = lane >> 3;
    const int v_lane = (lane & 7) * 8;
    const int voff_res = 2 * u_lane * kNumRoutes * hidden + v_lane;
    const int voff_x = 2 * u_lane * hidden + v_lane;
    // P16 Fn：一个 wave 只负责 route = wave；每个 operand 每 lane 16 B。
    constexpr int kP16RouteBytes = kNumRoutes == 1 ? 0 : kPackedFnRouteBytes;
    const int voff_fn = lane * kPackedFnLaneBytes + wave_u * kP16RouteBytes;
    const unsigned soff_res_wave =
        2u * static_cast<unsigned>(wave_u * 8) * static_cast<unsigned>(kNumRoutes * hidden);
    const unsigned soff_x_wave =
        2u * static_cast<unsigned>(wave_u * 8) * static_cast<unsigned>(hidden);

    // 截取首个 LDS 分配的地址以得到字节偏移。
    const unsigned arena_lds = static_cast<unsigned>(reinterpret_cast<uint64_t>(&arena[0]));
    const unsigned z_lds = arena_lds + static_cast<unsigned>(z_offset);
    // RX 缓冲空闲后，可复用其空间存放 ACC 部分和。
    float (*acc_smem)[2][256] = reinterpret_cast<float (*)[2][256]>(&arena[0]);
    // 本 wave 在每个平面里占 512 B（64 lane × 8 B），m0 只含 wave 项。
    const unsigned rx_wave_off = static_cast<unsigned>(wave_u) * kRxWaveBytes;
    // 本 lane 读 RX 的 LDS 地址：平面基址 + wave 切片 + lane*8。
    const unsigned rx_lane_off = static_cast<unsigned>(lane) * 8u;
    const int z_swz_own = z_swz_row_phase(own_token);
    const int z_own_row = own_token * kChunkK;
    // 每个 wave 处理本路 H32 块中的两个 K16 半片。
    constexpr int kTilesPerRoute = kChunkH / kMmacK;
    static_assert(kTilesPerRoute == 2, "P16 每个 route 在 32 列 chunk 内恰有两个 K16 片");
    const unsigned z_swz_a = static_cast<unsigned>(z_swz_row_phase(row));
    const int kt0 = 2 * wave_u;
    const int kt1 = kt0 + 1;
    const unsigned za_m0_lo = z_lds + 2u * static_cast<unsigned>(
                                         row * kChunkK + ((kt0 * kMmacK + col * 4) ^ z_swz_a));
    const unsigned za_m0_hi = z_lds + 2u * static_cast<unsigned>(
                                         row * kChunkK + ((kt1 * kMmacK + col * 4) ^ z_swz_a));
    const unsigned za_m1_lo = za_m0_lo + 2u * static_cast<unsigned>(16 * kChunkK);
    const unsigned za_m1_hi = za_m0_hi + 2u * static_cast<unsigned>(16 * kChunkK);

    // ---- mix 门控：post / pre / comb 一次读入，钉在序言最前段（RX 之前）--------
    // 地址钳位：M 尾块里 own_token 可能 >= tokens，钳到 num_tokens-1 让每条 lane 都读到
    // 合法地址；这些值只在 own_active 分支里被消费。prev_mix 为空时用 post_mix 顶上，
    // 地址同样合法（[T,4]），pre[] 只在 shifted 分支消费。
    float post[kNumRoutes];
    float comb[kNumRoutes][kNumRoutes];
    float pre[kNumRoutes];
    {
      const int mix_token = min(m_base + own_token, p.num_tokens - 1);
      const int64_t token = mix_token;
      const float *post_src = p.post_mix + token * kNumRoutes;
      const float *pre_src =
          (p.prev_mix != nullptr ? p.prev_mix : p.post_mix) + token * kNumRoutes;
      const float *comb_src = p.comb_mix + token * (kNumRoutes * kNumRoutes);
      fp32x4 p4;
      fp32x4 r4;
      fp32x4 c4[kNumRoutes];
      gld_mix(p4, r4, c4, post_src, pre_src, comb_src);
#pragma unroll
      for (int j = 0; j < kNumRoutes; ++j)
      {
        post[j] = p4[j];
        pre[j] = r4[j];
      }
#pragma unroll
      for (int i = 0; i < kNumRoutes; ++i)
#pragma unroll
        for (int j = 0; j < kNumRoutes; ++j)
          comb[i][j] = c4[i][j];
    }

    float sqr_acc = 0.0f;
    float squ_acc = 0.0f;
    // 每个 (M 组, N tile) 一个累加器：同一份 B fragment 喂两个 M 组。
    static_assert(groups == 1 || groups == 2, "手排流水按两个 M16 组展开（M0/M1 各两个 K16 片）");
    fp32x4 acc[groups][2];
#pragma unroll
    for (int m = 0; m < groups; ++m)
    {
      acc[m][0] = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
      acc[m][1] = fp32x4{0.0f, 0.0f, 0.0f, 0.0f};
    }

    // RX 双 bank + 一代预取。
    //
    // 请求序（同 wave，旧 → 新）与等待账本：
    //   序言        RX0×5 → Fn0×3 → RX1×5 → 头部 VM 门
    //   每轮（bulk）RX(c) 已在上一轮末尾就绪 → 五条 DS read（lgkmcnt(0) 交出寄存器）
    //               → Z 写 → S 条 store → 发布 → A 读 → Fn 门 → MMA
    //               → Fn(c+1)×3 → RX(c+2)×5（已释放 bank）→ 尾部 VM 门
    //   Fn 门       p0/p1 vmcnt(6)：年轻 load = p2 + RX(c+1)×5；p2 门 vmcnt(5)
    //   头部门      N≥2 → vmcnt(8)（Fn0 三条 + RX1 五条）；N=1 → vmcnt(3)
    //   尾部门      bulk → vmcnt(8)（Fn(c+1) 三条 + RX(c+2) 五条）；penultimate → vmcnt(3)
    // store 不计入后缀；split > 1 时按保守对照单独计代价。
    const unsigned rx_bank[2] = {arena_lds, arena_lds + static_cast<unsigned>(bank_bytes)};
    // Fn 三组跨越迭代：序言发 Fn(0)，每轮末尾回填 Fn(c+1)。
    u32x4 p0r;
    u32x4 p1r;
    u32x4 p2r;
    {
      const unsigned soff_fn0 =
          static_cast<unsigned>(h_begin >> 5) * static_cast<unsigned>(kPackedFnChunkBytes);
      if (own_active)
      {
        rx_lds_write<stream_bytes>(res_rsrc, x_rsrc, rx_bank[0] + rx_wave_off, soff_res_wave, soff_x_wave,
                     hidden, h_begin, voff_res, voff_x);
      }
      buf_load_fn_p16_burst(p0r, p1r, p2r, fn_rsrc, soff_fn0, voff_fn);
      if (chunks > 1)
      {
        if (own_active)
        {
          rx_lds_write<stream_bytes>(res_rsrc, x_rsrc, rx_bank[1] + rx_wave_off, soff_res_wave, soff_x_wave,
                       hidden, h_begin + kChunkH, voff_res, voff_x);
        }
        // 头部 RX0 的独立 VM 门：年轻 load = Fn0 三条 + RX1 五条
        wait_vmcnt_only<8>();
      }
      else
      {
        // N=1：只有 Fn0 三条年轻
        wait_vmcnt_only<3>();
      }
    }

#pragma unroll
    for (int c = 0; c < chunks; ++c)
    {
      const int h_c = h_begin + c * kChunkH;
      const bool has_next = (c + 1 < chunks);
      const unsigned soff_hc = 2u * static_cast<unsigned>(h_c);

      // ---- 1) 消费已就绪的 RX(c)：五条 DS read，lgkmcnt(0) 交出原输入寄存器 ------
      // 本轮入口不再发 RX/VW 门：ready bank 地址由上一轮末尾（或序言）的头部门交出。
      const unsigned rxa_bank = rx_bank[c & 1] + rx_wave_off + rx_lane_off;
      u32x2 rx[kNumRoutes];
      u32x2 rxx;
      if (!Compact || wave_u < 2)
        read_rx_lds(rxa_bank, rxa_bank + static_cast<unsigned>(stream_bytes),
                  rxa_bank + static_cast<unsigned>(2 * stream_bytes),
                  rxa_bank + static_cast<unsigned>(3 * stream_bytes),
                  rxa_bank + static_cast<unsigned>(4 * stream_bytes), rx[0], rx[1], rx[2],
                  rx[3], rxx);

      // ---- 2) post-mix：Z 的 BF16 RNE、平方和与 U（加法顺序与既有实现逐元素一致）----
      u32x2 zbuf[kNumRoutes];
      u32x2 uval = u32x2{0, 0};
      if (own_active)
      {
        const bf16x4 xv = __builtin_bit_cast(bf16x4, rxx);
        bf16x4 rv[kNumRoutes];
#pragma unroll
        for (int r = 0; r < kNumRoutes; ++r) rv[r] = __builtin_bit_cast(bf16x4, rx[r]);
        Bf16x4Bits zb[kNumRoutes];
#pragma unroll
        for (int j = 0; j < kNumRoutes; ++j)
        {
#pragma unroll
          for (int i = 0; i < 4; ++i)
          {
            float v = post[j] * bf16_bits_to_f32(xv[i]);
#pragma unroll
            for (int r = 0; r < kNumRoutes; ++r)
              v += comb[r][j] * bf16_bits_to_f32(rv[r][i]);
            const uint16_t bits = f32_to_bf16_rne_fast(v);
            zb[j].s[i] = bits;
            const float zr = bf16_bits_to_f32(bits);
            sqr_acc += zr * zr;
          }
          zbuf[j] = __builtin_bit_cast(u32x2, zb[j].v);
        }
        if (is_shifted)
        {
          Bf16x4Bits u;
#pragma unroll
          for (int i = 0; i < 4; ++i)
          {
            float v = 0.0f;
#pragma unroll
            for (int j = 0; j < kNumRoutes; ++j)
              v += pre[j] * bf16_bits_to_f32(zb[j].s[i]);
            const uint16_t bits = f32_to_bf16_rne_fast(v);
            u.s[i] = bits;
            const float ur = bf16_bits_to_f32(bits);
            squ_acc += ur * ur;
          }
          uval = __builtin_bit_cast(u32x2, u.v);
        }
      }
      else
      {
        // 保持 A tile 里补齐的行是零，以免 MMAC 出非有限值（与逐元素写零逐位等价）。
#pragma unroll
        for (int j = 0; j < kNumRoutes; ++j) zbuf[j] = u32x2{0, 0};
      }

      // ---- 4) Z 写 LDS：每 route 一条 ds_write_b64（8 B = 四个 bf16）-----------
      // z_swz 只动列下标的 bit4..6，own_col 是 4 的倍数 ⇒ 四个连续 bf16 在 LDS 里仍连续。
#pragma unroll
      for (int j = 0; j < kNumRoutes; ++j)
      {
        const unsigned z_addr = z_lds + 2u * static_cast<unsigned>(
                                             z_own_row + ((j * kChunkH + own_col) ^ z_swz_own));
        if (!Compact || wave_u < 2) ds_write_b64_asm(z_addr, zbuf[j]);
      }

      // ---- 4) Z 的跨 wave 发布：必要 LGKM 收口 --------------------------------
      // 四条 Z ds_write_b64 之后没有更年轻的真实 LGKM 请求，无法用非零 lgkmcnt(N) 证明
      // 它们已完成 ⇒ 按「Z 写完成发布 = LGKM 必要收口」保留整段收口。
      // 跨 wave 可见性仍只由它与 barrier 承担。
      sync_lgkm0_pinned();

      // ---- 5) A fragment 四条 ds_read_b64：M0 两片 → M1 两片 -------------------
      // packed P16 的 k 分配：wave 负责 route=wave 的两个 K16 片（2*wave、2*wave+1）。
      u32x2 a_m0[2];
      u32x2 a_m1[2];
      ds_read_b64_asm(za_m0_lo, a_m0[0]);
      ds_read_b64_asm(za_m0_hi, a_m0[1]);
      if constexpr (Compact)
        ready_lgkm_a<0>(a_m0[0], a_m0[1], a_m0[0], a_m0[1]);
      else
      {
      ds_read_b64_asm(za_m1_lo, a_m1[0]);
      ds_read_b64_asm(za_m1_hi, a_m1[1]);
      // M0 的两条先就绪：M1 的两条确实更年轻，这是本版唯一能给出非零证明的 LGKM 窗口。
      ready_lgkm_a<2>(a_m0[0], a_m0[1], a_m0[0], a_m0[1]);
      }

      // ---- 6) 步骤 1：就绪 M0 的 A 与 p0，发 A0*p0.half0 -----------------------
      // 保守计数：R = 当前 Fn 之后已真实发出的 RX(c+1) 条数
      // （bulk/penultimate 的生产 wave 为 5，非生产 wave 与 last 为 0）。
      // p0 的年轻 load = 当前 p1、p2，加 R ⇒ 2+R。
      u32x2 p0_lo;
      u32x2 p0_hi;
      if (has_next && prod_wave)
      {
        ready_vm_fn1<7>(p0r, p0_lo, p0_hi);
      }
      else
      {
        ready_vm_fn1<2>(p0r, p0_lo, p0_hi);
      }
      const BF16P16Pair p0 = {__builtin_bit_cast(bf16x4, p0_lo),
                              __builtin_bit_cast(bf16x4, p0_hi)};
      const bf16x4 a0m0 = __builtin_bit_cast(bf16x4, a_m0[0]);
      const bf16x4 a1m0 = __builtin_bit_cast(bf16x4, a_m0[1]);
      acc[0][0] = mmac_bf16_16x16x16(a0m0, p0.half0, acc[0][0]);

      // ---- 7) 就绪 p1（1+R），bulk/penultimate 在此发本轮 Z/U store，再完成 ----
      //      M0 tile0 的其余三次 MMAC（步骤 1 的后半）。
      u32x2 p1_lo;
      u32x2 p1_hi;
      if (has_next && prod_wave)
      {
        ready_vm_fn1<6>(p1r, p1_lo, p1_hi);
      }
      else
      {
        ready_vm_fn1<1>(p1r, p1_lo, p1_hi);
      }
      const BF16P16Pair p1 = {__builtin_bit_cast(bf16x4, p1_lo),
                              __builtin_bit_cast(bf16x4, p1_hi)};
      if (own_active && has_next)
      {
        buf_store_nres_burst(zbuf, nres_rsrc, soff_res_wave, soff_hc, hidden, voff_res);
        if (is_shifted) buf_store_x2(uval, u_rsrc, soff_x_wave + soff_hc, voff_x);
      }
      acc[0][0] = mmac_bf16_16x16x16(a0m0, p1.half0, acc[0][0]);
      acc[0][0] = mmac_bf16_16x16x16(a1m0, p0.half1, acc[0][0]);
      acc[0][0] = mmac_bf16_16x16x16(a1m0, p1.half1, acc[0][0]);

      // ---- 8) 步骤 2：就绪 M1 的 A ⇒ 读后复用会合 ⇒ M1 tile0 四次 MMAC ----
      // 此刻全部当前 Z 读取已经完成，把「读后复用会合」从本轮末尾提前到这里，
      // 后续 MMA 消费寄存器 A，下一轮 Fn/RX 发射都位于该会合之后。
      bf16x4 a0m1, a1m1;
      if constexpr (!Compact)
        ready_lgkm_a<0>(a_m1[0], a_m1[1], a_m1[0], a_m1[1]);
      sync_only_pinned();
      if constexpr (!Compact)
      {
        a0m1 = __builtin_bit_cast(bf16x4, a_m1[0]);
        a1m1 = __builtin_bit_cast(bf16x4, a_m1[1]);
        acc[1][0] = mmac_bf16_16x16x16(a0m1, p0.half0, acc[1][0]);
        acc[1][0] = mmac_bf16_16x16x16(a0m1, p1.half0, acc[1][0]);
        acc[1][0] = mmac_bf16_16x16x16(a1m1, p0.half1, acc[1][0]);
        acc[1][0] = mmac_bf16_16x16x16(a1m1, p1.half1, acc[1][0]);
      }

      // ---- 9) 步骤 3：p0/p1 已结束本轮全部使用 ⇒ 装入下一轮 p0/p1 ---------
      if (has_next)
      {
        const unsigned soff_fn_next =
            static_cast<unsigned>((h_begin >> 5) + c + 1) *
            static_cast<unsigned>(kPackedFnChunkBytes);
        buf_load_fn_half01(p0r, p1r, fn_rsrc, soff_fn_next, voff_fn);
      }

      // ---- 10) 步骤 4/5：就绪 p2（2+R），完成两组 tile1，再装入下一轮 p2 ---
      u32x2 p2_lo;
      u32x2 p2_hi;
      if (has_next && prod_wave)
      {
        ready_vm_fn1<7>(p2r, p2_lo, p2_hi);
      }
      else if (has_next)
      {
        ready_vm_fn1<2>(p2r, p2_lo, p2_hi);
      }
      else
      {
        ready_vm_fn1<0>(p2r, p2_lo, p2_hi); // last：后面没有更年轻的 load
      }
      const BF16P16Pair p2 = {__builtin_bit_cast(bf16x4, p2_lo),
                              __builtin_bit_cast(bf16x4, p2_hi)};
      // last 的当前 Z/U store 放在 p2 就绪之后、剩余 tile1 MMA 之前（本轮末段）：
      // 使最后的 VM 收口先于本轮输出写回。
      if (own_active && !has_next)
      {
        buf_store_nres_burst(zbuf, nres_rsrc, soff_res_wave, soff_hc, hidden, voff_res);
        if (is_shifted) buf_store_x2(uval, u_rsrc, soff_x_wave + soff_hc, voff_x);
      }
      // 投影 16..23：p2 的 N 列里 n<8 是 o=16+n 的 hi、n>=8 是 o=16+n-8 的 lo，
      // 两半落在同一次 MMAC 的不同 N 列上，折叠见发布前的 fold 段。
      acc[0][1] = mmac_bf16_16x16x16(a0m0, p2.half0, acc[0][1]);
      acc[0][1] = mmac_bf16_16x16x16(a1m0, p2.half1, acc[0][1]);
      if constexpr (!Compact)
      {
      acc[1][1] = mmac_bf16_16x16x16(a0m1, p2.half0, acc[1][1]);
      acc[1][1] = mmac_bf16_16x16x16(a1m1, p2.half1, acc[1][1]);
      }

      // ---- 11) 步骤 5/6：装入下一轮 p2，再发 RX(c+2)，最后做尾部门 ---------
      if (has_next)
      {
        const unsigned soff_fn_next_p2 =
            static_cast<unsigned>((h_begin >> 5) + c + 1) *
            static_cast<unsigned>(kPackedFnChunkBytes);
        buf_load_fn_p2(p2r, fn_rsrc, soff_fn_next_p2, voff_fn);
        if (c + 2 < chunks)
        {
          if (own_active)
          {
            rx_lds_write<stream_bytes>(res_rsrc, x_rsrc, rx_bank[c & 1] + rx_wave_off, soff_res_wave,
                         soff_x_wave, hidden, h_begin + (c + 2) * kChunkH, voff_res, voff_x);
          }
          // bulk 尾部：等 RX(c+1)，年轻 load = Fn(c+1)×3 + RX(c+2)×5（保守 VM 8）
          wait_vmcnt_only<8>();
        }
        else
        {
          // penultimate 尾部：只发了 Fn(last)，年轻 load 三条（保守 VM 3）
          wait_vmcnt_only<3>();
        }
      }

      // 注：把「Z 读后复用会合」提前到步骤 8，因此循环末尾不再有 WAR barrier；
      // 下一轮的 Z 写由那次会合保证在所有 A 读之后。
    }

    // ---- P16：tile 1（投影 16..23）的 hi/lo 折叠 -------------------------------
  // p2 把 o=16+n 的 hi 放在 N 列 n<8、lo 放在 n>=8；lane 持有的 4 个 C 分量是
  // {col, 4+col, 8+col, 12+col}，所以 hi 与 lo 恰好同 lane 相差 2 个分量，
  // 折叠是两次寄存器加法，不需要 shuffle / LDS。折叠放在写 acc_smem 之前，
  // 因此「4 个 wave 先各自求和、再按 ((w0+w1)+w2)+w3 合并」的顺序保持不变。
#pragma unroll
  for (int m = 0; m < groups; ++m)
  {
    F32x4Parts t;
    t.v = acc[m][1];
    // 列 8..15 在发布时按 o >= kNumHCOutputs 丢弃，显式写 0 以免被误读成有效值。
    acc[m][1] = fp32x4{t.f[0] + t.f[2], t.f[1] + t.f[3], 0.0f, 0.0f};
  }

  // ---- 发布 partial ----------------------------------------------------------
    // 一个 token 的 kThreadsPerToken(=8) 个 lane 恒在同一个 wave 内
    // （own_token = tid/8、wave = tid/64 ⇒ token 组 t 属于 wave t/8），
    // xor=1/2/4 的 shuffle 不跨组。归约完成后 tid % 8 == 0 的组首 lane 直接写 gmem，
    // 平方和由组首 lane 直接写 global，不经过共享数组中转。
    {
      float sr = sqr_acc;
      float su = squ_acc;
#pragma unroll
      for (int off = 1; off < kThreadsPerToken; off <<= 1)
      {
        sr += __shfl_xor(sr, off, 64);
        su += __shfl_xor(su, off, 64);
      }
      if ((tid % kThreadsPerToken) == 0 && own_active)
      {
        // kSqRSlot/kSqUSlot = 24/25 相邻且 8 B 对齐 ⇒ 一条 dwordx2。
        float *slot = p.partial +
                      (static_cast<int64_t>(m_base + own_token) * p.num_slots + split) *
                          kSlotsPerToken;
        gst_sq_x2(slot + kSqRSlot, sr, su);
      }
    }
    // chunk 循环结束后按 M 组发布累加器：四个 wave 各写自己那一槽 → 一条 barrier →
    // 各 wave 读四槽归约。求和顺序严格固定为 ((w0+w1)+w2)+w3。
    //
    // 这一段的全部 DS 访存为手排，两组投影的 global 写回
    // **集中到最后**：M0 的归约结果留在寄存器 → 同一块 8 KiB 被 M1 覆盖 → 两组一起写。
    // 槽布局沿用既有布局 [wave][tile][256]（wave 步长 2048 B、tile 步长 1024 B、
    // 每 lane 16 B），一槽一条 ds_write_b128；读侧 wave e 负责元素组 e，4 个 source wave
    // 各读一条 ds_read_b32（同一 tile、idx = lane*4 + e）。
    static_assert(kNumHCOutputs == 24 && kNumWaves == 4,
                  "四槽发布按 24 个投影槽、4 个 wave 手排：每 wave 2 组，tile1 只有 e<2 合法");
    {
      const unsigned acc_base = arena_lds; // ACC 接管 RX0 的前 8 KiB
      const unsigned acc_wave = static_cast<unsigned>(wave_u) * 2048u;
      const unsigned acc_lane16 = static_cast<unsigned>(lane) * 16u;
      const int e_grp = wave_u;
      const unsigned acc_idx4 = static_cast<unsigned>(lane * 4 + e_grp) * 4u;
      float proj[groups][2]; // [m][tile]
#pragma unroll
      for (int m = 0; m < groups; ++m)
      {
        F32x4Parts a0;
        F32x4Parts a1;
        a0.v = acc[m][0];
        a1.v = acc[m][1];
        // 各 wave 写自己的两个 fp32x4 槽（各 16 B/lane），写完结账再发布。
        ds_write_b128_asm(acc_base + acc_wave + 0u * 1024u + acc_lane16,
                          __builtin_bit_cast(u32x4, a0.v));
        ds_write_b128_asm(acc_base + acc_wave + 1u * 1024u + acc_lane16,
                          __builtin_bit_cast(u32x4, a1.v));
        drain_lgkm_pinned();
        sync_only_pinned();
        // 归约：8 个 (tile, e) 组，wave e 负责 (tile0, e) 与 (tile1, e)，正好 1/4。
        float v[2][4];
        read_acc8(acc_base + 0u * 2048u + acc_idx4, acc_base + 1u * 2048u + acc_idx4,
                  acc_base + 2u * 2048u + acc_idx4, acc_base + 3u * 2048u + acc_idx4,
                  acc_base + 0u * 2048u + 1024u + acc_idx4,
                  acc_base + 1u * 2048u + 1024u + acc_idx4,
                  acc_base + 2u * 2048u + 1024u + acc_idx4,
                  acc_base + 3u * 2048u + 1024u + acc_idx4, v);
        proj[m][0] = ((v[0][0] + v[0][1]) + v[0][2]) + v[0][3];
        proj[m][1] = ((v[1][0] + v[1][1]) + v[1][2]) + v[1][3];
        // 四槽单缓冲：下一组的写会覆盖刚读过的槽，读完必须先结账再会合。
        drain_lgkm_pinned();
        sync_only_pinned();
      }
      // 最后集中写两组投影 partial，按各自 token / tile 掩码（tile1 只有 wave<2 合法）。
#pragma unroll
      for (int m = 0; m < groups; ++m)
      {
        const int token = m_base + m * 16 + row;
        if (token >= p.num_tokens)
          continue;
        float *dst = p.partial +
                     (static_cast<int64_t>(token) * p.num_slots + split) * kSlotsPerToken +
                     col;
        gst_partial1(dst + e_grp * 4, proj[m][0]);
        if (wave_u < 2)
          gst_partial1(dst + 16 + e_grp * 4, proj[m][1]);
      }
    }

  }
}  // namespace deepgemm::mega_mhc
