// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// KA-W4A8-GEMM-ADBUF: A LDS 双缓冲版的 HIPC 计算体。只由
// gemm_w4a8_channelwise_tile_body 在 A_DBUF=true 时调用，原函数
// gemm_nt_marlin_prefill_w4a8 不变。
//
// MMA、int4 拆包、B 的 N32 寻址、B 的 n_loop 流水与 vmcnt 计数都照抄原函数。
// 只改 A：
//   - A LDS 两块 L[0]、L[1]，每块 WARP_M × 128 B（一个 kloop 的两个 K64 stage）。
//   - kloop j 开头发 G2S(j+2) → L[j%2]，排在本 kloop 的 B 之前。vmcnt 按发出
//     顺序递减，所以 B 的等待计数不用改，等到 B0 时 G2S(j+2) 也已落 LDS。
//   - kloop j 把 L[(j+1)%2] 读进 A_reg[(j+1)%2]。8 条 ds_read_b128 散在
//     MMA 组之间：组 0 后 2 条，组 1–6 后各 1 条，组 7 后不读。
//   - 每个 kloop 只有开头一道 `s_waitcnt vmcnt(0) lgkmcnt(0); s_barrier`：
//       RAW：G2S(j+1) 已落 L[(j+1)%2]，本 kloop 可以读；
//       WAR：上一 kloop 对 L[j%2] 的读已完成，G2S(j+2) 可以覆写。
//   - 每个 kloop 末尾 `s_waitcnt lgkmcnt(0)`。ds_read 是内联 asm，编译器以为
//     输出寄存器当场写好；回边上的 phi 拷贝若在等待之前，会拷到旧值。
//
// 原函数每个 kloop 有 4 道 s_barrier（gemm_core.md §2.4），8 条 ds_read 挤在
// 一处，12 个 wave 同时排 LDS 队列。

#include <cstdint>
#include <type_traits>

#include "gemm_nt_marlin_prefill_w4a8.cuh"

namespace deep_gemm::mega::w4a8::hipc_w4a8 {

template <int I, int END, typename F>
__forceinline__ __device__ void adbuf_static_for(F&& f) {
    if constexpr (I < END) {
        f(std::integral_constant<int, I>{});
        adbuf_static_for<I + 1, END>(f);
    }
}

// BLOCK_N 是 HIP_BLOCK_N（一趟 n_loop 覆盖的列数），与原函数的模板实参相同。
// SIZE_K 是编译期 K；kloop 按 2 展开，A_reg 的缓冲号才是常量。
template <int WARP_NUM, int BLOCK_N, int WARP_M, int WARP_N, int WARP_K,
          int SIZE_K, int N_LOOP_NUM, bool ABC_ORDER, int A_ISSUE_LIMIT,
          typename Element>
__forceinline__ __device__ void gemm_nt_marlin_prefill_w4a8_adbuf(
    const Element* input_ptr,
    const Element* weight_ptr,
    Element* A_lds,
    int max_n_len_offset,
    intx4 C_reg[][(WARP_M / 16) * (WARP_N / 16)],
    int warp_id,
    int size_n,
    const int32_t expert_id,
    const int bidx) {
    static_assert(WARP_K == 64, "BK=64: one K64 stage per half kloop");
    static_assert(WARP_N == 32, "N32 pack: one n_tile per wave");
    static_assert(WARP_M == 64 && N_LOOP_NUM == 4,
                  "read schedule is 8 ds_read over 8 MMA groups (WARP_M=64, N_LOOP=4)");
    static_assert(SIZE_K % 256 == 0, "kloop is unrolled by 2");
    static_assert(A_ISSUE_LIMIT == 0 || A_ISSUE_LIMIT == 4,
                  "4 waves fill 16 rows per m_tile");

    constexpr int MFMA_M = 16;
    constexpr int MFMA_N = 16;
    constexpr int MFMA_K = 32;
    constexpr int STAGE = 2;
    constexpr int M_TILES = WARP_M / MFMA_M;
    constexpr int kStageBytes = WARP_M * WARP_K;
    constexpr int kBufBytes = STAGE * kStageBytes;
    constexpr int k_loop_count = SIZE_K / 128;
    constexpr int size_k = SIZE_K;

    int lane_id = threadIdx.x & 63;
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;
    // 同 KA-W4A8-BM64-SPILL23。
    asm volatile("" : "+v"(lane_id), "+v"(row_id), "+v"(col_id));

    // warp_k_num=1：warp_n_id 就是 warp_id。
    const int warp_n_id = warp_id;
    const int stage_offset_b = (WARP_K / 2) * size_n;

    int g_row_B[WARP_N / 32];
    #pragma unroll
    for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
        const int s_index = (warp_n_id * (WARP_N / 32) + n_tile) * 32 * 32;
        g_row_B[n_tile] = s_index + row_id * 2 * 8 + col_id * 32 * 8;
    }

    // 同 KA-W4A8-FUSED-A-INDEX：A_ISSUE_LIMIT=4 时只有 wave 0–3 发 G2S。
    const int A_index = warp_id % 4;
    const bool a_issuer = (A_ISSUE_LIMIT == 0) || (warp_id < A_ISSUE_LIMIT);
    int g_row_A[M_TILES];
    #pragma unroll
    for (int m_tile = 0; m_tile < M_TILES; m_tile++) {
        const int s_offset = bidx * WARP_M + m_tile * MFMA_M + A_index * 4;
        const int row = std::min(s_offset + col_id, max_n_len_offset - 1);
        g_row_A[m_tile] = (expert_id * max_n_len_offset + row) * size_k + row_id * 4;
    }
    auto g_input = tcp_cache_swizzle_func_b8<128, Element>(input_ptr);

    // 每块 L[b] 的排布与原函数的 A LDS 相同：[stage][m_tile][16 行][64 B]。
    auto issue_a = [&](auto buf_c, int kloop) __attribute__((always_inline)) {
        constexpr int BUF = decltype(buf_c)::value;
        Element* lds = A_lds + BUF * kBufBytes;
        #pragma unroll
        for (int s = 0; s < STAGE; s++) {
            const int k_start = kloop * 128 + s * WARP_K;
            #pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; m_tile++) {
                inline_buffer_load_dword_lds(
                    lds, g_input,
                    (m_tile * 16 * WARP_K + A_index * 4 * WARP_K) / 4 + s * kStageBytes / 4,
                    k_start / 4, g_row_A[m_tile] / 4);
            }
        }
    };

    union_vec_opt<Element, WARP_K / 4> A_reg[2][M_TILES][STAGE];
    const uint32_t a_read_base =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(A_lds)) + row_id * 64 + col_id * 16;
    // 第 R 条读：stage R/4、m_tile R%4，偏移与原函数的 s_index 相同。
    auto read_a = [&](auto buf_c, auto r_c) __attribute__((always_inline)) {
        constexpr int BUF = decltype(buf_c)::value;
        constexpr int R = decltype(r_c)::value;
        constexpr int S = R / M_TILES;
        constexpr int M = R % M_TILES;
        constexpr int OFF = BUF * kBufBytes + S * kStageBytes + M * MFMA_M * 64;
        // 泛型 lambda 里只出现在 asm 操作数中的变量不会被 [&] 隐式捕获，先取到局部。
        auto& dst = A_reg[BUF][M][S].int4_array[0];
        const uint32_t base = a_read_base;
        asm volatile("ds_read_b128 %0, %1 offset:%2"
                     : "=v"(dst)
                     : "v"(base), "i"(OFF));
    };
    auto read_after_group = [&](auto buf_c, auto g_c) __attribute__((always_inline)) {
        constexpr int G = decltype(g_c)::value;
        if constexpr (G == 0) {
            read_a(buf_c, std::integral_constant<int, 0>{});
            read_a(buf_c, std::integral_constant<int, 1>{});
        } else if constexpr (G <= 6) {
            read_a(buf_c, std::integral_constant<int, G + 1>{});
        }
    };

    union_vec_opt<Element, WARP_K / 4> B_reg[WARP_N / MFMA_N][2][STAGE];

    // ---- 序幕：G2S(0) → L[0]、G2S(1) → L[1]；L[0] 落地后读进 A_reg[0]。
    if (a_issuer) {
        issue_a(std::integral_constant<int, 0>{}, 0);
        issue_a(std::integral_constant<int, 1>{}, 1);
    }
    __builtin_amdgcn_sched_barrier(0);
    // 在途的只有 2 × 8 条 G2S，vmcnt(8) 等完 L[0] 那 8 条。不发 G2S 的 wave 直接过。
    asm volatile("s_waitcnt vmcnt(%0)\n\ts_barrier" ::"i"(M_TILES * STAGE) : "memory");
    __builtin_amdgcn_sched_barrier(0);
    adbuf_static_for<0, M_TILES * STAGE>([&](auto r_c) __attribute__((always_inline)) {
        read_a(std::integral_constant<int, 0>{}, r_c);
    });
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);

    auto kloop_body = [&](auto cur_c, int kloop) __attribute__((always_inline)) {
        constexpr int CUR = decltype(cur_c)::value;

        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        if (a_issuer && kloop + 2 < k_loop_count) {
            issue_a(cur_c, kloop + 2);
        }
        __builtin_amdgcn_sched_barrier(0);

        union {
            vec<int, 4> v;
            uint32_t i[4];
        } weight_reg_tmp[WARP_N / 32][2][STAGE];

        const int k_start_b = kloop * (128 / 2) * size_n;
        auto issue_b = [&](auto nl_c) __attribute__((always_inline)) {
            constexpr int NL = decltype(nl_c)::value;
            constexpr int FLAG = NL & 1;
            const Element* cur_weight_ptr = weight_ptr + NL * BLOCK_N * 32;
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int s = 0; s < STAGE; s++) {
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
                    buffer_load_reg_dwordx4_w4a8(cur_weight_ptr,
                                                 weight_reg_tmp[n_tile][FLAG][s].v,
                                                 k_start_b + s * stage_offset_b,
                                                 g_row_B[n_tile]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        };

        // 拆包与 MMA 照抄原函数；A 取 A_reg[CUR]。
        auto unpack_mma = [&](auto nl_c, auto s_c) __attribute__((always_inline)) {
            constexpr int NL = decltype(nl_c)::value;
            constexpr int FLAG = NL & 1;
            constexpr int S = decltype(s_c)::value;
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
                #pragma unroll
                for (int it = 0; it < 2; it++) {
                    uint32_t packed_val[2];
                    #pragma unroll
                    for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
                        packed_val[k_tile] = weight_reg_tmp[n_tile][FLAG][S].i[it * 2 + k_tile];
                    }
                    #pragma unroll
                    for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
                        uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                        uint32_t packed_val_second = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                        B_reg[n_tile * 2 + it][FLAG][S].int2_array[k_tile][0] = *(int*)&packed_val_first;
                        B_reg[n_tile * 2 + it][FLAG][S].int2_array[k_tile][1] = *(int*)&packed_val_second;
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int m_tile = 0; m_tile < M_TILES; m_tile++) {
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
                    #pragma unroll
                    for (int it = 0; it < 2; it++) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++) {
                            auto& acc = C_reg[NL][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it];
                            if constexpr (ABC_ORDER) {
                                acc = mmac<Element>(
                                    *(vec<Element, 8>*)(&A_reg[CUR][m_tile][S].int8t_array[k_tile]),
                                    *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][FLAG][S].int8t_array[k_tile]),
                                    acc);
                            } else {
                                acc = mmac<Element>(
                                    *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][FLAG][S].int8t_array[k_tile]),
                                    *(vec<Element, 8>*)(&A_reg[CUR][m_tile][S].int8t_array[k_tile]),
                                    acc);
                            }
                        }
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            read_after_group(std::integral_constant<int, CUR ^ 1>{},
                             std::integral_constant<int, NL * 2 + S>{});
            __builtin_amdgcn_sched_barrier(0);
        };

        // B 流水与原函数相同：先发 n_loop 的 B，再算 n_loop-1。
        issue_b(std::integral_constant<int, 0>{});
        adbuf_static_for<1, N_LOOP_NUM>([&](auto nl_c) __attribute__((always_inline)) {
            constexpr int NL = decltype(nl_c)::value;
            issue_b(nl_c);
            vmcnt_only_wait(3 * (WARP_N / 32));
            unpack_mma(std::integral_constant<int, NL - 1>{}, std::integral_constant<int, 0>{});
            vmcnt_only_wait(2 * (WARP_N / 32));
            unpack_mma(std::integral_constant<int, NL - 1>{}, std::integral_constant<int, 1>{});
        });
        vmcnt_only_wait(1 * (WARP_N / 32));
        unpack_mma(std::integral_constant<int, N_LOOP_NUM - 1>{}, std::integral_constant<int, 0>{});
        vmcnt_only_wait(0);
        unpack_mma(std::integral_constant<int, N_LOOP_NUM - 1>{}, std::integral_constant<int, 1>{});

        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
    };

    #pragma unroll 1
    for (int kloop = 0; kloop < k_loop_count; kloop += 2) {
        kloop_body(std::integral_constant<int, 0>{}, kloop);
        kloop_body(std::integral_constant<int, 1>{}, kloop + 1);
    }
}

}  // namespace deep_gemm::mega::w4a8::hipc_w4a8
