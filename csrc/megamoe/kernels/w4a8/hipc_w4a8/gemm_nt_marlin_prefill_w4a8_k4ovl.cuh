// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// KA-W4A8-GEMM-K4OVL: 以 K4 为起点。B 的流水不变，不做跨组预取。
// 只改两处：覆写前的 WAR 从组头移到 step 12 末尾；下一组 A 的 G2S 在这道
// WAR 之后发出，由 step 13–15 的 MMA 掩盖。
//
// K4：    … step12 MMA | 发 step15 的 B | step13–15 | WAR | G2S(本组) | RAW | B×6 | step0
// K4OVL： … step12 MMA | 发 step15 的 B | WAR | G2S(下一组) | step13–15 | RAW | B×6 | step0
//
// 首组仍是：发本组 4 个 slot → vmcnt(0); s_barrier → B×6 → step 0。
// 最后一组不做 WAR，也不发 G2S。
// 只支持 k_span % 4 == 0。host TORCH_CHECK，body static_assert。不发越界哑 load。
//
// slot 分配与 K4 相同（PIN=12）：
//   wave 0–3 发 slot 0 和 slot 3，g=16
//   wave 4–7 发 slot 1，g=8
//   wave 8–11 发 slot 2，g=8
// s_barrier 不放进按 team 的分支。vmcnt 立即数按 team 与是否有下一组选择，
// 分支里只有 s_waitcnt。

#include <algorithm>

#include "gemm_nt_marlin_prefill_w4a8_k4buf.cuh"

namespace deep_gemm::mega::w4a8::hipc_w4a8 {

template<bool Is_store_A,
    int A_prefetch_level,
    int B_prefetch_level,
    int WARP_NUM,
    int BLOCK_M,
    int BLOCK_N,
    int BLOCK_K,
    int WARP_M,
    int WARP_N,
    int WARP_K,
    int STAGE,
    int GROUP_N,
    int GROUP_K,
    int SIZE_K,
    typename Element,
    typename ElementAccum = int32_t,
    int N_LOOP_NUM = 4,
    bool ABC_ORDER = false,
    int K_SPLIT = 1,
    int A_ISSUE_LIMIT = 0>
__forceinline__ __device__ void gemm_nt_marlin_prefill_w4a8_k4ovl(
    const Element* input_ptr,
    const Element* weight_ptr,
    Element* A_lds,
    Element* B_lds,
    float* input_scale_ptr,
    float* weight_scale_ptr,
    int max_n_len_offset,
    union_vec_opt<Element,WARP_K/4> A_reg[][STAGE],
    union_vec_opt<Element,WARP_K/4> B_reg[][2][STAGE],
    intx4 C_reg[][(WARP_M/16)*(WARP_N/16)],
    int warp_id,
    int seqlen_A_stride,
    int seqlen_B_stride,
    int scale_A_stride_m,
    int scale_A_stride_k,
    int scale_B_stride_e,
    int scale_B_stride_n,
    int scale_B_stride_k,
    const int32_t expert_id,
    const int bidx,
    int k_group
    ) {
    static_assert(STAGE == 2, "k4ovl copies the STAGE=2 body");
    static_assert(K_SPLIT == 1, "k4ovl groups kloop from k_base");
    static_assert(WARP_NUM == 12, "k4ovl issuers are waves 0-3, 4-7, 8-11");
    static_assert(A_ISSUE_LIMIT == 4, "k4ovl is the PIN=12 four-issuer body");
    static_assert(N_LOOP_NUM == 4, "k4ovl keeps the BN1536 N_LOOP=4 B pipeline");
    static_assert(WARP_M == 64, "k4ovl A buffer is 64 rows");

    constexpr int n_loop_num = N_LOOP_NUM;
    constexpr int kGroup = 4;
    // 一块 = 一个 kloop 的两个 K64 stage。与原函数 A LDS 的字节数相同。
    constexpr int kABufBytes = STAGE * WARP_M * WARP_K;

    const int size_k = (SIZE_K == 0) ? seqlen_A_stride : SIZE_K;
    const int k_loop_all = size_k / 128;
    const int k_span = k_loop_all / K_SPLIT;
    const int k_base = k_group * k_span;
    const int k_loop_count = k_base + k_span;

    int lane_id = threadIdx.x & 63;
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;
    // 同 KA-W4A8-BM64-SPILL23。
    asm volatile("" : "+v"(lane_id), "+v"(row_id), "+v"(col_id));
    constexpr int MFMA_M = 16;
    constexpr int MFMA_N = 16;
    constexpr int MFMA_K = 32;
    constexpr int READ_K = 64;
    constexpr int warp_k_num = BLOCK_K / WARP_K;
    int warp_k_id = warp_id % warp_k_num;
    int warp_n_id = warp_id / warp_k_num;

    const int size_n = scale_B_stride_e;
    const int stage_offset = warp_k_num * WARP_K;
    const int stage_offset_b = warp_k_num * (WARP_K / 2) * size_n;

    int g_row_A[WARP_M / MFMA_M];
    int g_row_B[WARP_N / MFMA_N];

    auto g_input = tcp_cache_swizzle_func_b8<128, Element>(input_ptr);

    #pragma unroll
    for (int n_tile = 0; n_tile < WARP_N / 32; n_tile++) {
        int s_index = (warp_n_id * (WARP_N / 32) + n_tile) * 32 * 32;
        int index = s_index + row_id * 2 * 8 + col_id * 32 * 8;
        g_row_B[n_tile] = index;
    }

    // 同 KA-W4A8-FUSED-A-INDEX。三组 wave 的 warp_id%4 都是 0..3。
    int A_index = warp_id % 4;

    #pragma unroll
    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++) {
        int s_offset = bidx * BLOCK_M + m_tile * MFMA_M + A_index * 4;
        int row = std::min(s_offset + col_id, max_n_len_offset - 1);
        g_row_A[m_tile] = (expert_id * max_n_len_offset + row) * size_k + row_id * 4;
    }

    // slot 3 与 slot 0 共用 wave 0–3。nslot<4 时不会发 slot 3。
    auto issue_slot = [&](int slot, int abs_k) __attribute__((always_inline)) {
        const int team = (slot == 3) ? 0 : slot;
        if (warp_id < team * 4 || warp_id >= team * 4 + 4) {
            return;
        }
        Element* buf = A_lds + slot * kABufBytes;
        int k_off = warp_k_id * WARP_K + abs_k * 128;
        #pragma unroll
        for (int stage = 0; stage < STAGE; ++stage) {
            #pragma unroll
            for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                #pragma unroll
                for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                    inline_buffer_load_dword_lds(
                        buf, g_input,
                        (m_tile * (16) * WARP_K + A_index * 4 * WARP_K) / 4
                            + stage * (WARP_M / 16) * (16) * WARP_K / 4,
                        (k_tile * READ_K + k_off) / 4,
                        (g_row_A[m_tile]) / 4);
                }
            }
            k_off += stage_offset;
        }
    };

    // 满组。k_span % 4 == 0 由 host 与 body 保证，这里不发不满 4 块的组。
    for (int group_k = k_base; group_k < k_loop_count; ) {
        constexpr int nslot = kGroup;
        if (group_k == k_base) {
            for (int slot = 0; slot < nslot; ++slot) {
                issue_slot(slot, group_k + slot);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        // RAW：这一组的 G2S 都已进 LDS，才能 ds_read。非首组的 G2S 在上一组 step 12 之后。
        asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);

        // 一组 16 步全部展开，n_loop 和缓冲号是编译期常数。
        union {
            vec<int, 4> v;
            uint32_t i[4];
        } weight_reg_tmp[WARP_N / 32][3][STAGE];
        if (nslot == 4) {
            k4buf_issue_b<0, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 0, 0, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            k4buf_issue_b<1, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 0, 1, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            k4buf_issue_b<2, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 0, 2, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            {

            if constexpr ((0 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (0 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (0 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (0 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 0 % 3;
                constexpr int n = 0 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<0, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 0, 3, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((1 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (1 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (1 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (1 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 1 % 3;
                constexpr int n = 1 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<1, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 1, 0, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((2 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (2 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (2 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (2 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 2 % 3;
                constexpr int n = 2 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<2, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 1, 1, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((3 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (3 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (3 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (3 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 3 % 3;
                constexpr int n = 3 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<0, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 1, 2, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((4 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (4 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (4 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (4 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 4 % 3;
                constexpr int n = 4 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<1, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 1, 3, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((5 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (5 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (5 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (5 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 5 % 3;
                constexpr int n = 5 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<2, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 2, 0, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((6 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (6 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (6 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (6 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 6 % 3;
                constexpr int n = 6 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<0, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 2, 1, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((7 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (7 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (7 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (7 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 7 % 3;
                constexpr int n = 7 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<1, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 2, 2, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((8 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (8 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (8 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (8 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 8 % 3;
                constexpr int n = 8 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<2, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 2, 3, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((9 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (9 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (9 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (9 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 9 % 3;
                constexpr int n = 9 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<0, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 3, 0, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((10 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (10 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (10 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (10 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 10 % 3;
                constexpr int n = 10 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<1, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 3, 1, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((11 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (11 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (11 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (11 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 11 % 3;
                constexpr int n = 11 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<2, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 3, 2, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            {

            if constexpr ((12 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (12 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                if constexpr (12 + 2 < 16) {
                    if (st == 0) { vmcnt_only_wait(5); }
                    else { vmcnt_only_wait(4); }
                } else if constexpr (12 + 1 < 16) {
                    if (st == 0) { vmcnt_only_wait(3); }
                    else { vmcnt_only_wait(2); }
                } else if (st == 0) {
                    vmcnt_only_wait(1);
                } else {
                    vmcnt_only_wait(0);
                }
                constexpr int buf = 12 % 3;
                constexpr int n = 12 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            k4buf_issue_b<0, BLOCK_N, WARP_N, WARP_K, STAGE, READ_K, Element>(weight_ptr, g_row_B, 3, 3, group_k, warp_k_id, size_n, stage_offset_b, reinterpret_cast<vec<int, 4>(*)[3][STAGE]>(weight_reg_tmp));
            }
            // K4OVL: step 12 的 MMA 与 step 15 的 B 之后。非最后一组先 WAR，再发下一组 4 个 slot。
            if (group_k + kGroup < k_loop_count) {
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
                for (int slot = 0; slot < kGroup; ++slot) {
                    issue_slot(slot, group_k + kGroup + slot);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            {

            if constexpr ((13 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (13 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                // K4OVL step 13 vmcnt。最后一组 g=0；team 0 的 g=16；team 1、2 的 g=8。
                if (st == 0) {
                    __builtin_amdgcn_sched_barrier(0);
                    const int k4ovl_team = __builtin_amdgcn_readfirstlane(warp_id) / 4;
                    if (group_k + kGroup >= k_loop_count) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(5));
                    } else if (k4ovl_team == 0) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(21));
                    } else {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(13));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                } else {
                    __builtin_amdgcn_sched_barrier(0);
                    const int k4ovl_team = __builtin_amdgcn_readfirstlane(warp_id) / 4;
                    if (group_k + kGroup >= k_loop_count) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(4));
                    } else if (k4ovl_team == 0) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(20));
                    } else {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(12));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                constexpr int buf = 13 % 3;
                constexpr int n = 13 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            }
            {

            if constexpr ((14 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (14 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                // K4OVL step 14 vmcnt。最后一组 g=0；team 0 的 g=16；team 1、2 的 g=8。
                if (st == 0) {
                    __builtin_amdgcn_sched_barrier(0);
                    const int k4ovl_team = __builtin_amdgcn_readfirstlane(warp_id) / 4;
                    if (group_k + kGroup >= k_loop_count) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(3));
                    } else if (k4ovl_team == 0) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(19));
                    } else {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(11));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                } else {
                    __builtin_amdgcn_sched_barrier(0);
                    const int k4ovl_team = __builtin_amdgcn_readfirstlane(warp_id) / 4;
                    if (group_k + kGroup >= k_loop_count) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(2));
                    } else if (k4ovl_team == 0) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(18));
                    } else {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(10));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                constexpr int buf = 14 % 3;
                constexpr int n = 14 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            }
            {

            if constexpr ((15 % 4) == 0) {
                __builtin_amdgcn_sched_barrier(0);
                Element* a_buf = A_lds + (15 / 4) * kABufBytes;
                #pragma unroll
                for (int st = 0; st < STAGE; ++st) {
                    #pragma unroll
                    for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / READ_K; ++k_tile) {
                            int s_index = m_tile * (16) * 64 + st * (WARP_M / 16) * (16) * WARP_K;
                            A_reg[m_tile][st].int4_array[k_tile] = *(vec<Element, 16>*)(
                                &a_buf[s_index + row_id * 64 + col_id * 16]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            #pragma unroll
            for (int st = 0; st < STAGE; ++st) {
                // K4OVL step 15 vmcnt。最后一组 g=0；team 0 的 g=16；team 1、2 的 g=8。
                if (st == 0) {
                    __builtin_amdgcn_sched_barrier(0);
                    const int k4ovl_team = __builtin_amdgcn_readfirstlane(warp_id) / 4;
                    if (group_k + kGroup >= k_loop_count) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(1));
                    } else if (k4ovl_team == 0) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(17));
                    } else {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(9));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                } else {
                    __builtin_amdgcn_sched_barrier(0);
                    const int k4ovl_team = __builtin_amdgcn_readfirstlane(warp_id) / 4;
                    if (group_k + kGroup >= k_loop_count) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(0));
                    } else if (k4ovl_team == 0) {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(16));
                    } else {
                        asm volatile("s_waitcnt vmcnt(%0)\n\t" :: "i"(8));
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
                constexpr int buf = 15 % 3;
                constexpr int n = 15 % 4;
                #pragma unroll
                for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                    #pragma unroll
                    for (int it = 0; it < 2; ++it) {
                        uint32_t packed_val[2];
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            packed_val[k_tile] = weight_reg_tmp[n_tile][buf][st].i[it * 2 + k_tile];
                        }
                        #pragma unroll
                        for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                            uint32_t hi = packed_val[k_tile] & 0xf0f0f0f0;
                            uint32_t lo = (packed_val[k_tile] << 4) & 0xf0f0f0f0;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][0] = *(int*)&hi;
                            B_reg[n_tile * 2 + it][0][st].int2_array[k_tile][1] = *(int*)&lo;
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int m_tile = 0; m_tile < WARP_M / MFMA_M; ++m_tile) {
                    #pragma unroll
                    for (int n_tile = 0; n_tile < WARP_N / 32; ++n_tile) {
                        #pragma unroll
                        for (int it = 0; it < 2; ++it) {
                            #pragma unroll
                            for (int k_tile = 0; k_tile < WARP_K / MFMA_K; ++k_tile) {
                                if constexpr (ABC_ORDER) {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                } else {
                                    C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                        *(vec<Element, 8>*)(&B_reg[n_tile * 2 + it][0][st].int8t_array[k_tile]),
                                        *(vec<Element, 8>*)(&A_reg[m_tile][st].int8t_array[k_tile]),
                                        C_reg[n][m_tile * (WARP_N / MFMA_N) + n_tile * 2 + it]);
                                }
                            }
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }

            }
        }
        group_k += nslot;
    }
}

}  // namespace deep_gemm::mega::w4a8::hipc_w4a8
