// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// KA-W4A8-GEMM-PINGPONG: A LDS 乒乓双缓冲版的 HIPC 计算体。只由
// gemm_w4a8_channelwise_tile_body 在 A_PINGPONG=true 时调用，原函数
// gemm_nt_marlin_prefill_w4a8 不变。
//
// 与原函数相同：B 的 n_loop 流水、ds_read 的位置、拆包与 MMA。不同的四处：
//   - A LDS 两块 L[0]、L[1]，每块 WARP_M × 128 B（一个 kloop 的两个 K64 stage）。
//     kloop j 读 L[j%2]，同一个 kloop 里发出的 G2S(j+1) 写 L[(j+1)%2]。
//     原函数 A_LDS_WAR_BARRIER 那道 `s_waitcnt lgkmcnt(0); s_barrier` 去掉：
//     L[(j+1)%2] 上一次在 kloop j-1 被读，kloop j 开头的 s_barrier 之前每个 wave
//     都已等完 lgkmcnt(0)，G2S(j+1) 在这道 barrier 之后才发。
//   - ds_read 之前原函数的 vmcnt_wait 换成 vmcnt_only_wait：kloop 开头的 s_barrier
//     已同时保证 RAW 与 WAR。非最后一个 kloop 只剩 2 道 s_barrier。
//   - A_ISSUE_LIMIT=4 时由最后 4 个 wave 发 G2S（PIN=12 为 wave 8–11），原函数是
//     wave 0–3。WARP_NUM 是 4 的倍数，这 4 个 wave 的 warp_id % 4 正好是 0..3。
//   - G2S(j+1) 从第 4 轮（n_loop 3）的 MMA 之前提前到第 3 轮（n_loop 2）的 MMA 之前，
//     排在 n_loop 3 的 B 之后。第 3 轮的两次 vmcnt 阈值加上在途 G2S 的条数；
//     第 4 轮时在途顺序仍是 B 在前、G2S 在后，阈值与原函数相同。
//   - G2S(j+1) 从第 4 轮（n_loop 3）的 MMA 之前提前到第 3 轮（n_loop 2）的 MMA 之前，
//     排在 n_loop 3 的 B 之后。第 3 轮的两次 vmcnt 阈值加上在途 G2S 的条数；
//     第 4 轮时在途顺序仍是 B 在前、G2S 在后，阈值与原函数相同。

#include <algorithm>

#include "gemm_nt_marlin_prefill_w4a8.cuh"

namespace deep_gemm::mega::w4a8::hipc_w4a8 {

// 模板参数与原函数相同，少了 A_LDS_WAR_BARRIER。A_lds 是两块，共 2 × WARP_M × 128 B。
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
__forceinline__ __device__ void gemm_nt_marlin_prefill_w4a8_pingpong(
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
    static_assert(STAGE == 2, "pingpong copies the STAGE=2 body");
    static_assert(K_SPLIT == 1, "pingpong buffer parity starts at k_base=0");
    static_assert(A_ISSUE_LIMIT == 0 || (A_ISSUE_LIMIT == 4 && WARP_NUM % 4 == 0),
                  "the last 4 waves must cover warp_id % 4 = 0..3 once");

    constexpr int n_loop_num = N_LOOP_NUM;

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
    const int stage_offset_b = warp_k_num * (WARP_K / 2 ) * size_n;
    // 一块 L[b] 的字节数，排布与原函数的 A LDS 相同：[stage][m_tile][16 行][64 B]。
    constexpr int kABufBytes = STAGE * WARP_M * WARP_K;
    // 一个发 G2S 的 wave 每个 kloop 发出的 G2S 条数。
    constexpr int kAG2S = STAGE * (WARP_M / MFMA_M) * (WARP_K / READ_K);

    int g_row_A[WARP_M / MFMA_M];
    int g_row_B[WARP_N / MFMA_N];

    auto g_input = tcp_cache_swizzle_func_b8<128, Element>(input_ptr);

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        int s_index = (warp_n_id  * (WARP_N / 32)  + n_tile ) * 32 * 32;
        int index = s_index + row_id  * 2 * 8  + col_id * 32 * 8;
        g_row_B[n_tile ] = index ;
    }

    // 同 KA-W4A8-FUSED-A-INDEX。KA-W4A8-GEMM-PINGPONG: A_ISSUE_LIMIT=4 时只有最后
    // 4 个 wave 发 G2S，其余 wave 仍参加 s_barrier，再从同一块 LDS 读 A。
    int A_index = warp_id % 4;
    const bool a_issuer = (A_ISSUE_LIMIT == 0) || (warp_id >= WARP_NUM - A_ISSUE_LIMIT);

    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
        int s_offset = bidx * BLOCK_M + m_tile * MFMA_M + A_index*4;
        int row = std::min(s_offset + col_id, max_n_len_offset - 1);
        g_row_A[m_tile] = (expert_id * max_n_len_offset + row) * size_k + row_id * 4;
    }

    // 把一个 stage 的 A 发进 a_buf。只由 a_issuer 的 wave 调用。
    auto issue_a_stage = [&](Element* a_buf, int stage, int k_off) __attribute__((always_inline)) {
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
                inline_buffer_load_dword_lds( a_buf,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K ) / 4 +  stage * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_off) / 4 , (g_row_A[m_tile] )/4);
            }
        }
    };

    int kloop = k_base;
    const int k_start = warp_k_id * (WARP_K ) + kloop * (128);

    // kloop 0 的 A 进 L[0]。
    if (a_issuer) {
        issue_a_stage(A_lds, 0, k_start);
        issue_a_stage(A_lds, 1, k_start + stage_offset);
    }

for(kloop  ;kloop < k_loop_count ;kloop++){

    // KA-W4A8-GEMM-PINGPONG: 本 kloop 读 L[kloop%2]，G2S(kloop+1) 写另一块。
    // kloop 是标量循环变量，两个指针都是 wave 内一致的值。
    Element* const a_rd = A_lds + ((kloop - k_base) & 1) * kABufBytes;
    Element* const a_wr = A_lds + (((kloop - k_base) & 1) ^ 1) * kABufBytes;

    __builtin_amdgcn_sched_barrier(0);
    // RAW：G2S(kloop) 已落 L[kloop%2]。WAR：上一个 kloop 对 L[(kloop+1)%2] 的读已完成。
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);

    int k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (128 / 2) * size_n;

    union {
        vec<int, 4> v;
        uint32_t i[4];
    } weight_reg_tmp[ WARP_N / 32][2][STAGE];

const Element* cur_weight_ptr = weight_ptr ;

int i =0;
int stage_b_flag =0;
int n_loop =0;

__builtin_amdgcn_sched_barrier(0);
#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
        buffer_load_reg_dwordx4_w4a8(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ] );
        }
}

__builtin_amdgcn_sched_barrier(0);

i = 1;

k_start_b += stage_offset_b;

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
        buffer_load_reg_dwordx4_w4a8(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b, g_row_B[n_tile ]   );
        }
}
__builtin_amdgcn_sched_barrier(0);

// KA-W4A8-GEMM-PINGPONG: 原函数这里是 vmcnt_wait（带 s_barrier）。kloop 开头刚等完
// vmcnt(0)，在途只有 n_loop 0 的 2 条 B，这条 waitcnt 不等任何东西；barrier 也不保护
// 跨 wave 的数据（RAW、WAR 都由 kloop 开头那道保证），所以只留 waitcnt。
vmcnt_only_wait(2 *( WARP_N / 32 ) );

    #pragma unroll
    for(int i =0;i<2;i++){
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
                int s_index = m_tile * (16) * 64 + + (i) * WARP_M / 16 * (16) * WARP_K;
                A_reg[m_tile][i].int4_array[k_tile] = *( vec<Element, 16> *) (&a_rd[ s_index + row_id * 64 + col_id * 16      ]);
            }
        }
    }

k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (WARP_K * 2 / 2) * size_n;

n_loop ++;

// 同 KA-W4A8-NLOOP-PIPE：先发下一 128 列 B，再 MMA 当前列。
// 必须全展开：下面按 n_loop 选择是否发 G2S，vmcnt 的立即数也随之不同。
#pragma unroll
for(n_loop;n_loop < n_loop_num;n_loop++)
{

stage_b_flag ^= 1;
cur_weight_ptr  +=   BLOCK_N * 32;
int i =0;

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
        buffer_load_reg_dwordx4_w4a8(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ]);
        }
}
__builtin_amdgcn_sched_barrier(0);

i = 1;

k_start_b += stage_offset_b;

__builtin_amdgcn_sched_barrier(0);
#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
        buffer_load_reg_dwordx4_w4a8(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ] );
        }
}
__builtin_amdgcn_sched_barrier(0);

// KA-W4A8-GEMM-PINGPONG: 最后一次迭代刚发完 n_loop 3 的 B，接着算第 3 轮（n_loop 2）。
// G2S(kloop+1) 放在这里，排在 n_loop 3 的 B 之后。最后一个 kloop 不发。
const bool a_g2s_here =
    a_issuer && (n_loop == n_loop_num - 1) && (kloop < k_loop_count - 1);
if (a_g2s_here) {
    const int k_next = warp_k_id * (WARP_K ) + (kloop + 1) * (128);
    issue_a_stage(a_wr, 0, k_next);
    issue_a_stage(a_wr, 1, k_next + stage_offset);
}
__builtin_amdgcn_sched_barrier(0);
// 在途顺序：n_loop 2 的 B（s0、s1）、n_loop 3 的 B（s0、s1）、G2S。等 n_loop 2 的 B
// 时允许更新的 G2S 仍在途，所以阈值加 kAG2S。
if (a_g2s_here) {
    vmcnt_only_wait( 3* ( WARP_N / 32 ) + kAG2S);
} else {
    vmcnt_only_wait( 3* ( WARP_N / 32 ));
}

n_loop--;
i = 0;
stage_b_flag ^= 1;

__builtin_amdgcn_sched_barrier(0);

__builtin_amdgcn_sched_barrier(0);

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;
            }
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            }
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile <  WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]),
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]),
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]),
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]),
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}

__builtin_amdgcn_sched_barrier(0);

if (a_g2s_here) {
    vmcnt_only_wait( 2* ( WARP_N / 32 ) + kAG2S);
} else {
    vmcnt_only_wait( 2* ( WARP_N / 32 ));
}

i = 1;

__builtin_amdgcn_sched_barrier(0);

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;
            }
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            }
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]),
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]),
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]),
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]),
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}

__builtin_amdgcn_sched_barrier(0);
stage_b_flag ^= 1;
n_loop ++;

k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (WARP_K * 2 / 2) * size_n;

}

    n_loop--;
    // KA-W4A8-GEMM-PINGPONG: 原函数这里有 A_LDS_WAR_BARRIER 栅栏和 G2S(kloop+1)。
    // 栅栏去掉；G2S 已在第 3 轮之前发出，在途顺序仍是 n_loop 3 的 B 在前、G2S 在后，
    // 所以下面的阈值与原函数相同（同 KA-W4A8-BN512-VMCNT）。最后一个 kloop 没发 G2S，
    // 由后面的 vmcnt_wait 补齐。
    if (a_issuer) {
        vmcnt_only_wait(  ( WARP_N / 32 ) + kAG2S );
    } else {
        vmcnt_only_wait(  ( WARP_N / 32 ) );
    }

if(kloop == k_loop_count - 1 ){
    vmcnt_wait(  ( WARP_N / 32 ) );
}

i = 0;

__builtin_amdgcn_sched_barrier(0);

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;
            }
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            }
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]),
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]),
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]),
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]),
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}

__builtin_amdgcn_sched_barrier(0);

    if (a_issuer) {
        vmcnt_wait(kAG2S);
    } else {
        // 同原函数：没有在途 A，vmcnt(0) 等完本 wave 的 B。
        vmcnt_wait(0);
    }

    if(kloop == k_loop_count - 1 ){
        vmcnt_wait(  0 );
    }

i = 1;

__builtin_amdgcn_sched_barrier(0);

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            uint32_t packed_val[2];
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                packed_val[k_tile] = *(uint32_t*)(&(weight_reg_tmp[n_tile ][stage_b_flag][i].i[it * 2 +k_tile])) ;
            }
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = (packed_val[k_tile] << 4) &  0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            }
        }
    }

__builtin_amdgcn_sched_barrier(0);

#pragma unroll
for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){
        #pragma unroll
        for(int it = 0 ;it < 2 ; it++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                if constexpr (ABC_ORDER) {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]),
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]),
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                } else {
                    C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it] = mmac<Element>(
                                *( vec<Element, 8> *)(&B_reg[n_tile * 2 + it][stage_b_flag][i].int8t_array[k_tile]),
                                *( vec<Element, 8> *)(&A_reg[m_tile][i].int8t_array[k_tile]),
                                C_reg[n_loop][m_tile*(WARP_N/MFMA_N) + n_tile * 2 + it]);
                }
            }
        }
    }
}
__builtin_amdgcn_sched_barrier(0);

__builtin_amdgcn_sched_barrier(0);

    }

}

}  // namespace deep_gemm::mega::w4a8::hipc_w4a8
