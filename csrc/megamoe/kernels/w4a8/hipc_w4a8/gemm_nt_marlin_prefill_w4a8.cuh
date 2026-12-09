// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Copied from DTK DeepGEMM:
//   csrc/arch/gfx936_gfx938_shared/m_grouped_w4a8_gemm_nt_masked_hipc.cu
// Original device compute body. Do not rewrite the MMA / pack / pipeline.

#include <algorithm>
#include "../runtime_experiment_flags.cuh"

namespace deep_gemm::mega::w4a8::hipc_w4a8 {

#include "w4a8_intrinsics.h"
#include "l1_g2s_experiment.cuh"

// KA-W4A8-L2-EXPERIMENT: empty for all existing callers; L2's optional
// continuous-K experiment injects its original scale-boundary operation.
struct NoKBoundary {
    __device__ __forceinline__ void operator()(int) const {}
};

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
    int A_ISSUE_LIMIT = 0,
    bool A_LDS_WAR_BARRIER = false,
    typename KBoundary = NoKBoundary,
    bool WideA = false,
    bool PrefetchB = false>
__forceinline__ __device__ void  gemm_nt_marlin_prefill_w4a8(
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
    int k_group,
    KBoundary boundary = KBoundary{}

    ) {

        constexpr int n_loop_num = N_LOOP_NUM;
        
    const int size_k = (SIZE_K == 0) ? seqlen_A_stride : SIZE_K;
    // KA-W4A8-N4-SPLITK: K_SPLIT=1 时与原来相同。K_SPLIT=2 时本组只跑一半 kloop。
    const int k_loop_all = size_k / 128;
    const int k_span = k_loop_all / K_SPLIT;
    const int k_base = k_group * k_span;
    const int k_loop_count = k_base + k_span;

    int lane_id = threadIdx.x & 63;
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;
    // KA-W4A8-BM64-SPILL23: g_row_B's col_id*256 stays inside this tile.
    // Empty asm, formulas below are unchanged.
    asm volatile("" : "+v"(lane_id), "+v"(row_id), "+v"(col_id));
    constexpr int MFMA_M = 16;
    constexpr int MFMA_N = 16;
    constexpr int MFMA_K = 32;
    constexpr int READ_K = 64;
    constexpr int warp_k_num = BLOCK_K / WARP_K;
    constexpr int warp_n_num = BLOCK_N / WARP_N;
    // KA-W4A8-BK128-WARP-K: warp_k_num=2 时 warp_n_id=warp_id/2，8 wave 只覆盖 4 个 N 组。
    // 且 warp_id=0 与 4 的 warp_k_id 同为 0，A_index%4 仍双写。不能靠改 BLOCK_K=128
    // 自动得到「wave0 搬 K0-63、wave4 搬 K64-127」。见
    // report/w4a8_masked_hipc/bk128_a_g2s_split.md。
    int warp_k_id = warp_id % warp_k_num;
    int warp_n_id = warp_id / warp_k_num;

    const int size_n = scale_B_stride_e;

    const int stage_offset = warp_k_num * WARP_K;
    const int stage_offset_b = warp_k_num * (WARP_K / 2 ) * size_n;
    const int lds_stage_offset = WARP_M * WARP_K;

    int g_row_A[WARP_M / MFMA_M];
    int g_row_B[WARP_N / MFMA_N];

    auto g_input = [&]() {
        if constexpr (WideA) {
            static_assert(WARP_M==64 && WARP_K==64 && WARP_NUM==4,
                          "wide-A experiment requires BM64 / four waves");
            return l1_experiment::a_resource(reinterpret_cast<const char*>(input_ptr),size_k,max_n_len_offset);
        } else return tcp_cache_swizzle_func_b8<128, Element>(input_ptr);
    }();

    #pragma unroll
    for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        // KA-W4A8-NLOOP-UNROLL-B: N32 tile = 1024B. warp_n_id=k 与
        // n_loop 内 cur_weight_ptr += BLOCK_N*32（128 列 = 4096B）是同一地址空间：
        // n_loop=1 的 wave0 ≡ N_LOOP=1 时的 wave4（s_index=4096）。
        int s_index = (warp_n_id  * (WARP_N / 32)  + n_tile ) * 32 * 32;
        int index = s_index + row_id  * 2 * 8  + col_id * 32 * 8;

            g_row_B[n_tile ] = index ;

    }

    // KA-W4A8-FUSED-A-INDEX: 4 wave 填 16 行; 8 N-wave 时 0..3 与 4..7 成对写同一 LDS 行。
    // HIPC: 4 waves fill 16 rows (4 rows/wave). warp_id%4 is a no-op for NUM_WARPS=4.
    // KA-W4A8-NLOOP-UNROLL-A: 把 n_loop=2 摊成 8 个 N-wave 时，B/store 可 1:1 展开，
    // A 协议仍是「恰好 4 个 wave 各写 4 行」。%4 双写不是合法展开（见
    // report/w4a8_masked_hipc/n_loop_to_n_waves.md）。要把 G2S 限制在 warp_id%8<4。
    // KA-W4A8-BN512-A: A_ISSUE_LIMIT=4 时只有 warp_id 0..3 发 G2S，4..7 仍参加
    // vmcnt_wait 里的 s_barrier，再从同一块 LDS 读 A。A_ISSUE_LIMIT=0 时下面的
    // if constexpr 被丢掉，4-wave 路径的 G2S 与改前相同。
    int A_index = warp_id % 4;
    

    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){

           

            int s_offset = bidx * BLOCK_M + m_tile * MFMA_M + A_index*4;
            int row = std::min(s_offset + col_id, max_n_len_offset - 1);
            g_row_A[m_tile] = (expert_id * max_n_len_offset + row) * size_k + row_id * 4;
            

    }

    int kloop = k_base;
    int k_start = warp_k_id * (WARP_K ) + kloop * (128);
    
    int i =0;

    if constexpr (WideA) {
        l1_experiment::load_a_x4(reinterpret_cast<char*>(A_lds),g_input,max_n_len_offset,size_k,k_start,0,warp_id);
    } else if constexpr (A_ISSUE_LIMIT == 0) {
    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                inline_buffer_load_dword_lds( A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K ) / 4 +  (0) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4 , (g_row_A[m_tile] )/4);
            

        }
    }
    } else if (warp_id < A_ISSUE_LIMIT) {
    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                inline_buffer_load_dword_lds( A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K ) / 4 +  (0) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4 , (g_row_A[m_tile] )/4);
            

        }
    }
    }
    

    i = 1;

    
    k_start += stage_offset;

    if constexpr (WideA) {
        l1_experiment::load_a_x4(reinterpret_cast<char*>(A_lds),g_input,max_n_len_offset,size_k,k_start,1,warp_id);
    } else if constexpr (A_ISSUE_LIMIT == 0) {
    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                inline_buffer_load_dword_lds(  A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K) / 4 +  (1) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4, (g_row_A[m_tile] )/4);

        }
    }
    } else if (warp_id < A_ISSUE_LIMIT) {
    #pragma unroll
    for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                inline_buffer_load_dword_lds(  A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K) / 4 +  (1) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4, (g_row_A[m_tile] )/4);

        }
    }
    }

    union {
        vec<int, 4> v;
        uint32_t i[4];
    } weight_reg_tmp[ WARP_N / 32][2][STAGE];


    vec<int,4> b_lookahead[WARP_N/32][STAGE];
    auto prefetch_b_start = [&](int next_kloop) {
        if constexpr (PrefetchB) {
            static_assert(WARP_N==32 && WARP_K==64 && STAGE==2,"L1 B lookahead geometry");
            #pragma unroll
            for (int nt=0;nt<WARP_N/32;++nt) {
                #pragma unroll
                for (int st=0;st<2;++st) {
                    const int off=warp_k_id*(WARP_K/2)*size_n + next_kloop*64*size_n + st*stage_offset_b;
                    buffer_load_reg_dwordx4_w4a8(weight_ptr,b_lookahead[nt][st],off,g_row_B[nt]);
                }
            }
        }
    };
    prefetch_b_start(k_base);
for(kloop  ;kloop < k_loop_count ;kloop++){

    __builtin_amdgcn_sched_barrier(0);
    if constexpr (PrefetchB) {
        auto* r=b_lookahead[0];
        asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" : "+v"(r[0]),"+v"(r[1]) : : "memory");
        __builtin_amdgcn_sched_barrier(0);
    } else { vmcnt_wait(0); }

    boundary(kloop);

    int k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (128 / 2) * size_n;
    

    
    

    
    

        

        

    

    

   

    

    
if constexpr (STAGE == 2){

const Element* cur_weight_ptr = weight_ptr ;

int i =0;        
int stage_b_flag =0;
int n_loop =0;

__builtin_amdgcn_sched_barrier(0);
#pragma unroll
for(int n_tile = 0; n_tile < WARP_N / 32; n_tile++){

        #pragma unroll
        for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){
            

        if constexpr (PrefetchB) weight_reg_tmp[n_tile][stage_b_flag][i].v=b_lookahead[n_tile][i];
        else buffer_load_reg_dwordx4_w4a8(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b , g_row_B[n_tile ] );
        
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
            

        if constexpr (PrefetchB) weight_reg_tmp[n_tile][stage_b_flag][i].v=b_lookahead[n_tile][i];
        else buffer_load_reg_dwordx4_w4a8(cur_weight_ptr, weight_reg_tmp[n_tile ][stage_b_flag][i].v, k_tile * 32 * size_n + k_start_b, g_row_B[n_tile ]   );
            
        }

}
__builtin_amdgcn_sched_barrier(0);

vmcnt_only_wait(2 *( WARP_N / 32 ) );

    #pragma unroll
    for(int i =0;i<2;i++){
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 
                int s_index = m_tile * (16) * 64 + + (i) * WARP_M / 16 * (16) * WARP_K;
                const int k16 = WideA ? (col_id ^ (row_id & 3)) : col_id;
                A_reg[m_tile][i].int4_array[k_tile] = *( vec<Element, 16> *) (&A_lds[ s_index + row_id * 64 + k16 * 16 ]);

            }
        } 
    }

k_start_b = warp_k_id * (WARP_K / 2 ) * size_n  + kloop * (WARP_K * 2 / 2) * size_n;

n_loop ++;

// KA-W4A8-NLOOP-PIPE: n_loop_num=2 时本环跑 1 次：先发下一 128 列 B，再 MMA 当前列。
// n_loop_num=1（8 N-wave fill-N）时本环为空，失去该 B/MMA 重叠。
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

   

__builtin_amdgcn_sched_barrier(0);
vmcnt_only_wait( 3* ( WARP_N / 32 ));

    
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
            uint32_t shifted_val[WARP_K / MFMA_K];
            if constexpr ((DG_W4A8_RUNTIME_OPT & 32)!=0 && WARP_K/MFMA_K==2) {
                const uint64_t bits=uint64_t(packed_val[0]) | (uint64_t(packed_val[1])<<32);
                uint64_t shifted;
                asm volatile("v_lshlrev_b64 %0,4,%1" : "=v"(shifted) : "v"(bits));
                shifted_val[0]=uint32_t(shifted);shifted_val[1]=uint32_t(shifted>>32);
            } else {
                #pragma unroll
                for(int k=0;k<WARP_K/MFMA_K;++k) shifted_val[k]=packed_val[k]<<4;
            }
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = shifted_val[k_tile] & 0xf0f0f0f0;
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

vmcnt_only_wait( 2* ( WARP_N / 32 ));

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
            uint32_t shifted_val[WARP_K / MFMA_K];
            if constexpr ((DG_W4A8_RUNTIME_OPT & 32)!=0 && WARP_K/MFMA_K==2) {
                const uint64_t bits=uint64_t(packed_val[0]) | (uint64_t(packed_val[1])<<32);
                uint64_t shifted;
                asm volatile("v_lshlrev_b64 %0,4,%1" : "=v"(shifted) : "v"(bits));
                shifted_val[0]=uint32_t(shifted);shifted_val[1]=uint32_t(shifted>>32);
            } else {
                #pragma unroll
                for(int k=0;k<WARP_K/MFMA_K;++k) shifted_val[k]=packed_val[k]<<4;
            }
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = shifted_val[k_tile] & 0xf0f0f0f0;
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
    // KA-W4A8-BN512-WAR: 8 个 N-wave 共用一块 A LDS。ds_read 之后、下一 kloop
    // 覆写 G2S 之前，先等本 wave 的 LDS 读完，再 s_barrier 等全 CTA。
    // A_LDS_WAR_BARRIER=false 时这段不进 4-wave 实例。
    if constexpr (A_LDS_WAR_BARRIER) {
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    }
    if(kloop <  k_loop_count - 1 ) {

        kloop++;
        k_start = warp_k_id * (WARP_K ) + kloop * (128);

        i =0;

        if constexpr (WideA) {
        l1_experiment::load_a_x4(reinterpret_cast<char*>(A_lds),g_input,max_n_len_offset,size_k,k_start,0,warp_id);
    } else if constexpr (A_ISSUE_LIMIT == 0) {
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                    inline_buffer_load_dword_lds( A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K ) / 4 +  (0) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4 , (g_row_A[m_tile] )/4);
                    

            }
        }
        } else if (warp_id < A_ISSUE_LIMIT) {
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                    inline_buffer_load_dword_lds( A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K ) / 4 +  (0) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4 , (g_row_A[m_tile] )/4);
                    

            }
        }
        }
        

        i = 1;

        
        k_start += stage_offset;

        if constexpr (WideA) {
        l1_experiment::load_a_x4(reinterpret_cast<char*>(A_lds),g_input,max_n_len_offset,size_k,k_start,1,warp_id);
    } else if constexpr (A_ISSUE_LIMIT == 0) {
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                    inline_buffer_load_dword_lds(  A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K) / 4 +  (1) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4, (g_row_A[m_tile] )/4);

            }
        }
        } else if (warp_id < A_ISSUE_LIMIT) {
        #pragma unroll
        for(int m_tile = 0; m_tile < WARP_M / MFMA_M; m_tile++){
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / READ_K; k_tile++){ 

                    inline_buffer_load_dword_lds(  A_lds,  g_input, (m_tile * (16) * WARP_K + A_index * 4 * WARP_K) / 4 +  (1) * (WARP_M / 16) * (16) * WARP_K / 4  ,  ( k_tile * READ_K + k_start) / 4, (g_row_A[m_tile] )/4);

            }
        }
        }
        kloop --;
    }
    
    

    // KA-W4A8-BN512-VMCNT: 这拍 wait 把刚发出的 A G2S 算进 vmcnt。
    // 没发 A 的 wave 若仍用同一个立即数，阈值高于在途 load，B 会没等完就拆包。
    // A_ISSUE_LIMIT=0 时只保留原来的一条。
    if constexpr (A_ISSUE_LIMIT == 0) {
        vmcnt_only_wait(  ( WARP_N / 32 ) + (2 * (WideA ? 1 : (WARP_M / MFMA_M) * (WARP_K / READ_K))) );
    } else if (warp_id < A_ISSUE_LIMIT) {
        vmcnt_only_wait(  ( WARP_N / 32 ) + (2 * (WideA ? 1 : (WARP_M / MFMA_M) * (WARP_K / READ_K))) );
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
            uint32_t shifted_val[WARP_K / MFMA_K];
            if constexpr ((DG_W4A8_RUNTIME_OPT & 32)!=0 && WARP_K/MFMA_K==2) {
                const uint64_t bits=uint64_t(packed_val[0]) | (uint64_t(packed_val[1])<<32);
                uint64_t shifted;
                asm volatile("v_lshlrev_b64 %0,4,%1" : "=v"(shifted) : "v"(bits));
                shifted_val[0]=uint32_t(shifted);shifted_val[1]=uint32_t(shifted>>32);
            } else {
                #pragma unroll
                for(int k=0;k<WARP_K/MFMA_K;++k) shifted_val[k]=packed_val[k]<<4;
            }
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = shifted_val[k_tile] & 0xf0f0f0f0;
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

    if constexpr (A_ISSUE_LIMIT == 0) {
        vmcnt_wait(2 * (WideA ? 1 : (WARP_M / MFMA_M) * (WARP_K / READ_K)));
    } else if (warp_id < A_ISSUE_LIMIT) {
        vmcnt_wait(2 * (WideA ? 1 : (WARP_M / MFMA_M) * (WARP_K / READ_K)));
    } else {
        // 没有在途 A。vmcnt(0) 等完本 wave 的 B，里面的 s_barrier 与发过 A 的 wave 对齐。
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
            uint32_t shifted_val[WARP_K / MFMA_K];
            if constexpr ((DG_W4A8_RUNTIME_OPT & 32)!=0 && WARP_K/MFMA_K==2) {
                const uint64_t bits=uint64_t(packed_val[0]) | (uint64_t(packed_val[1])<<32);
                uint64_t shifted;
                asm volatile("v_lshlrev_b64 %0,4,%1" : "=v"(shifted) : "v"(bits));
                shifted_val[0]=uint32_t(shifted);shifted_val[1]=uint32_t(shifted>>32);
            } else {
                #pragma unroll
                for(int k=0;k<WARP_K/MFMA_K;++k) shifted_val[k]=packed_val[k]<<4;
            }
            #pragma unroll
            for(int k_tile = 0; k_tile < WARP_K / MFMA_K; k_tile++){
                uint32_t packed_val_first = packed_val[k_tile] & 0xf0f0f0f0;
                uint32_t packed_val_second = shifted_val[k_tile] & 0xf0f0f0f0;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][0] = *(int*)&packed_val_first;
                B_reg[n_tile * 2 + it][stage_b_flag][i].int2_array[k_tile][1] = *(int*)&packed_val_second;
            } 
        }
    }

  

__builtin_amdgcn_sched_barrier(0);

if constexpr (PrefetchB) {
    if (kloop+1<k_loop_count) prefetch_b_start(kloop+1);
}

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
else if constexpr (STAGE == 1){
;
}

}
    }

}  // namespace deep_gemm::mega::w4a8::hipc_w4a8
