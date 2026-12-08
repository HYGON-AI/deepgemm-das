// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// BM=64 W4 L2 GEMM with group-wise A scales.
// Same tile, names, and store path as gemm_w4a8_channelwise_tile_body's
// W4 oneshot (SPLIT_K=1, DIV_ACC16=false). Added pieces are the boundary
// fp32 boundary-ratio table and one HIPC call per K group. The running
// int32 accumulator is rescaled by s_{g-1}/s_g before the next group.
// The channelwise function is not modified.
//
// Group width is the template parameter GROUP_SIZE (default 256).
// K_GROUPS = K / GROUP_SIZE. A group scales are fp32.
// Host passes B_scale/16. Store is acc * s_last * B_scale.
// The ratio table is BLOCK_M × (K_GROUPS + 1) floats, caller-provided so a
// fused kernel can place it after its A LDS. The UT shell still owns a
// __shared__ table and passes it.

#include "gemm_device_w4a8.cuh"
#include "l2_dequant_experiment.cuh"

namespace deep_gemm::mega::w4a8 {

// One K group of the W4 tile. Inlined into the group loop. A noinline call
// keeps C_reg's address in VGPRs beside the 128 int32 accumulators and spills
// to scratch (same ABI as channelwise isolated vs oneshot). The caller loop
// is pragma unroll 1, so this body is one copy, not one per group.
// k_group selects one K group. The span is K/K_SPLIT elements.
template <int K_SPLIT, int N_WAVES, int WARP_M, int HIP_BLOCK_N, int BLOCK_K,
          int WARP_N, int WARP_K, int STAGES, int N_LOOP_NUM>
__forceinline__ __device__ void gemm_w4a8_w4_one_kgroup(
    const char* g_input,
    const char* g_qweight,
    char* input_lds,
    char* qweight_lds,
    float* g_input_scale,
    float* g_weight_scale,
    int32_t valid_m,
    hipc_w4a8::union_vec_opt<char, WARP_K / 4> A_reg[][STAGES],
    hipc_w4a8::union_vec_opt<char, WARP_K / 4> B_reg[][2][STAGES],
    hipc_w4a8::intx4 C_reg[][(WARP_M / 16) * (WARP_N / 16)],
    int warp_n_id,
    int size_k,
    int size_n,
    int bidx,
    int k_group)
{
    using namespace hipc_w4a8;
    using Element = char;
    using scalar_t = __hip_bfloat16;
    constexpr bool DIRECT_DWORDX4 = true;
    constexpr int kAIssueLimit = 0;
    // All N-waves share A LDS: finish every reader before the next G2S overwrite.
    constexpr bool kAWarBarrier = true;
    gemm_nt_marlin_prefill_w4a8<
        false, 0, 0, N_WAVES,
        WARP_M, HIP_BLOCK_N, BLOCK_K,
        WARP_M, WARP_N, WARP_K,
        STAGES, /*GROUP_N=*/1, /*GROUP_K=*/1, /*SIZE_K=*/0,
        Element, scalar_t, N_LOOP_NUM, DIRECT_DWORDX4, K_SPLIT,
        kAIssueLimit, kAWarBarrier>(
            g_input, g_qweight, input_lds, qweight_lds,
            g_input_scale, g_weight_scale,
            valid_m, A_reg, B_reg, C_reg, warp_n_id,
            size_k, size_k,
            /*stride_asm=*/1, /*stride_ask=*/1, size_n, /*stride_bsn=*/1, /*stride_bsk=*/1,
            /*expert_id=*/0, bidx, k_group);
}

// Two f32 muls in one VALU. aicc (clang 18) does not form this from
// scalar `float * ratio`. The ratio is copied into both lanes. Rounding
// back to int32 stays __float2int_rn.
__device__ __forceinline__ float2 w4a8_pk_mul_f32(float2 a, float2 scale) {
    asm volatile("v_pk_mul_f32 %0, %0, %1 ; w4a8_pk_mul_f32" : "+v"(a) : "v"(scale));
    return a;
}

// Caller slices A / A_scale to this M tile and passes tile_m=0.
// matrixB is the expert base; tile_n selects the 512-column tile.
// matrixA_scale is fp32 [valid rows of this tile, K/GROUP_SIZE], row-major.
template <int32_t N, int K,
          int BLOCK_M = 64, int BLOCK_N = 512, int BLOCK_K = 64,
          int WARP_N = 32, int NUM_WARPS = 4, int PIPE_STAGE = 2,
          int N_WAVES_PIN = 4,
          int GROUP_SIZE = 256>
__forceinline__ __device__ void gemm_w4a8_bm64_groupwise_tile(
    const int8_t*  __restrict__ matrixA,
    const int8_t*  __restrict__ matrixB,
    const float*   __restrict__ matrixA_scale,
    const float*   __restrict__ matrixB_scale,
    int32_t tile_m,
    int32_t tile_n,
    int32_t valid_m,
    hip_bfloat16*  __restrict__ MatrixC,
    int32_t M,
    uint32_t math_warp_offset,
    int32_t C_stride,
    char* a_lds,
    float* smem_scale)
{
    constexpr int kL2Opt = DG_W4A8_L2_OPT < 0
        ? ((N==5120 && K==2304) ? (GROUP_SIZE==256 ? 20 : GROUP_SIZE==768 ? 35 : 0) : 0)
        : DG_W4A8_L2_OPT;
    if constexpr (kL2Opt & 1) {
    matrixA=l2_uniform_pointer(matrixA);matrixB=l2_uniform_pointer(matrixB);
    matrixA_scale=l2_uniform_pointer(matrixA_scale);matrixB_scale=l2_uniform_pointer(matrixB_scale);
    MatrixC=l2_uniform_pointer(MatrixC);
    valid_m=__builtin_amdgcn_readfirstlane(uint32_t(valid_m));
    tile_m=__builtin_amdgcn_readfirstlane(uint32_t(tile_m));
    tile_n=__builtin_amdgcn_readfirstlane(uint32_t(tile_n));
    C_stride=__builtin_amdgcn_readfirstlane(uint32_t(C_stride));
    }
    static_assert(BLOCK_M == 64 && BLOCK_N == 512, "groupwise UT is the W4 L2 tile");
    static_assert(WARP_N == 32, "W4A8 packed layout is N32");
    static_assert(BLOCK_K == 64, "W4A8 tile K is 64");
    static_assert(NUM_WARPS == 4 && N_WAVES_PIN == 4, "W4 is 4 N-waves");
    static_assert(PIPE_STAGE == 2, "HIPC production path is STAGES=2");
    static_assert(K % 128 == 0, "HIPC k_loop is size_k/128");

    constexpr int K_GROUPS = K / GROUP_SIZE;
    static_assert(K % GROUP_SIZE == 0, "K must be a multiple of the group");
    static_assert(GROUP_SIZE % 128 == 0, "GROUP_SIZE must be a multiple of 128");
    static_assert((K / 128) % K_GROUPS == 0, "each group is a whole number of kloops");
    constexpr int kScaleStride = K_GROUPS + 1;

    using Geom = W4A8WaveGeom<BLOCK_M, BLOCK_N, WARP_N, NUM_WARPS, N_WAVES_PIN>;
    static_assert(Geom::N_WAVES == 4 && Geom::HIP_BLOCK_N == 128 && Geom::N_LOOP_NUM == 4,
                  "W4: HIP_BLOCK_N=128, N_LOOP=4");
    static_assert(Geom::WARP_M == 64 && Geom::M_WAVES == 1, "BM=64 W4 does not split M");

    using namespace hipc_w4a8;
    using Element = char;
    using scalar_t = __hip_bfloat16;

    constexpr int N_WAVES = Geom::N_WAVES;
    constexpr int HIP_BLOCK_N = Geom::HIP_BLOCK_N;
    constexpr int N_LOOP_NUM = Geom::N_LOOP_NUM;
    constexpr int WARP_M = Geom::WARP_M;
    constexpr int WARP_K = BLOCK_K;
    constexpr int STAGES = PIPE_STAGE;
    constexpr int mfma_m = 16;
    constexpr int mfma_n = 16;

    const uint32_t math_tid = threadIdx.x - math_warp_offset;
    const int warp_id_vec = static_cast<int>(math_tid / kWarpSize);
    const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
    const int warp_n_id = warp_id % N_WAVES;
    const int warp_m_id = warp_id / N_WAVES;
    const int lane_id = static_cast<int>(math_tid % kWarpSize);
    const int row_id = lane_id % 16;
    const int col_id = lane_id / 16;

    Element* input_lds = reinterpret_cast<Element*>(a_lds)
        + warp_m_id * WARP_M * WARP_K * STAGES;
    Element* qweight_lds = input_lds;

    union_vec_opt<Element, WARP_K / 4> A_reg[WARP_M / mfma_m][STAGES];
    union_vec_opt<Element, WARP_K / 4> B_reg[WARP_N / mfma_n][2][STAGES];

    const int block_m_base = tile_m * BLOCK_M;
    const int bidx = tile_m * Geom::M_WAVES + warp_m_id;
    const int size_n = N;
    const int size_k = K;
    constexpr int stride_asm = K_GROUPS;

    const Element* g_input = reinterpret_cast<const Element*>(matrixA);
    const Element* g_qweight = reinterpret_cast<const Element*>(matrixB)
        + static_cast<int64_t>(tile_n) * 32 * BLOCK_N;
    float* g_input_scale = const_cast<float*>(matrixA_scale);
    float* g_weight_scale = const_cast<float*>(matrixB_scale)
        + static_cast<int64_t>(tile_n) * BLOCK_N;
    scalar_t* g_output = reinterpret_cast<scalar_t*>(MatrixC)
        + static_cast<int64_t>(tile_n) * BLOCK_N;

    // KA-W4A8-G768-RESCALE: only slot 0 (s_last) is consumed by the epilogue.
    // The K-group boundary ratios are read straight from the A-scale buffer in
    // the scale_group loop below, so the shared table no longer needs g>0 slots.
    // Invalid rows stay 1 so the epilogue multiplies them by a neutral scale.
    for (int row = static_cast<int>(math_tid); row < BLOCK_M; row += NUM_WARPS * kWarpSize) {
    if constexpr (kL2Opt & 4) {
        smem_scale[row]=(row<valid_m)?g_input_scale[row*stride_asm+K_GROUPS-1]:1.f;
        for(int g=1;g<K_GROUPS;++g)
            smem_scale[g*64+row]=(row<valid_m)?g_input_scale[row*stride_asm+g-1]*__frcp_rn(g_input_scale[row*stride_asm+g]):1.f;
    } else {
        smem_scale[row * kScaleStride] = (row < valid_m)
            ? g_input_scale[row * stride_asm + (K_GROUPS - 1)]
            : 1.0f;
    }
    }
    __syncthreads();

    intx4 C_reg[N_LOOP_NUM][(WARP_M / 16) * (WARP_N / 16)] = {0, 0, 0, 0};
    __builtin_amdgcn_sched_barrier(0);

    if constexpr (kL2Opt & 16) {
    auto boundary=[&](int step) {
        constexpr int Steps=GROUP_SIZE/128;
        if(step>0 && step%Steps==0)
            l2_rescale_experiment<K_GROUPS,WARP_M/16,N_LOOP_NUM,WARP_N/16,kL2Opt>(
                C_reg,g_input_scale,smem_scale,step/Steps,valid_m,row_id);
    };
    gemm_nt_marlin_prefill_w4a8<false,0,0,N_WAVES,WARP_M,HIP_BLOCK_N,BLOCK_K,
        WARP_M,WARP_N,WARP_K,STAGES,1,1,0,Element,scalar_t,N_LOOP_NUM,true,1,0,true>(
        g_input,g_qweight,input_lds,qweight_lds,nullptr,g_weight_scale,valid_m,
        A_reg,B_reg,C_reg,warp_n_id,size_k,size_k,1,1,size_n,1,1,0,bidx,0,boundary);
    __syncthreads();
    } else {
    #pragma unroll 1
    for (int scale_group = 0; scale_group < K_GROUPS; ++scale_group) {
        if (scale_group > 0) {
    if constexpr (kL2Opt) {
            l2_rescale_experiment<K_GROUPS,WARP_M/16,N_LOOP_NUM,WARP_N/16,kL2Opt>(
                C_reg,g_input_scale,smem_scale,scale_group,valid_m,row_id);
    } else {
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); ++min_tile_m) {
                const int row = min_tile_m * mfma_m + row_id;
                // KA-W4A8-G768-RESCALE: take the two group scales straight from
                // the A-scale buffer. The shared ratio slots read back as 0 for
                // the 3-group layout, which zeroed the int32 accumulator at
                // every K-group boundary and dropped the first two groups.
                const float s_prev = g_input_scale[row * stride_asm + scale_group - 1];
                const float s_cur  = g_input_scale[row * stride_asm + scale_group];
                const float ratio = (row < valid_m)
                    ? s_prev * __frcp_rn(s_cur) : 1.0f;
                // PK-MUL-RESCALE: one ratio, two adjacent int32 lanes.
                float2 ratio_pair;
                ratio_pair.x = ratio;
                ratio_pair.y = ratio;
                #pragma unroll
                for (int n_loop = 0; n_loop < N_LOOP_NUM; ++n_loop) {
                    #pragma unroll
                    for (int pair_id = 0; pair_id < (WARP_N / mfma_n); ++pair_id) {
                        const int tile_idx = min_tile_m * (WARP_N / mfma_n) + pair_id;
                        #pragma unroll
                        for (int reg_id = 0; reg_id < 4; reg_id += 2) {
                            float2 a;
                            a.x = static_cast<float>(C_reg[n_loop][tile_idx][reg_id]);
                            a.y = static_cast<float>(C_reg[n_loop][tile_idx][reg_id + 1]);
                            a = w4a8_pk_mul_f32(a, ratio_pair);
                            C_reg[n_loop][tile_idx][reg_id] = __float2int_rn(a.x);
                            C_reg[n_loop][tile_idx][reg_id + 1] = __float2int_rn(a.y);
                        }
                    }
                }
            }
    }
        }
        gemm_w4a8_w4_one_kgroup<K_GROUPS, N_WAVES, WARP_M, HIP_BLOCK_N, BLOCK_K,
                                WARP_N, WARP_K, STAGES, N_LOOP_NUM>(
            g_input, g_qweight, input_lds, qweight_lds,
            /*g_input_scale=*/nullptr, g_weight_scale,
            valid_m, A_reg, B_reg, C_reg, warp_n_id,
            size_k, size_n, bidx, scale_group);
        __syncthreads();
    }
    }
    __builtin_amdgcn_sched_barrier(0);

    // B scale after MMA, same as the channelwise body. Host already passed /16.
    float b_scale_dwordx4[N_LOOP_NUM][8];
    #pragma unroll
    for (int n_loop = 0; n_loop < N_LOOP_NUM; n_loop++) {
        const int scale_base = HIP_BLOCK_N * n_loop + warp_n_id * WARP_N + col_id * 8;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            b_scale_dwordx4[n_loop][i] = g_weight_scale[scale_base + i];
        }
    }
    vmcnt_only_wait(0);

    const int slice_row0 = block_m_base + warp_m_id * WARP_M;
    const bool full_direct_block = slice_row0 + WARP_M <= valid_m;
    auto store_direct_row = [&](int n_loop, int min_tile_m, int row) {
        const float a_scale_value = smem_scale[(kL2Opt&4)?row:row*kScaleStride];
        vec_element_8<scalar_t> packed_store_value;
        const int tile_idx = min_tile_m * (WARP_N / mfma_n);
        #pragma unroll
        for (int reg_id = 0; reg_id < 4; reg_id++) {
            #pragma unroll
            for (int pair_id = 0; pair_id < 2; pair_id++) {
                const int acc = C_reg[n_loop][tile_idx + pair_id][reg_id];
                const float scaled = static_cast<float>(acc) *
                                     a_scale_value *
                                     b_scale_dwordx4[n_loop][reg_id * 2 + pair_id];
                packed_store_value.data[reg_id * 2 + pair_id] =
                    b32_to_b16<scalar_t>(scaled);
            }
        }
        const int n_index = HIP_BLOCK_N * n_loop + warp_n_id * WARP_N + col_id * 8;
        *reinterpret_cast<vec_element_8<scalar_t>*>(
            &g_output[row * C_stride + n_index]) = packed_store_value;
    };

    if (full_direct_block) {
        #pragma unroll
        for (int n_loop = 0; n_loop < N_LOOP_NUM; n_loop++) {
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); min_tile_m++) {
                const int row = slice_row0 + min_tile_m * mfma_m + row_id;
                store_direct_row(n_loop, min_tile_m, row);
            }
        }
    } else {
        #pragma unroll
        for (int n_loop = 0; n_loop < N_LOOP_NUM; n_loop++) {
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); min_tile_m++) {
                const int row = slice_row0 + min_tile_m * mfma_m + row_id;
                if (row < valid_m) {
                    store_direct_row(n_loop, min_tile_m, row);
                }
            }
        }
    }
    (void)M;
}

}  // namespace deep_gemm::mega::w4a8
