// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// BM=64 W4 L1 epilogue with ONE INT8 quant scale per grouped N tiles.
//
// KA-W4A8-G768-QUANT: three consecutive n_blk tiles of the same (expert, m)
// share one scale. The production BM64 kernel selects this epilogue when
// kL1NGroup > 1; kL1NGroup == 1 uses one scale per 256 columns instead.
//
// Flow per CTA (one 768 group = n_blk 3g, 3g+1, 3g+2):
//   sub 0: GEMM -> SiLU -> park s as bf16 in tmp[0], running |max| in VGPR
//   sub 1: GEMM -> SiLU -> park s as bf16 in tmp[1], running |max| in VGPR
//   sub 2: GEMM -> SiLU -> keep s in s_reg, running |max| in VGPR
//   then ONE cross-wave amax reduce, one scale, and three quantize+store.
//
// Only sub 0/1 round-trip through global. The writer and the reader of a
// given 8-value chunk are the same thread (the column index depends on
// warp_n_id / col_id / half only), so no cross-thread sync is needed.
// The caller must keep `tmp` alive until this function returns; the UT owns
// one 2 x 64 x 256 bf16 block per CTA.

#include "gemm_device_w4a8.cuh"
#include "../activation_device.cuh"

namespace deep_gemm::mega::w4a8 {

// bf16 -> fp32 is exact: bf16 is the top half of an fp32.
__device__ __forceinline__ float w4a8_bf16_bits_to_f32(uint32_t bits) {
    union {
        uint32_t u;
        float f;
    } v;
    v.u = (bits & 0xffffu) << 16;
    return v.f;
}

// BMZ-w4a8: RNE fp32 -> bf16 bits. gfx936 (BW200) has no v_cvt_pk_bf16_f32,
// so the fallback below reproduces the same round-to-nearest-even in integer
// arithmetic (u + 0x7fff + lsb) >> 16.
__device__ __forceinline__ uint32_t w4a8_f32_to_bf16_rne_bits(float f) {
    union {
        uint32_t u;
        float f;
    } v;
    v.f = f;
    return (v.u + 0x7fffu + ((v.u >> 16) & 1u)) >> 16;
}

// Two fp32 -> one dword holding two RNE bf16 (low half = lo). One instruction
// instead of two v_cvt_bf16_f32 plus a shift/or (and no sched_barrier pair,
// which hipc_w4a8::b32_to_b16 carries). gfx938 v_cvt_pk_bf16_f32 is bit-exact
// RNE on both halves (report/w4a8_silu_narrow §4).
__device__ __forceinline__ uint32_t w4a8_bf16x2_bits(float lo, float hi) {
#if defined(__gfx938__)
    uint32_t out;
    asm volatile("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(out) : "v"(lo), "v"(hi));
    return out;
#else
    return w4a8_f32_to_bf16_rne_bits(lo) |
           (w4a8_f32_to_bf16_rne_bits(hi) << 16);
#endif
}

// One dword of parked bf16 -> two INT8 codes packed in the low 16 bits.
// Explicit dword packing on purpose: indexing a 16-byte vector by a loop
// variable is lowered as a broadcast on this target.
__device__ __forceinline__ uint32_t w4a8_park_codes(uint32_t bf2, float inv_scale) {
    const float lo = w4a8_bf16_bits_to_f32(bf2 & 0xffffu) * inv_scale;
    const float hi = w4a8_bf16_bits_to_f32(bf2 >> 16) * inv_scale;
    const int8_t qlo = static_cast<int8_t>(fminf(fmaxf(nearbyintf(lo), -127.0f), 127.0f));
    const int8_t qhi = static_cast<int8_t>(fminf(fmaxf(nearbyintf(hi), -127.0f), 127.0f));
    return static_cast<uint32_t>(static_cast<uint8_t>(qlo)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(qhi)) << 8);
}

// KA-W4A8-G768-UNIFORM-PTR: every pointer this epilogue receives is identical
// on all lanes of the CTA -- they come from the scheduler cursor (`m_idx`,
// `n_blk`, `expert_idx`), from `slices.*` (written by thread 0 into LDS before
// the __syncthreads of the caller) and from `local_buffer` + blockIdx.x. The
// compiler cannot see that, so the kL1NGroup=3 instance keeps all 64-bit
// pointers live in VGPRs across the K loop and spills 15 dwords (ScratchSize
// 64 B). readfirstlane moves each half to an SGPR; the value does not change,
// so the output stays bit-identical.
template <typename T>
__device__ __forceinline__ T* w4a8_uniform_ptr(T* p) {
    const uint64_t v = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return reinterpret_cast<T*>((static_cast<uint64_t>(hi) << 32) | lo);
}

// Caller passes A, A_scale, B and B_scale already sliced to this CTA:
//   A at row0, B at (3 * group_idx) * 32 * BLOCK_N, B_scale at 3 * group_idx * BLOCK_N.
// out_col_base = 3 * 256 * group_idx. sf_stride = N / 1536 (groups/row).
// tmp = (N_SUB - 1) x [64][256] bf16, row-major, 16-byte aligned.
template <int BLOCK_M = 64, int BLOCK_N = 512, int BLOCK_K = 64,
          int WARP_N = 32, int NUM_WARPS = 4, int PIPE_STAGE = 2,
          int N_WAVES_PIN = 4, int N_SUB = 3>
__forceinline__ __device__ void gemm_w4a8_bm64_silu_quant_g768(
    const int8_t* __restrict__ matrixA,
    const int8_t* __restrict__ matrixB,
    const float* __restrict__ matrixA_scale,
    const float* __restrict__ matrixB_scale,
    int32_t valid_m,
    int size_n,
    int size_k,
    int8_t* __restrict__ y_i8,
    float* __restrict__ y_sf,
    int32_t out_col_base,
    int32_t group_idx,
    int32_t ih,
    int32_t sf_stride,
    char* a_lds,
    __hip_bfloat16* __restrict__ tmp,
    float activation_clamp,
    bool fast_math)
{
    static_assert(BLOCK_M == 64 && BLOCK_N == 512, "silu-quant UT is the W4 tile");
    static_assert(WARP_N == 32 && BLOCK_K == 64 && PIPE_STAGE == 2, "W4A8 tile");
    static_assert(NUM_WARPS == 4 && N_WAVES_PIN == 4, "W4 is 4 N-waves");
    static_assert(N_SUB >= 2 && N_SUB <= 4,
                  "KA-W4A8-L1-NGROUP: the L1 quant group is 2, 3 or 4 n_blk");

    // KA-W4A8-G768-UNIFORM-PTR: see w4a8_uniform_ptr. `valid_m` is the eighth
    // CTA-uniform value; it gates rows, so it must agree on all lanes.
    matrixA = w4a8_uniform_ptr(matrixA);
    matrixB = w4a8_uniform_ptr(matrixB);
    matrixA_scale = w4a8_uniform_ptr(matrixA_scale);
    matrixB_scale = w4a8_uniform_ptr(matrixB_scale);
    y_i8 = w4a8_uniform_ptr(y_i8);
    y_sf = w4a8_uniform_ptr(y_sf);
    tmp = w4a8_uniform_ptr(tmp);
    valid_m = static_cast<int32_t>(
        __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(valid_m)));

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
    constexpr int MIN_TILES = WARP_M / mfma_m;
    constexpr bool DIRECT_DWORDX4 = true;
    constexpr int kSubCols = BLOCK_N / 2;                 // 256 output columns
    constexpr int kParkSubs = N_SUB - 1;
    constexpr int64_t kParkElems = int64_t(BLOCK_M) * kSubCols;

    const uint32_t math_tid = threadIdx.x;
    const int warp_id_vec = static_cast<int>(math_tid / kWarpSize);
    const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
    const int warp_n_id = warp_id;
    // KA-W4A8-BM64-SPILL23: non-const so the post-MMA asm can re-birth them.
    int lane_id = static_cast<int>(math_tid % kWarpSize);
    int row_id = lane_id % 16;
    int col_id = lane_id / 16;

    Element* input_lds = reinterpret_cast<Element*>(a_lds);
    Element* qweight_lds = input_lds;

    const Element* g_input = reinterpret_cast<const Element*>(matrixA);
    // KA-W4A8-GU-INTERLEAVE: TILE256 per 512-column tile.
    const Element* g_qweight = reinterpret_cast<const Element*>(matrixB);
    float* g_input_scale = const_cast<float*>(matrixA_scale);
    float* g_weight_scale = const_cast<float*>(matrixB_scale);

    // s of the running sub-tile: kept across the amax barrier, exactly like
    // the 256-column version. Sub 0/1 are parked before the next GEMM
    // overwrites it.
    float s_reg[MIN_TILES][2][8];
    // KA-W4A8-G768-QUANT: running |max| over the three sub-tiles. One set of
    // MIN_TILES floats; the quant only needs max(a0, a1, a2).
    float part[MIN_TILES];
    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
        part[min_tile_m] = 0.0f;
    }

    constexpr int kAIssueLimit = 0;
    constexpr bool kAWarBarrier = false;

    // KA-W4A8-G768-QUANT: one copy of the GEMM body. A full unroll would
    // triplicate it; the sub-tile index stays a runtime value.
    #pragma unroll 1
    for (int sub = 0; sub < N_SUB; ++sub) {
        const Element* g_qweight_sub = g_qweight
            + static_cast<int64_t>(sub) * 32 * BLOCK_N;
        float* g_weight_scale_sub = g_weight_scale
            + static_cast<int64_t>(sub) * BLOCK_N;

        union_vec_opt<Element, WARP_K / 4> A_reg[MIN_TILES][STAGES];
        union_vec_opt<Element, WARP_K / 4> B_reg[WARP_N / mfma_n][2][STAGES];
        intx4 C_reg[N_LOOP_NUM][(WARP_M / 16) * (WARP_N / 16)] = {0, 0, 0, 0};
        __builtin_amdgcn_sched_barrier(0);
        if constexpr ((DG_W4A8_L1_OPT & 2) != 0) {
            l1_experiment::gemm_bm64(g_input,g_qweight_sub,input_lds,valid_m,size_k,size_n,warp_id,C_reg);
        } else {
        gemm_nt_marlin_prefill_w4a8<
            false, 0, 0, N_WAVES,
            WARP_M, HIP_BLOCK_N, BLOCK_K,
            WARP_M, WARP_N, WARP_K,
            STAGES, /*GROUP_N=*/1, /*GROUP_K=*/1, /*SIZE_K=*/0,
            Element, scalar_t, N_LOOP_NUM, DIRECT_DWORDX4, /*SPLIT_K=*/1,
            kAIssueLimit, kAWarBarrier, NoKBoundary, ((DG_W4A8_L1_OPT & 1) != 0), ((DG_W4A8_RUNTIME_OPT & 16) != 0)>(
                g_input, g_qweight_sub, input_lds, qweight_lds,
                g_input_scale, g_weight_scale_sub,
                valid_m, A_reg, B_reg, C_reg, warp_n_id,
                size_k, size_k,
                /*stride_asm=*/1, /*stride_ask=*/1, size_n,
                /*stride_bsn=*/1, /*stride_bsk=*/1,
                /*expert_id=*/0, /*bidx=*/0, /*k_group=*/0);
        }
        __builtin_amdgcn_sched_barrier(0);
        // KA-W4A8-BM64-SPILL23: birth the ids after the K loop.
        asm volatile("" : "+v"(row_id), "+v"(col_id), "+v"(lane_id) :: "memory");

        // Share the GEMM body; specialize only its epilogue for full rows.
        auto consume_gemm = [&]<bool FullM>() {
        // DIV_ACC16 is false: host passed B_scale/16.
        float b_scale_dwordx4[N_LOOP_NUM][8];
        #pragma unroll
        for (int n_loop = 0; n_loop < N_LOOP_NUM; n_loop++) {
            const int scale_base = HIP_BLOCK_N * n_loop + warp_n_id * WARP_N + col_id * 8;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                b_scale_dwordx4[n_loop][i] = g_weight_scale_sub[scale_base + i];
            }
        }
        vmcnt_only_wait(0);

        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
            const int row = min_tile_m * mfma_m + row_id;
            const bool row_ok = FullM || row < valid_m;
            const float a_scale_value = row_ok ? g_input_scale[row] : 0.0f;
            float lane_amax = 0.0f;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int n_gate = half;
                const int n_up = half + 2;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int reg_id = i >> 1;
                    const int pair_id = i & 1;
                    const int tile_idx = min_tile_m * (WARP_N / mfma_n) + pair_id;
                    // KA-W4A8-SILU-ON-CREG / KA-W4A8-SILU-PAIR: NLOOP02
                    const float g = static_cast<float>(C_reg[n_gate][tile_idx][reg_id]) *
                                    a_scale_value * b_scale_dwordx4[n_gate][i];
                    const float u = static_cast<float>(C_reg[n_up][tile_idx][reg_id]) *
                                    a_scale_value * b_scale_dwordx4[n_up][i];
                    const float s = row_ok
                        ? deep_gemm::mega::hcu::swiglu_nv(g, u, activation_clamp, fast_math)
                        : 0.0f;
                    s_reg[min_tile_m][half][i] = s;
                    lane_amax = fmaxf(lane_amax, fabsf(s));
                }
            }
            // Row r sits on lanes {r, r+16, r+32, r+48}.
            lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 16));
            lane_amax = fmaxf(lane_amax, __shfl_xor(lane_amax, 32));
            part[min_tile_m] = fmaxf(part[min_tile_m], lane_amax);
        }

        if (sub < N_SUB - 1) {
            // KA-W4A8-G768-PARK: same thread reads this back later.
            scalar_t* park = tmp + static_cast<int64_t>(sub) * kParkElems;
            #pragma unroll
            for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
                const int row = min_tile_m * mfma_m + row_id;
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    uint4 raw;
                    raw.x = w4a8_bf16x2_bits(s_reg[min_tile_m][half][0], s_reg[min_tile_m][half][1]);
                    raw.y = w4a8_bf16x2_bits(s_reg[min_tile_m][half][2], s_reg[min_tile_m][half][3]);
                    raw.z = w4a8_bf16x2_bits(s_reg[min_tile_m][half][4], s_reg[min_tile_m][half][5]);
                    raw.w = w4a8_bf16x2_bits(s_reg[min_tile_m][half][6], s_reg[min_tile_m][half][7]);
                    const int n_index = HIP_BLOCK_N * half + warp_n_id * WARP_N + col_id * 8;
                    *reinterpret_cast<uint4*>(
                        park + static_cast<int64_t>(row) * kSubCols + n_index) = raw;
                }
            }
            // Order the park stores before the read-back below. Kept here so
            // the fence is not on the group tail.
            __threadfence_block();
        }
        };
        if constexpr ((DG_W4A8_RUNTIME_OPT & 8)!=0) {
            if (valid_m==64) consume_gemm.template operator()<true>();
            else consume_gemm.template operator()<false>();
        } else consume_gemm.template operator()<false>();

    }

    // KA-W4A8-G768-PRELOAD: pull the whole park area into registers BEFORE the
    // amax barrier. The barrier is a compiler scheduling barrier, so a load
    // left inside the quant tail would expose its full latency after the
    // scale is known. 16 x 16 B = 64 VGPR, all of which are free once the
    // third GEMM's C_reg is dead.
    uint4 preload[kParkSubs][MIN_TILES][2];
    #pragma unroll
    for (int sub = 0; sub < kParkSubs; ++sub) {
        const scalar_t* park = tmp + static_cast<int64_t>(sub) * kParkElems;
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
            const int row = min_tile_m * mfma_m + row_id;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int n_index = HIP_BLOCK_N * half + warp_n_id * WARP_N + col_id * 8;
                preload[sub][min_tile_m][half] = *reinterpret_cast<const uint4*>(
                    park + static_cast<int64_t>(row) * kSubCols + n_index);
            }
        }
    }

    // KA-W4A8-G768-QUANT: one cross-wave reduce for the whole 768 group.
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
    float* smem_amax = reinterpret_cast<float*>(a_lds);
    if (lane_id < 16) {
        #pragma unroll
        for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
            const int row_local = min_tile_m * mfma_m + row_id;
            smem_amax[row_local * NUM_WARPS + warp_id] = part[min_tile_m];
        }
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");

    #pragma unroll
    for (int min_tile_m = 0; min_tile_m < MIN_TILES; ++min_tile_m) {
        const int row = min_tile_m * mfma_m + row_id;
        if (row >= valid_m) {
            continue;
        }
        float row_amax = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            row_amax = fmaxf(row_amax, smem_amax[row * NUM_WARPS + w]);
        }
        const float scale = fmaxf(row_amax, 1.0e-10f) * (1.0f / 127.0f);
        const float inv_scale = __frcp_rn(scale);
        if (warp_id == 0 && lane_id < 16) {
            y_sf[static_cast<int64_t>(row) * sf_stride + group_idx] = scale;
        }
        const int col_id_8 = warp_n_id * WARP_N + col_id * 8;
        // Sub 0/1 come back from the park as bf16; sub 2 is still fp32.
        #pragma unroll
        for (int sub = 0; sub < N_SUB; ++sub) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int n_index = HIP_BLOCK_N * half + col_id_8;
                uint64_t packed = 0;
                if (sub < N_SUB - 1) {
                    const uint4 raw = preload[sub][min_tile_m][half];
                    packed = static_cast<uint64_t>(w4a8_park_codes(raw.x, inv_scale))
                        | (static_cast<uint64_t>(w4a8_park_codes(raw.y, inv_scale)) << 16)
                        | (static_cast<uint64_t>(w4a8_park_codes(raw.z, inv_scale)) << 32)
                        | (static_cast<uint64_t>(w4a8_park_codes(raw.w, inv_scale)) << 48);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float qv = fminf(
                            fmaxf(nearbyintf(s_reg[min_tile_m][half][i] * inv_scale), -127.0f),
                            127.0f);
                        packed |= (static_cast<uint64_t>(static_cast<uint8_t>(
                                       static_cast<int8_t>(qv))) << (i * 8));
                    }
                }
                *reinterpret_cast<uint64_t*>(
                    y_i8 + static_cast<int64_t>(row) * ih + out_col_base
                        + sub * kSubCols + n_index) = packed;
            }
        }
    }
}

}  // namespace deep_gemm::mega::w4a8
