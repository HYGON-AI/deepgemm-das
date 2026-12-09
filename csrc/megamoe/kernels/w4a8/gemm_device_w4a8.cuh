// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// W4A8 channelwise tile for MegaMoE LL.
// Thin adapter around the DTK HIPC kernel (black-box):
//   hipc_w4a8/w4a8_intrinsics.h
//   hipc_w4a8/gemm_nt_marlin_prefill_w4a8.cuh
//
// Same calling convention as gemm_channelwise_tile. Internals match
// DEEPGEMM_W4A8_I8_PERCHANNEL_MARLIN_HIP_NT_MASKED (DIRECT_DWORDX4=true).
//
// Wave geometry for BLOCK_N=256, WARP_N=32 (N32 packed B):
//   default N_WAVES_PIN=0 fills N first:
//     4 waves:  all along N, HIP_BLOCK_N=128, N_LOOP=2, WARP_M=BLOCK_M
//     8 waves:  all along N, HIP_BLOCK_N=256, N_LOOP=1, WARP_M=BLOCK_M
//     16 waves: 2 along M × 8 along N, N_LOOP=1, WARP_M=BLOCK_M/2
//   N_WAVES_PIN=4 keeps DeepGEMM's 4 N-waves (BN=128, N_LOOP=2, WN_eff=64)
//   and replicates that group along M.
//   N_WAVES_PIN=8 with BLOCK_N=512: 8 N-waves, HIP_BLOCK_N=256, N_LOOP=2.
//   Each wave still runs two serial 32-col passes (KA-W4A8-BN512).
//   N_WAVES_PIN=8 with BLOCK_M=64 and BLOCK_N=1024: same 8 N-waves,
//   N_LOOP=4, one-shot WARP_M=64 (KA-W4A8-BM64-ONESHOT). The body is
//   entered directly, not through the 32-row G2S split.
//     8 waves:  M 2 × N 4, WARP_M=BM/2  (BM=32)
//     16 waves: M 4 × N 4, WARP_M=BM/4 (BM=64)
// 16×32 N would be 512, so BM=16 + 16 waves cannot use the default mapping.

#include <algorithm>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "params_w4a8.h"
#include "hipc_w4a8/gemm_nt_marlin_prefill_w4a8.cuh"
#include "hipc_w4a8/gemm_nt_marlin_prefill_w4a8_adbuf.cuh"
#include "hipc_w4a8/gemm_nt_marlin_prefill_w4a8_pingpong.cuh"
#include "hipc_w4a8/gemm_nt_marlin_prefill_w4a8_k4buf.cuh"
#include "hipc_w4a8/gemm_nt_marlin_prefill_w4a8_k4ovl.cuh"
#include "hipc_w4a8/gemm_nt_marlin_prefill_w4a8_k4ovl2.cuh"

namespace deep_gemm::mega::w4a8 {

template <int BLOCK_M, int WARP_K = 64, int STAGES = 2>
constexpr int w4a8_tile_smem_bytes() {
    return BLOCK_M * WARP_K * STAGES;
}

// Pack extra warps along M once N is full (BLOCK_N / WARP_N N-waves),
// unless N_WAVES_PIN pins DeepGEMM's 4 N-waves and sends the rest to M.
// KA-W4A8-FUSED-GEOM: BN=256 WARP_N=32 → 8-wave N_LOOP=1; 16-wave 切 M;
// 4-wave HIP_BLOCK_N=128 N_LOOP=2。BM=16 不能 16-wave（WARP_M=8）。
// KA-W4A8-FUSED-N4-GEOM: N_WAVES_PIN=4 → HIP_BLOCK_N=128 N_LOOP=2，沿 M 复制。
template <int BLOCK_M, int BLOCK_N, int WARP_N, int NUM_WARPS, int N_WAVES_PIN = 0>
struct W4A8WaveGeom {
    static_assert(N_WAVES_PIN == 0 || N_WAVES_PIN == 4 || N_WAVES_PIN == 8 ||
                      N_WAVES_PIN == 12,
                  "N_WAVES_PIN must be 0 (fill N), 4 (DeepGEMM M-extend), "
                  "8 (BN=512), or 12 (BM=64 BN=1536)");
    static constexpr bool kSplitM = (NUM_WARPS * WARP_N > BLOCK_N);
    static constexpr int N_WAVES = (N_WAVES_PIN > 0)
        ? N_WAVES_PIN
        : (kSplitM ? (BLOCK_N / WARP_N) : NUM_WARPS);
    static constexpr int M_WAVES = NUM_WARPS / N_WAVES;
    static constexpr int HIP_BLOCK_N = N_WAVES * WARP_N;
    static constexpr int N_LOOP_NUM = BLOCK_N / HIP_BLOCK_N;
    static constexpr int WARP_M = BLOCK_M / M_WAVES;
};

// gfx938 `buffer_load ... lds` m0 is a 12-bit byte address: A G2S that
// lives outside [0, 4096) wraps. With BK=64 STAGES=2 that caps one inner
// call at BLOCK_M=32 (and a 16-wave M-group offset at +2048, not +4096).
// Larger tiles (BM=64) run as sequential 32-row inner calls.
// KA-W4A8-LDS-SHARED-A: the A staging LDS (BLOCK_M*BLOCK_K*PIPE_STAGE bytes,
// 256-aligned) is allocated by the CALLER and passed as a_lds, so the L1/L2
// instantiations inside one kernel share a single buffer instead of one
// function-static copy per instantiation.
// KA-W4A8-GEMM-ADBUF: A_DBUF=true 时 a_lds 是两倍大小（2 × BLOCK_M*BLOCK_K*PIPE_STAGE），
// 计算体换成 gemm_nt_marlin_prefill_w4a8_adbuf。默认 false，原路径不变。
// KA-W4A8-GEMM-PINGPONG: A_PINGPONG=true 时 a_lds 同样是两倍大小，计算体换成
// gemm_nt_marlin_prefill_w4a8_pingpong（A 两块交替，每个 kloop 2 道 s_barrier，
// wave 8–11 在第 3 轮 MMA 之前发 G2S）。默认 false，原路径不变。
// KA-W4A8-GEMM-K4BUF: A_K4=true 时 a_lds 是四倍大小（4 个 kloop），计算体换成
// gemm_nt_marlin_prefill_w4a8_k4buf。默认 false，原路径不变。
// KA-W4A8-GEMM-K4OVL: A_K4_OVL=1 时同样是四块 A，计算体换成
// gemm_nt_marlin_prefill_w4a8_k4ovl。默认 0。生产实例不传这个参数。
// KA-W4A8-GEMM-K4OVL2: A_K4_OVL=2 时计算体换成 gemm_nt_marlin_prefill_w4a8_k4ovl2。
// team 0 在 step 13 之后发 G2S，B 缓冲 4 格并跨组预取。生产实例不传这个参数。
template <int32_t N, int K,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_N, int NUM_WARPS, int PIPE_STAGE, int N_WAVES_PIN = 0, int SPLIT_K = 1,
          bool DIV_ACC16 = true, bool A_DBUF = false, bool A_PINGPONG = false,
          bool A_K4 = false, int A_K4_OVL = 0>
__device__ void gemm_w4a8_channelwise_tile_body(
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
    char* a_lds);

// Real call boundary so BM=64's two inner BM=32 launches cannot CSE A/B
// registers or delete vmcnt_wait(0) across n_blk. Inlining them into the
// fused n_blk loop left warps 4-7 (A_index%4 aliases) stale after n_blk 0.
template <int32_t N, int K,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_N, int NUM_WARPS, int PIPE_STAGE, int N_WAVES_PIN = 0,
          bool DIV_ACC16 = true>
__attribute__((noinline))
__device__ void gemm_w4a8_channelwise_tile_isolated(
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
    char* a_lds)
{
    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
    gemm_w4a8_channelwise_tile_body<N, K, BLOCK_M, BLOCK_N, BLOCK_K,
                                    WARP_N, NUM_WARPS, PIPE_STAGE, N_WAVES_PIN,
                                    /*SPLIT_K=*/1, DIV_ACC16>(
        matrixA, matrixB, matrixA_scale, matrixB_scale,
        tile_m, tile_n, valid_m, MatrixC, M, math_warp_offset, C_stride, a_lds);
}

// KA-W4A8-BM64-4W-INLINE: BM=64 one-shot that inlines the body into the kernel
// instead of crossing the noinline isolated() boundary. The swappc device-call
// ABI delivers the pointer args in VGPRs, so the K loop keeps address VGPRs
// live next to the 128 int32 accumulators and the callee spills to scratch:
// .vgpr_count 248 vs DeepGEMM contiguous 192 on the W4 tile. The call boundary
// is load-bearing for the fused multi-n_blk loop (compiler drops vmcnt_wait
// across n_blk; warps 4-7 then read stale A). A single tile per CTA does not
// have that loop, so this oneshot is inlined for both:
//   W4: NUM_WARPS=4, N_WAVES_PIN=4, BLOCK_N=512, N_LOOP=4, A_ISSUE_LIMIT=0
//   W8: NUM_WARPS=8, N_WAVES_PIN=8, BLOCK_N=1024, N_LOOP=4 (KA-W4A8-VGPR192-W8)
// W8 keeps the same per-thread accumulator set (N_LOOP=4). The extra four
// waves only cover the next 128 columns of each pass (HIP_BLOCK_N 128→256).
// PIN=8 still sets A_ISSUE_LIMIT=4 and the LDS WAR barrier inside the body.
// The fused multi-n_blk path must keep isolated().
// KA-W4A8-GEMM-ADBUF: A_DBUF 只转发给 body，见 body 的断言。
// KA-W4A8-GEMM-PINGPONG: A_PINGPONG 同样只转发给 body。
// KA-W4A8-GEMM-K4BUF: A_K4 同样只转发给 body。
// KA-W4A8-GEMM-K4OVL: A_K4_OVL 同样只转发给 body。
template <int32_t N, int K,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_N, int NUM_WARPS, int PIPE_STAGE, int N_WAVES_PIN = 0,
          bool DIV_ACC16 = true, bool A_DBUF = false, bool A_PINGPONG = false,
          bool A_K4 = false, int A_K4_OVL = 0>
__forceinline__ __device__ void gemm_w4a8_channelwise_tile_oneshot(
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
    char* a_lds)
{
    asm volatile("s_waitcnt vmcnt(0)\n\ts_barrier" ::: "memory");
    gemm_w4a8_channelwise_tile_body<N, K, BLOCK_M, BLOCK_N, BLOCK_K,
                                    WARP_N, NUM_WARPS, PIPE_STAGE, N_WAVES_PIN,
                                    /*SPLIT_K=*/1, DIV_ACC16, A_DBUF, A_PINGPONG, A_K4, A_K4_OVL>(
        matrixA, matrixB, matrixA_scale, matrixB_scale,
        tile_m, tile_n, valid_m, MatrixC, M, math_warp_offset, C_stride, a_lds);
}

template <int32_t N, int K,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_N, int NUM_WARPS, int PIPE_STAGE, int N_WAVES_PIN = 0, int SPLIT_K = 1>
__device__ void gemm_w4a8_channelwise_tile(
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
    char* a_lds)
{
    constexpr int kG2sLdsWindow = 4096;
    constexpr int kMaxInnerM = kG2sLdsWindow / (BLOCK_K * PIPE_STAGE);
    static_assert(kMaxInnerM == 32, "BK=64 STAGES=2 → 32-row G2S window");
    // KA-W4A8-FUSED-INNER32: fill-N BM>32 连续 inner 32。fused-L1 UT 已不再实例化
    // 8 N-wave；本分支仅在生产 PIN=0 且 BM>32 时仍可能走到。
    using InnerGeom =
        W4A8WaveGeom<kMaxInnerM, BLOCK_N, WARP_N, NUM_WARPS, N_WAVES_PIN>;
    if constexpr (BLOCK_M > kMaxInnerM && InnerGeom::WARP_M % 16 == 0) {
        static_assert(BLOCK_M % kMaxInnerM == 0,
                      "BLOCK_M must be a multiple of 32 to chunk past the 4KB G2S window");
        #pragma unroll 1
        for (int chunk = 0; chunk < BLOCK_M / kMaxInnerM; ++chunk) {
            const int row0 = chunk * kMaxInnerM;
            const int32_t left = valid_m - row0;
            if (left <= 0) {
                break;
            }
            const int32_t chunk_valid = (left < kMaxInnerM) ? left : kMaxInnerM;
            __syncthreads();
            gemm_w4a8_channelwise_tile_isolated<N, K, kMaxInnerM, BLOCK_N, BLOCK_K,
                                                WARP_N, NUM_WARPS, PIPE_STAGE, N_WAVES_PIN>(
                matrixA + static_cast<int64_t>(row0) * K,
                matrixB,
                matrixA_scale + row0,
                matrixB_scale,
                /*tile_m=*/0, tile_n, chunk_valid,
                MatrixC + static_cast<int64_t>(row0) * C_stride,
                M, math_warp_offset, C_stride, a_lds);
            __syncthreads();
        }
        return;
    } else {
        gemm_w4a8_channelwise_tile_body<N, K, BLOCK_M, BLOCK_N, BLOCK_K,
                                        WARP_N, NUM_WARPS, PIPE_STAGE, N_WAVES_PIN, SPLIT_K>(
            matrixA, matrixB, matrixA_scale, matrixB_scale,
            tile_m, tile_n, valid_m, MatrixC, M, math_warp_offset, C_stride, a_lds);
    }
}

// SPLIT_K=2：把 4 个 N-wave 加倍成 8 wave。wave 0–3 / 4–7 各算一半 K，
// 列映射仍是 N4（HIP_BLOCK_N=128，N_LOOP=2）。M 不拆：
//   BM=16 → WARP_M=16；BM=32 → WARP_M=32；BM=64 → WARP_M=64。
// 这不是 split_k=1 的 M2×N4 / M4×N4。
// KA-W4A8-N4-SPLITK / KA-W4A8-N4-SPLITK-BM
template <int32_t N, int K,
          int BLOCK_M, int BLOCK_N, int BLOCK_K,
          int WARP_N, int NUM_WARPS, int PIPE_STAGE, int N_WAVES_PIN, int SPLIT_K,
          bool DIV_ACC16, bool A_DBUF, bool A_PINGPONG, bool A_K4, int A_K4_OVL>
__device__ void gemm_w4a8_channelwise_tile_body(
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
    char* a_lds)
{
    static_assert(WARP_N == 32, "W4A8 packed layout is N32");
    static_assert(BLOCK_K == 64, "W4A8 tile K is 64");
    static_assert(BLOCK_M % 16 == 0, "BLOCK_M must be a multiple of MFMA_M");
    static_assert(K % 128 == 0, "HIPC k_loop is size_k/128");
    static_assert(PIPE_STAGE == 2, "HIPC production path is STAGES=2");

    constexpr int kGeomWarps = (SPLIT_K == 1) ? NUM_WARPS : (NUM_WARPS / SPLIT_K);
    using Geom = W4A8WaveGeom<BLOCK_M, BLOCK_N, WARP_N, kGeomWarps, N_WAVES_PIN>;
    static_assert(SPLIT_K == 1 || SPLIT_K == 2, "SPLIT_K is 1 or 2");
    // KA-W4A8-N4-SPLITK-BM: 8 wave = 两组 4 个 N-wave。BM 整段落在一个 wave 上。
    static_assert(SPLIT_K == 1 ||
                      (NUM_WARPS == 8 && N_WAVES_PIN == 4 &&
                       (BLOCK_M == 16 || BLOCK_M == 32 || BLOCK_M == 64)) ||
                      (NUM_WARPS == 16 && N_WAVES_PIN == 8 &&
                       (BLOCK_M == 16 || BLOCK_M == 32)),
                  "SPLIT_K=2 doubles an N-wave group: N4 8w BM=16/32/64, or bn512 16w BM=16/32");
    // KA-W4A8-BM64-ONESHOT: PIN=8 stays 8 N-waves and HIP_BLOCK_N=256.
    // BN=512 keeps N_LOOP=2. BM=64 BN=1024 keeps N_LOOP=4 (contiguous's
    // four serial 32-col passes, with the N-wave group doubled).
    static_assert(N_WAVES_PIN != 8 ||
                      (BLOCK_N == 512 && Geom::N_LOOP_NUM == 2) ||
                      (BLOCK_M == 64 && BLOCK_N == 1024 && Geom::N_LOOP_NUM == 4),
                  "N_WAVES_PIN=8 is BN=512 N_LOOP=2, or BM=64 BN=1024 N_LOOP=4");
    // KA-W4A8-UT-BN1536: 12 N-waves, HIP_BLOCK_N=384, N_LOOP=4. Same per-wave
    // tile as W4. PIN=4 and PIN=8 stay on the asserts above.
    static_assert(N_WAVES_PIN != 12 ||
                      (BLOCK_M == 64 && BLOCK_N == 1536 && NUM_WARPS == 12 &&
                       Geom::N_LOOP_NUM == 4),
                  "N_WAVES_PIN=12 is BM=64 BN=1536 N_LOOP=4, 12 warps");
    static_assert(K % (128 * SPLIT_K) == 0, "K must split evenly across 128-wide k loops");
    static_assert(BLOCK_N % WARP_N == 0, "BLOCK_N must be a multiple of WARP_N");
    static_assert(Geom::N_WAVES > 0 && BLOCK_N % Geom::HIP_BLOCK_N == 0,
                  "BLOCK_N must be a multiple of N-wave span");
    static_assert(NUM_WARPS % Geom::N_WAVES == 0,
                  "NUM_WARPS must be a multiple of N-waves (8 for BN=256)");
    static_assert(BLOCK_M % Geom::M_WAVES == 0, "BLOCK_M must split across M-waves");
    static_assert(Geom::WARP_M % 16 == 0,
                  "WARP_M must be a multiple of MFMA_M; BM=16 cannot use 16 waves "
                  "(N32 pack fills BN=256 with 8 N-waves, 16 waves need WARP_M=BM/2)");
    static_assert(Geom::N_LOOP_NUM >= 1, "N_LOOP_NUM must be positive");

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
    constexpr bool DIRECT_DWORDX4 = true;

    const uint32_t math_tid = threadIdx.x - math_warp_offset;
    const int warp_id_vec = static_cast<int>(math_tid / kWarpSize);
    const int warp_id = __builtin_amdgcn_readfirstlane(warp_id_vec);
    // KA-W4A8-FUSED-WAVE: warp_n 吃 32 列; 16-wave 时 warp_m 再切 WARP_M 行。
    const int k_group = (SPLIT_K == 1) ? 0 : (warp_id / N_WAVES);
    const int wave_in_group = (SPLIT_K == 1) ? warp_id : (warp_id % N_WAVES);
    const int warp_n_id = wave_in_group % N_WAVES;
    const int warp_m_id = (SPLIT_K == 1) ? (wave_in_group / N_WAVES) : 0;
    const int lane_id = static_cast<int>(math_tid % kWarpSize);
    const int row_id = lane_id % 16;
    const int col_id = lane_id / 16;

    // KA-W4A8-LDS-SHARED-A: a_lds is caller-allocated (BLOCK_M*BLOCK_K*PIPE_STAGE
    // bytes, 256-aligned); not function-static, so L1/L2 instantiations in one
    // kernel share a single buffer. Caller guarantees it does not alias fused
    // dynamic smem (expert_count / smem_l2_out).
    // 16-wave M-split: each M-group writes its own WARP_M×K×STAGES slice.
    const int lds_group = (SPLIT_K == 1) ? warp_m_id : k_group;
    Element* input_lds = reinterpret_cast<Element*>(a_lds)
        + lds_group * WARP_M * WARP_K * STAGES;
    Element* qweight_lds = input_lds;

    union_vec_opt<Element, WARP_K / 4> A_reg[WARP_M / mfma_m][STAGES];
    union_vec_opt<Element, WARP_K / 4> B_reg[WARP_N / mfma_n][2][STAGES];

    const int block_m_base = tile_m * BLOCK_M;
    const int32_t expert_id = 0;
    // Inner kernel uses bidx * WARP_M as the M origin of this wave's slice.
    const int bidx = tile_m * Geom::M_WAVES + warp_m_id;
    const int size_m = M;
    const int size_n = N;
    const int size_k = K;
    constexpr int stride_asm = 1;
    constexpr int stride_ask = 1;
    const int stride_bse = N;
    const int stride_bsn = 1;
    const int stride_bsk = 1;

    const Element* g_input = reinterpret_cast<const Element*>(matrixA);
    const Element* g_qweight = reinterpret_cast<const Element*>(matrixB)
        + static_cast<int64_t>(tile_n) * 32 * BLOCK_N;
    float* g_input_scale = const_cast<float*>(matrixA_scale);
    float* g_weight_scale = const_cast<float*>(matrixB_scale)
        + static_cast<int64_t>(tile_n) * BLOCK_N;
    scalar_t* g_output = reinterpret_cast<scalar_t*>(MatrixC)
        + static_cast<int64_t>(tile_n) * BLOCK_N;

    intx4 C_reg[N_LOOP_NUM][(WARP_M / 16) * (WARP_N / 16)] = {0, 0, 0, 0};
    __builtin_amdgcn_sched_barrier(0);

    constexpr int SIZE_K = 0;
    constexpr int GROUP_N = 1;
    constexpr int GROUP_K = 1;
    // KA-W4A8-BN512-A: PIN=8 (BN=512 and BM=64 BN=1024) gates A G2S and inserts
    // the LDS WAR barrier. PIN=0/4 keep A_ISSUE_LIMIT=0 so the 4-wave body is unchanged.
    // KA-W4A8-UT-BN1536: PIN=12 shares that gate. warp_id%4 aliases waves 0/4/8.
    constexpr int kAIssueLimit = (N_WAVES_PIN == 8 || N_WAVES_PIN == 12) ? 4 : 0;
    // KA-W4A8-UT-BM128: 恢复 DeepGEMM 在 A G2S 覆写前的栅栏，只对 BM128 生效。
    // PIN=12 opens the same window as PIN=8; PIN=4 stays off.
    constexpr bool kAWarBarrier =
        (N_WAVES_PIN == 8 || N_WAVES_PIN == 12) || (Geom::WARP_M == 128);
    // KA-W4A8-GEMM-ADBUF: 只在 PIN=12 的 BN=1536 UT 上验证过。
    static_assert(!A_DBUF ||
                      (N_WAVES_PIN == 12 && SPLIT_K == 1 && WARP_M == 64 && N_LOOP_NUM == 4),
                  "A_DBUF is the PIN=12 BM=64 BN=1536 N_LOOP=4 body");
    // KA-W4A8-GEMM-PINGPONG: 只在 PIN=12 的 BN=1536 UT 上验证过，不与 A_DBUF 同开。
    static_assert(!A_PINGPONG ||
                      (!A_DBUF && N_WAVES_PIN == 12 && SPLIT_K == 1 && WARP_M == 64 &&
                       N_LOOP_NUM == 4),
                  "A_PINGPONG is the PIN=12 BM=64 BN=1536 N_LOOP=4 body, without A_DBUF");
    // KA-W4A8-GEMM-K4BUF: 只在 PIN=12 的 BN=1536 UT 上走，不与 A_DBUF / A_PINGPONG 同开。
    static_assert(!A_K4 ||
                      (!A_DBUF && !A_PINGPONG && A_K4_OVL == 0 && N_WAVES_PIN == 12 &&
                       SPLIT_K == 1 && WARP_M == 64 && N_LOOP_NUM == 4),
                  "A_K4 is the PIN=12 BM=64 BN=1536 N_LOOP=4 body, without A_DBUF or A_PINGPONG");
    // KA-W4A8-GEMM-K4OVL: 与 A_K4 互斥。k_span = K/128，要求能被 4 整除。
    static_assert(A_K4_OVL == 0 || A_K4_OVL == 1 || A_K4_OVL == 2,
                  "A_K4_OVL is 0, 1 or 2");
    static_assert(A_K4_OVL == 0 ||
                      (!A_DBUF && !A_PINGPONG && !A_K4 && N_WAVES_PIN == 12 && SPLIT_K == 1 &&
                       WARP_M == 64 && N_LOOP_NUM == 4 && (K % 512 == 0)),
                  "A_K4_OVL is the PIN=12 BM=64 BN=1536 body, k_span % 4 == 0, "
                  "without A_DBUF, A_PINGPONG or A_K4");
    if constexpr (A_DBUF) {
        gemm_nt_marlin_prefill_w4a8_adbuf<
            N_WAVES, HIP_BLOCK_N, WARP_M, WARP_N, WARP_K, K, N_LOOP_NUM,
            DIRECT_DWORDX4, kAIssueLimit, Element>(
                g_input, g_qweight, input_lds,
                valid_m, C_reg, warp_n_id, size_n, expert_id, bidx);
    } else if constexpr (A_PINGPONG) {
        // 模板实参与下面的原函数相同，只少 kAWarBarrier。kAIssueLimit=4 在这里表示
        // 最后 4 个 wave 发 G2S，不是 wave 0–3。
        gemm_nt_marlin_prefill_w4a8_pingpong<
            false, 0, 0, N_WAVES,
            WARP_M, HIP_BLOCK_N, BLOCK_K,
            WARP_M, WARP_N, WARP_K,
            STAGES, GROUP_N, GROUP_K, SIZE_K,
            Element, scalar_t, N_LOOP_NUM, DIRECT_DWORDX4, SPLIT_K,
            kAIssueLimit>(
                g_input, g_qweight, input_lds, qweight_lds,
                g_input_scale, g_weight_scale,
                valid_m, A_reg, B_reg, C_reg, warp_n_id,
                size_k, size_k,
                stride_asm, stride_ask, stride_bse, stride_bsn, stride_bsk,
                expert_id, bidx, k_group);
    } else if constexpr (A_K4_OVL == 2) {
        gemm_nt_marlin_prefill_w4a8_k4ovl2<
            false, 0, 0, N_WAVES,
            WARP_M, HIP_BLOCK_N, BLOCK_K,
            WARP_M, WARP_N, WARP_K,
            STAGES, GROUP_N, GROUP_K, SIZE_K,
            Element, scalar_t, N_LOOP_NUM, DIRECT_DWORDX4, SPLIT_K,
            kAIssueLimit>(
                g_input, g_qweight, input_lds, qweight_lds,
                g_input_scale, g_weight_scale,
                valid_m, A_reg, B_reg, C_reg, warp_n_id,
                size_k, size_k,
                stride_asm, stride_ask, stride_bse, stride_bsn, stride_bsk,
                expert_id, bidx, k_group);
    } else if constexpr (A_K4_OVL == 1) {
        gemm_nt_marlin_prefill_w4a8_k4ovl<
            false, 0, 0, N_WAVES,
            WARP_M, HIP_BLOCK_N, BLOCK_K,
            WARP_M, WARP_N, WARP_K,
            STAGES, GROUP_N, GROUP_K, SIZE_K,
            Element, scalar_t, N_LOOP_NUM, DIRECT_DWORDX4, SPLIT_K,
            kAIssueLimit>(
                g_input, g_qweight, input_lds, qweight_lds,
                g_input_scale, g_weight_scale,
                valid_m, A_reg, B_reg, C_reg, warp_n_id,
                size_k, size_k,
                stride_asm, stride_ask, stride_bse, stride_bsn, stride_bsk,
                expert_id, bidx, k_group);
    } else if constexpr (A_K4) {
        gemm_nt_marlin_prefill_w4a8_k4buf<
            false, 0, 0, N_WAVES,
            WARP_M, HIP_BLOCK_N, BLOCK_K,
            WARP_M, WARP_N, WARP_K,
            STAGES, GROUP_N, GROUP_K, SIZE_K,
            Element, scalar_t, N_LOOP_NUM, DIRECT_DWORDX4, SPLIT_K,
            kAIssueLimit>(
                g_input, g_qweight, input_lds, qweight_lds,
                g_input_scale, g_weight_scale,
                valid_m, A_reg, B_reg, C_reg, warp_n_id,
                size_k, size_k,
                stride_asm, stride_ask, stride_bse, stride_bsn, stride_bsk,
                expert_id, bidx, k_group);
    } else {
    gemm_nt_marlin_prefill_w4a8<
        false, 0, 0, N_WAVES,
        WARP_M, HIP_BLOCK_N, BLOCK_K,
        WARP_M, WARP_N, WARP_K,
        STAGES, GROUP_N, GROUP_K, SIZE_K,
        Element, scalar_t, N_LOOP_NUM, DIRECT_DWORDX4, SPLIT_K,
        kAIssueLimit, kAWarBarrier>(
            g_input, g_qweight, input_lds, qweight_lds,
            g_input_scale, g_weight_scale,
            valid_m, A_reg, B_reg, C_reg, warp_n_id,
            size_k, size_k,
            stride_asm, stride_ask, stride_bse, stride_bsn, stride_bsk,
            expert_id, bidx, k_group);
    }
    __builtin_amdgcn_sched_barrier(0);

    if constexpr (SPLIT_K == 2) {
        // 只让 K 后半组把 int32 部分和放进 LDS，前半组留在寄存器里相加。
        // 缓冲按一个 m_tile、一个 n_loop 复用：4 wave × 64 lane × 8 int32 = 8 KB。
        // WARP_M=32/64 时 m_tile 不止一个，必须逐块加，否则行 16 之后缺后一半 K。
        // KA-W4A8-N4-SPLITK-BM
        __shared__ __align__(16) int sk_acc[N_WAVES][64][8];
        #pragma unroll 1
        for (int n_loop = 0; n_loop < N_LOOP_NUM; ++n_loop) {
            #pragma unroll 1
            for (int min_tile_m = 0; min_tile_m < (WARP_M / mfma_m); ++min_tile_m) {
                if (k_group == 1) {
                    #pragma unroll
                    for (int reg_id = 0; reg_id < 4; ++reg_id) {
                        #pragma unroll
                        for (int pair_id = 0; pair_id < (WARP_N / mfma_n); ++pair_id) {
                            const int tile_idx = min_tile_m * (WARP_N / mfma_n) + pair_id;
                            sk_acc[warp_n_id][lane_id][reg_id * 2 + pair_id] =
                                C_reg[n_loop][tile_idx][reg_id];
                        }
                    }
                }
                __syncthreads();
                if (k_group == 0) {
                    #pragma unroll
                    for (int reg_id = 0; reg_id < 4; ++reg_id) {
                        #pragma unroll
                        for (int pair_id = 0; pair_id < (WARP_N / mfma_n); ++pair_id) {
                            const int tile_idx = min_tile_m * (WARP_N / mfma_n) + pair_id;
                            C_reg[n_loop][tile_idx][reg_id] +=
                                sk_acc[warp_n_id][lane_id][reg_id * 2 + pair_id];
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (k_group != 0) {
            return;
        }
    }

    // KA-W4A8-BSCALE-AFTER-MMA: 与 contiguous 相同，B scale 在 MMA 返回后才读。
    // N_LOOP=4 时是 32 个 float。读在 K 循环之前会和 A/B/C 一起活过整个 kloop。
    // split-K 的 k_group!=0 已在上面返回，这里不再设 barrier。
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
        const float a_scale_value = g_input_scale[row * stride_asm];
        vec_element_8<scalar_t> packed_store_value;
        const int tile_idx = min_tile_m * (WARP_N / mfma_n);
        #pragma unroll
        for (int reg_id = 0; reg_id < 4; reg_id++) {
            #pragma unroll
            for (int pair_id = 0; pair_id < 2; pair_id++) {
                // KA-W4A8-DIV16-HOST: DIV_ACC16=false 时与 DeepGEMM contiguous
                // 一致——kernel 不除 16，host 侧传 B_scale/16。acc 恒为 16 的
                // 倍数（nibble 在 int8 高 4 位），两种约定数值相同。
                const int acc = DIV_ACC16
                    ? (C_reg[n_loop][tile_idx + pair_id][reg_id] / 16)
                    : C_reg[n_loop][tile_idx + pair_id][reg_id];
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
}

}  // namespace deep_gemm::mega::w4a8