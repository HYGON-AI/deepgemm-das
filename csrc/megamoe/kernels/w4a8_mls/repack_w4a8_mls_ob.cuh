// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Offline GPU weight repack: HIPC N32 (+ tile256 on L1) -> U1_OFFSET_BIN
// Tile-Major layout + odd-column 16x scale folding.
//
// Input (canonical W4A8 MegaMoE layout from transform_weights_for_mega_moe):
//   w13_v1:  [epr, 2*IH, H/2] int8  (HIPC N32 + tile256_gate_up)
//   w13s_v1: [epr, 2*IH]      fp32  (raw per-channel scale, tile256_gate_up)
//   w2_v1:   [epr, H, IH/2]   int8  (HIPC N32)
//   w2s_v1:  [epr, H]         fp32  (raw per-channel scale)
//
// Output (same byte size as input, zero extra memory):
//   w13_ob_tmaj: [epr, IH/128, H/64, 8, 1024]  int8
//   w13s_tmaj:   [epr, IH/128, 256]            fp32 (even: sf/16, odd: sf)
//   w2_ob_tmaj:  [epr, H/256, IH/64, 8, 1024]  int8
//   w2s_ob:      [epr, H]                      fp32 (even: sf/16, odd: sf)

#include <hip/hip_runtime.h>
#include <cstdint>

namespace deep_gemm::mega::w4a8_mls {

__device__ __forceinline__ void copy_block_v1_to_ob(
    const uint32_t* __restrict__ src_blk_u32,
    uint32_t* __restrict__ dst_blk_u32,
    uint32_t* sm_tmp,
    int tid)
{
    const int cg_v2 = tid >> 6;
    const int n_phys = (tid >> 1) & 31;
    const int k_half32 = tid & 1;
    const int k_g = (k_half32 << 2) | cg_v2;
    sm_tmp[tid] = src_blk_u32[((k_g >> 1) << 6) | (n_phys << 1) | (k_g & 1)];
    __syncthreads();
    if (tid < 64) {
        const uint32_t r0 = sm_tmp[tid * 4 + 0];
        const uint32_t r1 = sm_tmp[tid * 4 + 1];
        const uint32_t r2 = sm_tmp[tid * 4 + 2];
        const uint32_t r3 = sm_tmp[tid * 4 + 3];
        constexpr uint32_t m_hi = 0xf0f0f0f0u;
        constexpr uint32_t m_lo = 0x0f0f0f0fu;
        constexpr uint32_t bias8 = 0x08080808u;
        dst_blk_u32[tid * 4 + 0] = (r0 & m_hi)        | (((r2 >> 4) & m_lo) ^ bias8);
        dst_blk_u32[tid * 4 + 1] = ((r0 << 4) & m_hi) | ((r2 & m_lo)        ^ bias8);
        dst_blk_u32[tid * 4 + 2] = (r1 & m_hi)        | (((r3 >> 4) & m_lo) ^ bias8);
        dst_blk_u32[tid * 4 + 3] = ((r1 << 4) & m_hi) | ((r3 & m_lo)        ^ bias8);
    }
    __syncthreads();
}

__global__ __launch_bounds__(256)
void repack_w13_mls_ob_kernel(
    const int8_t* __restrict__ w13_v1,
    const float* __restrict__ w13s_v1,
    int8_t* __restrict__ w13_ob_tmaj,
    float* __restrict__ w13s_tmaj,
    int n_blk_l1,   // IH / 128
    int k1_stg,     // H / 64
    int l1_n32,     // (2 * IH) / 32
    int l1_n,       // 2 * IH
    float scale_mul)
{
    __shared__ uint32_t sm_tmp[256];
    const int e = blockIdx.x;
    const int t128 = blockIdx.y;
    const int k64 = blockIdx.z;
    const int tid = threadIdx.x;
    const int t256 = t128 >> 1;
    const int sub = t128 & 1;

    #pragma unroll
    for (int band = 0; band < 8; ++band) {
        const int is_up = band >> 2;
        const int b4 = band & 3;
        const int src_n32 = t256 * 16 + is_up * 8 + sub * 4 + b4;
        const int64_t src_off = (int64_t(e) * k1_stg + k64) * (int64_t(l1_n32) * 1024ll)
                              + int64_t(src_n32) * 1024ll;
        const int64_t dst_off = (((int64_t(e) * n_blk_l1 + t128) * k1_stg + k64) * 8 + band) * 1024ll;
        copy_block_v1_to_ob(
            reinterpret_cast<const uint32_t*>(w13_v1 + src_off),
            reinterpret_cast<uint32_t*>(w13_ob_tmaj + dst_off),
            sm_tmp, tid);
    }
    if (k64 == 0) {
        const int is_up = tid >> 7;
        const int c128 = tid & 127;
        const float sm = (tid & 1) ? (scale_mul * 16.0f) : scale_mul;
        const int64_t src_s = int64_t(e) * l1_n + t256 * 512 + is_up * 256 + sub * 128 + c128;
        const int64_t dst_s = (int64_t(e) * n_blk_l1 + t128) * 256 + tid;
        w13s_tmaj[dst_s] = w13s_v1[src_s] * sm;
    }
}

__global__ __launch_bounds__(256)
void repack_w2_mls_ob_kernel(
    const int8_t* __restrict__ w2_v1,
    const float* __restrict__ w2s_v1,
    int8_t* __restrict__ w2_ob_tmaj,
    float* __restrict__ w2s_out,
    int n_blk_l2,   // H / 256
    int k2_stg,     // IH / 64
    int l2_n32,     // H / 32
    int hidden,     // H
    float scale_mul)
{
    __shared__ uint32_t sm_tmp[256];
    const int e = blockIdx.x;
    const int tile_n = blockIdx.y;
    const int k64 = blockIdx.z;
    const int tid = threadIdx.x;

    #pragma unroll
    for (int band = 0; band < 8; ++band) {
        const int64_t src_off = (int64_t(e) * k2_stg + k64) * (int64_t(l2_n32) * 1024ll)
                              + int64_t(tile_n * 8 + band) * 1024ll;
        const int64_t dst_off = (((int64_t(e) * n_blk_l2 + tile_n) * k2_stg + k64) * 8 + band) * 1024ll;
        copy_block_v1_to_ob(
            reinterpret_cast<const uint32_t*>(w2_v1 + src_off),
            reinterpret_cast<uint32_t*>(w2_ob_tmaj + dst_off),
            sm_tmp, tid);
    }
    if (k64 == 0) {
        const float sm = (tid & 1) ? (scale_mul * 16.0f) : scale_mul;
        const int64_t idx = int64_t(e) * hidden + tile_n * 256 + tid;
        w2s_out[idx] = w2s_v1[idx] * sm;
    }
}

}  // namespace deep_gemm::mega::w4a8_mls
