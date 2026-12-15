// SPDX-License-Identifier: MIT

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once
#include "paged_mqa_logits/persistent_work.cuh"

#include "hip/hip_runtime.h"
#include "hip/hip_fp16.h"
#include "hip/hip_bf16.h"

#include "utils.h"

#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/cta_schedule.h"

namespace deepgemm {

typedef __fp16 fp16VecType;
typedef fp16VecType fp16x4 __attribute__((ext_vector_type(4)));
typedef fp16VecType fp16x8 __attribute__((ext_vector_type(8)));

using intx2 = __attribute__((__vector_size__(2 * sizeof(int)))) int;

typedef short v4bh __attribute__((ext_vector_type(4)));

typedef float fp32x2 __attribute__((ext_vector_type(2)));
typedef float fp32x4 __attribute__((ext_vector_type(4)));

typedef int v4i __attribute__((ext_vector_type(4)));

typedef union
{
    fp16x8 data;
    struct
    {
        fp16x4 front;
        fp16x4 rear;
    };
} f16x8_t;

// H8 reuses a 16-row MMAC tile while keeping the LDS Q/weight caches compact.
// Invalid rows never read LDS and enter MMAC/reduction as deterministic zero.
template <int kNumHeads, int kQTile, typename Operand, typename Element>
inline __device__ __forceinline__ Operand load_padded_q_operand(const Element* smem_q,
                                                                const int offset,
                                                                const int head_idx) {
    if constexpr (kNumHeads < kQTile) {
        if (head_idx >= kNumHeads) {
            Operand zero = {};
            return zero;
        }
    }
    return *reinterpret_cast<const Operand*>(&smem_q[offset]);
}

template <int kNumHeads, int kQTile>
inline __device__ __forceinline__ float load_padded_weight(const float* smem_weights, const int head_idx) {
    if constexpr (kNumHeads < kQTile) {
        return head_idx < kNumHeads ? smem_weights[head_idx] : 0.0f;
    }
    return smem_weights[head_idx];
}

inline __device__ __forceinline__ uint16_t fp8_e4m3fn_to_bf16(const uint8_t src) {
    const uint16_t sign = static_cast<uint16_t>(src & 0x80) << 8;
    const uint32_t magnitude = src & 0x7f;
    const uint32_t normal = 0x3c00 + (magnitude << 4);
    // E4M3FN subnormals are m * 2^-9; every value is exact and normal in BF16.
    const uint32_t subnormal = __float_as_uint(static_cast<float>(magnitude) * (1.0f / 512.0f)) >> 16;
    uint32_t bf16_magnitude = magnitude >= 8 ? normal : subnormal;
    bf16_magnitude = magnitude == 0x7f ? 0x7fc0 : bf16_magnitude;
    return sign | static_cast<uint16_t>(bf16_magnitude);
}

inline __device__ __forceinline__ bool has_zero_byte(const uint32_t value) {
    return ((value - 0x01010101u) & ~value & 0x80808080u) != 0;
}

inline __device__ __forceinline__ uint32_t normal_fp8x2_to_bf16x2(const uint32_t fp8_pair) {
    const uint32_t sign = (fp8_pair & 0x00800080u) << 8;
    const uint32_t magnitude = fp8_pair & 0x007f007fu;
    return sign | ((magnitude << 4) + 0x3c003c00u);
}

inline __device__ __forceinline__ void fp8x4_e4m3fn_to_bf16x4(
    const uint32_t fp8_values, uint32_t& bf16_values_01, uint32_t& bf16_values_23) {
    const uint32_t exponents = fp8_values & 0x78787878u;
    const uint32_t nan_test = (fp8_values & 0x7f7f7f7fu) ^ 0x7f7f7f7fu;
    if (!has_zero_byte(exponents) && !has_zero_byte(nan_test)) {
        const uint32_t fp8_pair_01 = (fp8_values & 0xffu) | ((fp8_values & 0xff00u) << 8);
        const uint32_t fp8_pair_23 = ((fp8_values >> 16) & 0xffu) | ((fp8_values >> 8) & 0xff0000u);
        bf16_values_01 = normal_fp8x2_to_bf16x2(fp8_pair_01);
        bf16_values_23 = normal_fp8x2_to_bf16x2(fp8_pair_23);
        return;
    }

    const auto* fp8_bytes = reinterpret_cast<const uint8_t*>(&fp8_values);
    auto* bf16_01 = reinterpret_cast<uint16_t*>(&bf16_values_01);
    auto* bf16_23 = reinterpret_cast<uint16_t*>(&bf16_values_23);
    bf16_01[0] = fp8_e4m3fn_to_bf16(fp8_bytes[0]);
    bf16_01[1] = fp8_e4m3fn_to_bf16(fp8_bytes[1]);
    bf16_23[0] = fp8_e4m3fn_to_bf16(fp8_bytes[2]);
    bf16_23[1] = fp8_e4m3fn_to_bf16(fp8_bytes[3]);
}

inline __device__ __forceinline__ f16x8_t convert_fp8x8_e4m3fn_to_bf16(
    const intx2& fp8_values) {
    f16x8_t bf16_values;
    const auto* fp8_words = reinterpret_cast<const uint32_t*>(&fp8_values);
    auto* bf16_words = reinterpret_cast<uint32_t*>(&bf16_values);
    fp8x4_e4m3fn_to_bf16x4(
        fp8_words[0], bf16_words[0], bf16_words[1]);
    fp8x4_e4m3fn_to_bf16x4(
        fp8_words[1], bf16_words[2], bf16_words[3]);
    return bf16_values;
}

// Expand E4M3FN exactly, including subnormals, without global scratch.
// Two independent 16-bit fields hold sign/magnitude. A packed FP16
// subtraction normalizes the eight E4M3 subnormal magnitudes exactly:
// (2^-6 + m*2^-9) - 2^-6. Every result is normal in FP16.
// Masks select normal/subnormal/NaN fields without per-byte EXEC branches.
__device__ __forceinline__ uint32_t fp8x2_e4m3fn_to_fp16(uint32_t pair) {
    const uint32_t mag=pair&0x007f007fu;
    const uint32_t normal=(mag<<7)+0x20002000u;
    const uint32_t sub_bits=(mag<<7)+0x24002400u;
    const __half2 sub=__hsub2(__builtin_bit_cast(__half2,sub_bits),
                             __builtin_bit_cast(__half2,uint32_t(0x24002400u)));
    const uint32_t exp=mag&0x00780078u;
    const uint32_t normal_mask=(((exp+0x00780078u)&0x00800080u)>>7)*0xffffu;
    const uint32_t not_nan=mag^0x007f007fu;
    const uint32_t finite_mask=(((not_nan+0x007f007fu)&0x00800080u)>>7)*0xffffu;
    const uint32_t value=(normal&normal_mask)|(__builtin_bit_cast(uint32_t,sub)&~normal_mask);
    return ((pair&0x00800080u)<<8)|(value&finite_mask)|(0x7fff7fffu&~finite_mask);
}

__device__ __forceinline__ f16x8_t convert_fp8x8_e4m3fn_to_fp16(intx2 words) {
    using u32x4=uint32_t __attribute__((ext_vector_type(4)));
    u32x4 result;
    #pragma unroll
    for(int j=0;j<2;++j) {
        const uint32_t bits=words[j];
        result[j*2]=fp8x2_e4m3fn_to_fp16((bits&0xffu)|((bits&0xff00u)<<8));
        result[j*2+1]=fp8x2_e4m3fn_to_fp16(((bits>>16)&0xffu)|((bits>>8)&0xff0000u));
    }
    return __builtin_bit_cast(f16x8_t,result);
}

#define DIRECT_LDS_WORDx4 16
#define DIRECT_LDS_WORDx2 8
#define DIRECT_LDS_WORD 4

#define WAIT_VMCNT_LDS(X)               \
    __builtin_amdgcn_sched_barrier(0);  \
    asm volatile(                       \
    "s_waitcnt vmcnt(%0)\n\t"           \
    "s_barrier\n"                       \
    :: "I"(X)                           \
    :);                                 \
    __builtin_amdgcn_sched_barrier(0);

#define CLEAR_ACC(acc, x)               \
    for (int i = 0; i < x; ++i) {       \
        acc[i] = {0.0f};                \
    }

#define CLEAR_ACC_2D(acc_2d, x, y)      \
    for (int j = 0; j < x; ++j) {       \
        CLEAR_ACC(acc_2d[j], y);        \
    }

inline __device__ void buffer_load_lds_x4(v4i* desc, uint8_t* smem_ptr, int offset) {
    #if defined(__gfx936__) || defined(__gfx938__)
    __builtin_amdgcn_raw_buffer_load_lds(*desc,
                                         // Cast address type to which compiler can recognize as lds type.
                                         *(__attribute__((address_space(3))) int**) (&smem_ptr),
                                         DIRECT_LDS_WORDx4,
                                         offset,
                                         0,
                                         0,
                                         0);
    #endif
}

inline __device__ void buffer_load_lds_x2(v4i* desc, uint8_t* smem_ptr, int offset) {
    #if defined(__gfx936__) || defined(__gfx938__)
    __builtin_amdgcn_raw_buffer_load_lds(*desc,
                                         *(__attribute__((address_space(3))) int**) (&smem_ptr),
                                         DIRECT_LDS_WORDx2,
                                         offset,
                                         0,
                                         0,
                                         0);
    #endif
}

template <typename Element, int kHeadDim, int kKvTile>
inline __device__ __forceinline__ void buffer_load_page_tile_lds(const Element* page,
                                                                 const int row_in_page,
                                                                 const int lane_idx,
                                                                 Element* smem_tile) {
    constexpr int kAlignment = 16 / sizeof(Element);
    constexpr int kLoadIter = kKvTile * kHeadDim / (WARP_SIZE_GPU * kAlignment);

    long glob_kv_desc[2];
    glob_kv_desc[0] = *reinterpret_cast<const long*>(&page);
    glob_kv_desc[1] = (static_cast<long>(0x20000) << 32) | 0xFFFFFFFE;
    auto* src = reinterpret_cast<v4i*>(glob_kv_desc);

    #pragma unroll
    for (int load_iter = 0; load_iter < kLoadIter; ++load_iter) {
        const int tile_linear_elem = (load_iter * WARP_SIZE_GPU + lane_idx) * kAlignment;
        const int page_linear_elem = row_in_page * kHeadDim + tile_linear_elem;
        #if defined(__gfx936__) || defined(__gfx938__)
        auto* lds_ptr = reinterpret_cast<uint8_t*>(smem_tile + load_iter * WARP_SIZE_GPU * kAlignment);
        buffer_load_lds_x4(src, lds_ptr, page_linear_elem * sizeof(Element));
        #else
        *reinterpret_cast<f16x8_t*>(smem_tile + tile_linear_elem) =
            *reinterpret_cast<const f16x8_t*>(page + page_linear_elem);
        #endif
    }
    __builtin_amdgcn_sched_barrier(0);
}

template <int kHeadDim, int kKvTile, int kKStage>
inline __device__ __forceinline__ void buffer_load_page_k_stage_lds(const uint8_t* page, const int row_in_page,
                                                                    const int k_stage, const int lane_idx,
                                                                    const bool valid, uint8_t* smem_stage) {
    constexpr int kAlignment = 16;
    constexpr int kLoadsPerRow = kKStage / kAlignment;
    static_assert(kKvTile * kLoadsPerRow == WARP_SIZE_GPU, "Invalid FP8 K-stage load shape");

    const int tile_row = lane_idx / kLoadsPerRow;
    const int tile_col = lane_idx % kLoadsPerRow * kAlignment;
    const int page_linear = valid ? (row_in_page + tile_row) * kHeadDim + k_stage * kKStage + tile_col : -1;

    long glob_kv_desc[2];
    glob_kv_desc[0] = *reinterpret_cast<const long*>(&page);
    glob_kv_desc[1] = (static_cast<long>(0x20000) << 32) | 0xFFFFFFFE;
    auto* src = reinterpret_cast<v4i*>(glob_kv_desc);
    buffer_load_lds_x4(src, smem_stage + tile_row * kKStage + tile_col, page_linear);
    __builtin_amdgcn_sched_barrier(0);
}

template<bool is_half = true>
inline __device__ void builtin_b16_mmac(const fp16x4& reg_a, const fp16x4& reg_b, fp32x4& reg_c) {
    #if defined(__gfx938__)
    if constexpr (is_half) {
        reg_c = __builtin_hcu_mmac_f32_16x16x16_f16_lit_lts(reg_a, reg_b, reg_c, false, false);
    } else {
        reg_c = __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(*(v4bh*)&reg_a, *(v4bh*)&reg_b, reg_c, false, false);
    }
    #elif defined(__gfx936__) || (__gfx928__)
    if constexpr (is_half) {
        reg_c = __builtin_amdgcn_mmac_f32_16x16x16f16(reg_a, reg_b, reg_c);
    } else {
        reg_c = __builtin_amdgcn_mmac_f32_16x16x16bf16(*(v4bh*) &reg_a, *(v4bh*) &reg_b, reg_c);
    }
    #endif
}

template <int kNextN = 1, int kNumHeads = 32, int BLOCK_KV = 64, int kNumWarps = 4, int kTokensPerWarp = 64>
__device__ __forceinline__ void
paged_mqa_logits_bf16_fp8_kv_persistent_tile_loop(const at::BFloat16* q, const uint8_t* kv_block, const float* kv_block_scales,
                             const float* weights, const uint64_t kv_cache_stride_bytes, const uint64_t logits_stride,
                             const uint64_t block_table_stride, PagedMqaContext context_lens, float* logits,
                             const int* block_table, int work_batch, int work_first, int work_last) {
    static_assert(kNextN == 1, "Persistent tile reuse supports R=1");
    constexpr int kHeadDim = 128;
    constexpr int K_TILE = 32;
    constexpr int K_STAGE = 64;
    constexpr int Q_TILE = 16;
    constexpr int KV_TILE = 16;
    constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    constexpr int K_BLOCK_MAX = kHeadDim / K_TILE;
    constexpr int K_BLOCKS_PER_STAGE = K_STAGE / K_TILE;
    constexpr int K_STAGE_ITER = kHeadDim / K_STAGE;
    constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
    constexpr int kNumKStages = 2;
    constexpr int kTokensPerCta = kTokensPerWarp * kNumWarps;
    constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
    static_assert(BLOCK_KV == 16 || BLOCK_KV == 32 || BLOCK_KV == 64, "Invalid BF16 Q + FP8 KV BLOCK_KV");
    static_assert(kNumHeads == 8 || kNumHeads == 16 || kNumHeads == 32 || kNumHeads == 64,
                          "Invalid BF16 Q + FP8 KV heads");
    static_assert(kTokensPerWarp == 64 && kNumWarps == 4, "Invalid BF16 Q + FP8 KV tiling");

    const int warp_idx = threadIdx.x / WARP_SIZE_GPU;
    const int lane_idx = threadIdx.x % WARP_SIZE_GPU;
    const int t_id = threadIdx.x;
    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];
    auto* smem_bf16 = reinterpret_cast<at::BFloat16*>(smem_buffer);

    const int q_idx = work_batch;
    int cta_idx = work_first;
    const int context_len = context_lens.extent<kNextN>(q_idx);
    const int num_kv = ceil_div(context_len, BLOCK_KV);
    int cta_seq_kv_offset = cta_idx * kTokensPerCta;
    const uint64_t base_logits_offset = q_idx * kNextN * logits_stride;

    if (cta_seq_kv_offset >= num_kv * BLOCK_KV) return;

    // Q and weights are loaded once for this request and reused by its KV tiles.
    f16x8_t reg_q_operand[kNextN][Q_ITER][K_BLOCK_MAX];
    float reg_weights[kNextN][Q_ITER * 4];
    {
        const auto* gQ = q + q_idx * kNumHeads * kHeadDim;
        const auto* gW = weights + q_idx * kNumHeads;
        constexpr int kAlignmentQ = 16 / sizeof(at::BFloat16);
        constexpr int fetch_q_cnt = constexpr_ceil_div(kNumHeads * kHeadDim, kNumWarps * WARP_SIZE_GPU * kAlignmentQ);
        constexpr int fetch_q_stride = kAlignmentQ * kNumWarps * WARP_SIZE_GPU;
        #pragma unroll
        for (int i = 0; i < fetch_q_cnt; ++i) {
            const int pos = t_id * kAlignmentQ + i * fetch_q_stride;
            if (pos + kAlignmentQ <= kNumHeads * kHeadDim) {
                *reinterpret_cast<f16x8_t*>(&smem_bf16[pos]) = *reinterpret_cast<const f16x8_t*>(&gQ[pos]);
            }
        }

        constexpr bool kWeightsReuseQ = kNumHeads >= KV_TILE * kNumWarps;
        auto* smem_weight = reinterpret_cast<float*>(smem_bf16 + (kWeightsReuseQ ? 0 : kNumHeads * kHeadDim));
        if constexpr (!kWeightsReuseQ) {
            if (warp_idx == 0 && lane_idx < kNumHeads) smem_weight[lane_idx] = gW[lane_idx];
        }
        __syncthreads();
        const int base_fetch_lds_q = lane_idx % Q_TILE * kHeadDim + lane_idx / Q_TILE * kAlignmentQ;
        #pragma unroll
        for (int h = 0; h < Q_ITER; ++h) {
            #pragma unroll
            for (int j = 0; j < K_BLOCK_MAX; ++j) {
                const int offset = base_fetch_lds_q + h * Q_TILE * kHeadDim + j * K_TILE;
                reg_q_operand[0][h][j] = load_padded_q_operand<kNumHeads, Q_TILE, f16x8_t>(
                    smem_bf16, offset, h * Q_TILE + lane_idx % Q_TILE);
            }
        }
        if constexpr (kWeightsReuseQ) {
            __syncthreads();
            if (warp_idx == 0 && lane_idx < kNumHeads) smem_weight[lane_idx] = gW[lane_idx];
            __syncthreads();
        }
        #pragma unroll
        for (int h = 0; h < Q_ITER; ++h) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                reg_weights[0][h * 4 + j] = load_padded_weight<kNumHeads, Q_TILE>(
                    smem_weight, h * Q_TILE + j * 4 + lane_idx / Q_TILE);
            }
        }
        __syncthreads();
    }

    // Q and weights remain in registers across every KV tile.
    while (true) {
        constexpr int smem_k_stage_size_per_warp = KV_TILE * K_STAGE;
        constexpr int smem_k_block_per_warp = kNumKStages * smem_k_stage_size_per_warp;
        auto* smem_warp_kv_start = smem_buffer + warp_idx * smem_k_block_per_warp;
        const uint64_t block_table_offset = q_idx * block_table_stride;
        const int kv_scale_stride = kv_cache_stride_bytes / sizeof(float);
        float sum_result[kNextN][KV_ITER] = {};
        float kv_scale[KV_ITER];
        int kv_block_idx[KV_ITER];

        {
            int lane_block_idx = -1;
            if (lane_idx < KV_ITER) {
                const int cta_tile_idx = lane_idx * kNumWarps + warp_idx;
                const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
                const int page_idx = seq_kv_tile_offset / BLOCK_KV;
                if (page_idx < num_kv) {
                    lane_block_idx = block_table[block_table_offset + page_idx];
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)\n\t");
            __builtin_amdgcn_sched_barrier(0);

            const int scale_kv_iter = lane_idx / KV_TILE;
            const int scale_block_shuffle_addr = scale_kv_iter * sizeof(int);
            int scale_block_idx;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                         "s_waitcnt lgkmcnt(0)\n\t"
                         : "=v"(scale_block_idx)
                         : "v"(scale_block_shuffle_addr), "v"(lane_block_idx)
                         :);
            __builtin_amdgcn_sched_barrier(0);

            const int scale_cta_tile_idx = scale_kv_iter * kNumWarps + warp_idx;
            const int scale_seq_kv_tile_offset = cta_seq_kv_offset + scale_cta_tile_idx * KV_TILE;
            float lane_scale = 0.0f;
            if (scale_block_idx != -1) {
                const auto* page_scales = kv_block_scales + static_cast<int64_t>(scale_block_idx) * kv_scale_stride;
                lane_scale = page_scales[scale_seq_kv_tile_offset % BLOCK_KV + lane_idx % KV_TILE];
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)\n\t");
            __builtin_amdgcn_sched_barrier(0);

        #pragma unroll
            for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
                const int block_shuffle_addr = kv_iter * sizeof(int);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                             "s_waitcnt lgkmcnt(0)\n\t"
                             : "=v"(kv_block_idx[kv_iter])
                             : "v"(block_shuffle_addr), "v"(lane_block_idx)
                             :);
                __builtin_amdgcn_sched_barrier(0);

                const int scale_shuffle_addr = (kv_iter * KV_TILE + lane_idx % KV_TILE) * sizeof(float);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                             "s_waitcnt lgkmcnt(0)\n\t"
                             : "=v"(kv_scale[kv_iter])
                             : "v"(scale_shuffle_addr), "v"(lane_scale)
                             :);
                __builtin_amdgcn_sched_barrier(0);
            }

        }

        const auto buffer_load_raw_k_stage = [&](const int kv_iter, const int k_stage, const int smem_stage) {
            const int cta_tile_idx = kv_iter * kNumWarps + warp_idx;
            const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
            const int page_idx = seq_kv_tile_offset / BLOCK_KV;
            const int block_idx = kv_block_idx[kv_iter];
            const bool valid = page_idx < num_kv && block_idx != -1;
            const auto* page = valid ? kv_block + static_cast<int64_t>(block_idx) * kv_cache_stride_bytes : kv_block;
            buffer_load_page_k_stage_lds<kHeadDim, KV_TILE, K_STAGE>(
                page, seq_kv_tile_offset % BLOCK_KV, k_stage, lane_idx, valid,
                smem_warp_kv_start + smem_stage * smem_k_stage_size_per_warp);
        };

        {
            buffer_load_raw_k_stage(0, 0, 0);
            buffer_load_raw_k_stage(0, 1, 1);
        }
        const int base_fetch_lds_kv = lane_idx % KV_TILE * K_STAGE + lane_idx / KV_TILE * 8;
    #pragma unroll
        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {

            fp32x4 acc[kNextN][Q_ITER] = {};

    #pragma unroll
            for (int k_stage = 0; k_stage < K_STAGE_ITER; ++k_stage) {
                v4i raw_kv_words;
                {
                    const int linear_k_stage = kv_iter * K_STAGE_ITER + k_stage;
                    const int next_linear_k_stage = linear_k_stage + 1;
                    if (next_linear_k_stage < KV_ITER * K_STAGE_ITER) {
                        WAIT_VMCNT_LDS(1);
                    } else {
                        WAIT_VMCNT_LDS(0);
                    }

                    auto* smem_stage_start = smem_warp_kv_start + linear_k_stage % kNumKStages * smem_k_stage_size_per_warp;
                    const int lds_addr = reinterpret_cast<size_t>(smem_stage_start + base_fetch_lds_kv);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("ds_read2_b64 %0, %1 offset1:4\n\t"
                                 "s_waitcnt lgkmcnt(0)\n\t"
                                 : "=v"(raw_kv_words)
                                 : "v"(lds_addr)
                                 :);
                    __builtin_amdgcn_sched_barrier(0);

                    const int prefetch_linear_k_stage = linear_k_stage + kNumKStages;
                    if (prefetch_linear_k_stage < KV_ITER * K_STAGE_ITER) {
                        const int next_kv_iter = prefetch_linear_k_stage / K_STAGE_ITER;
                        const int next_k_stage = prefetch_linear_k_stage % K_STAGE_ITER;
                        buffer_load_raw_k_stage(next_kv_iter, next_k_stage, prefetch_linear_k_stage % kNumKStages);
                    }
                }
                const auto* raw_kv_operand = reinterpret_cast<const intx2*>(&raw_kv_words);

    #pragma unroll
                for (int k_block = 0; k_block < K_BLOCKS_PER_STAGE; ++k_block) {
                    const f16x8_t reg_kv_operand =
                        convert_fp8x8_e4m3fn_to_bf16(raw_kv_operand[k_block]);
                    const int q_k_block = k_stage * K_BLOCKS_PER_STAGE + k_block;
    #pragma unroll
                    for (int r = 0; r < kNextN; ++r) {
                        #pragma unroll
                        for (int i = 0; i < Q_ITER; ++i) {
                            builtin_b16_mmac<false>(reg_kv_operand.front, reg_q_operand[r][i][q_k_block].front, acc[r][i]);
                            builtin_b16_mmac<false>(reg_kv_operand.rear, reg_q_operand[r][i][q_k_block].rear, acc[r][i]);
                        }
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < kNextN; ++r) {
                float sum = 0.0f;
        #pragma unroll
                for (int j = 0; j < Q_ITER; ++j) {
        #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sum += fmaxf(acc[r][j][k], 0.0f) * reg_weights[r][j * 4 + k];
                    }
                }
                sum *= kv_scale[kv_iter];
        #pragma unroll
                for (uint32_t shfl_idx = 16; shfl_idx <= 32; shfl_idx <<= 1) {
                    const uint32_t shuffle_addr = (lane_idx + shfl_idx) * sizeof(float);
                    float shuffled_sum;
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                                 "s_waitcnt lgkmcnt(0)\n\t"
                                 : "=v"(shuffled_sum)
                                 : "v"(shuffle_addr), "v"(sum)
                                 :);
                    __builtin_amdgcn_sched_barrier(0);
                    sum += shuffled_sum;
                }
                sum_result[r][kv_iter] = sum;
            }
        }

    #pragma unroll
        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
            const int seq_kv_tile_offset = cta_seq_kv_offset +
                ((kv_iter * kNumWarps + warp_idx) * KV_TILE);
            if (lane_idx < KV_TILE) {
                const int seq_kv_offset = seq_kv_tile_offset + lane_idx;
                #pragma unroll
                for (int r = 0; r < kNextN; ++r) {
                    const uint64_t output_offset = base_logits_offset + r * logits_stride + seq_kv_offset;
                    if (seq_kv_offset < context_lens.limit<kNextN>(q_idx, r, context_len)) {
                        logits[output_offset] = sum_result[r][kv_iter];
                    }
                }
            }
        }

        // Stop in tile units before forming a one-past-end token offset.
        if (++cta_idx >= work_last) break;
        cta_seq_kv_offset = cta_idx * kTokensPerCta;
    }
}

// Both 16-bit MMAC routes expand the same E4M3FN fragment. The query row
// count determines how many independent accumulators reuse that fragment.
template<bool Half, int Rows, int HeadTiles>
__device__ __forceinline__ void accumulate_paged_fp8_kv(
    const intx2& raw, const f16x8_t (&q)[Rows][HeadTiles][4], int col,
    fp32x4 (&acc)[Rows][HeadTiles]) {
    const f16x8_t k = Half ? convert_fp8x8_e4m3fn_to_fp16(raw) : convert_fp8x8_e4m3fn_to_bf16(raw);
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int h = 0; h < HeadTiles; ++h) {
            builtin_b16_mmac<Half>(k.front, q[r][h][col].front, acc[r][h]);
            builtin_b16_mmac<Half>(k.rear, q[r][h][col].rear, acc[r][h]);
        }
    }
}

template<int HeadTiles>
__device__ __forceinline__ float reduce_paged_fp8_kv_heads(
    const fp32x4 (&acc)[HeadTiles], const float* weights) {
    float sum = 0.f;
    #pragma unroll
    for (int h = 0; h < HeadTiles; ++h) {
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            sum += fmaxf(acc[h][c], 0.f) * weights[h * 4 + c];
    }
    return sum;
}

template<int Heads, int Next>
__global__ __launch_bounds__(256) void paged_mqa_logits_fp8_kv(
    const uint16_t* q, const uint8_t* kv, const float* weights, PagedMqaContext context,
    const int* table, float* output, int width, int table_stride) {
    constexpr int HeadTiles = Heads / 16;
    constexpr int Page = 64, Dim = 128;
    const int lane = threadIdx.x % 64, wave = threadIdx.x / 64;
    const int batch = blockIdx.y, query = blockIdx.x % Next;
    const int first = (blockIdx.x / Next) * 256, length = context.extent<Next>(batch);
    const int limit = context.limit<Next>(batch, query, length);
    const int64_t output_row = int64_t(batch * Next + query) * width;
    if (first >= limit) {
        return;
    }
    f16x8_t q_operand[1][HeadTiles][4];
    float reg_weights[HeadTiles * 4];
    #pragma unroll
    for (int h = 0; h < HeadTiles; ++h) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            q_operand[0][h][j] = *reinterpret_cast<const f16x8_t*>(
                q + int64_t(batch * Next + query) * Heads * Dim +
                (h * 16 + lane % 16) * Dim + lane / 16 * 8 + j * 32);
            reg_weights[h * 4 + j] = weights[(batch * Next + query) * Heads + h * 16 + j * 4 + lane / 16];
        }
    }
    const bool valid = first + wave * Page < length;
    const int page = valid ? table[int64_t(batch) * table_stride + first / Page + wave] : 0;
    const uint8_t* k = kv + int64_t(page) * Page * (Dim + 4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        intx2 raw[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            __builtin_memcpy(&raw[j], k + (i * 16 + lane % 16) * Dim + lane / 16 * 8 + j * 32, 8);
        fp32x4 acc[1][HeadTiles] = {};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            accumulate_paged_fp8_kv<true>(raw[j], q_operand, j, acc);
        float sum = reduce_paged_fp8_kv_heads(acc[0], reg_weights);
        sum += __shfl_down(sum, 16);
        sum += __shfl_down(sum, 32);
        const int token = first + wave * Page + i * 16 + lane;
        if (lane < 16 && token < limit) {
            const auto* scale = reinterpret_cast<const float*>(k + Page * Dim);
            output[output_row + token] = sum * scale[i * 16 + lane];
        }
    }
}

// The group size is shared by the page-major and small-page loaders.
constexpr int kPagedMqaWarps = 4;
constexpr int kPagedMqaTokensPerWave = 64;

template <int Next, int Heads>
constexpr bool paged_mqa_b16_kv_in_vgpr = Heads <= 16 && (Next == 3 || Next == 4);

template <int Next, int Heads, int Page>
constexpr bool paged_mqa_b16_reuses_kv =
    Page >= 16 && Next >= 2 && (Next <= 3 || Heads <= 16) && !(Next == 2 && Heads == 64);

template <int Next, int Heads, int Page>
constexpr bool paged_mqa_i8_reuses_kv = Page >= 16 && Next >= 2 && Heads <= 16;


template <typename Element, int kNextN = 1, int kNumHeads = 64,
          int kHeadDim = 128, int BLOCK_KV = 64,
          int kBatchSplit, int kNumWarps = 4,
          int kTokensPerWarp = BLOCK_KV>
__device__ __forceinline__ void paged_mqa_logits_persistent_tile_loop(const Element* q,
                                 const Element* kv_block,
                                 const float* weights,
                                 const uint64_t kv_cache_stride_bytes,
                                 const uint64_t logits_stride,
                                 const uint64_t block_table_stride,
                                 PagedMqaContext context_lens,
                                 float* logits,
                                 const int* block_table,
                                 int work_batch, int work_first, int work_last) {
    static_assert(kNextN == 1, "Persistent tile reuse supports R=1");
    const int warp_idx = threadIdx.x / WARP_SIZE_GPU;
    const int lane_idx = threadIdx.x % WARP_SIZE_GPU;
    const int t_id = threadIdx.x;

    static constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
    static constexpr int K_TILE = 32;
    static constexpr int Q_TILE = 16;
    static constexpr int KV_TILE = 16;
    static constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    static constexpr int K_BLOCK_MAX = kHeadDim / K_TILE;
    static constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
    static constexpr int kTokensPerCta = kTokensPerWarp * kNumWarps;
    static_assert(BLOCK_KV == 16 || BLOCK_KV == 32 || BLOCK_KV == 64, "Invalid page-major BLOCK_KV");
    static_assert(kTokensPerWarp == 64 && kNumWarps == 4, "Invalid page-major tiling");

    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];
    auto* smem_kv_block = reinterpret_cast<Element*>(smem_buffer);
    constexpr bool is_half = std::is_same<Element, at::Half>::value;

    const int next_n = kNextN != 1 ? blockIdx.x % kNextN : 0;
    const int q_idx = work_batch;
    int cta_idx = work_first;
    const int context_len = context_lens.extent<kNextN>(q_idx);
    const int num_kv = ceil_div(context_len, BLOCK_KV);
    int cta_seq_kv_offset = cta_idx * kTokensPerCta;
    const uint64_t base_logits_offset = q_idx * kNextN * logits_stride + next_n * logits_stride;

    if (cta_seq_kv_offset >= num_kv * BLOCK_KV) return;

    auto gQ = q + q_idx * kNextN * kNumHeads * kHeadDim + next_n * kNumHeads * kHeadDim;
    constexpr int kAlignmentQ = 16 / sizeof(Element);
    constexpr int fetch_q_cnt = constexpr_ceil_div(kNumHeads * kHeadDim,
                                                    kNumWarps * WARP_SIZE_GPU * kAlignmentQ);
    constexpr int fetch_q_stride = kAlignmentQ * kNumWarps * WARP_SIZE_GPU;

    #pragma unroll
    for (int i = 0; i < fetch_q_cnt; ++i) {
        const int pos = t_id * kAlignmentQ + i * fetch_q_stride;
        if (pos + kAlignmentQ <= kNumHeads * kHeadDim) {
            *reinterpret_cast<f16x8_t*>(&smem_kv_block[pos]) = *reinterpret_cast<const f16x8_t*>(&gQ[pos]);
        }
    }

    f16x8_t reg_q_operand[Q_ITER][K_BLOCK_MAX];
    const int base_fetch_lds_Q = lane_idx % Q_TILE * kHeadDim + lane_idx / Q_TILE * kAlignmentQ;

    auto gW = weights + q_idx * kNextN * kNumHeads + next_n * kNumHeads;
    auto* smem_weight = reinterpret_cast<float*>(smem_kv_block + kNumHeads * kHeadDim);
    float reg_weights[Q_ITER * 4];

    if constexpr (kNumHeads >= KV_TILE * kNumWarps) {
        smem_weight = reinterpret_cast<float*>(smem_kv_block);
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < Q_ITER; ++i) {
            #pragma unroll
            for (int j = 0; j < K_BLOCK_MAX; ++j) {
                const int offset = base_fetch_lds_Q + i * Q_TILE * kHeadDim + j * K_TILE;
                if constexpr (kNumHeads < Q_TILE) {
                    reg_q_operand[i][j] = load_padded_q_operand<kNumHeads, Q_TILE, f16x8_t>(
                        smem_kv_block, offset, i * Q_TILE + lane_idx % Q_TILE);
                } else {
                    reg_q_operand[i][j] = *reinterpret_cast<f16x8_t*>(&smem_kv_block[offset]);
                }
            }
        }

        __syncthreads();
        if (warp_idx == 0 && lane_idx < kNumHeads) {
            smem_weight[lane_idx] = gW[lane_idx];
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < Q_ITER; ++j) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if constexpr (kNumHeads < Q_TILE) {
                    reg_weights[j * 4 + k] = load_padded_weight<kNumHeads, Q_TILE>(
                        smem_weight, j * Q_TILE + k * 4 + lane_idx / Q_TILE);
                } else {
                    reg_weights[j * 4 + k] = smem_weight[j * Q_TILE + k * 4 + lane_idx / Q_TILE];
                }
            }
        }
    } else {
        if (warp_idx == 0 && lane_idx < kNumHeads) {
            smem_weight[lane_idx] = gW[lane_idx];
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < Q_ITER; ++i) {
            #pragma unroll
            for (int j = 0; j < K_BLOCK_MAX; ++j) {
                const int offset = base_fetch_lds_Q + i * Q_TILE * kHeadDim + j * K_TILE;
                if constexpr (kNumHeads < Q_TILE) {
                    reg_q_operand[i][j] = load_padded_q_operand<kNumHeads, Q_TILE, f16x8_t>(
                        smem_kv_block, offset, i * Q_TILE + lane_idx % Q_TILE);
                } else {
                    reg_q_operand[i][j] = *reinterpret_cast<f16x8_t*>(&smem_kv_block[offset]);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < Q_ITER; ++j) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                if constexpr (kNumHeads < Q_TILE) {
                    reg_weights[j * 4 + k] = load_padded_weight<kNumHeads, Q_TILE>(
                        smem_weight, j * Q_TILE + k * 4 + lane_idx / Q_TILE);
                } else {
                    reg_weights[j * 4 + k] = smem_weight[j * Q_TILE + k * 4 + lane_idx / Q_TILE];
                }
            }
        }
    }

    __syncthreads();

    // Q and weights remain in registers across every KV tile.
    while (true) {
        constexpr int smem_kv_block_per_warp = KV_TILE * kHeadDim;
        auto* smem_warp_kv_start = smem_kv_block + warp_idx * smem_kv_block_per_warp;
        const uint64_t block_table_offset = q_idx * block_table_stride;
        float sum_result[KV_ITER] = {0.0f};
        const auto prefetch_tile = [&](const int kv_iter) {
            const int cta_tile_idx = kv_iter * kNumWarps + warp_idx;
            const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
            const int page_idx = seq_kv_tile_offset / BLOCK_KV;
            if (page_idx < num_kv) {
                const int block_idx = block_table[block_table_offset + page_idx];
                const auto* page = kv_block + static_cast<int64_t>(block_idx) * BLOCK_KV * kHeadDim;
                buffer_load_page_tile_lds<Element, kHeadDim, KV_TILE>(page, seq_kv_tile_offset % BLOCK_KV,
                                                                      lane_idx, smem_warp_kv_start);
            }
        };

        prefetch_tile(0);

        #pragma unroll
        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
            const int cta_tile_idx = kv_iter * kNumWarps + warp_idx;
            const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
            const bool valid = seq_kv_tile_offset / BLOCK_KV < num_kv;

            #if defined(__gfx936__) || defined(__gfx938__)
            __builtin_amdgcn_sched_barrier(0);
            asm volatile(
                "s_waitcnt vmcnt(0)\n\t"
                "s_barrier\n\t");
            __builtin_amdgcn_sched_barrier(0);
            #else
            __syncthreads();
            #endif

            fp32x4 acc[Q_ITER];
            if (valid) {
                CLEAR_ACC(acc, Q_ITER);
            }

            const int base_fetch = lane_idx % KV_TILE * kHeadDim + lane_idx / KV_TILE * kAlignmentQ;
            #pragma unroll
            for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
                f16x8_t reg_kv_operand;
                if (valid) {
                    const int fetch_lds = base_fetch + k_block * K_TILE;
                    const int lds_addr = reinterpret_cast<size_t>(smem_warp_kv_start + fetch_lds);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile(
                        "\n ds_read_b128 %0, %1\n\t"
                        "s_waitcnt lgkmcnt(0)\n\t"
                        : "=v"(reg_kv_operand)
                        : "v"(lds_addr)
                        :);
                    __builtin_amdgcn_sched_barrier(0);
                }

                if (k_block == K_BLOCK_MAX - 1 && kv_iter + 1 < KV_ITER) {
                    prefetch_tile(kv_iter + 1);
                }

                if (valid) {
                    #pragma unroll
                    for (int i = 0; i < Q_ITER; ++i) {
                        builtin_b16_mmac<is_half>(reg_kv_operand.front, reg_q_operand[i][k_block].front, acc[i]);
                        builtin_b16_mmac<is_half>(reg_kv_operand.rear, reg_q_operand[i][k_block].rear, acc[i]);
                    }
                }
            }

            float sum = 0.0f;
            if (valid) {
                #pragma unroll
                for (int j = 0; j < Q_ITER; ++j) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sum += fmaxf(acc[j][k], 0.0f) * reg_weights[j * 4 + k];
                    }
                }
                #pragma unroll
                for (uint32_t shfl_idx = 16; shfl_idx <= 32; shfl_idx <<= 1) {
                    sum += __shfl_down_sync(0xffffffffffffffff, sum, shfl_idx);
                }
                sum_result[kv_iter] = sum;
            }
        }

        #pragma unroll
        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
            const int cta_tile_idx = kv_iter * kNumWarps + warp_idx;
            const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
            if (lane_idx < KV_TILE) {
                const int seq_kv_offset = seq_kv_tile_offset + lane_idx;
                if (seq_kv_offset < context_lens.limit<kNextN>(q_idx, next_n, context_len)) {
                    logits[base_logits_offset + seq_kv_offset] = sum_result[kv_iter];
                }
            }
        }

        // Stop in tile units before forming a one-past-end token offset.
        if (++cta_idx >= work_last) break;
        cta_seq_kv_offset = cta_idx * kTokensPerCta;
    }
}

// Small-page waves stage fewer Q vectors. Reading the fragments and weights
// uses the same LDS layout regardless of how the subsequent KV tile is loaded.
template <typename Element, int Heads, int Dim, int Warps, bool SmallPage>
__device__ __forceinline__ void stage_paged_mqa_qw(
    const Element* q, const float* weights, Element* lds, f16x8_t (&q_fragments)[(Heads + 15) / 16][Dim / 32],
    float (&weight_fragments)[((Heads + 15) / 16) * 4]) {
    constexpr int Alignment = 16 / sizeof(Element);
    constexpr int RequiredWarps = constexpr_ceil_div(Heads * Dim, WARP_SIZE_GPU * Alignment);
    constexpr int LoadWarps = SmallPage && RequiredWarps < Warps ? RequiredWarps : Warps;
    constexpr int FetchStride = Alignment * LoadWarps * WARP_SIZE_GPU;
    constexpr int QTiles = (Heads + 15) / 16;
    const int lane = threadIdx.x % WARP_SIZE_GPU;
    const int wave = threadIdx.x / WARP_SIZE_GPU;
    if (!SmallPage || wave < LoadWarps) {
#pragma unroll
        for (int i = 0; i < constexpr_ceil_div(Heads * Dim, FetchStride); ++i) {
            const int pos = threadIdx.x * Alignment + i * FetchStride;
            if (pos + Alignment <= Heads * Dim)
                *reinterpret_cast<f16x8_t*>(lds + pos) = *reinterpret_cast<const f16x8_t*>(q + pos);
        }
    }

    constexpr bool ReuseLds = Heads >= 16 * Warps;
    auto* lds_weights = reinterpret_cast<float*>(lds + (ReuseLds ? 0 : Heads * Dim));
    if constexpr (!ReuseLds) {
        if (wave == 0 && lane < Heads)
            lds_weights[lane] = weights[lane];
    }
    __syncthreads();

    const int offset = lane % 16 * Dim + lane / 16 * Alignment;
#pragma unroll
    for (int i = 0; i < QTiles; ++i) {
#pragma unroll
        for (int j = 0; j < Dim / 32; ++j) {
            const int pos = offset + i * 16 * Dim + j * 32;
            if constexpr (Heads < 16)
                q_fragments[i][j] = load_padded_q_operand<Heads, 16, f16x8_t>(lds, pos, i * 16 + lane % 16);
            else
                q_fragments[i][j] = *reinterpret_cast<f16x8_t*>(lds + pos);
        }
    }

    if constexpr (ReuseLds) {
        __syncthreads();
        if (wave == 0 && lane < Heads)
            lds_weights[lane] = weights[lane];
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < QTiles; ++j) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int head = j * 16 + k * 4 + lane / 16;
            if constexpr (Heads < 16)
                weight_fragments[j * 4 + k] = load_padded_weight<Heads, 16>(lds_weights, head);
            else
                weight_fragments[j * 4 + k] = lds_weights[head];
        }
    }
}

template <typename Element, int kNextN = 1, int kNumHeads = 64,
          int kHeadDim = 128, int BLOCK_KV = 64,
          int kBatchSplit, int kNumWarps = 4,
          int kTokensPerWarp = BLOCK_KV>
__device__ __forceinline__ void paged_mqa_logits_load_pages(const Element* q,
                                 const Element* kv_block,
                                 const float* weights,
                                 const int batch_size,
                                 const int num_kv_blocks,
                                 const uint64_t kv_cache_stride_bytes,
                                 const uint64_t logits_stride,
                                 const uint64_t block_table_stride,
                                 PagedMqaContext context_lens,
                                 float* logits,
                                 const int* block_table) {
    if constexpr (kNextN == 1) {
        PagedMqaWorkRange work(context_lens.data, context_lens.width, kNumWarps * kTokensPerWarp, batch_size);
        int work_batch, work_first, work_last;
        while (work.next(work_batch, work_first, work_last)) {
            paged_mqa_logits_persistent_tile_loop<Element, kNextN, kNumHeads, kHeadDim, BLOCK_KV, kBatchSplit, kNumWarps, kTokensPerWarp>(
                q, kv_block, weights, kv_cache_stride_bytes, logits_stride, block_table_stride,
                context_lens, logits, block_table, work_batch, work_first, work_last);
            __syncthreads(); // Q/KV LDS may be reused by the next request.
        }
        return;
    }

    const int warp_idx = threadIdx.x / WARP_SIZE_GPU;
    const int lane_idx = threadIdx.x % WARP_SIZE_GPU;
    const int t_id = threadIdx.x;

    static constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
    static constexpr int K_TILE = 32;
    static constexpr int Q_TILE = 16;
    static constexpr int KV_TILE = 16;
    static constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    static constexpr int K_BLOCK_MAX = kHeadDim / K_TILE;
    static constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
    static constexpr int kTokensPerCta = kTokensPerWarp * kNumWarps;
    static_assert(BLOCK_KV == 16 || BLOCK_KV == 32 || BLOCK_KV == 64, "Invalid page-major BLOCK_KV");
    static_assert(kTokensPerWarp == 64 && kNumWarps == 4, "Invalid page-major tiling");

    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];
    auto* smem_kv_block = reinterpret_cast<Element*>(smem_buffer);
    constexpr bool is_half = std::is_same<Element, at::Half>::value;

    const int next_n = kNextN != 1 ? blockIdx.x % kNextN : 0;
    const int q_idx = blockIdx.y;
    const int cta_idx = blockIdx.x / kNextN;
    const int context_len = context_lens.extent<kNextN>(q_idx);
    const int num_kv = ceil_div(context_len, BLOCK_KV);
    const int cta_seq_kv_offset = cta_idx * kTokensPerCta;
    const uint64_t base_logits_offset = q_idx * kNextN * logits_stride + next_n * logits_stride;

    if (cta_seq_kv_offset >= num_kv * BLOCK_KV) {
        return;
    }

    constexpr int kAlignmentQ = 16 / sizeof(Element);
    const auto* gQ = q + q_idx * kNextN * kNumHeads * kHeadDim + next_n * kNumHeads * kHeadDim;
    const auto* gW = weights + q_idx * kNextN * kNumHeads + next_n * kNumHeads;
    f16x8_t reg_q_operand[Q_ITER][K_BLOCK_MAX];
    float reg_weights[Q_ITER * 4];
    stage_paged_mqa_qw<Element, kNumHeads, kHeadDim, kNumWarps, false>(
        gQ, gW, smem_kv_block, reg_q_operand, reg_weights);

    __syncthreads();

    constexpr int smem_kv_block_per_warp = KV_TILE * kHeadDim;
    auto* smem_warp_kv_start = smem_kv_block + warp_idx * smem_kv_block_per_warp;
    const uint64_t block_table_offset = q_idx * block_table_stride;
    float sum_result[KV_ITER] = {0.0f};
    const auto prefetch_tile = [&](const int kv_iter) {
        const int cta_tile_idx = kv_iter * kNumWarps + warp_idx;
        const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
        const int page_idx = seq_kv_tile_offset / BLOCK_KV;
        if (page_idx < num_kv) {
            const int block_idx = block_table[block_table_offset + page_idx];
            const auto* page = kv_block + static_cast<int64_t>(block_idx) * BLOCK_KV * kHeadDim;
            buffer_load_page_tile_lds<Element, kHeadDim, KV_TILE>(page, seq_kv_tile_offset % BLOCK_KV,
                                                                  lane_idx, smem_warp_kv_start);
        }
    };

    prefetch_tile(0);

    #pragma unroll
    for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
        const int cta_tile_idx = kv_iter * kNumWarps + warp_idx;
        const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
        const bool valid = seq_kv_tile_offset / BLOCK_KV < num_kv;

        #if defined(__gfx936__) || defined(__gfx938__)
        __builtin_amdgcn_sched_barrier(0);
        asm volatile(
            "s_waitcnt vmcnt(0)\n\t"
            "s_barrier\n\t");
        __builtin_amdgcn_sched_barrier(0);
        #else
        __syncthreads();
        #endif

        fp32x4 acc[Q_ITER];
        if (valid) {
            CLEAR_ACC(acc, Q_ITER);
        }

        const int base_fetch = lane_idx % KV_TILE * kHeadDim + lane_idx / KV_TILE * kAlignmentQ;
        #pragma unroll
        for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
            f16x8_t reg_kv_operand;
            if (valid) {
                const int fetch_lds = base_fetch + k_block * K_TILE;
                const int lds_addr = reinterpret_cast<size_t>(smem_warp_kv_start + fetch_lds);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile(
                    "\n ds_read_b128 %0, %1\n\t"
                    "s_waitcnt lgkmcnt(0)\n\t"
                    : "=v"(reg_kv_operand)
                    : "v"(lds_addr)
                    :);
                __builtin_amdgcn_sched_barrier(0);
            }

            if (k_block == K_BLOCK_MAX - 1 && kv_iter + 1 < KV_ITER) {
                prefetch_tile(kv_iter + 1);
            }

            if (valid) {
                #pragma unroll
                for (int i = 0; i < Q_ITER; ++i) {
                    builtin_b16_mmac<is_half>(reg_kv_operand.front, reg_q_operand[i][k_block].front, acc[i]);
                    builtin_b16_mmac<is_half>(reg_kv_operand.rear, reg_q_operand[i][k_block].rear, acc[i]);
                }
            }
        }

        float sum = 0.0f;
        if (valid) {
            #pragma unroll
            for (int j = 0; j < Q_ITER; ++j) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    sum += fmaxf(acc[j][k], 0.0f) * reg_weights[j * 4 + k];
                }
            }
            #pragma unroll
            for (uint32_t shfl_idx = 16; shfl_idx <= 32; shfl_idx <<= 1) {
                sum += __shfl_down_sync(0xffffffffffffffff, sum, shfl_idx);
            }
            sum_result[kv_iter] = sum;
        }
    }

    #pragma unroll
    for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
        const int cta_tile_idx = kv_iter * kNumWarps + warp_idx;
        const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
        if (lane_idx < KV_TILE) {
            const int seq_kv_offset = seq_kv_tile_offset + lane_idx;
            if (seq_kv_offset < context_lens.limit<kNextN>(q_idx, next_n, context_len)) {
                logits[base_logits_offset + seq_kv_offset] = sum_result[kv_iter];
            }
        }
    }
}

template <int kNextN = 1, int kNumHeads = 32, int BLOCK_KV = 4, int kTokensPerWarp = 64, int kNumWarps = 4>
__device__ __forceinline__ void
paged_mqa_logits_fp8_kv_load_subpages(const at::BFloat16* q, const uint8_t* kv_block, const float* kv_block_scales,
                                         const float* weights, const uint64_t kv_cache_stride_bytes,
                                         const uint64_t logits_stride, const uint64_t block_table_stride,
                                         PagedMqaContext context_lens, float* logits, const int* block_table) {
    extern __shared__ __align__(128 * 8) uint8_t smem_buffer[];

    constexpr int kHeadDim = 128;
    constexpr int K_TILE = 32;
    constexpr int K_STAGE = 64;
    constexpr int Q_TILE = 16;
    constexpr int KV_TILE = 16;
    constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    constexpr int K_BLOCKS_PER_STAGE = K_STAGE / K_TILE;
    constexpr int K_STAGE_ITER = kHeadDim / K_STAGE;
    constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
    constexpr int PAGES_PER_WARP = kTokensPerWarp / BLOCK_KV;
    constexpr int SUBPAGES_PER_TILE = KV_TILE / BLOCK_KV;
    constexpr int kNumKStages = 2;
    constexpr int kTokensPerCta = kTokensPerWarp * kNumWarps;
    constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
    static_assert(BLOCK_KV == 4 || BLOCK_KV == 8, "Invalid BF16 Q + FP8 KV small-block K-stage pipeline");
    static_assert(kNumHeads == 8 || kNumHeads == 16 || kNumHeads == 32 || kNumHeads == 64,
                          "Invalid BF16 Q + FP8 KV heads");
    static_assert(kTokensPerWarp == 64 && kNumWarps == 4, "Invalid BF16 Q + FP8 KV tiling");

    const int warp_idx = threadIdx.x / WARP_SIZE_GPU;
    const int lane_idx = threadIdx.x % WARP_SIZE_GPU;
    const int t_id = threadIdx.x;
    auto* smem_bf16 = reinterpret_cast<at::BFloat16*>(smem_buffer);

    const int next_n = kNextN != 1 ? blockIdx.x % kNextN : 0;
    const int q_idx = blockIdx.y;
    const int cta_idx = blockIdx.x / kNextN;
    const int start_page_idx = cta_idx * kNumWarps * PAGES_PER_WARP;
    const int warp_page_idx = start_page_idx + warp_idx * PAGES_PER_WARP;
    const int context_len = context_lens.extent<kNextN>(q_idx);
    const int num_pages = ceil_div(context_len, BLOCK_KV);
    const int base_seq_kv_offset = warp_page_idx * BLOCK_KV;
    const uint64_t base_logits_offset = q_idx * kNextN * logits_stride + next_n * logits_stride;

    if (start_page_idx >= num_pages) {
        return;
    }

    const auto* gQ = q + q_idx * kNextN * kNumHeads * kHeadDim + next_n * kNumHeads * kHeadDim;
    constexpr int kAlignmentQ = 16 / sizeof(at::BFloat16);
    constexpr int fetch_q_cnt = constexpr_ceil_div(kNumHeads * kHeadDim, kNumWarps * WARP_SIZE_GPU * kAlignmentQ);
    constexpr int fetch_q_stride = kAlignmentQ * kNumWarps * WARP_SIZE_GPU;
#pragma unroll
    for (int i = 0; i < fetch_q_cnt; ++i) {
        const int pos = t_id * kAlignmentQ + i * fetch_q_stride;
        if (pos + kAlignmentQ <= kNumHeads * kHeadDim) {
            *reinterpret_cast<f16x8_t*>(&smem_bf16[pos]) = *reinterpret_cast<const f16x8_t*>(&gQ[pos]);
        }
    }

    const auto* gW = weights + q_idx * kNextN * kNumHeads + next_n * kNumHeads;
    auto* smem_weight = reinterpret_cast<float*>(smem_bf16 + kNumHeads * kHeadDim);
    f16x8_t reg_q_operand[Q_ITER][kHeadDim / K_TILE];
    const int base_fetch_lds_q = lane_idx % Q_TILE * kHeadDim + lane_idx / Q_TILE * kAlignmentQ;
    float reg_weights[Q_ITER * 4];

    if constexpr (kNumHeads >= KV_TILE * kNumWarps) {
        smem_weight = reinterpret_cast<float*>(smem_bf16);
        __syncthreads();

#pragma unroll
        for (int i = 0; i < Q_ITER; ++i) {
#pragma unroll
            for (int j = 0; j < kHeadDim / K_TILE; ++j) {
                const int offset = base_fetch_lds_q + i * Q_TILE * kHeadDim + j * K_TILE;
                if constexpr (kNumHeads < Q_TILE) {
                    reg_q_operand[i][j] = load_padded_q_operand<kNumHeads, Q_TILE, f16x8_t>(
                        smem_bf16, offset, i * Q_TILE + lane_idx % Q_TILE);
                } else {
                    reg_q_operand[i][j] = *reinterpret_cast<f16x8_t*>(&smem_bf16[offset]);
                }
            }
        }

        __syncthreads();
        if (warp_idx == 0 && lane_idx < kNumHeads) {
            smem_weight[lane_idx] = gW[lane_idx];
        }
        __syncthreads();

#pragma unroll
        for (int j = 0; j < Q_ITER; ++j) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if constexpr (kNumHeads < Q_TILE) {
                    reg_weights[j * 4 + k] = load_padded_weight<kNumHeads, Q_TILE>(
                        smem_weight, j * Q_TILE + k * 4 + lane_idx / Q_TILE);
                } else {
                    reg_weights[j * 4 + k] = smem_weight[j * Q_TILE + k * 4 + lane_idx / Q_TILE];
                }
            }
        }
    } else {
        if (warp_idx == 0 && lane_idx < kNumHeads) {
            smem_weight[lane_idx] = gW[lane_idx];
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < Q_ITER; ++i) {
#pragma unroll
            for (int j = 0; j < kHeadDim / K_TILE; ++j) {
                const int offset = base_fetch_lds_q + i * Q_TILE * kHeadDim + j * K_TILE;
                if constexpr (kNumHeads < Q_TILE) {
                    reg_q_operand[i][j] = load_padded_q_operand<kNumHeads, Q_TILE, f16x8_t>(
                        smem_bf16, offset, i * Q_TILE + lane_idx % Q_TILE);
                } else {
                    reg_q_operand[i][j] = *reinterpret_cast<f16x8_t*>(&smem_bf16[offset]);
                }
            }
        }

#pragma unroll
        for (int j = 0; j < Q_ITER; ++j) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if constexpr (kNumHeads < Q_TILE) {
                    reg_weights[j * 4 + k] = load_padded_weight<kNumHeads, Q_TILE>(
                        smem_weight, j * Q_TILE + k * 4 + lane_idx / Q_TILE);
                } else {
                    reg_weights[j * 4 + k] = smem_weight[j * Q_TILE + k * 4 + lane_idx / Q_TILE];
                }
            }
        }
    }
    __syncthreads();

    int lane_block_idx = -1;
    if (lane_idx < PAGES_PER_WARP && warp_page_idx + lane_idx < num_pages) {
        const uint64_t block_table_offset = q_idx * block_table_stride + warp_page_idx + lane_idx;
        lane_block_idx = block_table[block_table_offset];
    }
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n\t");
    __builtin_amdgcn_sched_barrier(0);

    int scale_block_idx;
    const int page_source_lane = lane_idx / BLOCK_KV;
    const int page_shuffle_addr = page_source_lane * sizeof(int);
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                 "s_waitcnt lgkmcnt(0)\n\t"
                 : "=v"(scale_block_idx)
                 : "v"(page_shuffle_addr), "v"(lane_block_idx)
                 :);
    __builtin_amdgcn_sched_barrier(0);

    float lane_scale = 0.0f;
    if (scale_block_idx != -1) {
        const int kv_scale_stride = kv_cache_stride_bytes / sizeof(float);
        const auto* page_scales = kv_block_scales + static_cast<int64_t>(scale_block_idx) * kv_scale_stride;
        lane_scale = page_scales[lane_idx % BLOCK_KV];
    }

    int overlapped_prefetched_block_idx = -1;
    if constexpr (kNumHeads != 32) {
        constexpr int kLoadsPerRow = K_STAGE / 16;
        const int tile_row = lane_idx / kLoadsPerRow;
        const int page_delta = tile_row / BLOCK_KV;
        const int block_shuffle_addr = page_delta * sizeof(int);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                     "s_waitcnt lgkmcnt(0)\n\t"
                     : "=v"(overlapped_prefetched_block_idx)
                     : "v"(block_shuffle_addr), "v"(lane_block_idx)
                     :);
        __builtin_amdgcn_sched_barrier(0);

        const int tile_col = lane_idx % kLoadsPerRow * 16;
        const bool valid = overlapped_prefetched_block_idx != -1;
        const auto* page =
            valid ? kv_block + static_cast<int64_t>(overlapped_prefetched_block_idx) * kv_cache_stride_bytes : kv_block;
        long glob_kv_desc[2];
        glob_kv_desc[0] = *reinterpret_cast<const long*>(&page);
        glob_kv_desc[1] = (static_cast<long>(0x20000) << 32) | 0xFFFFFFFE;
        auto* src = reinterpret_cast<v4i*>(glob_kv_desc);
        constexpr int kSmemStageBytes = KV_TILE * K_STAGE;
        constexpr int kSmemWarpBytes = kNumKStages * kSmemStageBytes;
        auto* smem_warp_kv_start = smem_buffer + warp_idx * kSmemWarpBytes;
#pragma unroll
        for (int k_stage = 0; k_stage < K_STAGE_ITER; ++k_stage) {
            const int page_linear = valid ? tile_row % BLOCK_KV * kHeadDim + k_stage * K_STAGE + tile_col : -1;
            auto* lds_ptr = smem_warp_kv_start + k_stage * kSmemStageBytes + tile_row * K_STAGE + tile_col;
            buffer_load_lds_x4(src, lds_ptr, page_linear);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (kNumHeads != 32) {
        asm volatile("s_waitcnt vmcnt(2)\n\t");
    } else {
        asm volatile("s_waitcnt vmcnt(0)\n\t");
    }
    __builtin_amdgcn_sched_barrier(0);

    float kv_scale[KV_ITER];
    if constexpr (kNumHeads != 32) {
        const int scale_lane = lane_idx % KV_TILE;
        const int scale_shuffle_addr_0 = (0 * KV_TILE + scale_lane) * sizeof(float);
        const int scale_shuffle_addr_1 = (1 * KV_TILE + scale_lane) * sizeof(float);
        const int scale_shuffle_addr_2 = (2 * KV_TILE + scale_lane) * sizeof(float);
        const int scale_shuffle_addr_3 = (3 * KV_TILE + scale_lane) * sizeof(float);
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("ds_bpermute_b32 %0, %4, %8\n\t"
                     "ds_bpermute_b32 %1, %5, %8\n\t"
                     "ds_bpermute_b32 %2, %6, %8\n\t"
                     "ds_bpermute_b32 %3, %7, %8\n\t"
                     "s_waitcnt lgkmcnt(0)\n\t"
                     : "=v"(kv_scale[0]), "=v"(kv_scale[1]), "=v"(kv_scale[2]), "=v"(kv_scale[3])
                     : "v"(scale_shuffle_addr_0), "v"(scale_shuffle_addr_1), "v"(scale_shuffle_addr_2),
                       "v"(scale_shuffle_addr_3), "v"(lane_scale)
                     :);
        __builtin_amdgcn_sched_barrier(0);
    } else {
#pragma unroll
        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
            const int scale_source_lane = kv_iter * KV_TILE + lane_idx % KV_TILE;
            const int scale_shuffle_addr = scale_source_lane * sizeof(float);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                         "s_waitcnt lgkmcnt(0)\n\t"
                         : "=v"(kv_scale[kv_iter])
                         : "v"(scale_shuffle_addr), "v"(lane_scale)
                         :);
            __builtin_amdgcn_sched_barrier(0);
        }
    }

    if (warp_page_idx >= num_pages) {
        return;
    }

    constexpr int smem_k_stage_size_per_warp = KV_TILE * K_STAGE;
    constexpr int smem_k_block_per_warp = kNumKStages * smem_k_stage_size_per_warp;
    auto* smem_warp_kv_start = smem_buffer + warp_idx * smem_k_block_per_warp;

    const auto get_raw_k_block_idx = [&](const int kv_iter) {
        constexpr int kLoadsPerRow = K_STAGE / 16;
        const int tile_row = lane_idx / kLoadsPerRow;
        const int page_delta = kv_iter * SUBPAGES_PER_TILE + tile_row / BLOCK_KV;
        const int block_shuffle_addr = page_delta * sizeof(int);
        int current_block_idx;
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                     "s_waitcnt lgkmcnt(0)\n\t"
                     : "=v"(current_block_idx)
                     : "v"(block_shuffle_addr), "v"(lane_block_idx)
                     :);
        __builtin_amdgcn_sched_barrier(0);
        return current_block_idx;
    };

    const auto buffer_load_raw_k_stage = [&](const int kv_iter, const int k_stage, const int smem_stage,
                                             const int current_block_idx) {
        constexpr int kLoadsPerRow = K_STAGE / 16;
        const int tile_row = lane_idx / kLoadsPerRow;
        const int tile_col = lane_idx % kLoadsPerRow * 16;
        const int page_delta = kv_iter * SUBPAGES_PER_TILE + tile_row / BLOCK_KV;

        const bool valid = page_delta < PAGES_PER_WARP && current_block_idx != -1;
        const auto* page =
            valid ? kv_block + static_cast<int64_t>(current_block_idx) * kv_cache_stride_bytes : kv_block;
        long glob_kv_desc[2];
        glob_kv_desc[0] = *reinterpret_cast<const long*>(&page);
        glob_kv_desc[1] = (static_cast<long>(0x20000) << 32) | 0xFFFFFFFE;
        auto* src = reinterpret_cast<v4i*>(glob_kv_desc);
        const int page_linear = valid ? tile_row % BLOCK_KV * kHeadDim + k_stage * K_STAGE + tile_col : -1;
        auto* lds_ptr = smem_warp_kv_start + smem_stage * smem_k_stage_size_per_warp + tile_row * K_STAGE + tile_col;
        buffer_load_lds_x4(src, lds_ptr, page_linear);
        __builtin_amdgcn_sched_barrier(0);
    };

    int prefetched_block_idx;
    if constexpr (kNumHeads != 32) {
        prefetched_block_idx = overlapped_prefetched_block_idx;
    } else {
        prefetched_block_idx = get_raw_k_block_idx(0);
        buffer_load_raw_k_stage(0, 0, 0, prefetched_block_idx);
        buffer_load_raw_k_stage(0, 1, 1, prefetched_block_idx);
    }
    const int base_fetch_lds_kv = lane_idx % KV_TILE * K_STAGE + lane_idx / KV_TILE * 8;
    float sum_result[KV_ITER];
    constexpr int kRawKSmemBytes = kNumWarps * kNumKStages * KV_TILE * K_STAGE;
    auto* smem_pipeline_results = reinterpret_cast<float*>(smem_buffer + kRawKSmemBytes) + warp_idx * KV_ITER * KV_TILE;
#pragma unroll
    for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
        fp32x4 acc[Q_ITER];
        CLEAR_ACC(acc, Q_ITER);

#pragma unroll
        for (int k_stage = 0; k_stage < K_STAGE_ITER; ++k_stage) {
            const int linear_k_stage = kv_iter * K_STAGE_ITER + k_stage;
            const int next_linear_k_stage = linear_k_stage + 1;
            if (next_linear_k_stage < KV_ITER * K_STAGE_ITER) {
                WAIT_VMCNT_LDS(1);
            } else {
                WAIT_VMCNT_LDS(0);
            }

            auto* smem_stage_start = smem_warp_kv_start + linear_k_stage % kNumKStages * smem_k_stage_size_per_warp;
            const int lds_addr = reinterpret_cast<size_t>(smem_stage_start + base_fetch_lds_kv);
            v4i raw_kv_words;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("ds_read2_b64 %0, %1 offset1:4\n\t"
                         "s_waitcnt lgkmcnt(0)\n\t"
                         : "=v"(raw_kv_words)
                         : "v"(lds_addr)
                         :);
            __builtin_amdgcn_sched_barrier(0);
            const auto* raw_kv_operand = reinterpret_cast<const intx2*>(&raw_kv_words);

            const int prefetch_linear_k_stage = linear_k_stage + kNumKStages;
            if (prefetch_linear_k_stage < KV_ITER * K_STAGE_ITER) {
                const int next_kv_iter = prefetch_linear_k_stage / K_STAGE_ITER;
                const int next_k_stage = prefetch_linear_k_stage % K_STAGE_ITER;
                if (next_k_stage == 0) {
                    prefetched_block_idx = get_raw_k_block_idx(next_kv_iter);
                }
                buffer_load_raw_k_stage(next_kv_iter, next_k_stage, prefetch_linear_k_stage % kNumKStages,
                                        prefetched_block_idx);
            }

#pragma unroll
            for (int k_block = 0; k_block < K_BLOCKS_PER_STAGE; ++k_block) {
                const f16x8_t reg_kv_operand =
                    convert_fp8x8_e4m3fn_to_bf16(raw_kv_operand[k_block]);
                const int q_k_block = k_stage * K_BLOCKS_PER_STAGE + k_block;
#pragma unroll
                for (int i = 0; i < Q_ITER; ++i) {
                    builtin_b16_mmac<false>(reg_kv_operand.front, reg_q_operand[i][q_k_block].front, acc[i]);
                    builtin_b16_mmac<false>(reg_kv_operand.rear, reg_q_operand[i][q_k_block].rear, acc[i]);
                }
            }
        }

        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < Q_ITER; ++j) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                sum += fmaxf(acc[j][k], 0.0f) * reg_weights[j * 4 + k];
            }
        }
        sum *= kv_scale[kv_iter];
#pragma unroll
        for (uint32_t shfl_idx = 16; shfl_idx <= 32; shfl_idx <<= 1) {
            const int shuffle_addr = (lane_idx + shfl_idx) * sizeof(float);
            float shuffled_sum;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                         "s_waitcnt lgkmcnt(0)\n\t"
                         : "=v"(shuffled_sum)
                         : "v"(shuffle_addr), "v"(sum)
                         :);
            __builtin_amdgcn_sched_barrier(0);
            sum += shuffled_sum;
        }
        if constexpr (kNumHeads == 64) {
            if (lane_idx < KV_TILE) {
                smem_pipeline_results[kv_iter * KV_TILE + lane_idx] = sum;
            }
        } else {
            sum_result[kv_iter] = sum;
        }
    }

    auto* smem_write_back = reinterpret_cast<float*>(smem_warp_kv_start);
    if constexpr (kNumHeads == 64) {
        smem_write_back = smem_pipeline_results;
    } else {
        if (lane_idx < KV_TILE) {
#pragma unroll
            for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
                smem_write_back[kv_iter * KV_TILE + lane_idx] = sum_result[kv_iter];
            }
        }
    }
    __syncthreads();

    const int seq_kv_offset = base_seq_kv_offset + lane_idx;
    if (seq_kv_offset < context_lens.limit<kNextN>(q_idx, next_n, context_len)) {
        logits[base_logits_offset + seq_kv_offset] = smem_write_back[lane_idx];
    }
}

template <typename Element, int kNextN = 1, int kNumHeads = 64,
          int kHeadDim = 128, int BLOCK_KV = 4,
          int kTokensPerWarp = 64, int kNumWarps = 4>
__device__ __forceinline__ void paged_mqa_logits_load_subpages(const Element* q,
                                             const Element* kv_block,
                                             const float* weights,
                                             const int batch_size,
                                             const int num_kv_blocks,
                                             const uint64_t kv_cache_stride_bytes,
                                             const uint64_t logits_stride,
                                             const uint64_t block_table_stride,
                                             PagedMqaContext context_lens,
                                             float* logits,
                                             const int* block_table) {
    const int& warp_idx = threadIdx.x / 64;
    const int& lane_idx = threadIdx.x % 64;
    const int& t_id = threadIdx.x;

    static constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;

    static constexpr int K_TILE = 32;
    static constexpr int Q_TILE = 16;
    static constexpr int KV_TILE = 16;
    static constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
    static constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
    static constexpr int PAGES_PER_WARP = kTokensPerWarp / BLOCK_KV;
    static constexpr int SUBPAGES_PER_TILE = KV_TILE / BLOCK_KV;
    static_assert((BLOCK_KV == 4 || BLOCK_KV == 8) &&
                          kTokensPerWarp == 64, "Invalid small BLOCK_KV");

    extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];

    constexpr bool is_half = std::is_same<Element, at::Half>::value;

    auto* smem_kv_block = reinterpret_cast<Element*>(smem_buffer);

    const auto next_n = kNextN != 1 ? blockIdx.x % kNextN : 0;

    int q_idx = blockIdx.y;
    int start_kv_idx = blockIdx.x / kNextN * kNumWarps * PAGES_PER_WARP;
    int warp_kv_idx = start_kv_idx + warp_idx * PAGES_PER_WARP;
    int context_len = context_lens.extent<kNextN>(q_idx);
    int num_kv = ceil_div(context_len, BLOCK_KV);

    auto base_logits_offset = q_idx * kNextN * logits_stride + next_n * logits_stride;
    auto base_seq_kv_offset = warp_kv_idx * BLOCK_KV;

    if (start_kv_idx >= num_kv) {
        return;
    }

    constexpr int K_BLOCK_MAX = kHeadDim / K_TILE;
    const auto* gQ = q + q_idx * kNextN * kNumHeads * kHeadDim + next_n * kNumHeads * kHeadDim;
    const auto* gW = weights + q_idx * kNextN * kNumHeads + next_n * kNumHeads;
    f16x8_t reg_q_operand[Q_ITER][K_BLOCK_MAX];
    float reg_weights[Q_ITER * 4];
    stage_paged_mqa_qw<Element, kNumHeads, kHeadDim, kNumWarps, true>(
        gQ, gW, smem_kv_block, reg_q_operand, reg_weights);

    int kv_block_idx[PAGES_PER_WARP];
    uint64_t block_table_offset = q_idx * block_table_stride + warp_kv_idx;
    #pragma unroll
    for (int i = 0; i < PAGES_PER_WARP; ++i) {
        kv_block_idx[i] = warp_kv_idx + i < num_kv ? block_table[block_table_offset + i] : -1;
    }

    __syncthreads();

    if (warp_kv_idx >= num_kv) {
        return;
    }

    constexpr int kAlignmentKV = 16 / sizeof(Element);
    constexpr int smem_kv_block_per_warp = KV_TILE * kHeadDim;
    auto smem_warp_kv_start = smem_kv_block + warp_idx * smem_kv_block_per_warp;
    auto base_fetch_lds_KV = lane_idx % 16 * kHeadDim + lane_idx / 16 * 8;

    fp32x4 acc[Q_ITER][KV_ITER];
    CLEAR_ACC_2D(acc, Q_ITER, KV_ITER);
    float sum_result[KV_ITER] = {0.f};
    f16x8_t reg_kv_operand;

    #pragma unroll
    for (uint32_t kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
        constexpr long stride = 0x0;
        #pragma unroll
        for (int subpage = 0; subpage < SUBPAGES_PER_TILE; ++subpage) {
            const int page_delta = kv_iter * SUBPAGES_PER_TILE + subpage;
            const int current_block_idx = page_delta < PAGES_PER_WARP ? kv_block_idx[page_delta] : -1;
            auto gKv = current_block_idx != -1 ? kv_block + (int64_t)current_block_idx * BLOCK_KV * kHeadDim : kv_block;

            long glob_kv_desc[2];
            glob_kv_desc[0] = *reinterpret_cast<const long *>(&gKv);
            glob_kv_desc[0] = glob_kv_desc[0] | stride << 48;
            glob_kv_desc[1] = (long) 0x20000 << 32 | 0xFFFFFFFE;
            auto *src = reinterpret_cast<v4i *>(glob_kv_desc);

            constexpr int PAGE_LOAD_ITER = BLOCK_KV / 4;
            #pragma unroll
            for (int load_iter = 0; load_iter < PAGE_LOAD_ITER; ++load_iter) {
                const int page_linear_elem = (load_iter * WARP_SIZE_GPU + lane_idx) * kAlignmentKV;
                const int row_in_page = page_linear_elem / kHeadDim;
                const int col_in_page = page_linear_elem - row_in_page * kHeadDim;
                const int row_in_tile = subpage * BLOCK_KV + row_in_page;
                auto smem_ptr = smem_warp_kv_start + row_in_tile * kHeadDim + col_in_page;
                int inner_warp_offset = current_block_idx != -1 ? page_linear_elem * sizeof(Element) : -1;
                #if defined(__gfx936__) || defined(__gfx938__)
                auto lds_ptr = reinterpret_cast<uint8_t *>(
                    smem_warp_kv_start + subpage * BLOCK_KV * kHeadDim +
                    load_iter * WARP_SIZE_GPU * kAlignmentKV);
                buffer_load_lds_x4(src, lds_ptr, inner_warp_offset);
                #else
                f16x8_t fetched;
                fetched.data = {0};
                if (current_block_idx != -1) {
                    fetched = *reinterpret_cast<const f16x8_t *>(gKv + page_linear_elem);
                }
                *reinterpret_cast<f16x8_t *>(smem_ptr) = fetched;
                #endif
            }
        }

        WAIT_VMCNT_LDS(0);

        #pragma unroll
        for (uint32_t k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
            auto fetch_lds_kv = base_fetch_lds_KV + k_block * K_TILE;
            int lds_addr = reinterpret_cast<size_t>(smem_warp_kv_start + fetch_lds_kv);
            __builtin_amdgcn_sched_barrier(0);
            asm volatile(
                "\n ds_read_b128 %0 ,%1\n\t"
                "s_waitcnt lgkmcnt(0) \n\t"
                : "=v"(reg_kv_operand)
                : "v"(lds_addr)
                :);
            __builtin_amdgcn_sched_barrier(0);

            #pragma unroll
            for (int i = 0; i < Q_ITER; ++i) {
                builtin_b16_mmac<is_half>(reg_kv_operand.front, reg_q_operand[i][k_block].front, acc[i][kv_iter]);
                builtin_b16_mmac<is_half>(reg_kv_operand.rear, reg_q_operand[i][k_block].rear, acc[i][kv_iter]);
            }

            if (k_block == K_BLOCK_MAX - 1) {
                const auto& transform = [&](const uint32_t& j, const uint32_t& k, const float& f) {
                    return fmaxf(f, 0) * reg_weights[j * 4 + k];
                };

                auto& sum = sum_result[kv_iter];
                for (int j = 0; j < Q_ITER; ++j) {
                    for (int k = 0; k < 4; ++k) {
                        sum += transform(j, k, acc[j][kv_iter][k]);
                    }
                }

                #pragma unroll
                for (uint32_t shfl_idx = 16, j = 0; j < 2; ++j, shfl_idx = shfl_idx << 1) {
                    sum += __shfl_down_sync(0xffffffffffffffff, sum, shfl_idx);
                }
            }
        }
    }

    auto* smem_write_back = reinterpret_cast<float*>(smem_warp_kv_start);
    if (lane_idx < KV_TILE) {
        #pragma unroll
        for (int i = 0; i < KV_ITER; ++i) {
            smem_write_back[i * KV_TILE + lane_idx] = sum_result[i];
        }
    }
    __syncthreads();

    float permuted_result = smem_write_back[lane_idx];

    auto seq_kv_offset = base_seq_kv_offset + lane_idx;
    if (seq_kv_offset < context_lens.limit<kNextN>(q_idx, next_n, context_len)) {
        logits[base_logits_offset + seq_kv_offset] = permuted_result;
    }
}

// The tile loader follows page geometry at compile time.
template <typename Element, int Next, int Heads, int Page>
__attribute__((amdgpu_flat_work_group_size(1, 512)))
#if defined(__gfx936__)
__attribute__((aligned((paged_mqa_b16_reuses_kv<Next, Heads, Page> ? 512 : 256))))
#endif
__global__ void paged_mqa_logits(const Element* q, const Element* kv_block, const float* weights,
    int batch, int num_pages, uint64_t kv_stride, uint64_t logits_stride, uint64_t block_table_stride,
    PagedMqaContext context_lens, float* logits, const int* block_table) {
    constexpr int Warps = kPagedMqaWarps;
    constexpr int TokensPerWave = kPagedMqaTokensPerWave;
    if constexpr (Page < 16) {
        paged_mqa_logits_load_subpages<Element, Next, Heads, 128, Page, TokensPerWave, Warps>(
            q, kv_block, weights, batch, num_pages, kv_stride, logits_stride, block_table_stride,
            context_lens, logits, block_table);
    } else if constexpr (paged_mqa_b16_reuses_kv<Next, Heads, Page>) {
        constexpr int kNextN = Next, kNumHeads = Heads, kHeadDim = 128, BLOCK_KV = Page;
        constexpr bool kKvInVgpr = paged_mqa_b16_kv_in_vgpr<Next, Heads>;
        constexpr int K_TILE = 32;
        constexpr int Q_TILE = 16;
        constexpr int KV_TILE = 16;
        constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
        constexpr int K_BLOCK_MAX = kHeadDim / K_TILE;
        constexpr int kNumWarps = 4;
        constexpr int KV_ITER = 4;
        constexpr int kTokensPerCta = kNumWarps * KV_ITER * KV_TILE;
        constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
        constexpr bool is_half = std::is_same<Element, at::Half>::value;

        static_assert(kNextN >= 2 && kNextN <= 5, "Invalid multi-next size");
        static_assert(BLOCK_KV == 16 || BLOCK_KV == 32 || BLOCK_KV == 64,
                              "Invalid page-major BLOCK_KV");
        static_assert(kHeadDim == 128, "Invalid head dimension");
        static_assert(!kKvInVgpr || kNumHeads <= 16,
                              "Register-KV multi-next path only supports up to 16 heads");

        const int warp_idx = threadIdx.x / WARP_SIZE_GPU;
        const int lane_idx = threadIdx.x % WARP_SIZE_GPU;
        const int t_id = threadIdx.x;
        const int q_idx = blockIdx.y;
        const int context_len = context_lens.extent<kNextN>(q_idx);
        const int num_kv = ceil_div(context_len, BLOCK_KV);
        const int cta_seq_kv_offset = blockIdx.x * kTokensPerCta;
        if (cta_seq_kv_offset >= num_kv * BLOCK_KV) {
            return;
        }

        // Keeping Q in registers across this CTA's four KV tiles is what lets one
        // wave reuse the same loaded K tile for every next query.
        f16x8_t reg_q_operand[kNextN][Q_ITER][K_BLOCK_MAX];
        const int base_fetch_q = lane_idx % Q_TILE * kHeadDim + lane_idx / Q_TILE * 8;
        #pragma unroll
        for (int next_n = 0; next_n < kNextN; ++next_n) {
            const auto* gQ = q + q_idx * kNextN * kNumHeads * kHeadDim + next_n * kNumHeads * kHeadDim;
            #pragma unroll
            for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
                #pragma unroll
                for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
                    const int head_idx = q_iter * Q_TILE + lane_idx % Q_TILE;
                    const int q_offset = base_fetch_q + q_iter * Q_TILE * kHeadDim + k_block * K_TILE;
                    f16x8_t value = {};
                    if (head_idx < kNumHeads) {
                        value = *reinterpret_cast<const f16x8_t*>(&gQ[q_offset]);
                    }
                    reg_q_operand[next_n][q_iter][k_block] = value;
                }
            }
        }

        float reg_weights[kNextN][Q_ITER * 4];
        #pragma unroll
        for (int next_n = 0; next_n < kNextN; ++next_n) {
            const auto* gW = weights + q_idx * kNextN * kNumHeads + next_n * kNumHeads;
            #pragma unroll
            for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
                #pragma unroll
                for (int weight_idx = 0; weight_idx < 4; ++weight_idx) {
                    const int head_idx = q_iter * Q_TILE + weight_idx * 4 + lane_idx / Q_TILE;
                    reg_weights[next_n][q_iter * 4 + weight_idx] = head_idx < kNumHeads ? gW[head_idx] : 0.0f;
                }
            }
        }

        extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];
        Element* smem_kv_tile = nullptr;
        if constexpr (!kKvInVgpr) {
            smem_kv_tile = reinterpret_cast<Element*>(smem_buffer) +
                warp_idx * KV_TILE * kHeadDim;
        }
        const uint64_t block_table_offset = q_idx * block_table_stride;
        const int base_fetch_kv = lane_idx % KV_TILE * kHeadDim + lane_idx / KV_TILE * 8;

        #pragma unroll
        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
            const int cta_tile_idx = kv_iter * kNumWarps + warp_idx;
            const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
            const bool valid = seq_kv_tile_offset / BLOCK_KV < num_kv;
            int kv_block_idx = -1;

            if (lane_idx == 0 && valid) {
                kv_block_idx = block_table[block_table_offset + seq_kv_tile_offset / BLOCK_KV];
            }
            kv_block_idx = __shfl_sync(0xffffffffffffffff, kv_block_idx, 0);
            f16x8_t reg_kv_operands[K_BLOCK_MAX] = {};
            if constexpr (kKvInVgpr) {
                if (kv_block_idx != -1) {
                    const auto* page = kv_block + static_cast<int64_t>(kv_block_idx) * BLOCK_KV * kHeadDim;
                    const int page_tile_offset = (seq_kv_tile_offset % BLOCK_KV) * kHeadDim + base_fetch_kv;
                    #pragma unroll
                    for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
                        reg_kv_operands[k_block] = *reinterpret_cast<const f16x8_t*>(
                            page + page_tile_offset + k_block * K_TILE);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
            } else if (kv_block_idx != -1) {
                const auto* page = kv_block + static_cast<int64_t>(kv_block_idx) * BLOCK_KV * kHeadDim;
                buffer_load_page_tile_lds<Element, kHeadDim, KV_TILE>(
                    page, seq_kv_tile_offset % BLOCK_KV, lane_idx, smem_kv_tile);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("s_waitcnt vmcnt(0)\n\t" ::: "memory");
                __builtin_amdgcn_sched_barrier(0);
            }

            #pragma unroll
            for (int next_n = 0; next_n < kNextN; ++next_n) {
                float sum = 0.0f;
                if (valid) {
                    fp32x4 acc[Q_ITER];
                    CLEAR_ACC(acc, Q_ITER);

                    #pragma unroll
                    for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
                        f16x8_t reg_kv_operand;
                        if constexpr (kKvInVgpr) {
                            reg_kv_operand = reg_kv_operands[k_block];
                        } else {
                            const int lds_addr = reinterpret_cast<size_t>(
                                smem_kv_tile + base_fetch_kv + k_block * K_TILE);
                            __builtin_amdgcn_sched_barrier(0);
                            asm volatile("ds_read_b128 %0, %1\n\t"
                                         "s_waitcnt lgkmcnt(0)\n\t"
                                         : "=v"(reg_kv_operand)
                                         : "v"(lds_addr)
                                         :);
                            __builtin_amdgcn_sched_barrier(0);
                        }

                        #pragma unroll
                        for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
                            builtin_b16_mmac<is_half>(
                                reg_kv_operand.front, reg_q_operand[next_n][q_iter][k_block].front, acc[q_iter]);
                            builtin_b16_mmac<is_half>(
                                reg_kv_operand.rear, reg_q_operand[next_n][q_iter][k_block].rear, acc[q_iter]);
                        }
                    }

                    #pragma unroll
                    for (int q_iter = 0; q_iter < Q_ITER; ++q_iter) {
                        #pragma unroll
                        for (int weight_idx = 0; weight_idx < 4; ++weight_idx) {
                            sum += fmaxf(acc[q_iter][weight_idx], 0.0f) *
                                reg_weights[next_n][q_iter * 4 + weight_idx];
                        }
                    }
                    #pragma unroll
                    for (uint32_t shfl_idx = 16; shfl_idx <= 32; shfl_idx <<= 1) {
                        sum += __shfl_down_sync(0xffffffffffffffff, sum, shfl_idx);
                    }
                }

                if (lane_idx < KV_TILE) {
                    const int seq_kv_offset = seq_kv_tile_offset + lane_idx;
                    const uint64_t base_logits_offset = q_idx * kNextN * logits_stride + next_n * logits_stride;
                    if (valid && seq_kv_offset < context_lens.limit<kNextN>(q_idx, next_n, context_len)) {
                        logits[base_logits_offset + seq_kv_offset] = sum;
                    }
                }
            }
        }
    } else {
        paged_mqa_logits_load_pages<Element, Next, Heads, 128, Page, Page * Warps, Warps, TokensPerWave>(
            q, kv_block, weights, batch, num_pages, kv_stride, logits_stride, block_table_stride,
            context_lens, logits, block_table);
    }
}

template <int kNextN = 1, int kNumHeads = 32, int BLOCK_KV = 64, int kNumWarps = 4, int kTokensPerWarp = 64>
__attribute__((amdgpu_flat_work_group_size(1, BLOCK_KV < 16 ? 512 : kNumWarps * WARP_SIZE_GPU)))
__global__ void paged_mqa_logits_fp8_kv(const at::BFloat16* q, const uint8_t* kv_block, const float* kv_block_scales,
                             const float* weights, const uint64_t kv_cache_stride_bytes, const uint64_t logits_stride,
                             const uint64_t block_table_stride, PagedMqaContext context_lens, float* logits,
                             const int* block_table, int batch_size) {
    if constexpr (BLOCK_KV < 16) {
        paged_mqa_logits_fp8_kv_load_subpages<kNextN, kNumHeads, BLOCK_KV, kTokensPerWarp, kNumWarps>(
            q, kv_block, kv_block_scales, weights, kv_cache_stride_bytes, logits_stride, block_table_stride,
            context_lens, logits, block_table);
    } else {
        if constexpr (kNextN == 1) {
            PagedMqaWorkRange work(context_lens.data, context_lens.width, kNumWarps * kTokensPerWarp, batch_size);
            int work_batch, work_first, work_last;
            while (work.next(work_batch, work_first, work_last)) {
                paged_mqa_logits_bf16_fp8_kv_persistent_tile_loop<kNextN, kNumHeads, BLOCK_KV, kNumWarps, kTokensPerWarp>(
                    q, kv_block, kv_block_scales, weights, kv_cache_stride_bytes, logits_stride,
                    block_table_stride, context_lens, logits, block_table, work_batch, work_first, work_last);
                __syncthreads(); // Q/KV LDS may be reused by the next request.
            }
            return;
        }

        constexpr int kHeadDim = 128;
        constexpr bool kRegisterKv = kNextN > 1;
        static_assert(kNextN == 1 || kNextN == 2, "Invalid BF16 Q + FP8 KV next_n");
        constexpr int K_TILE = 32;
        constexpr int K_STAGE = 64;
        constexpr int Q_TILE = 16;
        constexpr int KV_TILE = 16;
        constexpr int Q_ITER = constexpr_ceil_div(kNumHeads, Q_TILE);
        constexpr int K_BLOCK_MAX = kHeadDim / K_TILE;
        constexpr int K_BLOCKS_PER_STAGE = K_STAGE / K_TILE;
        constexpr int K_STAGE_ITER = kHeadDim / K_STAGE;
        constexpr int KV_ITER = kTokensPerWarp / KV_TILE;
        constexpr int kNumKStages = 2;
        constexpr int kTokensPerCta = kTokensPerWarp * kNumWarps;
        constexpr uint32_t kSwizzleAlignment = kHeadDim * 8;
        static_assert(BLOCK_KV == 16 || BLOCK_KV == 32 || BLOCK_KV == 64, "Invalid BF16 Q + FP8 KV BLOCK_KV");
        static_assert(kNumHeads == 8 || kNumHeads == 16 || kNumHeads == 32 || kNumHeads == 64,
                              "Invalid BF16 Q + FP8 KV heads");
        static_assert(kTokensPerWarp == 64 && kNumWarps == 4, "Invalid BF16 Q + FP8 KV tiling");

        const int warp_idx = threadIdx.x / WARP_SIZE_GPU;
        const int lane_idx = threadIdx.x % WARP_SIZE_GPU;
        const int t_id = threadIdx.x;
        extern __shared__ __align__(kSwizzleAlignment) uint8_t smem_buffer[];
        auto* smem_bf16 = reinterpret_cast<at::BFloat16*>(smem_buffer);

        const int q_idx = blockIdx.y;
        const int cta_idx = blockIdx.x;
        const int context_len = context_lens.extent<kNextN>(q_idx);
        const int num_kv = ceil_div(context_len, BLOCK_KV);
        const int cta_seq_kv_offset = cta_idx * kTokensPerCta;
        const uint64_t base_logits_offset = q_idx * kNextN * logits_stride;

        if (cta_seq_kv_offset >= num_kv * BLOCK_KV) {
            return;
        }

        if constexpr (kRegisterKv) {
            // Register-only waves are independent: no inactive wave needs to wait
            // at the LDS barriers used by the single-query path.
            const int wave_first = cta_seq_kv_offset + warp_idx * kTokensPerWarp;
            if (wave_first >= context_len) {
                return;
            }
        }

        // A CTA consumes every next query before advancing its KV tile. R=1
        // retains the established LDS Q cache; multi-next Q/weights stay in VGPRs.
        f16x8_t reg_q_operand[kNextN][Q_ITER][K_BLOCK_MAX];
        float reg_weights[kNextN][Q_ITER * 4];
        if constexpr (kNextN == 1) {
            const auto* gQ = q + q_idx * kNumHeads * kHeadDim;
            const auto* gW = weights + q_idx * kNumHeads;
            constexpr int kAlignmentQ = 16 / sizeof(at::BFloat16);
            constexpr int fetch_q_cnt = constexpr_ceil_div(kNumHeads * kHeadDim, kNumWarps * WARP_SIZE_GPU * kAlignmentQ);
            constexpr int fetch_q_stride = kAlignmentQ * kNumWarps * WARP_SIZE_GPU;
            #pragma unroll
            for (int i = 0; i < fetch_q_cnt; ++i) {
                const int pos = t_id * kAlignmentQ + i * fetch_q_stride;
                if (pos + kAlignmentQ <= kNumHeads * kHeadDim) {
                    *reinterpret_cast<f16x8_t*>(&smem_bf16[pos]) = *reinterpret_cast<const f16x8_t*>(&gQ[pos]);
                }
            }

            constexpr bool kWeightsReuseQ = kNumHeads >= KV_TILE * kNumWarps;
            auto* smem_weight = reinterpret_cast<float*>(smem_bf16 + (kWeightsReuseQ ? 0 : kNumHeads * kHeadDim));
            if constexpr (!kWeightsReuseQ) {
                if (warp_idx == 0 && lane_idx < kNumHeads) smem_weight[lane_idx] = gW[lane_idx];
            }
            __syncthreads();
            const int base_fetch_lds_q = lane_idx % Q_TILE * kHeadDim + lane_idx / Q_TILE * kAlignmentQ;
            #pragma unroll
            for (int h = 0; h < Q_ITER; ++h) {
                #pragma unroll
                for (int j = 0; j < K_BLOCK_MAX; ++j) {
                    const int offset = base_fetch_lds_q + h * Q_TILE * kHeadDim + j * K_TILE;
                    reg_q_operand[0][h][j] = load_padded_q_operand<kNumHeads, Q_TILE, f16x8_t>(
                        smem_bf16, offset, h * Q_TILE + lane_idx % Q_TILE);
                }
            }
            if constexpr (kWeightsReuseQ) {
                __syncthreads();
                if (warp_idx == 0 && lane_idx < kNumHeads) smem_weight[lane_idx] = gW[lane_idx];
                __syncthreads();
            }
            #pragma unroll
            for (int h = 0; h < Q_ITER; ++h) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    reg_weights[0][h * 4 + j] = load_padded_weight<kNumHeads, Q_TILE>(
                        smem_weight, h * Q_TILE + j * 4 + lane_idx / Q_TILE);
                }
            }
            __syncthreads();
        } else {
            #pragma unroll
            for (int r = 0; r < kNextN; ++r) {
                const auto* query = q + int64_t(q_idx * kNextN + r) * kNumHeads * kHeadDim;
                const auto* weight = weights + int64_t(q_idx * kNextN + r) * kNumHeads;
                #pragma unroll
                for (int h = 0; h < Q_ITER; ++h) {
                    #pragma unroll
                    for (int j = 0; j < K_BLOCK_MAX; ++j) {
                        const int q_head = h * Q_TILE + lane_idx % Q_TILE;
                        const int w_head = h * Q_TILE + j * 4 + lane_idx / Q_TILE;
                        reg_q_operand[r][h][j] = {};
                        if (q_head < kNumHeads) {
                            reg_q_operand[r][h][j] = *reinterpret_cast<const f16x8_t*>(
                                query + q_head * kHeadDim + (lane_idx / Q_TILE) * 8 + j * K_TILE);
                        }
                        reg_weights[r][h * 4 + j] = w_head < kNumHeads ? weight[w_head] : 0.0f;
                    }
                }
            }
        }

        constexpr int smem_k_stage_size_per_warp = KV_TILE * K_STAGE;
        constexpr int smem_k_block_per_warp = kNumKStages * smem_k_stage_size_per_warp;
        auto* smem_warp_kv_start = smem_buffer + warp_idx * smem_k_block_per_warp;
        const uint64_t block_table_offset = q_idx * block_table_stride;
        const int kv_scale_stride = kv_cache_stride_bytes / sizeof(float);
        float sum_result[kNextN][KV_ITER] = {};
        float kv_scale[KV_ITER];
        int kv_block_idx[KV_ITER];

        if constexpr (!kRegisterKv) {
            int lane_block_idx = -1;
            if (lane_idx < KV_ITER) {
                const int cta_tile_idx = lane_idx * kNumWarps + warp_idx;
                const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
                const int page_idx = seq_kv_tile_offset / BLOCK_KV;
                if (page_idx < num_kv) {
                    lane_block_idx = block_table[block_table_offset + page_idx];
                }
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)\n\t");
            __builtin_amdgcn_sched_barrier(0);

            const int scale_kv_iter = lane_idx / KV_TILE;
            const int scale_block_shuffle_addr = scale_kv_iter * sizeof(int);
            int scale_block_idx;
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                         "s_waitcnt lgkmcnt(0)\n\t"
                         : "=v"(scale_block_idx)
                         : "v"(scale_block_shuffle_addr), "v"(lane_block_idx)
                         :);
            __builtin_amdgcn_sched_barrier(0);

            const int scale_cta_tile_idx = scale_kv_iter * kNumWarps + warp_idx;
            const int scale_seq_kv_tile_offset = cta_seq_kv_offset + scale_cta_tile_idx * KV_TILE;
            float lane_scale = 0.0f;
            if (scale_block_idx != -1) {
                const auto* page_scales = kv_block_scales + static_cast<int64_t>(scale_block_idx) * kv_scale_stride;
                lane_scale = page_scales[scale_seq_kv_tile_offset % BLOCK_KV + lane_idx % KV_TILE];
            }
            __builtin_amdgcn_sched_barrier(0);
            asm volatile("s_waitcnt vmcnt(0)\n\t");
            __builtin_amdgcn_sched_barrier(0);

        #pragma unroll
            for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
                const int block_shuffle_addr = kv_iter * sizeof(int);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                             "s_waitcnt lgkmcnt(0)\n\t"
                             : "=v"(kv_block_idx[kv_iter])
                             : "v"(block_shuffle_addr), "v"(lane_block_idx)
                             :);
                __builtin_amdgcn_sched_barrier(0);

                const int scale_shuffle_addr = (kv_iter * KV_TILE + lane_idx % KV_TILE) * sizeof(float);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                             "s_waitcnt lgkmcnt(0)\n\t"
                             : "=v"(kv_scale[kv_iter])
                             : "v"(scale_shuffle_addr), "v"(lane_scale)
                             :);
                __builtin_amdgcn_sched_barrier(0);
            }

        }

        const auto buffer_load_raw_k_stage = [&](const int kv_iter, const int k_stage, const int smem_stage) {
            const int cta_tile_idx = kv_iter * kNumWarps + warp_idx;
            const int seq_kv_tile_offset = cta_seq_kv_offset + cta_tile_idx * KV_TILE;
            const int page_idx = seq_kv_tile_offset / BLOCK_KV;
            const int block_idx = kv_block_idx[kv_iter];
            const bool valid = page_idx < num_kv && block_idx != -1;
            const auto* page = valid ? kv_block + static_cast<int64_t>(block_idx) * kv_cache_stride_bytes : kv_block;
            buffer_load_page_k_stage_lds<kHeadDim, KV_TILE, K_STAGE>(
                page, seq_kv_tile_offset % BLOCK_KV, k_stage, lane_idx, valid,
                smem_warp_kv_start + smem_stage * smem_k_stage_size_per_warp);
        };

        if constexpr (!kRegisterKv) {
            buffer_load_raw_k_stage(0, 0, 0);
            buffer_load_raw_k_stage(0, 1, 1);
        }
        const int base_fetch_lds_kv = lane_idx % KV_TILE * K_STAGE + lane_idx / KV_TILE * 8;
#pragma unroll
        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
            const int tile_first = cta_seq_kv_offset +
                (kRegisterKv ? warp_idx * kTokensPerWarp + kv_iter * KV_TILE
                             : (kv_iter * kNumWarps + warp_idx) * KV_TILE);
            const uint8_t* direct_page = nullptr;
            if constexpr (kRegisterKv) {
                if (tile_first >= context_len) continue;
                const int page_idx = block_table[block_table_offset + tile_first / BLOCK_KV];
                direct_page = kv_block + int64_t(page_idx) * kv_cache_stride_bytes;
                kv_scale[kv_iter] = kv_block_scales[int64_t(page_idx) * kv_scale_stride +
                                                   tile_first % BLOCK_KV + lane_idx % KV_TILE];
            }
            intx2 reg_raw_kv[K_BLOCK_MAX];
            if constexpr (kRegisterKv) {
                #pragma unroll
                for (int j = 0; j < K_BLOCK_MAX; ++j) {
                    __builtin_memcpy(&reg_raw_kv[j], direct_page +
                        (tile_first % BLOCK_KV + lane_idx % KV_TILE) * kHeadDim +
                        (lane_idx / KV_TILE) * 8 + j * K_TILE, sizeof(intx2));
                }
            }
            fp32x4 acc[kNextN][Q_ITER] = {};

#pragma unroll
            for (int k_stage = 0; k_stage < K_STAGE_ITER; ++k_stage) {
                v4i raw_kv_words;
                if constexpr (kRegisterKv) {
                    __builtin_memcpy(&raw_kv_words, reg_raw_kv + k_stage * K_BLOCKS_PER_STAGE, sizeof(raw_kv_words));
                } else {
                    const int linear_k_stage = kv_iter * K_STAGE_ITER + k_stage;
                    const int next_linear_k_stage = linear_k_stage + 1;
                    if (next_linear_k_stage < KV_ITER * K_STAGE_ITER) {
                        WAIT_VMCNT_LDS(1);
                    } else {
                        WAIT_VMCNT_LDS(0);
                    }

                    auto* smem_stage_start = smem_warp_kv_start + linear_k_stage % kNumKStages * smem_k_stage_size_per_warp;
                    const int lds_addr = reinterpret_cast<size_t>(smem_stage_start + base_fetch_lds_kv);
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("ds_read2_b64 %0, %1 offset1:4\n\t"
                                 "s_waitcnt lgkmcnt(0)\n\t"
                                 : "=v"(raw_kv_words)
                                 : "v"(lds_addr)
                                 :);
                    __builtin_amdgcn_sched_barrier(0);

                    const int prefetch_linear_k_stage = linear_k_stage + kNumKStages;
                    if (prefetch_linear_k_stage < KV_ITER * K_STAGE_ITER) {
                        const int next_kv_iter = prefetch_linear_k_stage / K_STAGE_ITER;
                        const int next_k_stage = prefetch_linear_k_stage % K_STAGE_ITER;
                        buffer_load_raw_k_stage(next_kv_iter, next_k_stage, prefetch_linear_k_stage % kNumKStages);
                    }
                }
                const auto* raw_kv_operand = reinterpret_cast<const intx2*>(&raw_kv_words);

#pragma unroll
                for (int k_block = 0; k_block < K_BLOCKS_PER_STAGE; ++k_block) {
                    if constexpr (kNextN == 1) {
                        // The LDS-staged single query has its own instruction schedule.
                        const f16x8_t reg_kv_operand =
                            convert_fp8x8_e4m3fn_to_bf16(raw_kv_operand[k_block]);
                        const int q_k_block = k_stage * K_BLOCKS_PER_STAGE + k_block;
                        #pragma unroll
                        for (int r = 0; r < kNextN; ++r) {
                            #pragma unroll
                            for (int i = 0; i < Q_ITER; ++i) {
                                builtin_b16_mmac<false>(reg_kv_operand.front, reg_q_operand[r][i][q_k_block].front, acc[r][i]);
                                builtin_b16_mmac<false>(reg_kv_operand.rear, reg_q_operand[r][i][q_k_block].rear, acc[r][i]);
                            }
                        }
                    } else {
                        const int q_k_block = k_stage * K_BLOCKS_PER_STAGE + k_block;
                        accumulate_paged_fp8_kv<false>(raw_kv_operand[k_block], reg_q_operand, q_k_block, acc);
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < kNextN; ++r) {
                float sum = 0.0f;
                if constexpr (kNextN == 1) {
                    #pragma unroll
                    for (int j = 0; j < Q_ITER; ++j) {
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            sum += fmaxf(acc[r][j][k], 0.0f) * reg_weights[r][j * 4 + k];
                        }
                    }
                } else {
                    sum = reduce_paged_fp8_kv_heads(acc[r], reg_weights[r]);
                }
                sum *= kv_scale[kv_iter];
        #pragma unroll
                for (uint32_t shfl_idx = 16; shfl_idx <= 32; shfl_idx <<= 1) {
                    const uint32_t shuffle_addr = (lane_idx + shfl_idx) * sizeof(float);
                    float shuffled_sum;
                    __builtin_amdgcn_sched_barrier(0);
                    asm volatile("ds_bpermute_b32 %0, %1, %2\n\t"
                                 "s_waitcnt lgkmcnt(0)\n\t"
                                 : "=v"(shuffled_sum)
                                 : "v"(shuffle_addr), "v"(sum)
                                 :);
                    __builtin_amdgcn_sched_barrier(0);
                    sum += shuffled_sum;
                }
                sum_result[r][kv_iter] = sum;
            }
        }

#pragma unroll
        for (int kv_iter = 0; kv_iter < KV_ITER; ++kv_iter) {
            const int seq_kv_tile_offset = cta_seq_kv_offset +
                (kRegisterKv ? warp_idx * kTokensPerWarp + kv_iter * KV_TILE
                             : (kv_iter * kNumWarps + warp_idx) * KV_TILE);
            if (lane_idx < KV_TILE) {
                const int seq_kv_offset = seq_kv_tile_offset + lane_idx;
                #pragma unroll
                for (int r = 0; r < kNextN; ++r) {
                    const uint64_t output_offset = base_logits_offset + r * logits_stride + seq_kv_offset;
                    if (seq_kv_offset < context_lens.limit<kNextN>(q_idx, r, context_len)) {
                        logits[output_offset] = sum_result[r][kv_iter];
                    }
                }
            }
        }
    }
}

constexpr int kPagedMqaWaveTile = 16;

inline bool paged_mqa_operands_aligned(const PagedMqaWorkArgs& a) {
    return (reinterpret_cast<uintptr_t>(a.q) | reinterpret_cast<uintptr_t>(a.kv) | a.kv_stride) % 16 == 0;
}

template <class Fragment, bool Aligned>
__device__ __forceinline__ Fragment paged_mqa_load(const uint8_t* address) {
    if constexpr (Aligned) {
        return *reinterpret_cast<const Fragment*>(address);
    } else {
        Fragment fragment;
        __builtin_memcpy(&fragment, address, sizeof(fragment));
        return fragment;
    }
}

template <bool Inline, int Tile, int Queries = 2>
class PagedMqaQueryRange {
    const int64_t* prefix_;
    uint64_t cursor_, end_, base_ = 0;
    uint64_t lane_tiles_ = 0;
    int unit_ = 0;

public:
    __device__ __forceinline__ PagedMqaQueryRange(
        const PagedMqaWorkArgs& a, int units, int groups, unsigned worker, unsigned workers)
        : prefix_(a.prefix) {
        if constexpr (!Inline) {
            if constexpr (Queries == 4) {
                prefix_ += 2 * (a.batch * ((a.next_n + 1) / 2) + 1);
            }
            if constexpr (Tile == 64) {
                prefix_ += units + 1;
            }
        }
        uint64_t total, inclusive = 0;
        if constexpr (Inline) {
            const int lane = threadIdx.x & 63;
            if (lane < units) {
                const int request = groups == 1 ? lane : lane / groups;
                const int first = (lane - request * groups) * Queries;
                int length = 0;
                #pragma unroll
                for (int row = 0; row < Queries; ++row) {
                    if (first + row < a.next_n) {
                        length = ::max(length, a.context.limit(request, first + row, a.next_n));
                    }
                }
                lane_tiles_ = (uint64_t(length) + Tile - 1) / Tile;
            }
            inclusive = lane_tiles_;
            for (int offset = 1; offset < 64; offset <<= 1) {
                const uint64_t left = __shfl_up(inclusive, offset, 64);
                if (lane >= offset) {
                    inclusive += left;
                }
            }
            total = __shfl(inclusive, 63, 64);
        } else {
            total = prefix_[units];
        }
        const uint64_t quotient = total <= UINT32_MAX ? uint32_t(total) / workers : total / workers;
        const uint64_t remainder = total - quotient * workers;
        cursor_ = worker * quotient + ::min(uint64_t(worker), remainder);
        end_ = cursor_ + quotient + (worker < remainder);
        if (cursor_ >= end_) {
            return;
        }
        // Prefix counts are monotonic and omit empty query groups.
        if constexpr (Inline) {
            unit_ = __ffsll(__ballot(inclusive > cursor_)) - 1;
            base_ = __shfl(inclusive - lane_tiles_, unit_, 64);
        } else {
            int hi = units;
            while (unit_ < hi) {
                const int middle = unit_ + (hi - unit_) / 2;
                if (uint64_t(prefix_[middle + 1]) <= cursor_) {
                    unit_ = middle + 1;
                } else {
                    hi = middle;
                }
            }
            base_ = prefix_[unit_];
        }
    }

    __device__ __forceinline__ bool next(int& unit, int& first, int& last) {
        while (cursor_ < end_) {
            const uint64_t boundary = Inline ? base_ + __shfl(lane_tiles_, unit_, 64) : prefix_[unit_ + 1];
            const uint64_t stop = ::min(boundary, end_);
            unit = unit_++;
            first = int(cursor_ - base_);
            last = int(stop - base_);
            cursor_ = stop;
            base_ = boundary;
            if (first < last) {
                return true;
            }
        }
        return false;
    }
};

template <class Math, int Heads, int Rows, bool Subpage>
__device__ __forceinline__ void paged_mqa_score_span(
    const PagedMqaWorkArgs& a, int request, int first, int last, int first_query) {
    constexpr int dim = 128, head_tiles = (Heads + 15) / 16;
    constexpr int steps = dim / Math::Step, q_bytes = dim * Math::QBytes;
    constexpr int k_bytes = dim * Math::KBytes;
    const int lane = threadIdx.x & 63, pos = lane & 15, group = lane >> 4;
    const int row_base = request * a.next_n + first_query;
    int ends[Rows];
    int max_end = 0;
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        ends[row] = a.context.limit(request, first_query + row, a.next_n);
        max_end = ::max(max_end, ends[row]);
    }
    // The opaque plan is width-independent. An explicitly cropped output
    // may cover only part of a request's scheduled range.
    last = ::min(last, int((int64_t(max_end) + kPagedMqaWaveTile - 1) / kPagedMqaWaveTile));
    if (first >= last) {
        return;
    }

    // The last tile may contain padding pages. The limit is uniform within a wave.
    const int page_limit = Subpage
        ? ::min(a.table_cols, ((__builtin_amdgcn_readfirstlane(max_end) - 1) >> a.page_shift) + 1)
        : a.table_cols;
    using Fragment = typename Math::Fragment;
    Fragment q[Rows][head_tiles][steps];
    float weights[Rows][head_tiles][4];
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        const auto* query = a.q + int64_t(row_base + row) * Heads * q_bytes;
        const auto* weight = a.weights + int64_t(row_base + row) * Heads;
        #pragma unroll
        for (int h = 0; h < head_tiles; ++h) {
            const int head = h * 16 + pos;
            #pragma unroll
            for (int s = 0; s < steps; ++s) {
                q[row][h][s] = head < Heads
                    ? Math::load_q(query + head * q_bytes, s, group) : Fragment{};
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int weight_head = h * 16 + group + 4 * j;
                weights[row][h][j] = weight_head < Heads ? weight[weight_head] : 0.f;
            }
        }
    }

    const auto* table = a.table + int64_t(request) * a.table_stride;
    for (int tile = first; tile < last; ++tile) {
        const int begin = tile * kPagedMqaWaveTile;
        const int token = begin + pos;
        const int logical_page = (Subpage ? token : begin) >> a.page_shift;
        int physical_page = logical_page < page_limit ? table[logical_page] : -1;
        if constexpr (!Subpage) {
            physical_page = __builtin_amdgcn_readfirstlane(physical_page);
        }
        const bool valid_page = physical_page >= 0;
        const int in_page = token & (a.page - 1);
        const auto* page = a.kv + int64_t(valid_page ? physical_page : 0) * a.kv_stride;

        Fragment k[steps];
        if constexpr ((Subpage && Math::StageSubpages) || (Heads == 64 && Math::StageHighHeads)) {
            Math::load_subpages(a, physical_page, begin, k);
        } else {
            #pragma unroll
            for (int s = 0; s < steps; ++s) {
                k[s] = valid_page ? Math::load_k(page + in_page * k_bytes, s, group) : Fragment{};
            }
        }
        float scale = 1.f;
        if constexpr (Math::Scaled) {
            if (lane < 16 && valid_page) {
                scale = paged_mqa_load<float, Math::AlignedOperands>(
                    page + a.page * k_bytes + in_page * sizeof(float));
            }
        }

        // A single register fragment is consumed by each live query before
        // the wave issues its next KV tile. The query fragments stay live
        // for this contiguous range of tiles.
        #pragma unroll
        for (int row = 0; row < Rows; ++row) {
            if (begin >= ends[row]) {
                continue;
            }
            typename Math::Accumulator dots[head_tiles]{};
            // Independent head tiles hide MMAC dependency latency without
            // keeping a second query's accumulators live at the same time.
            #pragma unroll
            for (int s = 0; s < steps; ++s) {
                #pragma unroll
                for (int h = 0; h < head_tiles; ++h) {
                    Math::mma(k[s], q[row][h][s], dots[h]);
                }
            }
            float sum = 0.f;
            #pragma unroll
            for (int h = 0; h < head_tiles; ++h) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sum += fmaxf(float(dots[h][j]), 0.f) * weights[row][h][j];
                }
            }
            sum += __shfl_down(sum, 16, 64);
            sum += __shfl_down(sum, 32, 64);
            if (lane < 16 && valid_page && token < ends[row]) {
                a.logits[int64_t(row_base + row) * a.context.width + token] = sum * scale;
            }
        }
    }
}

template <class Math, int Heads, bool Subpage, bool Inline, int Queries, int Tile>
__global__ __launch_bounds__(256) void paged_mqa_logits_kv_reuse_kernel(PagedMqaWorkArgs a) {
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int groups = (a.next_n + Queries - 1) / Queries;
    const int units = a.batch * groups;
    PagedMqaQueryRange<Inline, Tile, Queries> range(a, units, groups, blockIdx.x * 4 + wave, gridDim.x * 4);
    int unit, first, last;
    while (range.next(unit, first, last)) {
        const int request = groups == 1 ? unit : unit / groups;
        const int query = (unit - request * groups) * Queries;
        first *= Tile / kPagedMqaWaveTile;
        last *= Tile / kPagedMqaWaveTile;
        if constexpr (Queries == 4) {
            if (query + 3 < a.next_n) {
                paged_mqa_score_span<Math, Heads, 4, Subpage>(a, request, first, last, query);
                continue;
            }
            if (query + 2 < a.next_n) {
                paged_mqa_score_span<Math, Heads, 3, Subpage>(a, request, first, last, query);
                continue;
            }
        }
        if (query + 1 < a.next_n) {
            paged_mqa_score_span<Math, Heads, 2, Subpage>(a, request, first, last, query);
        } else {
            paged_mqa_score_span<Math, Heads, 1, Subpage>(a, request, first, last, query);
        }
    }
}

template <class Math, int Heads, bool Subpage, int Queries, int Tile>
void launch_paged_mqa_tiled(PagedMqaWorkArgs args, int device, hipStream_t stream) {
    constexpr int threads = 256;
    const int64_t upper_tokens = std::min<int64_t>(args.context.width, int64_t(args.table_cols) * args.page);
    const uint64_t upper_tiles = (upper_tokens + 4 * Tile - 1) / (4 * Tile);
    const dim3 full(unsigned(upper_tiles), unsigned(args.batch * ((args.next_n + Queries - 1) / Queries)), 1);
    const auto kernel = args.prefix ? paged_mqa_logits_kv_reuse_kernel<Math, Heads, Subpage, false, Queries, Tile>
                                    : paged_mqa_logits_kv_reuse_kernel<Math, Heads, Subpage, true, Queries, Tile>;
    constexpr bool stage = (Subpage && Math::StageSubpages) || (Heads == 64 && Math::StageHighHeads);
    constexpr int lds = stage ? 4 * 16 * 128 : 0;
    const auto grid = paged_mqa_persistent_grid(full, Math::CtaKind, device, Heads, Queries);
    hipLaunchKernelGGL(kernel, grid, dim3(threads), lds, stream, args);
}

template <class Math, int Heads, int Tile = 16>
void launch_paged_mqa_pages(PagedMqaWorkArgs args, int device, hipStream_t stream) {
    const auto launch = [&]<int Queries>() {
        if (args.page < kPagedMqaWaveTile) {
            launch_paged_mqa_tiled<Math, Heads, true, Queries, Tile>(args, device, stream);
        } else {
            launch_paged_mqa_tiled<Math, Heads, false, Queries, Tile>(args, device, stream);
        }
    };
    // Four rows keep at most four Q fragments per row and lane.
    // B16 uses four K steps per head tile, whereas INT8 and FP8 use two.
    constexpr int q_fragments = ((Heads + 15) / 16) * (128 / Math::Step);
    if constexpr (q_fragments <= 4) {
        if (args.next_n > 2 && args.four_query_plan) {
            launch.template operator()<4>();
            return;
        }
    }
    launch.template operator()<2>();
}

} // namespace deepgemm
