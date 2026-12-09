// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "paged_mqa_logits_mls.hpp"
#include "paged_mqa_logits_fp8_impl.hpp"

namespace deepgemm {
#if defined(__gfx938__)
__device__ __forceinline__ void load_mls_tile(const uint8_t* src, uint8_t* dst) {
    matrix_load_128x16_b8_t(dst, make_mls_128x16_b8_srsrc(src, 128, 0));
}
__device__ __forceinline__ deepgemm::f8x16_t read_mls_tile(uint8_t* data) {
    return __builtin_bit_cast(deepgemm::f8x16_t, ds_read_matrix_trans_b8(data));
}
#define PAGED_MQA_MLS_WAIT(OP)                              \
    do {                                                    \
        __builtin_amdgcn_sched_barrier(0);                  \
        asm volatile(OP ::: "memory");                      \
        __builtin_amdgcn_sched_barrier(0);                  \
    } while (0)
#endif

#if defined(__gfx938__)
// Each wave scores 16, 32 or 64 tokens from a packed 64-token page.
template <int Heads, int Tiles, bool Persistent>
__device__ __forceinline__ void score_mls(
    const PagedMqaFp8PackedArgs& a, int batch, int first_tile, int last_tile, int query) {
    static_assert(Heads == 32 || Heads == 64);
    constexpr int tile_tokens = Tiles * 64;
    constexpr int wave_tokens = Tiles * 16;
    constexpr int head_tiles = (Heads + 15) / 16;
    const int lane = threadIdx.x % 64;
    const int wave = threadIdx.x / 64;
    constexpr int Page = 64;
    const int next_n = 1 << a.query_shift;
    const int query_row = batch * next_n + query;
    const uint64_t output_stride = a.width;
    constexpr uint64_t kv_stride = Page * 132;
    auto* out = a.logits + uint64_t(query_row) * output_stride;
    const int* page_table = a.table + uint64_t(batch) * a.table_stride;
    const int length = a.context[batch];
    int first = first_tile * tile_tokens;
    if (first >= length) {
        if (!Persistent && a.clean && threadIdx.x < tile_tokens &&
            uint64_t(first) + threadIdx.x < a.width)
            out[first + threadIdx.x] = -INFINITY;
        return;
    }

    extern __shared__ __align__(1024) uint8_t smem[];
    const auto* query_data = a.q + uint64_t(query_row) * Heads * 128;
    if (wave < head_tiles)
        load_mls_tile(query_data + wave * 2048, smem + wave * 2048);
    float weights[head_tiles];
    #pragma unroll
    for (int h = 0; h < head_tiles; ++h)
        weights[h] = a.weights[query_row * Heads + h * 16 + lane % 16];
    const auto read_page = [&](int first_token) {
        return first_token < length ? __builtin_amdgcn_readfirstlane(page_table[first_token / Page]) : -1;
    };
    int page = read_page(first + wave * wave_tokens);
    PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");
    __syncthreads();
    deepgemm::f8x16_t q_fragments[head_tiles][2];
    #pragma unroll
    for (int h = 0; h < head_tiles; ++h) {
        q_fragments[h][0] = read_mls_tile(smem + h * 2048);
        q_fragments[h][1] = read_mls_tile(smem + h * 2048 + 1024);
    }
    PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
    __syncthreads();

    uint8_t* scratch = smem + wave * 2048;
    float* result = reinterpret_cast<float*>(smem + 8192);
    while (true) {
        const int wave_first = first + wave * wave_tokens;
        const bool valid = page >= 0;
        const auto* page_data = a.kv + int64_t(valid ? page : 0) * kv_stride;
        const float scale = valid ? reinterpret_cast<const float*>(page_data + Page * 128)
            [(wave_first + lane % wave_tokens) % Page] : 0.f;
        const auto load_tile = [&](int tile) {
            if (valid)
                load_mls_tile(page_data + ((wave_first + tile * 16) % Page) * 128, scratch);
        };
        load_tile(0);
        PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");
        #pragma unroll
        for (int tile = 0; tile < Tiles; ++tile) {
            deepgemm::f8x16_t k_fragments[2] = {};
            if (valid) {
                k_fragments[0] = read_mls_tile(scratch);
                k_fragments[1] = read_mls_tile(scratch + 1024);
            }
            PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
            if (tile + 1 < Tiles)
                load_tile(tile + 1);
            fp32x4 sum = {};
            score_fp8_mls_fragments<head_tiles>(q_fragments, k_fragments, weights, sum);
            if (lane % 16 == 0) {
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    result[wave * wave_tokens + tile * 16 + lane / 16 * 4 + c] = sum[c];
            }
            if (tile + 1 < Tiles)
                PAGED_MQA_MLS_WAIT("s_waitcnt vmcnt(0)");
        }
        PAGED_MQA_MLS_WAIT("s_waitcnt lgkmcnt(0)");
        const int n = wave_first + lane;
        if (lane < wave_tokens && n < a.width && ((!Persistent && a.clean) || n < length)) {
            out[n] = n < length - next_n + query + 1 ?
                result[wave * wave_tokens + lane] * scale : -INFINITY;
        }
        if constexpr (!Persistent)
            break;
        if (++first_tile >= last_tile)
            break;
        first = first_tile * tile_tokens;
        page = read_page(first + wave * wave_tokens);
    }
}
#undef PAGED_MQA_MLS_WAIT
#endif

template <int Heads, int Tiles, bool SingleQuery>
__global__ __launch_bounds__(256) void paged_mqa_logits_fp8(PagedMqaFp8PackedArgs a) {
#if defined(__gfx938__)
    if constexpr (SingleQuery) {
        a.query_shift = 0;
        if (!a.clean) {
            PagedMqaWorkRange work(a.context, a.width, 64 * Tiles, a.batch_size);
            int batch, first, last;
            while (work.next(batch, first, last)) {
                score_mls<Heads, Tiles, true>(a, batch, first, last, 0);
                __syncthreads();
            }
            return;
        }
    }
    const int query = blockIdx.x & ((1 << a.query_shift) - 1);
    score_mls<Heads, Tiles, false>(a, blockIdx.y, blockIdx.x >> a.query_shift, 0, query);
#endif
}

#define INSTANTIATE_PAGED_MQA_MLS(Heads, Tiles)                                              \
    template __global__ void paged_mqa_logits_fp8<Heads, Tiles, true>(PagedMqaFp8PackedArgs); \
    template __global__ void paged_mqa_logits_fp8<Heads, Tiles, false>(PagedMqaFp8PackedArgs);

INSTANTIATE_PAGED_MQA_MLS(32, 1)
INSTANTIATE_PAGED_MQA_MLS(32, 2)
INSTANTIATE_PAGED_MQA_MLS(32, 4)
INSTANTIATE_PAGED_MQA_MLS(64, 1)
INSTANTIATE_PAGED_MQA_MLS(64, 2)
INSTANTIATE_PAGED_MQA_MLS(64, 4)

#undef INSTANTIATE_PAGED_MQA_MLS

} // namespace deepgemm
