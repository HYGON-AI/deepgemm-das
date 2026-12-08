// SPDX-License-Identifier: MIT

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "paged_mqa_logits/cta_schedule.h"
#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/paged_mqa_logits_dispatch.hpp"
#include "paged_mqa_logits_fp8_impl.hpp"
#include "paged_mqa_logits_mls.hpp"
#include "paged_mqa_logits/paged_mqa_logits_fp4_impl.hpp"
#include <algorithm>
#include <type_traits>

namespace deepgemm {

namespace {

constexpr int kFp8TokensPerCta = kPagedMqaWarps * kPagedMqaTokensPerWave;
constexpr int kFp8Threads = kPagedMqaWarps * WARP_SIZE_GPU;
constexpr int kFp8KvTileBytes = kPagedMqaWarps * 16 * 128;
// Regular pages add result scratch. Subpages use a two-stage KV pipe.
constexpr int kFp8PageLds = kFp8KvTileBytes + kFp8TokensPerCta * sizeof(float);
constexpr int kFp8SubpageLds = 2 * kFp8KvTileBytes;

} // namespace

torch::Tensor launch_paged_mqa_logits_fp8_gfx938(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int max_model_len,
    bool clean_logits,
    const std::optional<torch::Tensor>& out) {
    const int batch_size = q.size(0), next_n = q.size(1), heads = q.size(2);
    const int page_size = cache.size(1);
    const bool subpages = page_size < 16;
    const bool packed = paged_mqa_logits_has_packed_fp8_pages(q, cache, block_table);
    TORCH_CHECK(packed || next_n == 1 || next_n == 2,
                "paged_mqa_logits: unsupported dtype, shape or tensor layout");
    if (packed)
        check_paged_mqa_logits_fp8_packed_layout(q, cache, block_table);

    const int64_t width = (packed || out) ? max_model_len :
        align<int64_t>(max_model_len, subpages ? kFp8TokensPerCta : page_size);
    auto logits = out ? *out :
        torch::empty({int64_t(batch_size) * next_n, width}, q.options().dtype(torch::kFloat));
    if (!packed && !out)
        logits = logits.slice(-1, 0, max_model_len);

    const auto* q_bytes = static_cast<const uint8_t*>(q.data_ptr());
    const auto* kv_bytes = cache.data_ptr<uint8_t>();
    const auto* weight_data = weights.data_ptr<float>();
    const auto* lengths = context_lens.data_ptr<int>();
    const auto* table = block_table.data_ptr<int>();
    auto* output = logits.data_ptr<float>();
    // PyTorch allows arbitrary row strides on a contiguous single-row view.
    const uint64_t logits_stride = out ? max_model_len : logits.stride(0);

    const auto table_width = block_table.size(1);
    const int64_t launch_tokens = clean_logits ? max_model_len :
        std::min<int64_t>(max_model_len, table_width * page_size);
    const bool single_query = next_n == 1;
    const bool persistent = single_query && !subpages && !clean_logits;
    const int lds = subpages ? kFp8SubpageLds : kFp8PageLds;
    const auto stream = at::hip::getCurrentHIPStream();
    const auto launch = [&](auto kernel, int tokens_per_cta, auto... args) {
        dim3 grid(ceil_div(launch_tokens, int64_t{tokens_per_cta}) * next_n, batch_size);
        if (persistent)
            grid = paged_mqa_persistent_grid<1>(grid, kernel, kFp8Threads, lds, q.get_device(), false);
        hipLaunchKernelGGL(kernel, grid, dim3(kFp8Threads), lds, stream, args...);
    };

    DISPATCH_NUM_HEADS(heads, NUM_HEADS, [&] {
        if constexpr (NUM_HEADS == 32 || NUM_HEADS == 64) {
            if (packed) {
                const PagedMqaFp8PackedArgs args{
                    q_bytes, kv_bytes, weight_data, lengths, table, output,
                    max_model_len, static_cast<int>(table_width), batch_size, next_n / 2, clean_logits,
                };
                const auto launch_tiles = [&](auto tiles) {
                    constexpr int Tiles = decltype(tiles)::value;
                    const auto kernel = single_query ? paged_mqa_logits_fp8<NUM_HEADS, Tiles, true>
                                                     : paged_mqa_logits_fp8<NUM_HEADS, Tiles, false>;
                    launch(kernel, 64 * Tiles, args);
                };
                // Small grids favor less serial KV work per wave; large grids reuse Q.
                const int64_t elements = int64_t(batch_size) * next_n * max_model_len;
                if (elements <= 16384) {
                    launch_tiles(std::integral_constant<int, 1>{});
                } else if (elements <= 32768) {
                    launch_tiles(std::integral_constant<int, 2>{});
                } else {
                    launch_tiles(std::integral_constant<int, 4>{});
                }
                return;
            }
        }
        using Element = at::Float8_e4m3fn;
        const auto* scales = reinterpret_cast<const float*>(kv_bytes + page_size * q.size(3));
        const int num_pages = cache.size(0);
        DISPATCH_BLOCK_KV(page_size, BLOCK_KV, [&] {
            DISPATCH_NEXT_N(next_n, NEXT_N, [&] {
                launch(paged_mqa_logits_fp8<Element, NEXT_N, NUM_HEADS, BLOCK_KV>, kFp8TokensPerCta,
                       reinterpret_cast<const Element*>(q_bytes), reinterpret_cast<const Element*>(kv_bytes),
                       scales, weight_data, batch_size, num_pages, uint64_t(cache.stride(0)),
                       logits_stride, uint64_t(block_table.stride(0)), lengths, output, table, clean_logits);
            });
        });
    });
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "paged_mqa_logits launch: ", hipGetErrorString(error));
    return logits;
}

using PagedFp4Fp8x8 = int __attribute__((ext_vector_type(2)));
struct PagedFp4Fp8 {
    using Fragment = PagedFp4Fp8x8;
    static constexpr int Steps = 4;
    static constexpr int ConvertSteps = 1;
    __device__ static int lo(unsigned x) {
        return ::min(::min(x & 255, (x >> 8) & 255), ::min((x >> 16) & 255, x >> 24));
    }
    __device__ static int hi(unsigned x) {
        return ::max(::max(x & 255, (x >> 8) & 255), ::max((x >> 16) & 255, x >> 24));
    }
    __device__ static int pivot(unsigned x) {
        return ::min(hi(x), lo(x) + 5);
    }
    // Fold each head's positive Q exponent into its weight once. The K
    // exponent is common to the head reduction and is restored only once.
    // Bound weights so this rearrangement cannot overflow its intermediates.
    __device__ static bool normal_weight(float w) {
        const float magnitude = fabsf(w);
        return magnitude == 0.f || (magnitude >= 0x1p-48f && magnitude <= 0x1p48f);
    }
    __device__ static float prepare_weight(float w, int q) {
        return ldexpf(w, q - 127);
    }
    __device__ static float finish(float value, int k) {
        return ldexpf(value, k - 127);
    }
    __device__ static bool normal(unsigned x) {
        return lo(x) >= 96 && hi(x) <= 160 && hi(x) - lo(x) <= 11;
    }
    __device__ static Fragment convert(PagedFp4Uint4 bits, int step, int e, int pivot) {
        const int delta = pivot - e;
        const unsigned word = bits[step];
        const unsigned hi = 0x4c484440u - unsigned(delta) * 0x08080808u;
        const unsigned lo = 0x3c383000u - unsigned(delta) * 0x08080800u;
        const unsigned even = __builtin_amdgcn_perm(hi, lo, word & 0x07070707u) | ((word & 0x08080808u) << 4);
        const unsigned odd = __builtin_amdgcn_perm(hi, lo, (word >> 4) & 0x07070707u) | (word & 0x80808080u);
        return {int(__builtin_amdgcn_perm(odd, even, 0x05010400u)), int(__builtin_amdgcn_perm(odd, even, 0x07030602u))};
    }
    __device__ static void convert_block(PagedFp4Uint4 bits, int step, int exp, int pivot, Fragment* out) {
        out[0] = convert(bits, step, exp, pivot);
    }
    __device__ static PagedFp4Float4 mma(Fragment k, Fragment q, PagedFp4Float4 c) {
        return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(k, q, c, false, false);
    }
};
void launch_paged_mqa_fp4_fp8(PagedMqaFp4Args a, int device, hipStream_t stream) {
    launch_paged_mqa_fp4<PagedFp4Fp8>(a, device, stream);
}

} // namespace deepgemm
