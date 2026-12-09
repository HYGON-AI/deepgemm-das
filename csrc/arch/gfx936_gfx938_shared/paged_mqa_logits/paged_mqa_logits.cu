// SPDX-License-Identifier: MIT

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "paged_mqa_logits/cta_schedule.h"
#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/paged_mqa_logits_dispatch.hpp"
#include "paged_mqa_logits/paged_mqa_logits_impl.hpp"
#include "paged_mqa_logits/paged_mqa_logits_fp4_impl.hpp"
#include "paged_mqa_logits/paged_mqa_logits_int8_impl.hpp"

#include "hip/hip_runtime.h"
#include "hip/hip_fp16.h"
#include <algorithm>

namespace deepgemm {

torch::Tensor launch_paged_mqa_logits(
    const torch::Tensor& q,
    const torch::Tensor& fused_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int max_context_len,
    bool clean_logits,
    const std::optional<torch::Tensor>& supplied_output) {
    int batch_size, next_n, num_heads, head_dim;
    int num_kv_blocks, block_kv, num_heads_kv, head_dim_with_sf;

    std::tie(batch_size, next_n, num_heads, head_dim) = get_shape<4>(q);
    std::tie(num_kv_blocks, block_kv, num_heads_kv, head_dim_with_sf) = get_shape<4>(fused_kv_cache);
    const auto& [batch_size_] = get_shape<1>(context_lens);
    const auto& [batch_size_next_n, num_heads_] = get_shape<2>(weights);
    const auto& [batch_size__, max_block_len] = get_shape<2>(block_table);
    const auto& kv_cache_stride_bytes = fused_kv_cache.stride(0);
    const auto& block_table_stride = block_table.stride(0);

    TORCH_CHECK(batch_size == batch_size_ and batch_size == batch_size__);
    TORCH_CHECK(batch_size_next_n == batch_size * next_n);
    TORCH_CHECK(num_heads == num_heads_ and num_heads_kv == 1);

    TORCH_CHECK(next_n >= 1 and next_n <= 5);
    TORCH_CHECK(block_kv == 4 or block_kv == 8 or block_kv == 16 or block_kv == 32 or block_kv == 64);

    TORCH_CHECK(q.is_contiguous());
    TORCH_CHECK(kv_cache_stride_bytes % sizeof(float) == 0);
    TORCH_CHECK(fused_kv_cache.stride(1) == head_dim_with_sf);
    TORCH_CHECK(fused_kv_cache.stride(2) == head_dim_with_sf);
    TORCH_CHECK(fused_kv_cache.stride(3) == 1);
    TORCH_CHECK(weights.is_contiguous());
    TORCH_CHECK(context_lens.is_contiguous());
    TORCH_CHECK(block_table.stride(1) == 1);

    TORCH_CHECK(weights.scalar_type() == torch::kFloat);
    TORCH_CHECK(context_lens.scalar_type() == torch::kInt32);
    TORCH_CHECK(block_table.scalar_type() == torch::kInt32);

    torch::Tensor kv_cache_scales;
    torch::Tensor kv_cache;
    const bool kv_is_fp8 = fused_kv_cache.scalar_type() == torch::kByte;
    const bool q_is_int8 = q.scalar_type() == torch::kInt8;
    const bool kv_is_int8 = fused_kv_cache.scalar_type() == torch::kInt8;
    const bool kv_is_quantized = kv_is_fp8 || kv_is_int8;

    if (kv_is_quantized) {
        TORCH_CHECK(head_dim_with_sf == head_dim + static_cast<int>(sizeof(float)));
        TORCH_CHECK(kv_is_int8 ? q_is_int8 : q.scalar_type() == torch::kBFloat16);
        const auto kv_dtype = kv_is_int8 ? torch::kInt8 : torch::kFloat8_e4m3fn;

        kv_cache = torch::from_blob(
            fused_kv_cache.data_ptr(),
            {num_kv_blocks, block_kv, head_dim},
            {kv_cache_stride_bytes, head_dim, 1},
            torch::TensorOptions().dtype(kv_dtype)
        );

        kv_cache_scales = torch::from_blob(
            reinterpret_cast<uint8_t*>(fused_kv_cache.data_ptr()) + block_kv * head_dim,
            {num_kv_blocks, block_kv},
            {kv_cache_stride_bytes / static_cast<int>(sizeof(float)), 1},
            torch::TensorOptions().dtype(torch::kFloat32)
        );
    } else {
        TORCH_CHECK(!q_is_int8);
        TORCH_CHECK(fused_kv_cache.scalar_type() == torch::kFloat16 ||
                    fused_kv_cache.scalar_type() == torch::kBFloat16);
        kv_cache = torch::from_blob(
            fused_kv_cache.data_ptr(),
            {num_kv_blocks, block_kv, head_dim},
            {kv_cache_stride_bytes, head_dim, 1},
            torch::TensorOptions().dtype(torch::kFloat16)
        );
    }

    constexpr int num_math_warp_groups = kPagedMqaWarps;
    constexpr int mmac_row_tile = 16;
    constexpr int kTokensPerWarp = kPagedMqaTokensPerWave;
    constexpr int kTokensPerCta = kTokensPerWarp * num_math_warp_groups;

    // Subpage stores need padded storage even when the caller supplies an output.
    const bool use_supplied_output = supplied_output && block_kv >= mmac_row_tile;
    const int64_t output_alignment = block_kv < mmac_row_tile ? kTokensPerCta : block_kv;
    const int64_t aligned_max_context_len = use_supplied_output ? max_context_len :
        align(static_cast<int64_t>(max_context_len), output_alignment);

    torch::Tensor logits = use_supplied_output ? *supplied_output :
        torch::empty({batch_size * next_n, aligned_max_context_len}, q.options().dtype(torch::kFloat))
            .slice(-1, 0, max_context_len);

    // Shared memory required by the Q cache and KV pipeline.
    // for fp16: prefetch_seq_kv_stage = 1, k_tile = 32;
    // smem_per_warp = prefetch_seq_kv_stage * head_dim * seq_kv_tile(16) * sizeof(T) = 32 * head_dim
    const int smem_kv_pipe_size = num_math_warp_groups * 32 * head_dim;
    const int smem_q_cache_size = num_heads * head_dim * static_cast<int>(q.element_size());
    // The BF16/FP16 kernels reuse the Q cache for weights when a full four-wave H64 Q tile fills LDS. Quantized-Q
    // kernels retain Q, weights, and scales together until all three have been consumed.
    const bool weights_reuse_q_cache = !q_is_int8 && num_heads >= mmac_row_tile * num_math_warp_groups;
    const int smem_weight_cache_size =
        weights_reuse_q_cache ? 0 : num_heads * static_cast<int>(sizeof(float));
    const int smem_scale_cache_size =
        q_is_int8 ? num_math_warp_groups * 64 * static_cast<int>(sizeof(float)) : 0;
    const int smem_cache_size = smem_q_cache_size + smem_weight_cache_size + smem_scale_cache_size;

    const int smem_size = block_kv < mmac_row_tile ? std::max(smem_kv_pipe_size, smem_cache_size) : smem_kv_pipe_size;
    // The page-table shape is a fixed upper bound even when graph replay changes
    // device context lengths. Output stride and launch width are independent.
    const int64_t launch_tokens = clean_logits ? max_context_len :
        std::min<int64_t>(max_context_len, static_cast<int64_t>(max_block_len) * block_kv);
    const int max_chunk_size = ceil_div(launch_tokens, int64_t{kTokensPerCta});

    const dim3 multi_next_grid = {(uint32_t)max_chunk_size, (uint32_t)batch_size, 1};
    const auto make_per_query_grid = [&](int dispatched_next_n) {
        return dim3{(uint32_t)(max_chunk_size * dispatched_next_n), (uint32_t)batch_size, 1};
    };
    const dim3 block = {(uint32_t)(num_math_warp_groups * WARP_SIZE_GPU), 1, 1};

    const auto stream = at::hip::getCurrentHIPStream();

    if (!kv_is_quantized) {
        const auto launch = [&](auto element) {
            using Element = decltype(element);
            DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
                DISPATCH_MULTI_NEXT_N(next_n, NEXT_N, [&] {
                    const dim3 per_query_grid = make_per_query_grid(NEXT_N);
                    DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                        auto kernel = paged_mqa_logits<Element, NEXT_N, NUM_HEADS, BLOCK_KV>;
                        auto launch_grid = per_query_grid;
                        int lds = smem_size;
                        if constexpr (paged_mqa_b16_reuses_kv<NEXT_N, NUM_HEADS, BLOCK_KV>) {
                            constexpr bool kv_in_vgpr = paged_mqa_b16_kv_in_vgpr<NEXT_N, NUM_HEADS>;
                            launch_grid = multi_next_grid;
                            lds = kv_in_vgpr ? 0 : 4 * 16 * 128 * sizeof(Element);
                        } else if constexpr (BLOCK_KV >= 16 && NEXT_N == 1) {
                            launch_grid = paged_mqa_persistent_grid<NEXT_N>(
                                per_query_grid, kernel, block.x, lds, q.get_device(), clean_logits);
                        }
                        paged_mqa_logits<Element, NEXT_N, NUM_HEADS, BLOCK_KV><<<launch_grid, block, lds, stream>>>(
                            reinterpret_cast<Element*>(q.data_ptr()), reinterpret_cast<Element*>(kv_cache.data_ptr()),
                            weights.data_ptr<float>(), batch_size, num_kv_blocks, kv_cache_stride_bytes,
                            aligned_max_context_len, block_table_stride, context_lens.data_ptr<int32_t>(),
                            logits.data_ptr<float>(), block_table.data_ptr<int32_t>(), clean_logits);
                    });
                });
            });
        };
        if (q.scalar_type() == at::kHalf) {
            launch(at::Half{});
        } else {
            TORCH_INTERNAL_ASSERT(q.scalar_type() == at::kBFloat16);
            launch(at::BFloat16{});
        }
    } else if (kv_is_fp8) {
        const int bf16_fp8_num_kv_stages = num_heads == 64 ? 2 : 1;
        const int bf16_fp8_raw_kv_smem_size = bf16_fp8_num_kv_stages * num_math_warp_groups * mmac_row_tile * head_dim;
        const int bf16_fp8_q_smem_size = num_heads * head_dim * static_cast<int>(sizeof(at::BFloat16));
        const int bf16_fp8_cache_smem_size = num_heads >= mmac_row_tile * num_math_warp_groups
                                                 ? bf16_fp8_q_smem_size
                                                 : bf16_fp8_q_smem_size + smem_weight_cache_size;
        const int bf16_fp8_smem_size = std::max(bf16_fp8_raw_kv_smem_size, bf16_fp8_cache_smem_size);

        DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
            DISPATCH_NEXT_N(next_n, NEXT_N, [&] {
                DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                    const int lds = BLOCK_KV < 16 || NEXT_N == 1 ? bf16_fp8_smem_size : 0;
                    auto launch_grid = BLOCK_KV < 16 ? make_per_query_grid(NEXT_N) : multi_next_grid;
                    if constexpr (NEXT_N == 1 && BLOCK_KV >= 16) {
                        launch_grid = paged_mqa_persistent_grid<NEXT_N>(
                            multi_next_grid, paged_mqa_logits_fp8_kv<NEXT_N, NUM_HEADS, BLOCK_KV>,
                            block.x, lds, q.get_device(), clean_logits);
                    }
                    paged_mqa_logits_fp8_kv<NEXT_N, NUM_HEADS, BLOCK_KV><<<launch_grid, block, lds, stream>>>(
                        q.data_ptr<at::BFloat16>(), reinterpret_cast<uint8_t*>(kv_cache.data_ptr()),
                        kv_cache_scales.data_ptr<float>(), weights.data_ptr<float>(), kv_cache_stride_bytes,
                        aligned_max_context_len, block_table_stride, context_lens.data_ptr<int32_t>(),
                        logits.data_ptr<float>(), block_table.data_ptr<int32_t>(), clean_logits, batch_size);
                });
            });
        });
    } else {
        DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
            DISPATCH_MULTI_NEXT_N(next_n, NEXT_N, [&] {
                const dim3 per_query_grid = make_per_query_grid(NEXT_N);
                DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                    auto kernel = paged_mqa_logits_int8<int8_t, NEXT_N, NUM_HEADS, BLOCK_KV>;
                    auto launch_grid = per_query_grid;
                    int lds = smem_size;
                    if constexpr (paged_mqa_i8_reuses_kv<NEXT_N, NUM_HEADS, BLOCK_KV>) {
                        launch_grid = multi_next_grid;
                        lds = 0;
                    } else if constexpr (BLOCK_KV >= 16 && NEXT_N == 1) {
                        launch_grid = paged_mqa_persistent_grid<NEXT_N>(
                            per_query_grid, kernel, block.x, lds, q.get_device(), clean_logits);
                    }
                    paged_mqa_logits_int8<int8_t, NEXT_N, NUM_HEADS, BLOCK_KV><<<launch_grid, block, lds, stream>>>(
                        q.data_ptr<int8_t>(), kv_cache.data_ptr<int8_t>(), kv_cache_scales.data_ptr<float>(),
                        weights.data_ptr<float>(), batch_size, num_kv_blocks, kv_cache_stride_bytes,
                        aligned_max_context_len, block_table_stride, context_lens.data_ptr<int32_t>(),
                        logits.data_ptr<float>(), block_table.data_ptr<int32_t>(), clean_logits);
                });
            });
        });
    }

    const hipError_t result = hipGetLastError();
    TORCH_CHECK(result == hipSuccess, "paged_mqa_logits launch: ", hipGetErrorString(result));
    if (supplied_output && !use_supplied_output) {
        supplied_output->copy_(logits);
        return *supplied_output;
    }
    return logits;
}

// Shape-fixed scan: device lengths may change on every graph replay.
static __global__ void paged_mqa_fp4_metadata_kernel(const int* lens, int* schedule, int rows, int n, int ctas) {
    // Two routes per uint64 node retain the 64 KB LDS ceiling while avoiding
    // overflow when many long contexts contribute more than 2^32 splits.
    extern __shared__ uint64_t prefix[];
    const bool paired = n > 1 && rows / n >= 8;
    const int routes = paired ? rows / n * ((n + 1) / 2) : rows;
    const int pairs = (routes + 1) / 2;
    int size = 1;
    while (size < pairs)
        size <<= 1;
    const int tid = threadIdx.x;
    for (int i = tid; i < size; i += 256) {
        uint64_t count = 0;
        for (int route = 2 * i; route < ::min(2 * i + 2, routes); ++route)
            count += (uint64_t(paged_fp4_route_length(lens, route, n, paired)) + 255) / 256;
        prefix[i] = count;
    }
    __syncthreads();
    for (int step = 1; step < size; step <<= 1) {
        for (int i = (tid + 1) * 2 * step - 1; i < size; i += 512 * step)
            prefix[i] += prefix[i - step];
        __syncthreads();
    }
    const uint64_t total = prefix[size - 1];
    __syncthreads();
    if (tid == 0)
        prefix[size - 1] = 0;
    __syncthreads();
    for (int step = size / 2; step; step >>= 1) {
        for (int i = (tid + 1) * 2 * step - 1; i < size; i += 512 * step) {
            const uint64_t left = prefix[i - step];
            prefix[i - step] = prefix[i];
            prefix[i] += left;
        }
        __syncthreads();
    }
    for (int i = tid; i <= ctas; i += 256) {
        const uint64_t target = uint64_t(i) * (total / ctas) + ::min(uint64_t(i), total % ctas);
        int lo = 0, hi = pairs;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            const uint64_t end = mid + 1 < pairs ? prefix[mid + 1] : total;
            if (end <= target)
                lo = mid + 1;
            else
                hi = mid;
        }
        int route = routes;
        uint64_t offset = 0;
        if (lo < pairs) {
            route = 2 * lo;
            offset = target - prefix[lo];
            const uint64_t first = (uint64_t(paged_fp4_route_length(lens, route, n, paired)) + 255) / 256;
            if (offset >= first) {
                ++route;
                offset -= first;
            }
        }
        schedule[2 * i] = route;
        schedule[2 * i + 1] = offset;
    }
}

void launch_paged_mqa_fp4_metadata(const int* lens, int* schedule, int rows, int n, int ctas, hipStream_t stream) {
    const bool paired = n > 1 && rows / n >= 8;
    const int routes = paired ? rows / n * ((n + 1) / 2) : rows;
    int size = 1;
    while (size < (routes + 1) / 2)
        size <<= 1;
    paged_mqa_fp4_metadata_kernel<<<1, 256, size * sizeof(uint64_t), stream>>>(lens, schedule, rows, n, ctas);
}

#if defined(DEEPGEMM_ENABLE_GFX936)
void launch_paged_mqa_fp4_fp16(PagedMqaFp4Args a, int device, hipStream_t stream) {
    launch_paged_mqa_fp4<PagedFp4Fp16>(a, device, stream);
}
#endif

} // namespace deepgemm
