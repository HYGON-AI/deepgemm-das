// SPDX-License-Identifier: MIT

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "paged_mqa_logits/cta_schedule.h"
#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/paged_mqa_logits_dispatch.hpp"
#include "paged_mqa_logits/paged_mqa_logits_impl.hpp"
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
    const std::optional<torch::Tensor>& supplied_output) {
    int batch_size, next_n, num_heads, head_dim;
    int num_kv_blocks, block_kv, num_heads_kv, head_dim_with_sf;

    std::tie(batch_size, next_n, num_heads, head_dim) = get_shape<4>(q);
    std::tie(num_kv_blocks, block_kv, num_heads_kv, head_dim_with_sf) = get_shape<4>(fused_kv_cache);
    const auto batch_size_ = context_lens.size(0);
    const auto lengths = paged_mqa_context(context_lens, max_context_len);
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

    // Stores are bounded by the visible width, including subpage tails.
    const int64_t output_alignment = block_kv < mmac_row_tile ? kTokensPerCta : block_kv;
    const int64_t aligned_max_context_len = supplied_output ? max_context_len :
        align(static_cast<int64_t>(max_context_len), output_alignment);

    torch::Tensor logits = supplied_output ? *supplied_output :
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
    const int64_t launch_tokens =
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
                        auto launch_grid = per_query_grid;
                        int lds = smem_size;
                        if constexpr (paged_mqa_b16_reuses_kv<NEXT_N, NUM_HEADS, BLOCK_KV>) {
                            constexpr bool kv_in_vgpr = paged_mqa_b16_kv_in_vgpr<NEXT_N, NUM_HEADS>;
                            launch_grid = multi_next_grid;
                            lds = kv_in_vgpr ? 0 : 4 * 16 * 128 * sizeof(Element);
                        } else if constexpr (BLOCK_KV >= 16 && NEXT_N == 1) {
                            launch_grid = paged_mqa_persistent_grid(per_query_grid, PagedMqaCtaKind::dense_b16, q.get_device());
                        }
                        paged_mqa_logits<Element, NEXT_N, NUM_HEADS, BLOCK_KV><<<launch_grid, block, lds, stream>>>(
                            reinterpret_cast<Element*>(q.data_ptr()), reinterpret_cast<Element*>(kv_cache.data_ptr()),
                            weights.data_ptr<float>(), batch_size, num_kv_blocks, kv_cache_stride_bytes,
                            aligned_max_context_len, block_table_stride, lengths,
                            logits.data_ptr<float>(), block_table.data_ptr<int32_t>());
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
                        launch_grid = paged_mqa_persistent_grid(multi_next_grid, PagedMqaCtaKind::dense_fp8_kv, q.get_device(), NUM_HEADS);
                    }
                    paged_mqa_logits_fp8_kv<NEXT_N, NUM_HEADS, BLOCK_KV><<<launch_grid, block, lds, stream>>>(
                        q.data_ptr<at::BFloat16>(), reinterpret_cast<uint8_t*>(kv_cache.data_ptr()),
                        kv_cache_scales.data_ptr<float>(), weights.data_ptr<float>(), kv_cache_stride_bytes,
                        aligned_max_context_len, block_table_stride, lengths,
                        logits.data_ptr<float>(), block_table.data_ptr<int32_t>(), batch_size);
                });
            });
        });
    } else {
        DISPATCH_BLOCK_KV(block_kv, BLOCK_KV, [&] {
            DISPATCH_MULTI_NEXT_N(next_n, NEXT_N, [&] {
                const dim3 per_query_grid = make_per_query_grid(NEXT_N);
                DISPATCH_NUM_HEADS(num_heads, NUM_HEADS, [&] {
                    auto launch_grid = per_query_grid;
                    int lds = smem_size;
                    if constexpr (paged_mqa_i8_reuses_kv<NEXT_N, NUM_HEADS, BLOCK_KV>) {
                        launch_grid = multi_next_grid;
                        lds = 0;
                    } else if constexpr (BLOCK_KV >= 16 && NEXT_N == 1) {
                        launch_grid = paged_mqa_persistent_grid(per_query_grid, PagedMqaCtaKind::dense_int8, q.get_device());
                    }
                    paged_mqa_logits_int8<int8_t, NEXT_N, NUM_HEADS, BLOCK_KV><<<launch_grid, block, lds, stream>>>(
                        q.data_ptr<int8_t>(), kv_cache.data_ptr<int8_t>(), kv_cache_scales.data_ptr<float>(),
                        weights.data_ptr<float>(), batch_size, num_kv_blocks, kv_cache_stride_bytes,
                        aligned_max_context_len, block_table_stride, lengths,
                        logits.data_ptr<float>(), block_table.data_ptr<int32_t>());
                });
            });
        });
    }

    const hipError_t result = hipGetLastError();
    TORCH_CHECK(result == hipSuccess, "paged_mqa_logits launch: ", hipGetErrorString(result));
    return logits;
}

namespace {

__global__ __launch_bounds__(256) void paged_mqa_metadata_kernel(
    const int* lengths, int64_t* prefix, int batch, int next_n, int stride) {
    __shared__ uint64_t wave_ends[2][4], carry[2];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const int queries = blockIdx.x == 0 ? 2 : 4;
    const int groups = (next_n + queries - 1) / queries, units = batch * groups;
    if (queries == 4) {
        prefix += 2 * (batch * ((next_n + 1) / 2) + 1);
    }
    const int plane = units + 1;
    if (!tid) {
        prefix[0] = prefix[plane] = 0;
        carry[0] = carry[1] = 0;
    }
    __syncthreads();
    for (int base = 0; base < units; base += 256) {
        const int unit = base + tid;
        int length = 0;
        if (unit < units) {
            const int request = groups == 1 ? unit : unit / groups;
            const int first = (unit - request * groups) * queries;
            const int last = ::min(first + queries, next_n);
            if (stride) {
                const auto* l = lengths + int64_t(request) * stride;
                for (int i = first; i < last; ++i) {
                    length = ::max(length, l[i]);
                }
            } else {
                length = ::max(0, lengths[request] - (next_n - last));
            }
        }
        uint64_t inclusive[2] = {
            (uint64_t(length) + 15) / 16,
            (uint64_t(length) + 63) / 64,
        };
        for (int offset = 1; offset < 64; offset <<= 1) {
            #pragma unroll
            for (int layout = 0; layout < 2; ++layout) {
                const uint64_t left = __shfl_up(inclusive[layout], offset, 64);
                if (lane >= offset) {
                    inclusive[layout] += left;
                }
            }
        }
        if (lane == 63) {
            wave_ends[0][wave] = inclusive[0];
            wave_ends[1][wave] = inclusive[1];
        }
        __syncthreads();
        #pragma unroll
        for (int layout = 0; layout < 2; ++layout) {
            uint64_t offset = carry[layout];
            for (int w = 0; w < wave; ++w) {
                offset += wave_ends[layout][w];
            }
            if (unit < units) {
                prefix[layout * plane + unit + 1] = offset + inclusive[layout];
            }
        }
        __syncthreads();
        if (!tid) {
            #pragma unroll
            for (int layout = 0; layout < 2; ++layout) {
                carry[layout] += wave_ends[layout][0] + wave_ends[layout][1] +
                                 wave_ends[layout][2] + wave_ends[layout][3];
            }
        }
        __syncthreads();
    }
}

template <bool Half, bool Fp8Q, bool Fp8K, bool Aligned>
struct PagedMqaB16 {
    using Fragment = f16x8_t;
    using Accumulator = fp32x4;
    static constexpr int Step = 32, QBytes = Fp8Q ? 1 : 2, KBytes = Fp8K ? 1 : 2;
    static constexpr auto CtaKind = !Fp8Q ? PagedMqaCtaKind::tiled_b16
        : Aligned ? PagedMqaCtaKind::tiled_fp8_cast : PagedMqaCtaKind::tiled_fp8_cast_unaligned;
    static constexpr bool Scaled = Fp8K;
    static constexpr bool AlignedOperands = Aligned;
    static constexpr bool StageSubpages = false, StageHighHeads = false;

    template <bool Fp8>
    static __device__ __forceinline__ Fragment load(const uint8_t* row, int step, int group) {
        if constexpr (Fp8) {
            const auto raw = paged_mqa_load<intx2, Aligned>(row + step * 32 + group * 8);
            if constexpr (Half) {
                return convert_fp8x8_e4m3fn_to_fp16(raw);
            } else {
                return convert_fp8x8_e4m3fn_to_bf16(raw);
            }
        } else {
            return paged_mqa_load<Fragment, Aligned>(row + step * 64 + group * 16);
        }
    }

    static __device__ __forceinline__ Fragment load_q(const uint8_t* row, int step, int group) {
        return load<Fp8Q>(row, step, group);
    }

    static __device__ __forceinline__ Fragment load_k(const uint8_t* row, int step, int group) {
        return load<Fp8K>(row, step, group);
    }

    static __device__ __forceinline__ void mma(Fragment k, Fragment q, Accumulator& c) {
        builtin_b16_mmac<Half>(k.front, q.front, c);
        builtin_b16_mmac<Half>(k.rear, q.rear, c);
    }
};

template <bool Aligned>
struct PagedMqaInt8 {
    using Fragment = i8x16_t;
    using Accumulator = int32x4_t;
    static constexpr int Step = 64, QBytes = 1, KBytes = 1;
    static constexpr auto CtaKind = PagedMqaCtaKind::tiled_int8;
    static constexpr bool Scaled = true;
    static constexpr bool AlignedOperands = Aligned;
    static constexpr bool StageSubpages = false, StageHighHeads = Aligned;

    static __device__ __forceinline__ Fragment load_q(const uint8_t* row, int step, int group) {
        return paged_mqa_load<Fragment, Aligned>(row + step * 64 + group * 16);
    }

    static __device__ __forceinline__ Fragment load_k(const uint8_t* row, int step, int group) {
        return load_q(row, step, group);
    }

    static __device__ __forceinline__ void load_subpages(
        const PagedMqaWorkArgs& a, int physical_page, int begin, Fragment (&k)[2]) {
        extern __shared__ __align__(1024) uint8_t lds[];
        const int lane = threadIdx.x & 63;
        auto* tile = lds + (threadIdx.x >> 6) * 2048;
        const int page_tokens = ::min(16, a.page);
        for (int i = 0; i < 16 / page_tokens; ++i) {
            const int page = __shfl(physical_page, i * page_tokens, 64);
            if (page < 0) {
                continue;
            }
            const auto* payload = a.kv + int64_t(page) * a.kv_stride + (begin & (a.page - 1)) * 128;
            alignas(16) long desc[2] = {static_cast<long>(reinterpret_cast<uintptr_t>(payload)),
                                       (long(0x20000) << 32) | 0xfffffffe};
            auto* destination = tile + i * page_tokens * 128;
            if (a.page == 4) {
                buffer_load_lds_x2(reinterpret_cast<v4i*>(desc), destination, lane * 8);
            } else {
                buffer_load_lds_x4(reinterpret_cast<v4i*>(desc), destination, lane * 16);
                if (a.page >= 16) {
                    buffer_load_lds_x4(reinterpret_cast<v4i*>(desc), destination + 1024, lane * 16 + 1024);
                }
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
        const auto* token = tile + (lane & 15) * 128 + (lane >> 4) * 16;
        k[0] = physical_page >= 0 ? *reinterpret_cast<const Fragment*>(token) : Fragment{};
        k[1] = physical_page >= 0 ? *reinterpret_cast<const Fragment*>(token + 64) : Fragment{};
        __builtin_amdgcn_sched_barrier(0);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_sched_barrier(0);
    }

    static __device__ __forceinline__ void mma(Fragment k, Fragment q, Accumulator& c) {
        builtin_i8_mmac(k.front, q.front, c);
        builtin_i8_mmac(k.rear, q.rear, c);
    }
};

} // namespace

torch::Tensor make_paged_mqa_plan(const torch::Tensor& context_lens, int next_n) {
    const int batch = context_lens.size(0);
    // One wave can scan these query groups at the point of use. The
    // unmodified lengths tensor remains live during graph replay.
    if (batch * ((next_n + 1) / 2) <= 64) {
        return context_lens;
    }
    auto plan = torch::empty({paged_mqa_plan_size(batch, next_n)}, context_lens.options().dtype(at::kLong));
    const int stride = context_lens.dim() == 2 ? context_lens.size(1) : 0;
    const auto stream = at::hip::getCurrentHIPStream(context_lens.get_device());
    paged_mqa_metadata_kernel<<<next_n > 2 ? 2 : 1, 256, 0, stream>>>(
        context_lens.data_ptr<int>(), plan.data_ptr<int64_t>(), batch, next_n, stride);
    TORCH_CHECK(hipGetLastError() == hipSuccess, "paged MQA work plan launch failed");
    return plan;
}

torch::Tensor launch_paged_mqa_logits_scheduled(
    const torch::Tensor& q, const torch::Tensor& kv_cache, const torch::Tensor& weights,
    const torch::Tensor& context_lens, const torch::Tensor& block_table, const torch::Tensor& plan,
    int width, const std::optional<torch::Tensor>& out, bool gfx938) {
    const int batch = q.size(0), next_n = q.size(1), heads = q.size(2), page = kv_cache.size(1);
    auto logits = out ? *out : torch::empty({int64_t(batch) * next_n, width}, weights.options());
    const int device = q.get_device();
    const auto stream = at::hip::getCurrentHIPStream(device);
    const auto* prefix = plan.scalar_type() == at::kLong ? plan.data_ptr<int64_t>() : nullptr;
    const PagedMqaWorkArgs args{
        static_cast<const uint8_t*>(q.data_ptr()), static_cast<const uint8_t*>(kv_cache.data_ptr()),
        weights.data_ptr<float>(), block_table.data_ptr<int>(), prefix,
        logits.data_ptr<float>(), paged_mqa_context(context_lens, width), kv_cache.stride(0) * kv_cache.element_size(),
        block_table.stride(0), batch, next_n, page, __builtin_ctz(unsigned(page)), int(block_table.size(1)),
        !prefix || plan.numel() == paged_mqa_plan_size(batch, next_n),
    };

    if (gfx938 && q.scalar_type() == at::ScalarType::Float8_e4m3fn) {
#ifdef DEEPGEMM_ENABLE_GFX938
        launch_paged_mqa_logits_fp8_scheduled(args, heads, device, stream);
#else
        TORCH_CHECK(false, "paged MQA FP8 compute requires a gfx938 build");
#endif
    } else {
        const auto launch = [&]<bool Aligned>() {
            DISPATCH_NUM_HEADS(heads, Heads, [&] {
                if (q.scalar_type() == at::kChar) {
                    launch_paged_mqa_pages<PagedMqaInt8<Aligned>, Heads>(args, device, stream);
                } else if (q.scalar_type() == at::kHalf) {
                    launch_paged_mqa_pages<PagedMqaB16<true, false, false, Aligned>, Heads>(args, device, stream);
                } else if (q.scalar_type() == at::ScalarType::Float8_e4m3fn) {
                    using CastFp8 = PagedMqaB16<true, true, true, Aligned>;
                    if (!gfx938 && next_n == 2) {
                        launch_paged_mqa_pages<CastFp8, Heads, 64>(args, device, stream);
                    } else {
                        launch_paged_mqa_pages<CastFp8, Heads>(args, device, stream);
                    }
                } else if (kv_cache.scalar_type() == at::kByte) {
                    launch_paged_mqa_pages<PagedMqaB16<false, false, true, Aligned>, Heads>(args, device, stream);
                } else {
                    launch_paged_mqa_pages<PagedMqaB16<false, false, false, Aligned>, Heads>(args, device, stream);
                }
            });
        };
        if (paged_mqa_operands_aligned(args)) {
            launch.template operator()<true>();
        } else {
            launch.template operator()<false>();
        }
    }
    const auto result = hipGetLastError();
    TORCH_CHECK(result == hipSuccess, "paged MQA multi-query launch: ", hipGetErrorString(result));
    return logits;
}

} // namespace deepgemm
