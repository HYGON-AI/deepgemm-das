// SPDX-License-Identifier: MIT

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include "paged_mqa_logits/cta_schedule.h"
#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/paged_mqa_logits_dispatch.hpp"
#include "paged_mqa_logits_fp8_impl.hpp"
#include "paged_mqa_logits_mls.hpp"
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
    const auto lengths = paged_mqa_context(context_lens, max_model_len);
    const auto* table = block_table.data_ptr<int>();
    auto* output = logits.data_ptr<float>();
    // PyTorch allows arbitrary row strides on a contiguous single-row view.
    const uint64_t logits_stride = out ? max_model_len : logits.stride(0);

    const auto table_width = block_table.size(1);
    const int64_t launch_tokens = std::min<int64_t>(max_model_len, table_width * page_size);
    const bool single_query = next_n == 1;
    const bool persistent = single_query && !subpages;
    const int lds = subpages ? kFp8SubpageLds : kFp8PageLds;
    const auto stream = at::hip::getCurrentHIPStream();
    const auto launch = [&](auto kernel, int tokens_per_cta, auto... args) {
        dim3 grid(ceil_div(launch_tokens, int64_t{tokens_per_cta}) * next_n, batch_size);
        if (persistent) {
            grid = paged_mqa_persistent_grid(grid, PagedMqaCtaKind::dense_fp8, q.get_device());
        }
        hipLaunchKernelGGL(kernel, grid, dim3(kFp8Threads), lds, stream, args...);
    };

    DISPATCH_NUM_HEADS(heads, NUM_HEADS, [&] {
        if constexpr (NUM_HEADS == 32 || NUM_HEADS == 64) {
            if (packed) {
                const PagedMqaFp8PackedArgs args{
                    q_bytes, kv_bytes, weight_data, lengths, table, output,
                    max_model_len, static_cast<int>(table_width), batch_size, next_n / 2,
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
                       logits_stride, uint64_t(block_table.stride(0)), lengths, output, table);
            });
        });
    });
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "paged_mqa_logits launch: ", hipGetErrorString(error));
    return logits;
}

namespace {

#define PAGED_MQA_FP8_WAIT(instruction)             \
    do {                                            \
        __builtin_amdgcn_sched_barrier(0);            \
        asm volatile(instruction ::: "memory");     \
        __builtin_amdgcn_sched_barrier(0);            \
    } while (false)

template <bool Aligned>
struct PagedMqaFp8 {
    using Fragment = f8x16_t;
    using Accumulator = fp32x4;
    static constexpr int Step = 64, QBytes = 1, KBytes = 1;
    static constexpr auto CtaKind = PagedMqaCtaKind::tiled_fp8;
    static constexpr bool Scaled = true, StageSubpages = Aligned, StageHighHeads = false;
    static constexpr bool AlignedOperands = Aligned;

    static __device__ __forceinline__ Fragment load_q(const uint8_t* row, int step, int group) {
        return paged_mqa_load<Fragment, Aligned>(row + step * 64 + group * 16);
    }

    static __device__ __forceinline__ Fragment load_k(const uint8_t* row, int step, int group) {
        return load_q(row, step, group);
    }

    static __device__ __forceinline__ void mma(Fragment k, Fragment q, Accumulator& c) {
        builtin_fp8_mmac(k.front, q.front, c);
        builtin_fp8_mmac(k.rear, q.rear, c);
    }

    static __device__ __forceinline__ void load_subpages(
        const PagedMqaWorkArgs& a, int physical_page, int, Fragment (&k)[2]) {
        extern __shared__ __align__(1024) uint8_t lds[];
        const int lane = threadIdx.x & 63;
        auto* tile = lds + (threadIdx.x >> 6) * 2048;
        const int subpages = 16 / a.page;
        for (int s = 0; s < subpages; ++s) {
            const int page = __shfl(physical_page, s * a.page, 64);
            if (page < 0) {
                continue;
            }
            const auto* payload = a.kv + int64_t(page) * a.kv_stride;
            alignas(16) long desc[2];
            desc[0] = reinterpret_cast<uintptr_t>(payload);
            desc[1] = (long(0x20000) << 32) | 0xfffffffe;
            auto* destination = tile + s * a.page * 128;
            if (a.page == 4) {
                buffer_load_lds_x2(reinterpret_cast<v4i*>(desc), destination, lane * 8);
            } else {
                buffer_load_lds_x4(reinterpret_cast<v4i*>(desc), destination, lane * 16);
            }
        }
        PAGED_MQA_FP8_WAIT("s_waitcnt vmcnt(0)");
        const auto* token = tile + (lane & 15) * 128 + (lane >> 4) * 16;
        k[0] = physical_page >= 0 ? *reinterpret_cast<const Fragment*>(token) : Fragment{};
        k[1] = physical_page >= 0 ? *reinterpret_cast<const Fragment*>(token + 64) : Fragment{};
        PAGED_MQA_FP8_WAIT("s_waitcnt lgkmcnt(0)");
    }
};

template <int Heads, int Rows>
__device__ __forceinline__ void paged_mqa_mls_score_span(
    const PagedMqaWorkArgs& a, int request, int query, int first, int last) {
    constexpr int head_tiles = (Heads + 15) / 16, q_tile_bytes = 16 * 128;
    const int lane = threadIdx.x & 63, wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6);
    const int row_base = request * a.next_n + query;
    int ends[Rows], max_end = 0;
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        ends[row] = a.context.limit(request, query + row, a.next_n);
        max_end = ::max(max_end, ends[row]);
    }
    last = ::min(last, int((int64_t(max_end) + 63) / 64));
    if (first >= last) {
        return;
    }

    extern __shared__ __align__(1024) uint8_t lds[];
    float weights[Rows][head_tiles];
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        const auto* payload = a.q + int64_t(row_base + row) * Heads * 128;
        if (wave < head_tiles) {
            const auto srsrc = make_mls_128x16_b8_srsrc(
                payload + wave * q_tile_bytes, 128, Heads == 8 ? 8u : 0u);
            matrix_load_128x16_b8_t(lds + (row * head_tiles + wave) * q_tile_bytes, srsrc);
        }
        #pragma unroll
        for (int h = 0; h < head_tiles; ++h) {
            const int head = h * 16 + lane % 16;
            weights[row][h] = head < Heads ? a.weights[int64_t(row_base + row) * Heads + head] : 0.f;
        }
    }
    PAGED_MQA_FP8_WAIT("s_waitcnt vmcnt(0)");
    __syncthreads();
    f8x16_t q[Rows][head_tiles][2];
    #pragma unroll
    for (int row = 0; row < Rows; ++row) {
        #pragma unroll
        for (int h = 0; h < head_tiles; ++h) {
            auto* q_tile = lds + (row * head_tiles + h) * q_tile_bytes;
            q[row][h][0] = __builtin_bit_cast(f8x16_t, ds_read_matrix_trans_b8(q_tile));
            q[row][h][1] = __builtin_bit_cast(f8x16_t, ds_read_matrix_trans_b8(q_tile + 1024));
        }
    }
    PAGED_MQA_FP8_WAIT("s_waitcnt lgkmcnt(0)");
    __syncthreads();

    const int* table = a.table + int64_t(request) * a.table_stride;
    auto* scratch = lds + wave * q_tile_bytes;
    const auto load_tile = [&](int index) {
        const int logical_page = index >> a.page_shift;
        const int physical_page = index < max_end && logical_page < a.table_cols
            ? __builtin_amdgcn_readfirstlane(table[logical_page]) : -1;
        const auto* page = physical_page >= 0 ? a.kv + int64_t(physical_page) * a.kv_stride : nullptr;
        if (page) {
            const auto* payload = page + (index & (a.page - 1)) * 128;
            matrix_load_128x16_b8_t(scratch, make_mls_128x16_b8_srsrc(payload, 128, 0));
        }
        return page;
    };
    const auto* page = load_tile(first * 64 + wave * 16);
    for (int tile = first; tile < last; ++tile) {
        const int token = tile * 64 + wave * 16;
        const int column = token + (lane / 16) * 4;
        PAGED_MQA_FP8_WAIT("s_waitcnt vmcnt(0)");
        f8x16_t k[2];
        fp32x4 scale;
        if (page) {
            k[0] = __builtin_bit_cast(f8x16_t, ds_read_matrix_trans_b8(scratch));
            k[1] = __builtin_bit_cast(f8x16_t, ds_read_matrix_trans_b8(scratch + 1024));
            if (lane % 16 == 0) {
                const auto* sf = reinterpret_cast<const float*>(page + a.page * 128);
                scale = *reinterpret_cast<const fp32x4*>(sf + (column & (a.page - 1)));
            }
        }
        PAGED_MQA_FP8_WAIT("s_waitcnt lgkmcnt(0)");
        const auto* next_page = tile + 1 < last ? load_tile(token + 64) : nullptr;
        if (page) {
            #pragma unroll
            for (int row = 0; row < Rows; ++row) {
                if (token >= ends[row]) {
                    continue;
                }
                fp32x4 sum{};
                score_fp8_mls_fragments<head_tiles>(q[row], k, weights[row], sum);
                if (lane % 16 == 0 && column < ends[row]) {
                    auto* out = a.logits + int64_t(row_base + row) * a.context.width + column;
                    const fp32x4 result = sum * scale;
                    if (a.context.width % 4 == 0 && column + 3 < ends[row]) {
                        *reinterpret_cast<fp32x4*>(out) = result;
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            if (column + j < ends[row]) {
                                out[j] = result[j];
                            }
                        }
                    }
                }
            }
        }
        page = next_page;
    }
    __syncthreads();
}

template <int Heads, bool Inline, int Queries>
__global__ __launch_bounds__(256) void paged_mqa_logits_fp8_mls_kv_reuse_kernel(PagedMqaWorkArgs a) {
    const int groups = (a.next_n + Queries - 1) / Queries, units = a.batch * groups;
    PagedMqaQueryRange<Inline, 64, Queries> range(a, units, groups, blockIdx.x, gridDim.x);
    int unit, first, last;
    while (range.next(unit, first, last)) {
        const int request = groups == 1 ? unit : unit / groups;
        const int query = (unit - request * groups) * Queries;
        if constexpr (Queries == 4) {
            if (query + 3 < a.next_n) {
                paged_mqa_mls_score_span<Heads, 4>(a, request, query, first, last);
                continue;
            }
            if (query + 2 < a.next_n) {
                paged_mqa_mls_score_span<Heads, 3>(a, request, query, first, last);
                continue;
            }
        }
        if (query + 1 < a.next_n) {
            paged_mqa_mls_score_span<Heads, 2>(a, request, query, first, last);
        } else {
            paged_mqa_mls_score_span<Heads, 1>(a, request, query, first, last);
        }
    }
}

} // namespace

#undef PAGED_MQA_FP8_WAIT

void launch_paged_mqa_logits_fp8_scheduled(PagedMqaWorkArgs args, int heads, int device, hipStream_t stream) {
    const bool aligned = paged_mqa_operands_aligned(args);
    DISPATCH_NUM_HEADS(heads, Heads, [&] {
        if (args.page >= 16 && aligned) {
            const int64_t upper = std::min<int64_t>(args.context.width, int64_t(args.table_cols) * args.page);
            const auto launch = [&]<int Queries>() {
                const dim3 full(unsigned((upper + 63) / 64), unsigned(args.batch * ((args.next_n + Queries - 1) / Queries)));
                constexpr int q_lds = Queries * ((Heads + 15) / 16) * 2048;
                constexpr int lds = q_lds > 8192 ? q_lds : 8192;
                const auto kernel = args.prefix ? paged_mqa_logits_fp8_mls_kv_reuse_kernel<Heads, false, Queries>
                                                : paged_mqa_logits_fp8_mls_kv_reuse_kernel<Heads, true, Queries>;
                const auto grid = paged_mqa_persistent_grid(full, PagedMqaCtaKind::tiled_fp8_mls, device, Heads, Queries);
                hipLaunchKernelGGL(kernel, grid, dim3(256), lds, stream, args);
            };
            if constexpr (Heads <= 32) {
                if (args.next_n > 2 && args.four_query_plan) {
                    launch.template operator()<4>();
                    return;
                }
            }
            launch.template operator()<2>();
        } else if (aligned) {
            if constexpr (Heads <= 32) {
                if (args.next_n == 1) {
                    launch_paged_mqa_pages<PagedMqaFp8<true>, Heads, 64>(args, device, stream);
                    return;
                }
            }
            launch_paged_mqa_pages<PagedMqaFp8<true>, Heads>(args, device, stream);
        } else {
            launch_paged_mqa_pages<PagedMqaFp8<false>, Heads>(args, device, stream);
        }
    });
}

} // namespace deepgemm
