// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "paged_mqa_logits/paged_mqa_logits_fp4_impl.hpp"
namespace deepgemm {
#if defined(DEEPGEMM_ENABLE_GFX936)
template <int HT, int TableBlock>
__global__ __launch_bounds__(256) void paged_mqa_fp4_fp16_extent_kernel(PagedMqaFp4Args a) {
    paged_mqa_fp4_extent_compute<PagedFp4Fp16, HT, TableBlock>(a);
}

template <int HT, int TableBlock>
__global__ __launch_bounds__(256) void paged_mqa_fp4_fp16_persistent_kv_reuse_kernel(PagedMqaFp4Args a) {
    paged_mqa_fp4_persistent_compute<PagedFp4Fp16, HT, TableBlock>(a);
}

template <int HT, int TableBlock>
__global__ __launch_bounds__(256) void paged_mqa_fp4_fp16_direct_kernel(PagedMqaFp4Args a) {
    paged_mqa_fp4_direct_compute<PagedFp4Fp16, HT, TableBlock, true>(a);
}

template <int HT, int TableBlock>
__global__ __launch_bounds__(256) void paged_mqa_fp4_fp16_direct_kv_reuse_kernel(PagedMqaFp4Args a) {
    paged_mqa_fp4_direct_compute<PagedFp4Fp16, HT, TableBlock, false, true>(a);
}

template <int HT, int TableBlock>
static void launch_fp4_fp16(PagedMqaFp4Args a, hipStream_t stream) {
    if (a.direct) {
        const bool grouped = a.indices || a.request_plan;
        const dim3 grid((a.width + 63) / 64, grouped ? a.rows / 2 + a.rows % 2 : a.rows);
        if (grouped) {
            paged_mqa_fp4_fp16_direct_kv_reuse_kernel<HT, TableBlock><<<grid, 256, 0, stream>>>(a);
        } else {
            paged_mqa_fp4_fp16_direct_kernel<HT, TableBlock><<<grid, 256, 0, stream>>>(a);
        }
        return;
    }
    if (!a.request_plan) {
        paged_mqa_fp4_fp16_extent_kernel<HT, TableBlock><<<a.schedule_ctas, 256, 0, stream>>>(a);
        return;
    }
    paged_mqa_fp4_fp16_persistent_kv_reuse_kernel<HT, TableBlock><<<a.schedule_ctas, 256, 0, stream>>>(a);
}

void launch_paged_mqa_fp4_fp16(PagedMqaFp4Args a, hipStream_t stream) {
    if (a.table_shift == 3) {
        if (a.heads == 16) {
            launch_fp4_fp16<1, 8>(a, stream);
        } else if (a.heads == 32) {
            launch_fp4_fp16<2, 8>(a, stream);
        } else {
            launch_fp4_fp16<4, 8>(a, stream);
        }
    } else {
        if (a.heads == 16) {
            launch_fp4_fp16<1, 64>(a, stream);
        } else if (a.heads == 32) {
            launch_fp4_fp16<2, 64>(a, stream);
        } else {
            launch_fp4_fp16<4, 64>(a, stream);
        }
    }
}
#endif

// Populate all grid boundaries. A short work list uses contiguous ranges
// large enough to amortize decoding a query, then repeats the end sentinel.
__device__ __forceinline__ uint64_t paged_fp4_work_boundary(uint64_t total, int cta, int ctas) {
    constexpr int MinWork = 4;
    const int active = total ? int(::min(uint64_t(ctas), (total + MinWork - 1) / MinWork)) : 1;
    return total * ::min(cta, active) / active;
}

// A request is a maximal adjacent run of IDs. QSpan=2 is only the first
// compute strategy; the run boundary remains explicit for every original row.
// Fixed launch/size, including empty contexts, permit capture and replay.
__global__ void paged_mqa_fp4_metadata_single_wave_kernel(const int* lens, const int* ids,
                                                           int64_t* plan, int rows, int ctas) {
    const int lane = threadIdx.x & 63;
    const bool live = lane < rows;
    const bool start = live && (!ids || !lane || ids[lane] != ids[lane - 1]);
    const uint64_t starts = __ballot(start);
    const int begin = 63 - __builtin_clzll(starts & (~uint64_t(0) >> (63 - lane)));
    const bool span = live && (lane - begin) % 2 == 0;
    const bool pair = span && ids && lane + 1 < rows && ids[lane + 1] == ids[lane];
    const int count = int(span) + int(pair);
    int reach = span ? ::max(lens[lane], 0) : 0;
    if (pair) {
        reach = ::max(reach, lens[lane + 1]);
    }
    uint32_t prefix = (uint32_t(reach) + 255) / 256 * count;
#pragma unroll
    for (int delta = 1; delta < 64; delta <<= 1) {
        const uint32_t other = __shfl_up(prefix, delta, 64);
        if (lane >= delta) {
            prefix += other;
        }
    }
    const uint32_t total = __shfl(prefix, 63, 64);
    const int requests = __popcll(starts), spans = __popcll(__ballot(span));
    if (blockIdx.x == 0 && threadIdx.x < 64 && live) {
        plan[4 + lane] = begin;
        plan[4 + rows + lane] = (uint64_t(count) << 32) | uint32_t(reach);
        plan[4 + 2 * rows + lane] = prefix;
        if (!lane) {
            plan[0] = 3;
            plan[1] = requests;
            plan[2] = spans;
            plan[3] = total;
        }
    }
    // All lanes participate in the same six shuffles, even in the last partial wave.
    const int cta = int(blockIdx.x) * 256 + threadIdx.x;
    const uint64_t target = paged_fp4_work_boundary(total, cta, ctas);
    int route = 0;
#pragma unroll
    for (int delta = 32; delta > 0; delta >>= 1) {
        const int index = route + delta - 1;
        const uint32_t value = __shfl(prefix, index, 64);
        if (index < rows && value <= target) {
            route += delta;
        }
    }
    if (target == total) {
        route = rows;
    }
    const uint32_t previous = __shfl(prefix, ::max(route - 1, 0), 64);
    const int paired = __shfl(int(pair), ::min(route, 63), 64);
    if (cta <= ctas) {
        const uint64_t before = route ? previous : 0;
        plan[4 + 3 * rows + cta] = (uint64_t(route) << 32) | ((target - before) >> paired);
    }
}

template <bool CachePrefix>
__global__ void paged_mqa_fp4_metadata_kernel(const int* lens, const int* ids,
                                                       int64_t* plan, int rows, int ctas) {
    // Cache the inclusive cost and pair bit for the CTA boundary searches.
    extern __shared__ uint64_t prefix[];
    __shared__ int run_wave[4], carry_run, request_count, span_count;
    __shared__ uint64_t cost_wave[4], carry_cost;
    __shared__ int count_wave[4], spans_wave[4];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    if (!tid) {
        carry_run = 0;
        carry_cost = 0;
        request_count = 0;
        span_count = 0;
    }
    __syncthreads();
    for (int base = 0; base < rows; base += 256) {
        const int row = base + tid;
        const bool start = row < rows && (!ids || row == 0 || ids[row] != ids[row - 1]);
        const uint64_t starts_mask = __ballot(start);
        const uint64_t preceding = starts_mask & (~uint64_t(0) >> (63 - lane));
        int begin = preceding ? base + 64 * wave + 63 - __builtin_clzll(preceding) : carry_run;
        if (lane == 63) {
            run_wave[wave] = begin;
        }
        const int starts = __popcll(starts_mask);
        if (!lane) {
            count_wave[wave] = starts;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wave) {
                begin = ::max(begin, run_wave[w]);
            }
        }
        const bool span = row < rows && (row - begin) % 2 == 0;
        int count = 0, reach = 0;
        if (row < rows) {
            if (!blockIdx.x) {
                plan[4 + row] = begin;
            }
            if (span) {
                count = ids && row + 1 < rows && ids[row + 1] == ids[row] ? 2 : 1;
                reach = ::max(lens[row], 0);
                if (count == 2) {
                    reach = ::max(reach, lens[row + 1]);
                }
            }
            if (!blockIdx.x) {
                plan[4 + rows + row] = (uint64_t(count) << 32) | uint32_t(reach);
            }
        }
        const int spans = __popcll(__ballot(span));
        if (!lane) {
            spans_wave[wave] = spans;
        }
        // A wave owns at most 65 rows including a pair crossing its boundary.
        uint32_t wave_cost = (uint32_t(reach) + 255) / 256 * count;
#pragma unroll
        for (int delta = 1; delta < 64; delta <<= 1) {
            const uint32_t other = __shfl_up(wave_cost, delta, 64);
            if (lane >= delta) {
                wave_cost += other;
            }
        }
        if (lane == 63) {
            cost_wave[wave] = wave_cost;
        }
        __syncthreads();
        uint64_t cost = carry_cost + wave_cost;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wave) {
                cost += cost_wave[w];
            }
        }
        if (row < rows) {
            if (!blockIdx.x) {
                plan[4 + 2 * rows + row] = cost;
            }
            if constexpr (CachePrefix) {
                prefix[row] = (cost << 1) | uint64_t(count == 2);
            }
        }
        __syncthreads();
        if (!tid) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                carry_run = ::max(carry_run, run_wave[w]);
                carry_cost += cost_wave[w];
                request_count += count_wave[w];
                span_count += spans_wave[w];
            }
        }
        __syncthreads();
    }
    if (!blockIdx.x && !tid) {
        plan[0] = 3;
        plan[1] = request_count;
        plan[2] = span_count;
        plan[3] = carry_cost;
    }
    for (int cta = blockIdx.x * 256 + tid; cta <= ctas; cta += gridDim.x * 256) {
        const uint64_t target = paged_fp4_work_boundary(carry_cost, cta, ctas);
        int lo = 0, hi = rows;
        while (lo < hi) {
            const int mid = (lo + hi) / 2;
            if ((CachePrefix ? prefix[mid] >> 1 : uint64_t(plan[4 + 2 * rows + mid])) <= target) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        const uint64_t before = lo ? (CachePrefix ? prefix[lo - 1] >> 1 : uint64_t(plan[4 + 2 * rows + lo - 1])) : 0;
        const int count = lo < rows
            ? (CachePrefix ? 1 + int(prefix[lo] & 1) : int(uint64_t(plan[4 + rows + lo]) >> 32))
            : 1;
        plan[4 + 3 * rows + cta] = (uint64_t(lo) << 32) | ((target - before) >> (count == 2));
    }
}

void launch_paged_mqa_fp4_metadata(const int* lens, const int* indices, int64_t* plan,
                                          int rows, int ctas, hipStream_t stream) {
    if (rows > 0 && rows <= 64) {
        paged_mqa_fp4_metadata_single_wave_kernel<<<(ctas + 256) / 256, 256, 0, stream>>>(lens, indices, plan, rows, ctas);
    } else if (rows <= 2048) {
        paged_mqa_fp4_metadata_kernel<true><<<(ctas + 256) / 256, 256, rows * sizeof(uint64_t), stream>>>(lens, indices, plan, rows, ctas);
    } else {
        paged_mqa_fp4_metadata_kernel<false><<<1, 256, 0, stream>>>(lens, indices, plan, rows, ctas);
    }
}
} // namespace deepgemm
