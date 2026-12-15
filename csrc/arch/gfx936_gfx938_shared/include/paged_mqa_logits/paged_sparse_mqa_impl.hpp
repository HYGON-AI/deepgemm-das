// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "paged_mqa_logits/paged_sparse_mqa.h"

#include "paged_mqa_logits/cta_schedule.h"
#include <type_traits>

namespace deepgemm {
using SparseMqaBf16x4 = short __attribute__((ext_vector_type(4)));
using SparseMqaFloat4 = float __attribute__((ext_vector_type(4)));
__device__ inline int64_t sparse_mqa_physical_block(const PagedSparseMqaMapping& a, int row, int slot) {
    const int length = a.lens[int64_t(row) * a.lens_stride];
    const int64_t count = min(int64_t(a.capacity), (int64_t(length) + a.block - 1) / a.block);
    if (slot >= count || length <= 0) {
        return -1;
    }
    const int logical = a.candidates[int64_t(row) * a.candidate_stride + slot];
    const int64_t token = int64_t(logical) * a.block;
    // Length determines the active slot count. As in upstream metadata,
    // graph replay may shrink it while retaining the allocated candidates.
    if (logical < 0 || token / a.page >= a.table_cols) {
        __builtin_trap();
    }
    const int page = a.table[int64_t(row) * a.table_stride + token / a.page];
    if (page < 0) {
        __builtin_trap();
    }
    return int64_t(page) * a.page + token % a.page;
}

__device__ inline SparseMqaFloat4 sparse_mqa_bf16_mmac(SparseMqaBf16x4 a, SparseMqaBf16x4 b, SparseMqaFloat4 c) {
#if defined(__gfx938__)
    return __builtin_hcu_mmac_f32_16x16x16_bf16_lit_lts(a, b, c, false, false);
#elif defined(__gfx936__)
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
#else
    return c; // Runtime entry rejects architectures other than gfx936/gfx938.
#endif
}

template <bool FP4> __device__ __forceinline__ SparseMqaBf16x4 sparse_mqa_unpack_bf16(const uint8_t* p, int d) {
    unsigned word;
    if constexpr (FP4) {
        uint16_t v;
        __builtin_memcpy(&v, p + d / 2, sizeof(v));
        word = v;
    } else {
        __builtin_memcpy(&word, p + d, sizeof(word));
    }
    SparseMqaBf16x4 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (FP4) {
            const unsigned code = (word >> (j * 4)) & 15, mag = code & 7;
            const unsigned value = mag ? 0x3f00 + ((mag >= 2 ? mag : 0) << 6) : 0;
            result[j] = ((code & 8) << 12) | value;
        } else {
            const unsigned code = (word >> (j * 8)) & 255, mag = code & 7, exp = (code >> 3) & 15;
            const unsigned sub = __float_as_uint(float(mag) * (1.f / 512.f)) >> 16;
            unsigned value = exp ? ((exp + 120) << 7) | (mag << 4) : sub;
            value = ((code & 127) == 127) ? 0x7fc0 : value;
            result[j] = ((code & 128) << 8) | value;
        }
    }
    return result;
}

using SparseMqaUint4 = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ SparseMqaUint4 sparse_mqa_load16(const uint8_t* p) {
    // The public API also accepts unaligned bases/strides. Preserve that path
    // while allowing a single vector load for naturally aligned operands.
    if ((reinterpret_cast<uintptr_t>(p) & 15) == 0) {
        return *reinterpret_cast<const SparseMqaUint4*>(p);
    }
    SparseMqaUint4 value;
    __builtin_memcpy(&value, p, 16);
    return value;
}

template <bool FP4> __device__ __forceinline__ SparseMqaBf16x4 sparse_mqa_scaled_bf16(unsigned word, unsigned e) {
    SparseMqaBf16x4 result;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (FP4) {
            const unsigned code = (word >> (4 * j)) & 15, mag = code & 7;
            const int bits = 0x3f00 + ((mag >= 2 ? mag : 0) << 6) + (int(e) - 127) * 128;
            result[j] = ((code & 8) << 12) | (mag ? bits : 0);
        } else {
            const unsigned code = (word >> (8 * j)) & 255, mag = code & 7, exp = (code >> 3) & 15;
            unsigned bits = exp ? ((exp + 120) << 7) | (mag << 4) : (__float_as_uint(float(mag) * (1.f / 512.f)) >> 16);
            bits = (code & 127) == 127 ? 0x7fc0 : bits;
            result[j] = ((code & 128) << 8) | ((bits && bits < 0x7f80) ? int(bits) + (int(e) - 127) * 128 : bits);
        }
    }
    return result;
}

__device__ inline int sparse_mqa_live_tokens(const PagedSparseMqaMapping& m, int row) {
    const int64_t length = max(m.lens[int64_t(row) * m.lens_stride], 0);
    return int(min(int64_t(m.capacity), (length + m.block - 1) / m.block)) * m.block;
}

// Request plan: header, row lengths/tasks, request runs, Q spans, union
// lengths, physical union blocks and two original slot refs.
// Span storage occupies count*M entries starting at its original first row.
// QSpan=2 bounds references without an unbounded U*request_length matrix.
__host__ __device__ inline int64_t sparse_mqa_span_offset(const PagedSparseMqaMapping& m) {
    return int64_t(m.rows) * (1 + (m.capacity * m.block + 1023) / 1024) + 4;
}

__device__ inline bool sparse_mqa_union_address(const PagedSparseMqaAddressArgs& opt, int row, int t,
                                                   int (&slots)[2], bool (&live)[2], int64_t& page, int& offset) {
    const auto& a = opt.base;
    const auto& m = a.mapping;
    const auto* extra = a.metadata + sparse_mqa_span_offset(m);
    const int entry = t >> opt.block_shift, inblock = t & (m.block - 1);
    slots[0] = slots[1] = -1;
    live[0] = live[1] = false;
    const int lane = threadIdx.x & 63, source = (lane & 15) & ~(m.block - 1);
    const bool valid = entry < extra[2 * m.rows + row];
    uint64_t refs = UINT64_MAX, base = 0;
    if (lane < 16 && !inblock && valid) {
        const int64_t index = int64_t(row) * m.capacity + entry;
        refs = extra[3 * m.rows + int64_t(m.rows) * m.capacity + index];
        base = extra[3 * m.rows + index];
    }
    refs = uint64_t(__shfl(unsigned(refs), source, 64)) |
           (uint64_t(__shfl(unsigned(refs >> 32), source, 64)) << 32);
    base = uint64_t(__shfl(unsigned(base), source, 64)) |
           (uint64_t(__shfl(unsigned(base >> 32), source, 64)) << 32);
    if (!valid) {
        return false;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        slots[i] = int(uint32_t(refs >> (32 * i)));
        live[i] = slots[i] >= 0;
    }
    if (!live[0] && !live[1]) {
        return false;
    }
    const uint64_t physical = base + inblock;
    page = opt.page_shift >= 0 ? physical >> opt.page_shift : physical / unsigned(m.page);
    offset = physical - uint64_t(page) * m.page;
    if (page >= a.pages) {
        __builtin_trap();
    }
    return true;
}

struct SparseMqaBf16 {
    using Fragment = SparseMqaBf16x4;
    struct Raw { Fragment a, b; };
    static constexpr int Steps = 8;
    __device__ static int pivot(unsigned) { return 127; }

    __device__ static bool normal(unsigned sf) {
        // The caller's wave-wide vote covers all four scale groups: each
        // token/head is represented once in every group of sixteen lanes.
        const int group = (threadIdx.x & 63) >> 4;
        const unsigned e = (sf >> (8 * group)) & 255;
        return e >= 96 && e <= 160;
    }

    template <bool FP4>
    __device__ static Fragment convert(SparseMqaUint4 lo, SparseMqaUint4 hi, int s, unsigned sf, int) {
        const int gl = (threadIdx.x & 63) >> 4;
        const unsigned word = FP4 ? lo[s / 2] >> ((s & 1) * 16) : s < 4 ? lo[s] : hi[s - 4];
        return sparse_mqa_scaled_bf16<FP4>(word, (sf >> (8 * gl)) & 255);
    }

    template <bool FP4>
    __device__ static Raw raw(const uint8_t* p, int g) {
        const int gl = (threadIdx.x & 63) >> 4;
        return {sparse_mqa_unpack_bf16<FP4>(p, g * 32 + gl * 4),
                sparse_mqa_unpack_bf16<FP4>(p, g * 32 + 16 + gl * 4)};
    }

    __device__ static SparseMqaFloat4 mma(Fragment k, Fragment q, SparseMqaFloat4 c) {
        return sparse_mqa_bf16_mmac(k, q, c);
    }

    __device__ static SparseMqaFloat4 raw_mma(Raw k, Raw q) {
        return mma(k.b, q.b, mma(k.a, q.a, SparseMqaFloat4{0, 0, 0, 0}));
    }

    __device__ static float restore(float v, int, int) { return v; }

    __device__ static bool normal_weight(float) { return true; }

    __device__ static float prepare_weight(float w, int) { return w; }

    __device__ static float finish(float value, int) { return value; }
};

// K fragments are shared within the span. Each output slot has one union owner.
template <class Math, bool FP4, int HT, bool Exact>
__device__ __forceinline__ uint32_t sparse_mqa_score_tiles(
    PagedSparseMqaAddressArgs opt, int row, int count, int first, int last, uint32_t pending) {
    const auto& a = opt.base;
    const auto& m = a.mapping;
    constexpr int Payload = FP4 ? 64 : 128, Steps = Exact ? 4 : Math::Steps;
    using Operand = std::conditional_t<Exact, typename Math::Raw, typename Math::Fragment>;
    const int lane = threadIdx.x & 63, pos = lane & 15, gl = lane >> 4, wave = threadIdx.x >> 6;
    Operand q[2][HT][Steps];
    unsigned qs[2][HT][4];
    float weights[2][HT][4];
    bool qnormal = true;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (i >= count) {
            continue;
        }
#pragma unroll
        for (int h = 0; h < HT; ++h) {
            const int head = h * 16 + pos;
            const unsigned packed = head < a.heads ?
                a.scales[int64_t(row + i) * a.sf_row + head * a.sf_head] : 0x7f7f7f7fu;
            const int pivot = Math::pivot(packed);
            if constexpr (!Exact) {
                qnormal &= Math::normal(packed);
            }
            const auto* qp = a.q + int64_t(row + i) * a.q_row + min(head, a.heads - 1) * a.q_head;
            SparseMqaUint4 qlo{0, 0, 0, 0}, qhi{0, 0, 0, 0};
            if constexpr (!Exact) {
                if (head < a.heads) {
                    qlo = sparse_mqa_load16(qp + gl * (FP4 ? 16 : 32));
                    if constexpr (!FP4) {
                        qhi = sparse_mqa_load16(qp + gl * 32 + 16);
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < Steps; ++s) {
                if constexpr (Exact) {
                    q[i][h][s] = head < a.heads ? Math::template raw<FP4>(qp, s) : Operand{};
                } else {
                    q[i][h][s] = head < a.heads ? Math::template convert<FP4>(qlo, qhi, s, packed, pivot) : Operand{};
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int wh = h * 16 + j * 4 + gl;
                qs[i][h][j] = __shfl(Exact ? packed : unsigned(pivot), j * 4 + gl, 64);
                float w = wh < a.heads ? a.weights[int64_t(row + i) * a.weight_row + wh * a.weight_head] : 0.f;
                if constexpr (!Exact) {
                    qnormal &= Math::normal_weight(w);
                    w = Math::prepare_weight(w, qs[i][h][j]);
                }
                weights[i][h][j] = w;
            }
        }
    }
    if constexpr (!Exact) {
        qnormal = __all(qnormal);
    }
#pragma unroll 1
    for (int tile = first; tile < last; ++tile) {
        if constexpr (Exact) {
            if (!(pending & (1u << (tile - first)))) {
                continue;
            }
        }
        const int t = tile * 64 + wave * 16 + pos;
        int slots[2]; bool live[2];
        int64_t page = 0; int offset = 0;
        const bool any = sparse_mqa_union_address(opt, row, t, slots, live, page, offset);
        unsigned ks = 0x7f7f7f7fu;
        if (any) {
            __builtin_memcpy(&ks, a.kv + page * a.kv_stride + int64_t(m.page) * Payload + offset * 4, 4);
        }
        const int pivot = Math::pivot(ks);
        if constexpr (!Exact) {
            const bool normal = qnormal && __all(Math::normal(ks));
            if (!normal) {
                pending |= 1u << (tile - first);
                continue;
            }
        }
        bool member[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            member[i] = __any(live[i]);
        }
        SparseMqaFloat4 dots[2][HT];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
#pragma unroll
            for (int h = 0; h < HT; ++h) {
                dots[i][h] = {0, 0, 0, 0};
            }
        }
        const auto* kp = a.kv + page * a.kv_stride + int64_t(offset) * Payload;
        SparseMqaUint4 lo{0, 0, 0, 0}, hi{0, 0, 0, 0};
        if constexpr (!Exact) {
            if (any) {
                lo = sparse_mqa_load16(kp + gl * (FP4 ? 16 : 32));
                if constexpr (!FP4) {
                    hi = sparse_mqa_load16(kp + gl * 32 + 16);
                }
            }
        }
#pragma unroll
        for (int s = 0; s < Steps; ++s) {
            Operand k;
            if constexpr (Exact) {
                k = any ? Math::template raw<FP4>(kp, s) : Operand{};
                // Match the established group kernel's live-range control:
                // permit K loads ahead, consume prior accumulators before
                // issuing another group of MMACs and scale arithmetic.
                if constexpr (sizeof(Operand) == sizeof(typename Math::Fragment)) {
                    if constexpr (HT == 1) {
                        asm volatile("" : "+v"(k) : "v"(dots[0][0]), "v"(dots[1][0]));
                    } else {
                        asm volatile("" : "+v"(k) : "v"(dots[0][0]), "v"(dots[0][1]), "v"(dots[1][0]), "v"(dots[1][1]));
                    }
                } else {
                    if constexpr (HT == 1) {
                        asm volatile("" : "+v"(k.a), "+v"(k.b) : "v"(dots[0][0]), "v"(dots[1][0]));
                    } else {
                        asm volatile("" : "+v"(k.a), "+v"(k.b) : "v"(dots[0][0]), "v"(dots[0][1]), "v"(dots[1][0]), "v"(dots[1][1]));
                    }
                }
            } else {
                if constexpr (FP4) {
                    asm volatile("" : "+v"(lo) : "v"(dots[0][0]), "v"(dots[1][0]));
                } else {
                    asm volatile("" : "+v"(lo), "+v"(hi) : "v"(dots[0][0]), "v"(dots[1][0]));
                }
                k = Math::template convert<FP4>(lo, hi, s, ks, pivot);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (!member[i]) {
                    continue;
                }
#pragma unroll
                for (int h = 0; h < HT; ++h) {
                    if constexpr (Exact) {
                        const auto raw = Math::raw_mma(k, q[i][h][s]);
                        const int ke = (ks >> (s * 8)) & 255;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            unsigned packed = qs[i][h][j];
                            asm volatile("" : "+v"(packed) : "v"(raw));
                            const int qe = (packed >> (s * 8)) & 255;
                            dots[i][h][j] += (qe == 255 || ke == 255) ? NAN : ldexpf(raw[j], qe + ke - 254);
                        }
                    } else {
                        dots[i][h] = Math::mma(k, q[i][h][s], dots[i][h]);
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (i >= count) {
                continue;
            }
            float sum = 0.f;
#pragma unroll
            for (int h = 0; h < HT; ++h) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (h * 16 + j * 4 + gl < a.heads) {
                        const float v = Exact ? dots[i][h][j] : Math::restore(dots[i][h][j], qs[i][h][j], pivot);
                        sum += (isnan(v) ? v : fmaxf(v, 0.f)) * weights[i][h][j];
                    }
                }
            }
            sum += __shfl_xor(sum, 16, 64);
            sum += __shfl_xor(sum, 32, 64);
            if constexpr (!Exact) {
                sum = Math::finish(sum, pivot);
            }
            if (!gl && slots[i] >= 0) {
                a.out[int64_t(row + i) * a.out_row + slots[i] * m.block + (t & (m.block - 1))] = live[i] ? sum : -INFINITY;
            }
        }
    }
    return pending;
}

template <class Math, bool FP4, int HT, bool Exact, bool TileTasks>
__global__ __launch_bounds__(256) void paged_sparse_mqa_logits_kv_reuse_kernel(PagedSparseMqaAddressArgs opt) {
    const auto& a = opt.base;
    const auto& m = a.mapping;
    const auto* header = a.metadata;
    const auto* extra = header + sparse_mqa_span_offset(m);
    // Bound virtual slots by the capacity of a two-query union.
    const int tokens = m.capacity * m.block;
    const int shift = TileTasks ? (tokens <= 32 ? 0 : tokens <= 64 ? 1 : tokens <= 128 ? 2 : tokens <= 256 ? 3 : 4) : 0;
    for (uint64_t work = blockIdx.x; work < (uint64_t(header[0]) << shift); work += gridDim.x) {
        const uint64_t task = work >> shift;
        const uint64_t entry = header[4 + m.rows + task];
        const int row = uint32_t(entry), begin = (entry >> 32) & 65535, end = entry >> 48;
        const int first = begin + (TileTasks ? int(work & ((1u << shift) - 1)) : 0);
        const int last = TileTasks ? min(first + 1, end) : end;
        if constexpr (TileTasks) {
            if (first >= last) {
                continue;
            }
        } else if (first == last) {
            continue;
        }
        const int count = extra[m.rows + row];
        if constexpr (Exact) {
            sparse_mqa_score_tiles<Math, FP4, HT, true>(opt, row, count, first, last, UINT32_MAX);
        } else {
            const uint32_t pending = sparse_mqa_score_tiles<Math, FP4, HT, false>(opt, row, count, first, last, 0);
            if (pending) {
                sparse_mqa_score_tiles<Math, FP4, HT, true>(opt, row, count, first, last, pending);
            }
        }
    }
}

template <class Math, bool FP4, int HT, bool Exact, bool TileTasks>
static void launch_sparse_mqa_tiled(PagedSparseMqaAddressArgs opt, int device, hipStream_t stream) {
    const auto& a = opt.base;
    const int tokens = a.mapping.capacity * a.mapping.block;
    const int shift = TileTasks ? (tokens <= 32 ? 0 : tokens <= 64 ? 1 : tokens <= 128 ? 2 : tokens <= 256 ? 3 : 4) : 0;
    const dim3 full(uint64_t(a.mapping.rows) * ((a.tiles_per_row + 15) / 16) << shift);
    constexpr auto kind = FP4 ? PagedMqaCtaKind::sparse_fp4 : PagedMqaCtaKind::sparse_fp8;
    const auto grid = paged_mqa_persistent_grid(full, kind, device);
    paged_sparse_mqa_logits_kv_reuse_kernel<Math, FP4, HT, Exact, TileTasks><<<grid, 256, 0, stream>>>(opt);
}

template <class Math, bool FP4, int HT, bool Exact = false>
static void launch_sparse_mqa(PagedSparseMqaAddressArgs opt, int device, hipStream_t stream) {
    const auto& m = opt.base.mapping;
    const int tokens = m.capacity * m.block;
    if (m.rows <= 64 && tokens <= 1024 && (m.rows > 1 || tokens > 128)) {
        launch_sparse_mqa_tiled<Math, FP4, HT, Exact, true>(opt, device, stream);
    } else {
        launch_sparse_mqa_tiled<Math, FP4, HT, Exact, false>(opt, device, stream);
    }
}
} // namespace deepgemm
