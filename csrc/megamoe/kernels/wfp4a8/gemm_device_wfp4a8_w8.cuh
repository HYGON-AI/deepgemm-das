// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include "gemm_device_wfp4a8.cuh"

namespace deep_gemm::mega::wfp4a8 {

namespace w8 {
constexpr int kMaxM = 144;
}

// The nine logical scales per row are tightly packed within each original
// M64 block. Its physical allocation reserves 18 floats per row.
__device__ __forceinline__ void wfp4a8_w8_l2_prepare_scales(
    const float* input_scale, float* ratios, int valid_m) {
    constexpr int Rows = w8::kMaxM;
    constexpr int Groups = 9;
    constexpr int M64ScaleStride = 64 * 18;
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < Rows) {
        if (tid < valid_m) {
            const float* source = input_scale + (tid / 64) * M64ScaleStride
                + (tid % 64) * Groups;
            float scales[Groups];
            #pragma unroll
            for (int group = 0; group < Groups; ++group)
                scales[group] = source[group];
            asm volatile("" : "+v"(scales[0]), "+v"(scales[1]), "+v"(scales[2]),
                               "+v"(scales[3]), "+v"(scales[4]), "+v"(scales[5]),
                               "+v"(scales[6]), "+v"(scales[7]), "+v"(scales[8]) :: "memory");
            ratios[tid] = scales[Groups - 1] * kWfp4a8Bf8Restore;
            #pragma unroll
            for (int group = 1; group < Groups; ++group)
                ratios[group * Rows + tid] = scales[group - 1] * __frcp_rn(scales[group]);
        } else {
            #pragma unroll
            for (int group = 0; group < Groups; ++group)
                ratios[group * Rows + tid] = 1.0f;
        }
    }
    __syncthreads();
}

template <int M16Tiles>
__device__ __forceinline__ void wfp4a8_w8_l2_epilogue(
    const float* weight_scale, const float* ratios,
    const uint64_t* combine_rows, int valid_m,
    wfp4a8_acc_t (&c)[2][2 * M16Tiles]) {
    static_assert(M16Tiles >= 1 && M16Tiles <= 9);
    constexpr int HalfN = 256;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid / 64);
    const int row_id = lane & 15;
    const int column = wave * 32 + (lane >> 4) * 8;

    float bscale[2][8];
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            bscale[n][i] = weight_scale[column + n * HalfN + i];
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

    #pragma unroll
    for (int mi = 0; mi < M16Tiles; ++mi) {
        const int row = 16 * mi + row_id;
        if (row >= valid_m)
            continue;
        // Each descriptor is the address of this row in the current N512
        // tile of the destination rank's combine buffer.
        auto* dst = reinterpret_cast<hip_bfloat16*>(combine_rows[row]);
        const float a_scale = ratios[row];
        const auto a_scale2 = make_float2(a_scale, a_scale);
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            vec<uint32_t, 4> packed;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tile = 2 * mi;
                const float2 acc = make_float2(c[n][tile][i], c[n][tile + 1][i]);
                const float2 bsc = make_float2(bscale[n][2 * i], bscale[n][2 * i + 1]);
                const auto val = wfp4a8_pk_mul_f32(wfp4a8_pk_mul_f32(acc, a_scale2), bsc);
                packed[i] = wfp4a8_cvt_pk_bf16_f32(val.x, val.y);
            }
            *reinterpret_cast<vec<uint32_t, 4>*>(dst + column + n * HalfN) = packed;
        }
    }
}

namespace w8 {

constexpr int kM = 128;
constexpr int kN = 512;
constexpr int kWaves = 8;
constexpr int kAStageBytes = kM * 64;
constexpr int kHalfN = kN / 2;

union AReg {
    intx4 dword4;
    vec<char, 8> fp8[2];
};
union Packed {
    vec<int, 4> dword4;
    uint32_t word[4];
};
union BReg {
    vec<uint32_t, 2> dword2;
    vec<char, 8> fp8;
};

struct Addresses {
    vec4_uint a_resource;
    vec4_uint b_resource;
    uint32_t a_global;
    uint32_t b_global;
    uint32_t a_lds_write;
    uint32_t a_lds_read;
    int wave;
};

template <int Bank, int M16Tiles>
__device__ __forceinline__ void load_a(const Addresses& p, int stage) {
    // This wave owns a 16-row staging segment. Fragments that the tile
    // never reads need no G2S, regardless of which wave computes the rows.
    if constexpr (M16Tiles < kWaves) {
        if (p.wave >= M16Tiles)
            return;
    }
    const auto m0 = p.a_lds_write + Bank * kAStageBytes;
    const auto k_offset = static_cast<uint32_t>(stage * 64);
    asm volatile("s_mov_b32 m0, %1\n\t"
                 "s_nop 0\n\t"
                 "buffer_load_dwordx4 %0, %2, %3 offen lds"
                 :
                 : "v"(p.a_global), "s"(m0), "s"(p.a_resource), "s"(k_offset)
                 : "m0", "memory");
}

template <int FullN>
__device__ __forceinline__ void load_b(const Addresses& p, int stage, Packed* packed) {
    const uint32_t gate_offset = static_cast<uint32_t>(stage * (32 * FullN) + (p.wave << 10));
    const uint32_t up_offset = gate_offset + 32 * kHalfN;
    asm volatile("buffer_load_dwordx4 %0, %2, %3, %4 offen\n\t"
                 "buffer_load_dwordx4 %1, %2, %3, %5 offen"
                 : "=&v"(packed[0].dword4), "=&v"(packed[1].dword4)
                 : "v"(p.b_global), "s"(p.b_resource), "s"(gate_offset), "s"(up_offset)
                 : "memory");
}

template <int FullN>
__device__ __forceinline__ void refill_b(
    const Addresses& p, int stage, Packed* packed, BReg (&decoded)[2][2][2]) {
    const uint32_t gate_offset = static_cast<uint32_t>(stage * (32 * FullN) + (p.wave << 10));
    const uint32_t up_offset = gate_offset + 32 * kHalfN;
    // Keep freshly decoded fragments live independently of the packed slots.
    asm volatile("buffer_load_dwordx4 %0, %2, %3, %4 offen\n\t"
                 "buffer_load_dwordx4 %1, %2, %3, %5 offen"
                 : "+&v"(packed[0].dword4), "+&v"(packed[1].dword4)
                 : "v"(p.b_global), "s"(p.b_resource), "s"(gate_offset), "s"(up_offset),
                   "v"(decoded[0][0][0].dword2), "v"(decoded[0][0][1].dword2),
                   "v"(decoded[0][1][0].dword2), "v"(decoded[0][1][1].dword2),
                   "v"(decoded[1][0][0].dword2), "v"(decoded[1][0][1].dword2),
                   "v"(decoded[1][1][0].dword2), "v"(decoded[1][1][1].dword2)
                 : "memory");
}

template <int Bank, int Group, int M16Tiles>
__device__ __forceinline__ void read_a(const Addresses& p, AReg* group) {
    // Unused M16 fragments have no consumers, even when their wave staged A.
    constexpr uint32_t base = Bank * kAStageBytes + 2 * Group * 1024;
    if constexpr (2 * Group + 1 < M16Tiles) {
        asm volatile("ds_read_b128 %0, %2 offset:%3\n\t"
                     "ds_read_b128 %1, %2 offset:%4"
                     : "=&v"(group[0].dword4), "=&v"(group[1].dword4)
                     : "v"(p.a_lds_read), "i"(base), "i"(base + 1024)
                     : "memory");
    } else if constexpr (2 * Group < M16Tiles) {
        asm volatile("ds_read_b128 %0, %1 offset:%2"
                     : "=&v"(group[0].dword4)
                     : "v"(p.a_lds_read), "i"(base) : "memory");
    }
}

template <int Group, int YoungerReads, int M16Tiles>
__device__ __forceinline__ void accumulate(
    AReg* a, const BReg (&b)[2][2][2], wfp4a8_acc_t (&c)[2][2 * M16Tiles]) {
    constexpr int Rows = M16Tiles - 2 * Group >= 2 ? 2 : 1;
    if constexpr (Rows == 2) {
        asm volatile("s_waitcnt lgkmcnt(%2)"
                     : "+v"(a[0].dword4), "+v"(a[1].dword4)
                     : "i"(YoungerReads) : "memory");
    } else {
        asm volatile("s_waitcnt lgkmcnt(%1)"
                     : "+v"(a[0].dword4) : "i"(YoungerReads) : "memory");
    }
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int row = 0; row < Rows; ++row) {
                const int tile = Group * 4 + row * 2;
                c[n][tile] = mmac_fp8<char, true>(a[row].fp8[k], b[n][k][0].fp8, c[n][tile]);
                c[n][tile + 1] = mmac_fp8<char, true>(a[row].fp8[k], b[n][k][1].fp8, c[n][tile + 1]);
            }
        }
    }
}

template <int Bank, int Fragment>
__device__ __forceinline__ void read_a_one(const Addresses& p, AReg& a) {
    constexpr uint32_t offset = Bank * kAStageBytes + Fragment * 1024;
    asm volatile("ds_read_b128 %0, %1 offset:%2"
                 : "=&v"(a.dword4) : "v"(p.a_lds_read), "i"(offset) : "memory");
}

template <int Bank, int Fragment>
__device__ __forceinline__ void accumulate_m144_lds(
    const Addresses& p, AReg (&slots)[2], const BReg (&b)[2][2][2],
    wfp4a8_acc_t (&c)[2][18]) {
    auto& ar = slots[Fragment & 1];
    constexpr int YoungerReads = Fragment < 7 ? 1 : 0;
    asm volatile("s_waitcnt lgkmcnt(%1)"
                 : "+v"(ar.dword4) : "i"(YoungerReads) : "memory");
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            const int tile = 2 * Fragment;
            c[n][tile] = mmac_fp8<char, true>(ar.fp8[k], b[n][k][0].fp8, c[n][tile]);
            c[n][tile + 1] = mmac_fp8<char, true>(ar.fp8[k], b[n][k][1].fp8, c[n][tile + 1]);
        }
    }
    if constexpr (Fragment + 2 < 8)
        read_a_one<Bank, Fragment + 2>(p, ar);
    if constexpr (Fragment + 1 < 8)
        accumulate_m144_lds<Bank, Fragment + 1>(p, slots, b, c);
}

template <int K, int FullN, int M16Tiles, bool Groupwise>
__device__ __forceinline__ void gemm(
    const int8_t* input, const int8_t* weight, char* lds, int valid_m,
    const float* ratios, wfp4a8_acc_t (&c)[2][2 * M16Tiles]) {
    static_assert(M16Tiles > 0 && M16Tiles <= 9);
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 63u;
    const uint32_t row = lane & 15u;
    const uint32_t k_group = lane >> 4;
    const uint32_t a_row = tid >> 2;
    const uint32_t a_col = ((tid & 3u) ^ ((a_row >> 1) & 3u)) << 4;
    const int wave = __builtin_amdgcn_readfirstlane(static_cast<int>(tid >> 6));
    const uint32_t lds_base = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(lds));
    const Addresses p{
        wfp4a8_a_resource(reinterpret_cast<const char*>(input), K, valid_m),
        wfp4a8_b_resource(reinterpret_cast<const char*>(weight)),
        (a_row < valid_m ? a_row : valid_m - 1) * K + a_col,
        (k_group << 8) + (row << 4),
        lds_base + (static_cast<uint32_t>(wave) << 10),
        lds_base + (row << 6) + ((k_group ^ ((row >> 1) & 3u)) << 4),
        wave,
    };
    uint32_t bf8_mask;
    asm("s_mov_b32 %0, 0x8e8e8e8e" : "=s"(bf8_mask));

    // The ninth M16 reads the next physical M64 block directly. The
    // original 128-row LDS stages and their write pattern are unchanged.
    const auto ninth_resource = wfp4a8_b_resource(reinterpret_cast<const char*>(input));
    const uint32_t ninth_row = (kM + row < valid_m) ? kM + row : valid_m - 1;
    const uint32_t ninth_a = ninth_row * K + (k_group << 4);
    Packed packed[2];
    load_a<0, M16Tiles>(p, 0);
    load_b<FullN>(p, 0, packed);
    asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier" ::: "memory");

    auto step = [&]<int Bank>(int stage) {
        AReg a[2][2];
        AReg single[2];
        if constexpr (M16Tiles == 9) {
            read_a_one<Bank, 0>(p, single[0]);
            read_a_one<Bank, 1>(p, single[1]);
        } else {
            read_a<Bank, 0, M16Tiles>(p, a[0]);
            read_a<Bank, 1, M16Tiles>(p, a[1]);
        }
        asm volatile("s_waitcnt vmcnt(0)"
                     : "+v"(packed[0].dword4), "+v"(packed[1].dword4) :: "memory");
        __builtin_amdgcn_sched_barrier(0);

        if constexpr (Groupwise && Bank == 0) {
            if (stage > 0 && stage % 4 == 0) {
                const int group = stage / 4;
                #pragma unroll
                for (int mi = 0; mi < M16Tiles; ++mi) {
                    const float ratio = ratios[group * kMaxM + 16 * mi + row];
                    const auto ratio2 = make_float2(ratio, ratio);
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            auto& acc = c[n][2 * mi + j];
                            const auto lo = wfp4a8_pk_mul_f32(make_float2(acc[0], acc[1]), ratio2);
                            const auto hi = wfp4a8_pk_mul_f32(make_float2(acc[2], acc[3]), ratio2);
                            acc = {lo.x, lo.y, hi.x, hi.y};
                        }
                    }
                }
            }
        }

        BReg b[2][2][2];
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                uint32_t f0, s0, f1, s1;
                const uint32_t p0 = packed[n].word[2 * nh];
                const uint32_t p1 = packed[n].word[2 * nh + 1];
                f0 = p0 & bf8_mask;
                s0 = __builtin_bitreverse32(p0) & bf8_mask;
                f1 = p1 & bf8_mask;
                s1 = __builtin_bitreverse32(p1) & bf8_mask;
                b[n][0][nh].dword2 = {f0, s0};
                b[n][1][nh].dword2 = {f1, s1};
            }
        }

        AReg ninth;
        if constexpr (M16Tiles == 9) {
            const uint32_t k_offset = stage * 64;
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                         : "=&v"(ninth.dword4)
                         : "v"(ninth_a), "s"(ninth_resource), "s"(k_offset)
                         : "memory");
        }

        if (stage + 1 < K / 64) {
            load_a<Bank ^ 1, M16Tiles>(p, stage + 1);
            refill_b<FullN>(p, stage + 1, packed, b);
        }
        __builtin_amdgcn_sched_barrier(0);

        if constexpr (M16Tiles == 9) {
            accumulate_m144_lds<Bank, 0>(p, single, b, c);
            asm volatile("s_waitcnt vmcnt(0)" : "+v"(ninth.dword4) :: "memory");
            accumulate<4, 0, M16Tiles>(&ninth, b, c);
        } else {
            constexpr auto next_reads = [](int remain) {
                return remain >= 2 ? 2 : remain > 0 ? remain : 0;
            };
            accumulate<0, next_reads(M16Tiles - 2), M16Tiles>(a[0], b, c);
            read_a<Bank, 2, M16Tiles>(p, a[0]);
            if constexpr (M16Tiles > 2)
                accumulate<1, next_reads(M16Tiles - 4), M16Tiles>(a[1], b, c);
            read_a<Bank, 3, M16Tiles>(p, a[1]);
            if constexpr (M16Tiles > 4)
                accumulate<2, next_reads(M16Tiles - 6), M16Tiles>(a[0], b, c);
            if constexpr (M16Tiles > 6)
                accumulate<3, 0, M16Tiles>(a[1], b, c);
        }
        if (stage + 1 < K / 64)
            asm volatile("s_waitcnt vmcnt(2)\n\ts_barrier" ::: "memory");
    };
    #pragma unroll 1
    for (int stage = 0; stage < K / 64; stage += 2) {
        step.template operator()<0>(stage);
        step.template operator()<1>(stage + 1);
    }
}

template <int M16Tiles, bool FastActivation>
__device__ __forceinline__ void l1_quantize(
    const float* input_scale, const float* weight_scale, int valid_m,
    int8_t* output, float* output_scale, int group, char* lds,
    float activation_clamp, bool fast_math, wfp4a8_acc_t (&c)[2][2 * M16Tiles]) {
    constexpr int OutputStride = 2304;
    constexpr int ScaleGroups = OutputStride / kHalfN;
    const int tid = threadIdx.x;
    const int lane = tid & 63;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const int row_id = lane & 15;
    const int column = wave * 32 + (lane >> 4) * 8;

    float gate_scale[8], up_scale[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        gate_scale[i] = weight_scale[column + i];
        up_scale[i] = weight_scale[column + i + kHalfN];
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");

    // All waves have finished reading A before the reduction uses its LDS.
    __syncthreads();
    auto* wave_max = reinterpret_cast<float*>(lds);

    #pragma unroll
    for (int mi = 0; mi < M16Tiles; ++mi) {
        const int row = 16 * mi + row_id;
        const bool row_ok = row < valid_m;
        const float a_scale = row_ok ? input_scale[row] * kWfp4a8Bf8Restore : 0.f;
        float amax = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tile = 2 * mi + (i & 1);
            const int reg = i / 2;
            float gate_weighted = c[0][tile][reg] * gate_scale[i];
            float up_weighted = c[1][tile][reg] * up_scale[i];
            // Match the four-wave shape's two rounded scale multiplications.
            asm("" : "+v"(gate_weighted), "+v"(up_weighted));
            const float gate = gate_weighted * a_scale;
            const float up = up_weighted * a_scale;
            const float value = row_ok
                ? deep_gemm::mega::hcu::swiglu_nv(gate, up, activation_clamp, FastActivation || fast_math)
                : 0.f;
            c[0][tile][reg] = value;
            amax = fmaxf(amax, fabsf(value));
        }
        amax = fmaxf(amax, __shfl_xor(amax, 16));
        amax = fmaxf(amax, __shfl_xor(amax, 32));
        if (lane < 16)
            wave_max[row * kWaves + wave] = amax;
    }
    __syncthreads();

    #pragma unroll
    for (int mi = 0; mi < M16Tiles; ++mi) {
        const int row = 16 * mi + row_id;
        if (row >= valid_m)
            continue;
        float amax = 0.f;
        #pragma unroll
        for (int wave_idx = 0; wave_idx < kWaves; ++wave_idx)
            amax = fmaxf(amax, wave_max[row * kWaves + wave_idx]);
        const float scale = fmaxf(amax, 1.e-10f) * (1.f / 448.f);
        const float inv_scale = __frcp_rn(scale);
        if (wave == 0 && lane < 16) {
            // Each M64 allocation reserves twice the NG1 logical scale stride.
            const int physical_row = row + 64 * (row / 64);
            output_scale[physical_row * ScaleGroups + group] = scale;
        }
        float q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            q[i] = c[0][2 * mi + (i & 1)][i / 2] * inv_scale;
        const uint32_t lo = wfp4a8_pack4_fp8(q[0], q[1], q[2], q[3]);
        const uint32_t hi = wfp4a8_pack4_fp8(q[4], q[5], q[6], q[7]);
        *reinterpret_cast<uint64_t*>(output + row * OutputStride + column) =
            static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
    }
}

} // namespace w8

namespace w8 {

template <typename Run>
__device__ __forceinline__ void select_rows(int valid_m, Run run) {
    if (valid_m <= 16)
        run.template operator()<1>();
    else if (valid_m <= 64)
        run.template operator()<4>();
    else if (valid_m <= 80)
        run.template operator()<5>();
    else if (valid_m <= 128)
        run.template operator()<8>();
    else
        run.template operator()<9>();
}

template <bool FastActivation>
__device__ __forceinline__ void l1(
    const int8_t* input, const int8_t* weight, const float* input_scale,
    const float* weight_scale, int valid_m, int8_t* output, float* output_scale,
    int group, char* lds, float activation_clamp, bool fast_math) {
    input = w4a8_uniform_ptr(input);
    weight = w4a8_uniform_ptr(weight);
    input_scale = w4a8_uniform_ptr(input_scale);
    weight_scale = w4a8_uniform_ptr(weight_scale);
    output = w4a8_uniform_ptr(output);
    output_scale = w4a8_uniform_ptr(output_scale);
    auto run = [&]<int M16Tiles>() {
        wfp4a8_acc_t c[2][2 * M16Tiles]{};
        gemm<5120, 4608, M16Tiles, false>(input, weight, lds, valid_m, nullptr, c);
        l1_quantize<M16Tiles, FastActivation>(input_scale, weight_scale, valid_m,
            output + group * kHalfN, output_scale, group, lds, activation_clamp, fast_math, c);
    };
    select_rows(valid_m, run);
}

__device__ __forceinline__ void l2(
    const int8_t* input, const int8_t* weight, const float* input_scale,
    const float* weight_scale, int valid_m, char* lds, float* ratios,
    const uint64_t* combine_rows) {
    input = w4a8_uniform_ptr(input);
    weight = w4a8_uniform_ptr(weight);
    input_scale = w4a8_uniform_ptr(input_scale);
    weight_scale = w4a8_uniform_ptr(weight_scale);
    wfp4a8_w8_l2_prepare_scales(input_scale, ratios, valid_m);
    auto run = [&]<int M16Tiles>() {
        wfp4a8_acc_t c[2][2 * M16Tiles]{};
        gemm<2304, 5120, M16Tiles, true>(input, weight, lds, valid_m, ratios, c);
        wfp4a8_w8_l2_epilogue<M16Tiles>(weight_scale, ratios, combine_rows, valid_m, c);
    };
    select_rows(valid_m, run);
}

} // namespace w8
} // namespace deep_gemm::mega::wfp4a8
