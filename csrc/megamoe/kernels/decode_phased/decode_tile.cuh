// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Decode (small-token) phased GEMM tile for HCU gfx938.
//
// It is a PARALLEL implementation to gemm_device.cuh / gemm_device_ht.cuh --
// nothing in those files changes.  Differences from the source:
//   * namespace renamed (step5_pair32 -> decode_pair32) and swiglu split out
//     so the default path can reuse the local `swiglu_nv` semantics;
//   * `ScaleStride` template parameter: the L2 activation scale is read from
//     the shared group-wise l2_sf buffer at [row * ScaleStride], so no
//     separate single-scale buffer is needed for the GEMM side;
//   * L1 weight layout assumption documented below.
//
// Weight layout (7D pair32, shared by FP8 and INT8):
//   [E, K/64, N/32, 2, 4, 16, 16]
// Byte offset for one B operand packet:
//   k64*(N/32)*2048 + n32*2048 + pair*1024 + col_group*256 + row*16
// which is byte-identical to the w6-family `buffer_load_dwordx4` gather used
// by csrc/arch/gfx938/m_grouped_fp8_gemm_nt_masked_pair32.
//
// Interleaved V4.1 EPLB weights have a separate [4, 2] layout tag
// instead of [2, 4]. See decode_interleaved.cuh for their byte order.
//
// For GateUp (L1) tiles the N axis keeps SEPARATED halves:
//   columns [0, N/2) = gate, columns [N/2, N) = up.
// The MegaMoE w6 packer interleaves gate/up with granularity 8 instead, so a
// pair32 weight tensor must NOT be gate/up interleaved (see
// transform_weights_for_mega_moe(weight_layout="pair32")).

#include <type_traits>
#include "activation_device.cuh"
#include "decode_interleaved.cuh"
#include "params.h"

namespace deep_gemm::mega::hcu::decode_pair32 {

#if defined(__gfx938__)

using I8x8 = int8_t __attribute__((ext_vector_type(8)));
using I32x4 = int32_t __attribute__((ext_vector_type(4)));
using U32x4 = uint32_t __attribute__((ext_vector_type(4)));
using F32x4 = float __attribute__((ext_vector_type(4)));
using Bf16x8 = uint16_t __attribute__((ext_vector_type(8)));

constexpr int kStepK = 128;

union Fragment {
    I8x8 halves[2];
    I32x4 words;
};

struct WeightPacket {
    Fragment fragments[4];
};

using CompactFragment = uint32_t __attribute__((ext_vector_type(3)));
struct CompactWeightPacket {
    CompactFragment fragments[4];
};

// Undo the fourth word distributed across bits 6 and 7 of each byte.
__device__ __forceinline__ uint32_t expand_byte_selector(uint32_t code) {
    const uint32_t base = __builtin_amdgcn_perm(
        0xc6c2c180u, 0x46424100u, code & 0x07070707u);
    uint32_t result;
    asm("v_bfi_b32 %0, %1, %2, %3"
        : "=v"(result) : "s"(0x38383838u), "v"(code), "v"(base));
    return result;
}

__device__ __forceinline__ Fragment expand_interleaved_weight(CompactFragment packed) {
    Fragment result;
    uint32_t low, last;
    asm("v_bfi_b32 %0, %1, %2, %3"
        : "=v"(low) : "s"(0x0c0c0c0cu), "v"(packed[1] >> 4), "v"(packed[0] >> 6));
    asm("v_bfi_b32 %0, %1, %2, %3"
        : "=v"(last) : "s"(0x30303030u), "v"(packed[2] >> 2), "v"(low));
    result.words = I32x4{
        static_cast<int32_t>(expand_byte_selector(packed[0])),
        static_cast<int32_t>(expand_byte_selector(packed[1])),
        static_cast<int32_t>(expand_byte_selector(packed[2])),
        static_cast<int32_t>(expand_byte_selector(last))};
    return result;
}

__device__ __forceinline__ uint32_t expand_weight_word(uint32_t codes, uint32_t extra) {
    // The byte selector includes the sign. Bits 3, 4 and 5 travel verbatim.
    const uint32_t base = __builtin_amdgcn_perm(
        0xc6c2c180u, 0x46424100u, codes & 0x07070707u);
    uint32_t with_bit3, result;
    asm("v_bfi_b32 %0, %1, %2, %3"
        : "=v"(with_bit3) : "s"(0x08080808u), "v"(codes), "v"(base));
    asm("v_bfi_b32 %0, %1, %2, %3"
        : "=v"(result) : "s"(0x30303030u), "v"(extra), "v"(with_bit3));
    return result;
}

template <bool Interleaved>
__device__ __forceinline__ Fragment expand_weight(CompactFragment packed) {
    if constexpr (Interleaved) return expand_interleaved_weight(packed);
    Fragment result;
    result.words = I32x4{
        static_cast<int32_t>(expand_weight_word(packed[0], packed[2] << 4)),
        static_cast<int32_t>(expand_weight_word(packed[0] >> 4, packed[2] << 2)),
        static_cast<int32_t>(expand_weight_word(packed[1], packed[2])),
        static_cast<int32_t>(expand_weight_word(packed[1] >> 4, packed[2] >> 2))};
    return result;
}

__device__ __forceinline__ void wait_global() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void tile_barrier() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ U32x4 resource(const void* base, uint32_t bytes) {
    const uint64_t address = reinterpret_cast<uint64_t>(base);
    return U32x4{
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address))),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(address >> 32))),
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(bytes)), 0x00020000u};
}

// Async DMA of one 16-byte A panel into LDS with a bank-confusing layout.
// Waves whose 8-row group is entirely outside valid_rows issue nothing.
template <int K, int Rows>
__device__ __forceinline__ void stage_activation(
    int8_t* shared, const U32x4& input, int stage, int wave, int lane, int valid_rows) {
    if (wave * 8 >= valid_rows) return;
    asm volatile("" : "+s"(wave));
    const int row_group = lane >> 3;
    const int panel = ((lane & 7) ^ row_group) * 16;
    const int offset = (wave * 8 + row_group) * K + stage * kStepK + panel;
    constexpr int activation_bytes = Rows * kStepK;
    auto* lds = shared + (stage % 2) * activation_bytes + wave * 1024;
    __builtin_amdgcn_raw_buffer_load_lds(input,
        (__attribute__((address_space(3))) int*)lds, 16, offset, 0, 0, 0);
}

// One dwordx4 instruction per 1 KiB plane, with one packet per wave.
template <int N, bool Interleaved>
__device__ __forceinline__ void load_weights(
    WeightPacket& packet, const U32x4& weights, int stage, int n32, int lane, int expert, int experts) {
    if constexpr (Interleaved) {
        using Layout = InterleavedLayout<N, false>;
        const int first = __builtin_amdgcn_readfirstlane(Layout::first(experts, expert, stage, n32) * 16);
        #pragma unroll
        for (int f = 0; f < 4; ++f) {
            const int stripe = first + Layout::offset(f) * 16;
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                         : "=v"(packet.fragments[f].words)
                         : "v"(Layout::lane_offset(lane) * 16), "s"(weights), "s"(stripe) : "memory");
        }
        return;
    }
    constexpr int n32_bytes = 2 * 4 * 16 * 16;
    const int first = __builtin_amdgcn_readfirstlane((stage * 2 * (N / 32) + n32) * n32_bytes);
    const int lane_offset = lane * 16;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int stripe = first + half * (N / 32) * n32_bytes;
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0"
                     : "=v"(packet.fragments[half * 2].words)
                     : "v"(lane_offset), "s"(weights), "s"(stripe) : "memory");
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:1024"
                     : "=v"(packet.fragments[half * 2 + 1].words)
                     : "v"(lane_offset), "s"(weights), "s"(stripe) : "memory");
    }
}

template <int N, bool Interleaved>
__device__ __forceinline__ void load_weights(
    CompactWeightPacket& packet, const U32x4& weights, int stage, int n32, int lane, int expert, int experts) {
    if constexpr (Interleaved) {
        using Layout = InterleavedLayout<N, true>;
        const int first = __builtin_amdgcn_readfirstlane(Layout::first(experts, expert, stage, n32) * 16);
        U32x4 words[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int stripe = first + Layout::offset(i) * 16;
            asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen"
                         : "=v"(words[i]) : "v"(Layout::lane_offset(lane) * 16), "s"(weights), "s"(stripe) : "memory");
        }
        #pragma unroll
        for (int f = 0; f < 4; ++f)
            packet.fragments[f] = CompactFragment{words[0][f], words[1][f], words[2][f]};
        return;
    }
    constexpr int stripe_bytes = 2 * kWarpSize * 12;
    const int first = __builtin_amdgcn_readfirstlane(
        (stage * 2 * (N / 32) + n32) * stripe_bytes);
    const int lane_offset = lane * 12;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const int stripe = first + half * (N / 32) * stripe_bytes;
        asm volatile("buffer_load_dwordx3 %0, %1, %2, %3 offen offset:0"
                     : "=v"(packet.fragments[half * 2])
                     : "v"(lane_offset), "s"(weights), "s"(stripe) : "memory");
        asm volatile("buffer_load_dwordx3 %0, %1, %2, %3 offen offset:768"
                     : "=v"(packet.fragments[half * 2 + 1])
                     : "v"(lane_offset), "s"(weights), "s"(stripe) : "memory");
    }
}

template <int Offset>
__device__ __forceinline__ void read_activations(
    uint32_t first_address, uint32_t second_address, Fragment& first, Fragment& second) {
    asm volatile("ds_read_b128 %0, %2 offset:%c4\n\t"
                 "ds_read_b128 %1, %3 offset:%c4\n\t"
                 "s_waitcnt lgkmcnt(0)"
                 : "=&v"(first.words), "=&v"(second.words)
                 : "v"(first_address), "v"(second_address), "n"(Offset) : "memory");
}

template <bool Interleaved>
__device__ __forceinline__ void accumulate(
    F32x4 (&acc)[2], const Fragment& a, const WeightPacket& b, int half) {
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const auto& weight = b.fragments[half * 2 + pair];
        acc[pair] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
            a.halves[0], weight.halves[0], acc[pair], 0, 0);
        acc[pair] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
            a.halves[1], weight.halves[1], acc[pair], 0, 0);
    }
}

template <bool Interleaved>
__device__ __forceinline__ void accumulate(
    F32x4 (&acc)[2], const Fragment& a, const CompactWeightPacket& b, int half) {
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const auto weight = expand_weight<Interleaved>(b.fragments[half * 2 + pair]);
        acc[pair] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
            a.halves[0], weight.halves[0], acc[pair], 0, 0);
        acc[pair] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
            a.halves[1], weight.halves[1], acc[pair], 0, 0);
    }
}

template <bool Interleaved, int RowHalves>
__device__ __forceinline__ void accumulate_compact_rows(
    F32x4 (&acc)[RowHalves][2], const Fragment (&a)[RowHalves],
    const CompactWeightPacket& b, int half) {
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const auto weight = expand_weight<Interleaved>(b.fragments[half * 2 + pair]);
        #pragma unroll
        for (int row = 0; row < RowHalves; ++row)
            acc[row][pair] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                a[row].halves[0], weight.halves[0], acc[row][pair], 0, 0);
        #pragma unroll
        for (int row = 0; row < RowHalves; ++row)
            acc[row][pair] = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(
                a[row].halves[1], weight.halves[1], acc[row][pair], 0, 0);
    }
}

template <bool Interleaved>
__device__ __forceinline__ void accumulate(
    I32x4 (&acc)[2], const Fragment& a, const WeightPacket& b, int half) {
    // Pair32 uses the non-interleaved MMA layout, as in the standalone INT8 GEMM.
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const auto& weight = b.fragments[half * 2 + pair];
        acc[pair] = __builtin_hcu_mmac_i32_16x16x32_i8(a.halves[0], weight.halves[0], acc[pair]);
        acc[pair] = __builtin_hcu_mmac_i32_16x16x32_i8(a.halves[1], weight.halves[1], acc[pair]);
    }
}

__device__ __forceinline__ uint16_t bf16_bits(float value) {
    return __builtin_bit_cast(uint16_t, hip_bfloat16(value));
}

__device__ __forceinline__ float from_bf16(uint16_t value) {
    return __uint_as_float(static_cast<uint32_t>(value) << 16);
}

// Reference-style SwiGLU on bf16 bit patterns (matches the Step5 source).
__device__ __forceinline__ float swiglu_step5(
    float gate, float up, float limit, bool fast_math) {
    gate = static_cast<float>(hip_bfloat16(gate));
    up = static_cast<float>(hip_bfloat16(up));
    const float denominator = 1.0f + (fast_math ? __expf(-gate) : expf(-gate));
    const float silu = fast_math ? gate * __frcp_rn(denominator) : gate / denominator;
    return static_cast<float>(hip_bfloat16(fminf(silu, limit) * fminf(fmaxf(up, -limit), limit)));
}

extern "C" __device__ float decode_pair32_fast_div(float, float) __asm("llvm.amdgcn.fdiv.fast");
extern "C" __device__ float decode_pair32_exp2(float) __asm("llvm.exp2.f32");

// Step5 native bit-domain SwiGLU with a post-SiLU gate clamp.
__device__ __forceinline__ uint16_t native_swiglustep(uint16_t gate, uint16_t up, float clamp) {
    const float g = from_bf16(gate);
    const float u = from_bf16(up);
    const float denominator = 1.0f + decode_pair32_exp2((0.0f - g) * 0x1.715476p0f);
    const float silu = decode_pair32_fast_div(g, denominator);
    return bf16_bits(fminf(silu, clamp) * fminf(fmaxf(u, -clamp), clamp));
}

// Default: exactly the unified path's swiglu_nv semantics on bf16 operands.
// ClampAfterSiLU preserves the post-SiLU clamp with either fast_math setting.
template <bool ClampAfterSiLU>
__device__ __forceinline__ uint16_t decode_swiglu_bits(
    uint16_t gate, uint16_t up, float clamp, bool fast_math) {
    if constexpr (ClampAfterSiLU) {
        if (fast_math) return native_swiglustep(gate, up, clamp);
        return bf16_bits(swiglu_step5(from_bf16(gate), from_bf16(up), clamp, false));
    } else {
        return bf16_bits(swiglu_nv(from_bf16(gate), from_bf16(up), clamp, fast_math));
    }
}

// One workgroup tile of the decode phased kernel.  G1 writes BF16 activation
// columns to the full-row quantization handoff; G2 writes BF16 to the scratch
// tile that the packed scatter drains.
//   N, K          : problem extents (N = 2*intermediate for G1, hidden for G2)
//   Columns       : tile width in N
//   GateUp        : L1 (gate/up pairing) vs L2 (plain down projection)
//   ScaleStride   : stride (in floats) between consecutive rows of a_scale
template <int N, int K, int Columns, bool GateUp, bool PeerStore = false, int Waves = 16,
          bool WaveLocalA = false, bool SplitK = false, bool ClampAfterSiLU = false,
          int ScaleStride = 1, int Rows = 16, bool IsInt8 = false, bool Compact = false,
          bool Interleaved = false, bool PrivateA = false>
__device__ __forceinline__ void tile(
    const char* matrix_a, const float* a_scale, const char* matrix_b, const float* b_scale,
    int column_base, int valid_rows, hip_bfloat16* scratch, uint16_t* activation,
    hip_bfloat16* const* peer_rows, float clamp, bool fast_math, int expert = 0, int experts = 1) {
    static_assert(Columns == 128 || Columns == 256 || Columns == 512 || Columns == 1024);
    static_assert(Waves == 4 || Waves == 8 || Waves == 16);
    static_assert(Rows == 16 || Rows == 32 || Rows == 48);
    static_assert(Rows == 16 || !WaveLocalA, "32/48-row tile only supports staged LDS A");
    static_assert(Rows == 16 || !SplitK, "32/48-row tile does not support SplitK");
    static_assert(K % (2 * kStepK) == 0);
    static_assert(!SplitK || (GateUp && !WaveLocalA && Columns <= 512 && Waves == 8 &&
                              K % (4 * kStepK) == 0));
    constexpr int partitions = SplitK ? 2 : 1;
    constexpr int stages = K / (partitions * kStepK);
    constexpr int activation_bytes = Rows * kStepK;
    constexpr int row_halves = Rows / 16;
    constexpr int waves_per_partition = Waves / partitions;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWarpSize);
    const int lane = threadIdx.x % kWarpSize;
    const int partition = wave / waves_per_partition;
    const int local_wave = wave % waves_per_partition;
    const int first_stage = partition * stages;
    const int last_stage = first_stage + stages;
    constexpr int band_columns = waves_per_partition * 32;
    constexpr int bands = Columns > band_columns ? Columns / band_columns : 1;
    const bool math_wave = local_wave < Columns / 32;
    const int row = lane & 15;
    const int panel = lane >> 4;
    // Match the two gate/up pairs in each consecutive four-panel group.
    constexpr bool paired = Interleaved && Rows == 16 && GateUp && Waves == 8;
    const int raw_warp_col = 32 * (paired
        ? ((local_wave & 1) | ((local_wave & 2) << 1) | ((local_wave & 4) >> 1))
        : local_wave);
    auto weight_column = [&](int band) {
        const int col = band * band_columns + raw_warp_col;
        return GateUp ? column_base / 2 + col % (Columns / 2) +
            (col / (Columns / 2)) * (N / 2) : column_base + col;
    };

    // For one-band raw tiles both scales can be fetched while the K loop
    // streams the weight panels. Never read A scales for padding rows.
    constexpr bool prefetch_scales = Interleaved && !Compact && Rows == 16 && bands == 1;
    float activation_scale = 0;
    F32x4 channel_scale[2];
    if constexpr (prefetch_scales) {
        if (row < valid_rows) activation_scale = a_scale[row * ScaleStride];
        const float* col = b_scale + weight_column(0) + panel * 8;
        // Scale tensors may be contiguous slices with only float alignment.
        __builtin_memcpy(channel_scale, col, sizeof(channel_scale));
    }

    constexpr bool single_prefetch = Interleaved;
    auto* shared = reinterpret_cast<int8_t*>(scratch) + (PrivateA ? wave : partition) * 2 * activation_bytes;
    const auto lhs = resource(matrix_a, valid_rows * K);
    const auto rhs = resource(matrix_b, N * K / 4 * (Compact ? 3 : 4) * (Interleaved ? experts : 1));
    const uint32_t lds = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(shared));
    const uint32_t a_first = lds + row * kStepK + (panel ^ (row & 7)) * 16;
    const uint32_t a_second = lds + row * kStepK + ((panel + 4) ^ (row & 7)) * 16;
    const uint32_t a_first_hi = lds + (row + 16) * kStepK + (panel ^ (row & 7)) * 16;
    const uint32_t a_second_hi = lds + (row + 16) * kStepK + ((panel + 4) ^ (row & 7)) * 16;
    const uint32_t a_first_third = lds + (row + 32) * kStepK + (panel ^ (row & 7)) * 16;
    const uint32_t a_second_third = lds + (row + 32) * kStepK + ((panel + 4) ^ (row & 7)) * 16;
    using Accumulator = std::conditional_t<IsInt8, I32x4, F32x4>;
    Accumulator acc[bands][row_halves][2]{};
    std::conditional_t<Compact, CompactWeightPacket, WeightPacket> weights[2][bands];
    if constexpr (Interleaved && Rows == 16 && !PrivateA) {
        // Keep the next packet in flight across the CTA barrier. A third
        // slot lets the loader issue k+2 before using the current fragments.
        static_assert((Waves == 4 || Waves == 8) && !SplitK);
        constexpr int pending = Compact ? (GateUp ? 0 : 2) : 4;
        std::conditional_t<Compact, CompactWeightPacket, WeightPacket> queue[3][bands];
        auto issue = [&](auto tag, int s) {
            constexpr int id = decltype(tag)::value;
            if (local_wave * 8 < __builtin_amdgcn_readfirstlane(valid_rows)) {
                const int group = lane >> 3;
                const int pos = ((lane & 7) ^ group) * 16;
                const int offset = (local_wave * 8 + group) * K + s * kStepK + pos;
                __builtin_amdgcn_raw_buffer_load_lds(lhs,
                    (__attribute__((address_space(3))) int*)(lds + id * activation_bytes + local_wave * 1024),
                    16, offset, 0, 0, 0);
            }
            #pragma unroll
            for (int band = 0; band < bands; ++band)
                load_weights<N, true>(queue[id][band], rhs, s, weight_column(band) / 32, lane, expert, experts);
        };
        using Zero = std::integral_constant<int, 0>;
        using One = std::integral_constant<int, 1>;
        using Two = std::integral_constant<int, 2>;
        issue(Zero{}, 0);
        issue(One{}, 1);
        auto consume = [&](auto tag, int s) {
            constexpr int id = decltype(tag)::value;
            __builtin_amdgcn_sched_barrier(0);
            if (s + 1 < stages)
                asm volatile("s_waitcnt vmcnt(%c0)" :: "n"(pending) : "memory");
            else
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            tile_barrier();
            if (s + 2 < stages)
                issue(std::integral_constant<int, (id + 2) % 3>{}, s + 2);
            Fragment first, second;
            read_activations<id * activation_bytes>(a_first, a_second, first, second);
            #pragma unroll
            for (int band = 0; band < bands; ++band) {
                accumulate<true>(acc[band][0], first, queue[id][band], 0);
                accumulate<true>(acc[band][0], second, queue[id][band], 1);
            }
        };
        #pragma unroll 1
        for (int s = 0; s < stages; s += 3) {
            consume(Zero{}, s);
            if (s + 1 < stages) consume(One{}, s + 1);
            if (s + 2 < stages) consume(Two{}, s + 2);
        }
        tile_barrier();
    } else if constexpr (WaveLocalA) {
        if (math_wave) {
            Fragment a[2][2];
            auto load_operands = [&](auto slot_tag, int stage) {
                constexpr int slot = decltype(slot_tag)::value;
                const auto* ptr = matrix_a + row * K + stage * kStepK + panel * 16;
                if (row < valid_rows) {
                    a[slot][0].words = *reinterpret_cast<const I32x4*>(ptr);
                    a[slot][1].words = *reinterpret_cast<const I32x4*>(ptr + 64);
                } else {
                    a[slot][0].words = I32x4{};
                    a[slot][1].words = I32x4{};
                }
                #pragma unroll
                for (int band = 0; band < bands; ++band)
                    load_weights<N, Interleaved>(weights[slot][band], rhs, stage, weight_column(band) / 32, lane, expert, experts);
            };
            load_operands(std::integral_constant<int, 0>{}, 0);
            wait_global();
            auto execute = [&](auto slot_tag, int stage) {
                constexpr int slot = decltype(slot_tag)::value;
                if (stage + 1 < stages)
                    load_operands(std::integral_constant<int, 1 - slot>{}, stage + 1);
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int band = 0; band < bands; ++band) {
                    accumulate<Interleaved>(acc[band][0], a[slot][0], weights[slot][band], 0);
                    accumulate<Interleaved>(acc[band][0], a[slot][1], weights[slot][band], 1);
                }
                wait_global();
            };
            #pragma unroll 1
            for (int stage = 0; stage < stages; stage += 2) {
                execute(std::integral_constant<int, 0>{}, stage);
                execute(std::integral_constant<int, 1>{}, stage + 1);
            }
        }
    } else {
        auto stage_a = [&](int stage) {
            if constexpr (PrivateA) {
                static_assert(Rows == 16 && Waves == 4);
                stage_activation<K, Rows>(shared, lhs, stage, 0, lane, valid_rows);
                stage_activation<K, Rows>(shared, lhs, stage, 1, lane, valid_rows);
            } else {
                stage_activation<K, Rows>(shared, lhs, stage, local_wave, lane, valid_rows);
            }
        };
        auto stage_b = [&](auto slot_tag, int stage) {
            constexpr int slot = decltype(slot_tag)::value;
            #pragma unroll
            for (int band = 0; band < bands; ++band)
                load_weights<N, Interleaved>(weights[slot][band], rhs, stage,
                                             weight_column(band) / 32, lane, expert, experts);
        };
        stage_a(first_stage);
        if (math_wave) {
            stage_b(std::integral_constant<int, 0>{}, first_stage);
            if constexpr (!single_prefetch)
                stage_b(std::integral_constant<int, 1>{}, first_stage + 1);
        }
        wait_global();
        if constexpr (!PrivateA) tile_barrier();

        auto execute_stage = [&](auto slot_tag, int stage) {
            constexpr int slot = decltype(slot_tag)::value;
            if (stage + 1 < last_stage) {
                stage_a(stage + 1);
                if (single_prefetch && math_wave)
                    stage_b(std::integral_constant<int, 1 - slot>{}, stage + 1);
            }
            if (math_wave) {
                Fragment first[row_halves], second[row_halves];
                read_activations<slot * activation_bytes>(a_first, a_second, first[0], second[0]);
                if constexpr (row_halves >= 2)
                    read_activations<slot * activation_bytes>(a_first_hi, a_second_hi, first[1], second[1]);
                if constexpr (row_halves == 3)
                    read_activations<slot * activation_bytes>(a_first_third, a_second_third, first[2], second[2]);
                if constexpr (Compact && row_halves > 1) {
                    #pragma unroll
                    for (int band = 0; band < bands; ++band) {
                        accumulate_compact_rows<Interleaved>(acc[band], first, weights[slot][band], 0);
                        accumulate_compact_rows<Interleaved>(acc[band], second, weights[slot][band], 1);
                    }
                } else {
                    #pragma unroll
                    for (int rh = 0; rh < row_halves; ++rh) {
                        #pragma unroll
                        for (int band = 0; band < bands; ++band)
                            accumulate<Interleaved>(acc[band][rh], first[rh], weights[slot][band], 0);
                        #pragma unroll
                        for (int band = 0; band < bands; ++band)
                            accumulate<Interleaved>(acc[band][rh], second[rh], weights[slot][band], 1);
                    }
                }
            }
            wait_global();
            if (!single_prefetch && math_wave && stage + 2 < last_stage)
                stage_b(slot_tag, stage + 2);
            if constexpr (!PrivateA) tile_barrier();
        };
        #pragma unroll 1
        for (int stage = first_stage; stage < last_stage; stage += 2) {
            execute_stage(std::integral_constant<int, 0>{}, stage);
            execute_stage(std::integral_constant<int, 1>{}, stage + 1);
        }
    }

    if constexpr (PrivateA) tile_barrier();
    const bool valid = math_wave && row < valid_rows;
    if constexpr (SplitK) {
        // Both partitions are done with activation LDS at the last tile
        // barrier. Reuse scratch for the other partition's partials.
        auto* partial = reinterpret_cast<Accumulator*>(scratch)
            + (local_wave * kWarpSize + lane) * bands * 2;
        if (partition == 1 && valid) {
            #pragma unroll
            for (int band = 0; band < bands; ++band) {
                partial[band * 2] = acc[band][0][0];
                partial[band * 2 + 1] = acc[band][0][1];
            }
        }
        __syncthreads();
        if (partition != 0) return;
        if (valid) {
            #pragma unroll
            for (int band = 0; band < bands; ++band) {
                acc[band][0][0] += partial[band * 2];
                acc[band][0][1] += partial[band * 2 + 1];
            }
        }
    }
    auto epilogue = [&](int band, int rh) {
        Bf16x8 result{};
        if constexpr (prefetch_scales) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                // Match the original (acc * activation scale) * weight scale
                // rounding order, including when built with fast-math.
                float scaled;
                asm("v_mul_f32 %0, %1, %2" : "=v"(scaled)
                    : "v"(activation_scale), "v"(acc[band][rh][c % 2][c / 2]));
                result[c] = bf16_bits(scaled * channel_scale[c / 4][c % 4]);
            }
            return result;
        }
        const float scale = a_scale[(row + rh * 16) * ScaleStride];
        const float* ws = b_scale + weight_column(band) + panel * 8;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            result[2 * c] = bf16_bits(static_cast<float>(acc[band][rh][0][c]) * scale * ws[2 * c]);
            result[2 * c + 1] = bf16_bits(static_cast<float>(acc[band][rh][1][c]) * scale * ws[2 * c + 1]);
        }
        return result;
    };
    auto* out = reinterpret_cast<uint16_t*>(scratch);
    auto valid_row = [&](int rh) {
        return math_wave && row + rh * 16 < valid_rows;
    };
    auto write_activation = [&](int rh, int col, const Bf16x8& gate, const Bf16x8& up) {
        Bf16x8 values;
        #pragma unroll
        for (int c = 0; c < 8; ++c)
            values[c] = decode_swiglu_bits<ClampAfterSiLU>(gate[c], up[c], clamp, fast_math);
        const int output_row = row + rh * 16;
        *reinterpret_cast<Bf16x8*>(activation + output_row * (N / 2) + column_base / 2 + col) = values;
    };
    if constexpr (GateUp && Columns >= 2 * band_columns) {
        #pragma unroll
        for (int rh = 0; rh < row_halves; ++rh) {
            if (valid_row(rh)) {
                #pragma unroll
                for (int band = 0; band < bands / 2; ++band) {
                    write_activation(rh, band * band_columns + raw_warp_col + panel * 8,
                                     epilogue(band, rh), epilogue(band + bands / 2, rh));
                }
            }
        }
    } else if constexpr (GateUp) {
        constexpr int half = Columns / 2;
        Bf16x8 gate[row_halves][bands]{};
        #pragma unroll
        for (int rh = 0; rh < row_halves; ++rh) {
            const int output_row = row + rh * 16;
            #pragma unroll
            for (int band = 0; band < bands; ++band) {
                const int col = band * band_columns + raw_warp_col + panel * 8;
                if (valid_row(rh)) {
                    const auto result = epilogue(band, rh);
                    if (col < half)
                        gate[rh][band] = result;
                    else
                        *reinterpret_cast<Bf16x8*>(out + output_row * half + col - half) = result;
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (int rh = 0; rh < row_halves; ++rh) {
            const int output_row = row + rh * 16;
            #pragma unroll
            for (int band = 0; band < bands; ++band) {
                const int col = band * band_columns + raw_warp_col + panel * 8;
                if (valid_row(rh) && col < half) {
                    const auto up = *reinterpret_cast<const Bf16x8*>(out + output_row * half + col);
                    write_activation(rh, col, gate[rh][band], up);
                }
            }
        }
    } else {
        #pragma unroll
        for (int rh = 0; rh < row_halves; ++rh) {
            if (!valid_row(rh)) continue;
            const int output_row = row + rh * 16;
            auto* target = PeerStore ? reinterpret_cast<uint16_t*>(peer_rows[output_row]) + column_base
                                     : out + output_row * Columns;
            #pragma unroll
            for (int band = 0; band < bands; ++band) {
                *reinterpret_cast<Bf16x8*>(target + band * band_columns + raw_warp_col + panel * 8)
                    = epilogue(band, rh);
            }
        }
    }
}

#endif // defined(__gfx938__)

} // namespace deep_gemm::mega::hcu::decode_pair32
