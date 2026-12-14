// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// KA-WFP4A8-DECODE: fp4 E2M1 packed weight -> fp8 E4M3 MMA operand.
//
// Numeric contract follows moe_c's WFP4A8 channelwise path:
//   code 0..7  -> 0, 0.5, 1, 1.5, 2, 3, 4, 6   (e2m1 magnitudes)
//   code 8..15 -> the same values with the sign bit set (-0 is 0x80)
// Every magnitude is exactly representable in e4m3, so the fp4 -> fp8 decode is
// lossless and no compensation term is needed. The per-output-channel fp32
// weight scale is applied in the epilogue only (no /16, no e8m0).
//
// Nibble order is the MegaMoE HIPC N32 packing contract, unchanged from W4A8:
//   byte j of a dword: high nibble = k[8g + j], low nibble = k[8g + 4 + j]
// so the high nibbles of the four bytes are MMA operand bytes 0..3 (k 0..3 of
// the group) and the low nibbles are operand bytes 4..7 (k 4..7).

#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace deep_gemm::mega::wfp4a8 {

template <typename T, int N>
using vec = __attribute__((__vector_size__(N * sizeof(T)))) T;

using intx4 = vec<int, 4>;
using vec4_uint = vec<uint32_t, 4>;

// Accumulator of the fp8 MMA: fp32 (4 floats per lane per 16x16 tile).
using wfp4a8_acc_t = vec<float, 4>;

// Preloaded register constants for zero-LDS v_perm_b32 fp4 -> fp8 decode.
// Keeping lut0 in 1 VGPR and lut1 + bitmasks in SGPRs respects VOP3's
// single-SGPR constant-bus limit while costing only 1 VGPR across the K-loop.
struct Wfp4a8PermConsts {
    uint32_t lut0_v;  // VGPR: {0x00, 0x30, 0x38, 0x3c} -> codes 0..3
    uint32_t lut1_s;  // SGPR: {0x40, 0x44, 0x48, 0x4c} -> codes 4..7
    uint32_t m70_s;   // SGPR: 0x70707070u (high-nibble magnitude mask)
    uint32_t m07_s;   // SGPR: 0x07070707u (low-nibble magnitude mask)
    uint32_t m80_s;   // SGPR: 0x80808080u (byte sign-bit mask)
};

__device__ __forceinline__ Wfp4a8PermConsts wfp4a8_make_perm_consts() {
    Wfp4a8PermConsts c;
#if defined(__gfx938__) || defined(__gfx936__)
    asm("v_mov_b32 %0, 0x3c383000" : "=v"(c.lut0_v));
    asm("s_mov_b32 %0, 0x4c484440" : "=s"(c.lut1_s));
    asm("s_mov_b32 %0, 0x70707070" : "=s"(c.m70_s));
    asm("s_mov_b32 %0, 0x07070707" : "=s"(c.m07_s));
    asm("s_mov_b32 %0, 0x80808080" : "=s"(c.m80_s));
#else
    c.lut0_v = 0x3c383000u;
    c.lut1_s = 0x4c484440u;
    c.m70_s = 0x70707070u;
    c.m07_s = 0x07070707u;
    c.m80_s = 0x80808080u;
#endif
    return c;
}

// Zero-LDS paired decode of two packed dwords (16 fp4 E2M1 codes -> 2 x 8B
// fp8 E4M3 MMA operands) in 14 VALU instructions (7 VALU / dword):
//   - v_and_b32(0x70707070) + v_lshrrev_b64(4): low nibbles of m1 are 0, so
//     the 64-bit right shift has zero cross-dword contamination.
//   - v_lshlrev_b64(4) + v_bfi_b32(0x80808080): bits shifted from p0 into
//     p1[3:0] are masked off by 0x80808080, so zero cross-dword contamination.
//   - v_perm_b32 maps 3-bit magnitude 0..7 -> exact e4m3 byte (bit 7 == 0),
//     and v_bfi_b32 merges the sign bit in one instruction.
__device__ __forceinline__ void wfp4a8_decode_fp4_pair(
    uint32_t p0,
    uint32_t p1,
    const Wfp4a8PermConsts& c,
    uint32_t& first0,
    uint32_t& second0,
    uint32_t& first1,
    uint32_t& second1) {
#if defined(__gfx938__) || defined(__gfx936__)
    uint32_t m0, m1;
    asm("v_and_b32 %0, %2, %1" : "=v"(m0) : "v"(p0), "s"(c.m70_s));
    asm("v_and_b32 %0, %2, %1" : "=v"(m1) : "v"(p1), "s"(c.m70_s));
    const uint64_t m_pair = (static_cast<uint64_t>(m1) << 32) | static_cast<uint64_t>(m0);
    uint64_t sel_hi_pair;
    asm("v_lshrrev_b64 %0, 4, %1" : "=v"(sel_hi_pair) : "v"(m_pair));
    const uint32_t sel_hi0 = static_cast<uint32_t>(sel_hi_pair);
    const uint32_t sel_hi1 = static_cast<uint32_t>(sel_hi_pair >> 32);
    uint32_t mag_hi0, mag_hi1;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(mag_hi0) : "s"(c.lut1_s), "v"(c.lut0_v), "v"(sel_hi0));
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(mag_hi1) : "s"(c.lut1_s), "v"(c.lut0_v), "v"(sel_hi1));
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(first0) : "s"(c.m80_s), "v"(p0), "v"(mag_hi0));
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(first1) : "s"(c.m80_s), "v"(p1), "v"(mag_hi1));

    uint32_t sel_lo0, sel_lo1;
    asm("v_and_b32 %0, %2, %1" : "=v"(sel_lo0) : "v"(p0), "s"(c.m07_s));
    asm("v_and_b32 %0, %2, %1" : "=v"(sel_lo1) : "v"(p1), "s"(c.m07_s));
    uint32_t mag_lo0, mag_lo1;
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(mag_lo0) : "s"(c.lut1_s), "v"(c.lut0_v), "v"(sel_lo0));
    asm("v_perm_b32 %0, %1, %2, %3" : "=v"(mag_lo1) : "s"(c.lut1_s), "v"(c.lut0_v), "v"(sel_lo1));
    const uint64_t p_pair = (static_cast<uint64_t>(p1) << 32) | static_cast<uint64_t>(p0);
    uint64_t s_pair;
    asm("v_lshlrev_b64 %0, 4, %1" : "=v"(s_pair) : "v"(p_pair));
    const uint32_t s0 = static_cast<uint32_t>(s_pair);
    const uint32_t s1 = static_cast<uint32_t>(s_pair >> 32);
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(second0) : "s"(c.m80_s), "v"(s0), "v"(mag_lo0));
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(second1) : "s"(c.m80_s), "v"(s1), "v"(mag_lo1));
#else
    (void)p0; (void)p1; (void)c;
    first0 = second0 = first1 = second1 = 0u;
#endif
}

// Packed fp32 multiply: 2 fp32 muls in 1 VALU instruction.
__device__ __forceinline__ float2 wfp4a8_pk_mul_f32(float2 a, float2 b) {
#if defined(__gfx938__) || defined(__gfx936__)
    asm("v_pk_mul_f32 %0, %0, %1" : "+v"(a) : "v"(b));
    return a;
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}

__device__ __forceinline__ uint32_t wfp4a8_f32_to_bf16_rne_bits(float f) {
    union {
        uint32_t u;
        float f;
    } v;
    v.f = f;
    return (v.u + 0x7fffu + ((v.u >> 16) & 1u)) >> 16;
}

// Hardware packed 2x fp32 -> 2x bf16 on gfx938 (no sched_barrier walls),
// exact RNE bit fallback on gfx936 and other targets.
__device__ __forceinline__ uint32_t wfp4a8_cvt_pk_bf16_f32(float a, float b) {
#if defined(__gfx938__)
    uint32_t out;
    asm("v_cvt_pk_bf16_f32 %0, %1, %2" : "=v"(out) : "v"(a), "v"(b));
    return out;
#else
    return wfp4a8_f32_to_bf16_rne_bits(a) |
           (wfp4a8_f32_to_bf16_rne_bits(b) << 16);
#endif
}

// Optional streaming write-through 16B store (slc).
__device__ __forceinline__ void wfp4a8_store_dwordx4_slc(
    void* base_ptr, uint32_t byte_offset, vec<uint32_t, 4> val) {
#if defined(__gfx938__) || defined(__gfx936__)
    const uint64_t addr = reinterpret_cast<uint64_t>(base_ptr);
    vec4_uint rsrc;
    rsrc[0] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr));
    rsrc[1] = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(addr >> 32)) + 0x00800000u;
    rsrc[2] = 0x80000000u;
    rsrc[3] = 0x00020000u;
    asm volatile("buffer_store_dwordx4 %0, %1, %2, 0 offen slc\n"
                 :
                 : "v"(val), "v"(byte_offset), "s"(rsrc)
                 : "memory");
#else
    *reinterpret_cast<vec<uint32_t, 4>*>(static_cast<char*>(base_ptr) + byte_offset) = val;
#endif
}

// The MMAC operands use the same 8-byte-per-lane layout as INT8 16x16x32.
// lit/lts select the accumulator layout. The opcode selects the B format.
constexpr uint32_t kWfp4a8Bf8Mask = 0x8e8e8e8eu;
constexpr float kWfp4a8Bf8Restore = 0x1p14f;

template <class Element, bool kBf8Weights = false>
__device__ __forceinline__ vec<float, 4> mmac_fp8(
    const vec<Element, 8>& v1,
    const vec<Element, 8>& v2,
    vec<float, 4>& v3) {
#if defined(__gfx936__) || defined(__gfx928__) || defined(__gfx92a__) || \
    defined(__gfx938__)
#if defined(__gfx938__)
    if constexpr (kBf8Weights)
        return __builtin_hcu_mmac_f32_16x16x32_fp8_bf8_lit_lts(v1, v2, v3, 0, 0);
#endif
    v3 = __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(v1, v2, v3, 0, 0);
#endif
    return v3;
}

// fp32 -> e4m3 byte, matching MegaMoE's production fp8 activation path.
__device__ __forceinline__ float wfp4a8_clip_fp8(float x) {
    return fminf(448.0f, fmaxf(-448.0f, x));
}

__device__ __forceinline__ uint32_t wfp4a8_pack4_fp8(
    float x0, float x1, float x2, float x3) {
#if defined(__gfx938__) || defined(__gfx936__) || defined(__gfx94__) || \
    defined(__gfx12__)
    uint32_t packed = 0;
    packed = __builtin_hcu_cvt_pk_fp8_f32(
        wfp4a8_clip_fp8(x0), wfp4a8_clip_fp8(x1), packed, false);
    packed = __builtin_hcu_cvt_pk_fp8_f32(
        wfp4a8_clip_fp8(x2), wfp4a8_clip_fp8(x3), packed, true);
    return packed;
#else
    auto cvt = [](float v) -> uint32_t {
        v = wfp4a8_clip_fp8(v);
        const uint32_t bits = __float_as_uint(v);
        return static_cast<uint32_t>(static_cast<uint8_t>(bits >> 24));
    };
    return cvt(x0) | (cvt(x1) << 8) | (cvt(x2) << 16) | (cvt(x3) << 24);
#endif
}

}  // namespace deep_gemm::mega::wfp4a8
