// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "paged_mqa_logits/paged_sparse_mqa_impl.hpp"

namespace deepgemm {
using SparseMqaInt2 = int __attribute__((ext_vector_type(2)));

// gfx938 uses the same E4M3FN encoding as the public MXFP8 payload. E2M1
// values also embed exactly in E4M3FN, without applying their UE8M0 scales.
template <bool FP4> __device__ __forceinline__ SparseMqaInt2 sparse_mqa_fp8_fragment(const uint8_t* p, int d) {
    SparseMqaInt2 result;
    if constexpr (!FP4) {
        __builtin_memcpy(&result, p + d, 8);
    } else {
        unsigned bits;
        __builtin_memcpy(&bits, p + d / 2, 4);
        const unsigned even =
            __builtin_amdgcn_perm(0x4c484440u, 0x3c383000u, bits & 0x07070707u) | ((bits & 0x08080808u) << 4);
        const unsigned odd =
            __builtin_amdgcn_perm(0x4c484440u, 0x3c383000u, (bits >> 4) & 0x07070707u) | (bits & 0x80808080u);
        result = {int(__builtin_amdgcn_perm(odd, even, 0x05010400u)),
                  int(__builtin_amdgcn_perm(odd, even, 0x07030602u))};
    }
    return result;
}

__device__ __forceinline__ SparseMqaFloat4 sparse_mqa_fp8_mmac(SparseMqaInt2 k, SparseMqaInt2 q) {
    return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(k, q, SparseMqaFloat4{0, 0, 0, 0}, false, false);
}

// E2M1 magnitudes [0,.5,1,1.5,2,3,4,6] remain exactly representable in
// E4M3FN for delta in [-6,5]. The pivot guard is based on tensor contents.
__device__ __forceinline__ SparseMqaInt2 sparse_mqa_rescale_fp4_to_fp8(unsigned bits, int delta) {
    const unsigned hi = 0x4c484440u - unsigned(delta) * 0x08080808u;
    const unsigned lo = 0x3c383000u - unsigned(delta) * 0x08080800u;
    const unsigned even = __builtin_amdgcn_perm(hi, lo, bits & 0x07070707u) | ((bits & 0x08080808u) << 4);
    const unsigned odd = __builtin_amdgcn_perm(hi, lo, (bits >> 4) & 0x07070707u) | (bits & 0x80808080u);
    return {int(__builtin_amdgcn_perm(odd, even, 0x05010400u)), int(__builtin_amdgcn_perm(odd, even, 0x07030602u))};
}
} // namespace deepgemm
