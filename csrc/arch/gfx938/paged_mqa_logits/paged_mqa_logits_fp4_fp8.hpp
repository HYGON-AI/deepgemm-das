// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include "paged_mqa_logits/paged_mqa_logits_fp4_impl.hpp"

namespace deepgemm {
using PagedFp4Bf8x8 = int __attribute__((ext_vector_type(2)));
struct PagedFp4Bf8 {
    using Fragment = PagedFp4Bf8x8;
    static constexpr int Steps = 4;
    static constexpr int ConvertSteps = 1;
    // E2M1 mantissas fit E5M2 exactly. The common interval keeps every
    // nonzero input normal without rescaling the weights or the output.
    __device__ static bool normal(unsigned x) {
        return PagedFp4Fp16::normal(x);
    }

    __device__ static Fragment convert(PagedFp4Uint4 bits, int step, int e) {
        const unsigned delta = unsigned(e - 127);
        const unsigned word = bits[step];
        const unsigned hi = 0x46444240u + delta * 0x04040404u;
        const unsigned lo = 0x3e3c3800u + delta * 0x04040400u;
        const unsigned even = __builtin_amdgcn_perm(hi, lo, word & 0x07070707u) | ((word & 0x08080808u) << 4);
        const unsigned odd = __builtin_amdgcn_perm(hi, lo, (word >> 4) & 0x07070707u) | (word & 0x80808080u);
        return {int(__builtin_amdgcn_perm(odd, even, 0x05010400u)), int(__builtin_amdgcn_perm(odd, even, 0x07030602u))};
    }

    __device__ static void convert_block(PagedFp4Uint4 bits, int step, int exp, Fragment* out) {
        out[0] = convert(bits, step, exp);
    }

    __device__ static PagedFp4Float4 mma(Fragment k, Fragment q, PagedFp4Float4 c) {
        return __builtin_hcu_mmac_f32_16x16x32_bf8_bf8_lit_lts(k, q, c, false, false);
    }
};
} // namespace deepgemm
