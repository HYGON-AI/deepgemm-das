// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "paged_sparse_mqa_fp8_impl.hpp"

namespace deepgemm {
struct SparseMqaFp8 {
    using Fragment = SparseMqaInt2;
    using Raw = Fragment;
    static constexpr int Steps = 4;
    __device__ static int lo(unsigned sf) { return min(min(sf & 255, (sf >> 8) & 255), min((sf >> 16) & 255, sf >> 24)); }

    __device__ static int hi(unsigned sf) { return max(max(sf & 255, (sf >> 8) & 255), max((sf >> 16) & 255, sf >> 24)); }

    __device__ static int pivot(unsigned sf) { return min(hi(sf), lo(sf) + 5); }

    __device__ static bool normal(unsigned sf) { return lo(sf) >= 96 && hi(sf) <= 160 && hi(sf) - lo(sf) <= 11; }

    template <bool FP4>
    __device__ static Fragment convert(SparseMqaUint4 lo, SparseMqaUint4, int s, unsigned sf, int pivot) {
        static_assert(FP4, "rescaling only applies to MXFP4");
        const int gl = (threadIdx.x & 63) >> 4;
        return sparse_mqa_rescale_fp4_to_fp8(lo[s], pivot - int((sf >> (gl * 8)) & 255));
    }

    template <bool FP4>
    __device__ static Raw raw(const uint8_t* p, int g) {
        return sparse_mqa_fp8_fragment<FP4>(p, g * 32 + ((threadIdx.x & 63) >> 4) * 8);
    }

    __device__ static SparseMqaFloat4 mma(Fragment k, Fragment q, SparseMqaFloat4 c) {
        return __builtin_hcu_mmac_f32_16x16x32_fp8_fp8_lit_lts(k, q, c, false, false);
    }

    __device__ static SparseMqaFloat4 raw_mma(Raw k, Raw q) { return sparse_mqa_fp8_mmac(k, q); }

    // Apply the same bounded FP32 weight folding as paged MXFP4.
    // Exceptional weights use the complete group arithmetic with original w.
    __device__ static bool normal_weight(float w) {
        const float magnitude = fabsf(w);
        return magnitude == 0.f || (magnitude >= 0x1p-48f && magnitude <= 0x1p48f);
    }

    __device__ static float prepare_weight(float w, int q) { return ldexpf(w, q - 127); }

    __device__ static float restore(float v, int, int) { return v; }

    __device__ static float finish(float value, int k) { return ldexpf(value, k - 127); }
};

void launch_paged_sparse_mqa_fp8(PagedSparseMqaAddressArgs args, bool fp4, int device, hipStream_t stream) {
    if (fp4) {
        if (args.base.heads <= 16) {
            launch_sparse_mqa<SparseMqaFp8, true, 1>(args, device, stream);
        } else {
            launch_sparse_mqa<SparseMqaFp8, true, 2>(args, device, stream);
        }
    } else {
        if (args.base.heads <= 16) {
            launch_sparse_mqa<SparseMqaFp8, false, 1, true>(args, device, stream);
        } else {
            launch_sparse_mqa<SparseMqaFp8, false, 2, true>(args, device, stream);
        }
    }
}
} // namespace deepgemm
