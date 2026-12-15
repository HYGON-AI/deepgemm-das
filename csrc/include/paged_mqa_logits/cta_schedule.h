// SPDX-License-Identifier: MIT

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include <algorithm>
#include <cstring>
#include <hip/hip_runtime.h>
#include <c10/util/Exception.h>

namespace deepgemm {

enum class PagedMqaCtaKind {
    dense_b16, dense_fp8_kv, dense_int8, dense_fp8,
    tiled_b16, tiled_fp8_cast, tiled_fp8_cast_unaligned, tiled_int8, tiled_fp8, tiled_fp8_mls,
    dense_fp4, sparse_fp4, sparse_fp8,
};

// Budgets are per physical CU. Heads and queries identify the already
// selected compute specialization. A budget may queue more CTAs than can
// reside at once when shorter work ranges improve load balance.
inline constexpr int paged_mqa_ctas_per_cu(PagedMqaCtaKind kind, bool gfx938, int heads, int queries) {
    switch (kind) {
    case PagedMqaCtaKind::dense_b16:
    case PagedMqaCtaKind::dense_int8:
    case PagedMqaCtaKind::tiled_int8:
        return 4;
    case PagedMqaCtaKind::dense_fp8_kv:
        return heads == 64 ? 4 : 8;
    case PagedMqaCtaKind::dense_fp8:
        return 7;
    case PagedMqaCtaKind::tiled_b16:
        return heads <= 16 ? (gfx938 ? 6 : 7) : heads == 32 ? 5 : 6;
    case PagedMqaCtaKind::tiled_fp8_cast:
        return heads == 32 ? 6 : 8;
    case PagedMqaCtaKind::tiled_fp8_cast_unaligned:
        return 7;
    case PagedMqaCtaKind::tiled_fp8:
        return heads == 64 || (heads == 32 && queries == 4) ? 4 : 8;
    case PagedMqaCtaKind::tiled_fp8_mls:
        if (((heads + 15) / 16) * queries > 4) {
            return 4;
        }
        return queries == 4 ? 8 : 6;
    case PagedMqaCtaKind::dense_fp4:
    case PagedMqaCtaKind::sparse_fp4:
    case PagedMqaCtaKind::sparse_fp8:
        return 8;
    }
    return 4;
}

inline int paged_mqa_cta_count(PagedMqaCtaKind kind, int device, int heads = 0, int queries = 0) {
    struct Device {
        int id = -1;
        int cus = 0;
        bool gfx938 = false;
    };
    static thread_local Device cached;
    if (cached.id != device) {
        hipDeviceProp_t props{};
        TORCH_CHECK(hipGetDeviceProperties(&props, device) == hipSuccess && props.multiProcessorCount > 0,
                    "paged MQA: cannot query device properties for the CTA budget");
        cached = {device, props.multiProcessorCount, std::strncmp(props.gcnArchName, "gfx938", 6) == 0};
    }
    return cached.cus * paged_mqa_ctas_per_cu(kind, cached.gfx938, heads, queries);
}

inline dim3 paged_mqa_persistent_grid(dim3 full, PagedMqaCtaKind kind, int device,
                                      int heads = 0, int queries = 0) {
    // Tensor shapes bound the available work even when the actual lengths
    // and mappings change during graph replay.
    return dim3(std::min(uint64_t(full.x) * full.y, uint64_t(paged_mqa_cta_count(kind, device, heads, queries))));
}

} // namespace deepgemm
