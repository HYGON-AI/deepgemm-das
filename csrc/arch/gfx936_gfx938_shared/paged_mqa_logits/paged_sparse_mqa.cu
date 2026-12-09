// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "paged_mqa_logits/cta_schedule.h"
#include "paged_mqa_logits/paged_sparse_mqa_impl.hpp"

namespace deepgemm {

void launch_paged_sparse_mqa_metadata(const PagedSparseMqaMapping& mapping, int64_t* metadata, hipStream_t stream) {
    paged_sparse_mqa_metadata_kernel<kPagedSparseMqaReuseTiles>
        <<<mapping.rows, kPagedSparseMqaThreads, 0, stream>>>(mapping, metadata);
}

template <bool FP4, int HeadTiles>
static void launch_paged_sparse_mqa_bf16_typed(PagedSparseMqaAddressArgs args, int device, hipStream_t stream) {
    const auto& a = args.base;
    const int chunks_per_row = (a.tiles_per_row + kPagedSparseMqaReuseTiles - 1) / kPagedSparseMqaReuseTiles;
    const dim3 grid(uint64_t(a.mapping.rows) * chunks_per_row);
    const auto kernel = paged_sparse_mqa_bf16_kernel<FP4, HeadTiles>;
    const auto resident_grid = paged_mqa_persistent_grid<1>(grid, kernel, kPagedSparseMqaThreads, 0, device, false);
    paged_sparse_mqa_bf16_kernel<FP4, HeadTiles><<<resident_grid, kPagedSparseMqaThreads, 0, stream>>>(args);
}

void launch_paged_sparse_mqa_bf16(PagedSparseMqaAddressArgs args, bool fp4, int device, hipStream_t stream) {
    const bool single_head_tile = args.base.heads <= 16;
    if (fp4 && single_head_tile) {
        launch_paged_sparse_mqa_bf16_typed<true, 1>(args, device, stream);
    } else if (fp4) {
        launch_paged_sparse_mqa_bf16_typed<true, 2>(args, device, stream);
    } else if (single_head_tile) {
        launch_paged_sparse_mqa_bf16_typed<false, 1>(args, device, stream);
    } else {
        launch_paged_sparse_mqa_bf16_typed<false, 2>(args, device, stream);
    }
}

} // namespace deepgemm
