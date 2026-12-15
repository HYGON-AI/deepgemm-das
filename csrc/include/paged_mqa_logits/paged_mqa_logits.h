// SPDX-License-Identifier: MIT

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>
#include <torch/extension.h>
#include <climits>
#include <optional>

#include "paged_mqa_logits/persistent_work.cuh"

namespace deepgemm {

inline PagedMqaContext paged_mqa_context(const torch::Tensor& lengths, int width) {
    return {lengths.data_ptr<int>(), lengths.dim() == 2 ? int(lengths.size(1)) : 0, width};
}

struct PagedMqaWorkArgs {
    const uint8_t *q, *kv;
    const float* weights;
    const int* table;
    const int64_t* prefix;
    float* logits;
    PagedMqaContext context;
    int64_t kv_stride, table_stride;
    int batch, next_n, page, page_shift, table_cols;
    bool four_query_plan;
};

inline int64_t paged_mqa_plan_size(int batch, int next_n) {
    const int64_t pair_plane = int64_t(batch) * ((next_n + 1) / 2) + 1;
    const int64_t quad_plane = next_n > 2 ? int64_t(batch) * ((next_n + 3) / 4) + 1 : 0;
    return 2 * (pair_plane + quad_plane);
}

torch::Tensor make_paged_mqa_plan(const torch::Tensor& context_lens, int next_n);

torch::Tensor launch_paged_mqa_logits_scheduled(
    const torch::Tensor& q, const torch::Tensor& kv_cache, const torch::Tensor& weights,
    const torch::Tensor& context_lens, const torch::Tensor& block_table, const torch::Tensor& plan,
    int width, const std::optional<torch::Tensor>& out, bool gfx938);

void launch_paged_mqa_logits_fp8_scheduled(PagedMqaWorkArgs args, int heads, int device, hipStream_t stream);

torch::Tensor launch_paged_mqa_logits(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int max_model_len,
    const std::optional<torch::Tensor>& out);

torch::Tensor launch_paged_mqa_logits_fp8_gfx936(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int max_model_len,
    const std::optional<torch::Tensor>& out);

torch::Tensor launch_paged_mqa_logits_fp8_gfx938(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int max_model_len,
    const std::optional<torch::Tensor>& out);

inline bool paged_mqa_logits_has_packed_fp8_pages(
    const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& block_table) {
    const auto next_n = q.size(1);
    const auto heads = q.size(2);
    return cache.size(1) == 64 && (next_n == 1 || next_n == 2 || next_n == 4) &&
           (heads == 32 || heads == 64) && cache.size(0) <= INT_MAX / (64 * 132) &&
           cache.is_contiguous() && block_table.is_contiguous();
}

inline bool paged_mqa_logits_fp8_aligned(const torch::Tensor& q, const torch::Tensor& cache) {
    return (reinterpret_cast<uintptr_t>(q.data_ptr()) | reinterpret_cast<uintptr_t>(cache.data_ptr())) % 4 == 0;
}

inline void check_paged_mqa_logits_fp8_packed_layout(
    const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& block_table) {
    TORCH_CHECK(paged_mqa_logits_fp8_aligned(q, cache),
                "paged_mqa_logits: Q/cache storage must be 4-byte aligned");
    TORCH_CHECK(block_table.size(1) <= INT_MAX, "paged_mqa_logits: page table is too wide");
}

struct PagedMqaFp4Args {
    const uint8_t* q;
    const uint8_t* kv;
    const int* sf;
    const int* lens;
    const int* table;
    const float* weights;
    float* output;
    int64_t kv_stride;
    int64_t weight_stride;
    int64_t table_stride;
    int64_t output_stride;
    int heads;
    int width;
    int table_shift;
    int schedule_ctas;
    bool direct;
    int rows = 0;
    const int64_t* request_plan = nullptr;
    const int* indices = nullptr;
};

// Header, request starts, query-span descriptors, work prefix and CTA boundaries.
void launch_paged_mqa_fp4_metadata(const int* lens, const int* indices, int64_t* plan,
                                   int rows, int ctas, hipStream_t stream);

void launch_paged_mqa_fp4_fp16(PagedMqaFp4Args args, hipStream_t stream);

void launch_paged_mqa_fp4_fp8(PagedMqaFp4Args args, hipStream_t stream);

} // namespace deepgemm
