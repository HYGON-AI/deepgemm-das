// SPDX-License-Identifier: MIT

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#pragma once

#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <ATen/hip/HIPContext.h>
#include <torch/all.h>
#include <torch/extension.h>
#include <climits>
#include <optional>

namespace deepgemm {

torch::Tensor launch_paged_mqa_logits(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int max_model_len,
    bool clean_logits,
    const std::optional<torch::Tensor>& out);

torch::Tensor launch_paged_mqa_logits_fp8_gfx936(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int max_model_len,
    bool clean_logits,
    const std::optional<torch::Tensor>& out);

torch::Tensor launch_paged_mqa_logits_fp8_gfx938(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int max_model_len,
    bool clean_logits,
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
    const int* schedule;
    const float* weights;
    float* output;
    int64_t kv_stride;
    int64_t weight_stride;
    int64_t table_stride;
    int64_t output_stride;
    int heads;
    int width;
    int table_shift;
    int rows_per_request;
    int routes;
    int schedule_ctas;
    bool paired;
    bool small_kernel;
};

void launch_paged_mqa_fp4_metadata(
    const int* lens, int* schedule, int rows, int rows_per_request, int ctas, hipStream_t stream);
void launch_paged_mqa_fp4_fp16(PagedMqaFp4Args args, int device, hipStream_t stream);
void launch_paged_mqa_fp4_fp8(PagedMqaFp4Args args, int device, hipStream_t stream);

} // namespace deepgemm
