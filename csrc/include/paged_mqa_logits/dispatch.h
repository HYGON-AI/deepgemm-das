// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#pragma once

#include <torch/extension.h>

#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

namespace deepgemm {

std::vector<torch::Tensor> page_mqa_logits_sparse_mask(
    const torch::Tensor& q,
    const torch::Tensor& fused_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int64_t max_model_len,
    bool clean_logits,
    int64_t num_warps,
    int64_t persistent_ctas);

std::vector<torch::Tensor> page_mqa_logits_sparse_mask_grouped(
    const torch::Tensor& q,
    const torch::Tensor& fused_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int64_t max_model_len,
    bool clean_logits,
    int64_t num_warps,
    int64_t persistent_ctas,
    int64_t group_size);

std::vector<torch::Tensor> page_mqa_logits_sparse_mask_grouped_int8(
    const torch::Tensor& q,
    const torch::Tensor& packed_kv_cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int64_t max_model_len,
    bool clean_logits,
    int64_t num_warps,
    int64_t persistent_ctas,
    int64_t group_size);

torch::Tensor get_paged_mqa_logits_metadata(
    const torch::Tensor& context_lens, int64_t block_kv,
    const std::optional<torch::Tensor>& indices);

torch::Tensor fp8_fp4_paged_mqa_logits(
    const std::tuple<torch::Tensor, std::optional<torch::Tensor>>& q,
    const torch::Tensor& kv_cache, const torch::Tensor& weights, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, const std::optional<torch::Tensor>& schedule_meta, int64_t max_context_len,
    const std::optional<torch::Tensor>& indices, bool is_prefill);

} // namespace deepgemm
