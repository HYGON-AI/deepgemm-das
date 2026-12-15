// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "arch_dispatch.h"

#include "paged_mqa_logits/paged_sparse_mqa.h"
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <climits>
#include <string>

namespace deepgemm {
static void sparse_mqa_check_tensor(const torch::Tensor& t, const torch::Tensor& ref, at::ScalarType type, int ndim,
                                    const char* name) {
    TORCH_CHECK(t.is_cuda() && t.device() == ref.device(), name, ": expected same GPU device");
    TORCH_CHECK(t.scalar_type() == type && t.dim() == ndim, name, ": invalid dtype or rank");
    for (auto stride : t.strides()) {
        TORCH_CHECK(stride >= 0, name, ": negative stride");
    }
}

static hipDeviceProp_t sparse_mqa_device_properties(int device) {
    hipDeviceProp_t p{};
    TORCH_CHECK(hipGetDeviceProperties(&p, device) == hipSuccess, "cannot query sparse MQA device");
    const std::string arch(p.gcnArchName);
    TORCH_CHECK(arch.rfind("gfx936", 0) == 0 || arch.rfind("gfx938", 0) == 0,
                "paged sparse MQA supports gfx936/gfx938");
    return p;
}

static void sparse_mqa_check_dimensions(int64_t rows, int64_t capacity, int64_t block, int64_t page) {
    TORCH_CHECK(rows >= 0 && rows <= INT_MAX, "invalid number of query rows");
    TORCH_CHECK(capacity > 0 && capacity <= 4096 && capacity % 4 == 0,
                "capacity must be a positive multiple of 4 <=4096");
    TORCH_CHECK((block == 8 || block == 16) && page > 0 && page <= INT_MAX && page % block == 0,
                "sparse_block_kv must be 8 or 16; page_kv must be a positive multiple");
}

static PagedSparseMqaMapping sparse_mqa_mapping(const torch::Tensor& lens, const torch::Tensor& table,
                                                const torch::Tensor& candidates, int64_t page, int64_t block) {
    sparse_mqa_check_tensor(lens, lens, at::kInt, 1, "context_lens");
    sparse_mqa_check_tensor(table, lens, at::kInt, 2, "block_table");
    sparse_mqa_check_tensor(candidates, lens, at::kInt, 2, "sparse_kv_block_indices");
    const auto rows = lens.size(0), capacity = candidates.size(1);
    sparse_mqa_check_dimensions(rows, capacity, block, page);
    TORCH_CHECK(table.size(0) == rows && candidates.size(0) == rows && table.stride(1) == 1 &&
                    candidates.stride(1) == 1,
                "invalid mapping shapes/strides");
    return {lens.data_ptr<int>(),
            table.data_ptr<int>(),
            candidates.data_ptr<int>(),
            lens.stride(0),
            table.stride(0),
            candidates.stride(0),
            table.size(1),
            int(rows),
            int(capacity),
            int(page),
            int(block)};
}

static bool sparse_mqa_fp4_type(at::ScalarType type) {
    TORCH_CHECK(type == at::kChar || type == at::kByte || type == at::ScalarType::Float8_e4m3fn,
                "qk dtype must be packed int8/uint8 MXFP4 or float8_e4m3fn MXFP8");
    return type != at::ScalarType::Float8_e4m3fn;
}

static int64_t paged_sparse_mqa_metadata_bytes(int64_t rows, int64_t capacity, int64_t block) {
    const auto chunk_tokens = kPagedSparseMqaTileTokens * kPagedSparseMqaReuseTiles;
    const int64_t chunks = (capacity * block + chunk_tokens - 1) / chunk_tokens;
    return (rows * (2 * capacity + 4 + chunks) + 4) * sizeof(int64_t);
}

torch::Tensor get_paged_sparse_mqa_logits_metadata(const torch::Tensor& lens, const torch::Tensor& table,
                                                   const torch::Tensor& indices, int64_t page,
                                                   const torch::Tensor& candidates, at::ScalarType dtype,
                                                   int64_t block) {
    const auto rows = lens.dim() == 1 ? lens : lens.view({-1});
    auto mapping = sparse_mqa_mapping(rows, table, candidates, page, block);
    sparse_mqa_check_tensor(indices, lens, at::kInt, 1, "indices");
    TORCH_CHECK(indices.size(0) == mapping.rows, "indices must have one request id per row");
    mapping.indices = indices.data_ptr<int>();
    mapping.indices_stride = indices.stride(0);
    sparse_mqa_fp4_type(dtype);
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(lens.device());
    sparse_mqa_device_properties(lens.get_device());
    auto metadata = torch::empty({paged_sparse_mqa_metadata_bytes(mapping.rows, mapping.capacity, block)},
                                 lens.options().dtype(at::kByte));
    if (mapping.rows) {
#if DEEPGEMM_HAS_GFX93X
        launch_paged_sparse_mqa_metadata(mapping, reinterpret_cast<int64_t*>(metadata.data_ptr()),
                                         at::hip::getCurrentHIPStream());
        TORCH_CHECK(hipGetLastError() == hipSuccess, "paged sparse metadata launch failed");
#else
        ::deepgemm::arch::unsupported("get_paged_sparse_mqa_logits_metadata");
#endif
    }
    return metadata;
}

torch::Tensor fp8_fp4_paged_sparse_mqa_logits(
    const std::tuple<torch::Tensor, std::optional<torch::Tensor>>& q, const torch::Tensor& kv,
    const torch::Tensor& weights, const torch::Tensor& metadata, int64_t capacity, int64_t block) {
    const auto& [data, scales] = q;
    TORCH_CHECK(data.is_cuda() && data.dim() == 4 && data.size(1) == 1, "q must be GPU [B,1,H,D]");
    const bool fp4 = sparse_mqa_fp4_type(data.scalar_type());
    const int64_t rows = data.size(0), heads = data.size(2), payload = fp4 ? 64 : 128;
    TORCH_CHECK(data.size(3) == payload && data.stride(3) == 1, "invalid q layout");
    TORCH_CHECK(heads >= 4 && heads <= 32 && heads % 4 == 0, "H must be 4..32 in steps of 4");
    TORCH_CHECK(scales && scales->sizes() == data.sizes().slice(0, 3), "q scales must be [B,1,H]");
    const auto& sf = *scales;
    sparse_mqa_check_tensor(sf, data, at::kInt, 3, "q scales");
    sparse_mqa_check_tensor(weights, data, at::kFloat, 2, "weights");
    TORCH_CHECK(weights.size(0) == rows && weights.size(1) == heads, "weights must be [R,H]");
    sparse_mqa_check_tensor(kv, data, at::kByte, 4, "KV");
    const int64_t page = kv.size(1);
    sparse_mqa_check_dimensions(rows, capacity, block, page);
    TORCH_CHECK(kv.size(2) == 1 && kv.size(3) == payload + 4 && kv.stride(3) == 1 && kv.stride(1) == payload + 4 &&
                    kv.stride(0) >= page * (payload + 4),
                "KV must have page-local payload/scales storage with optional page padding");
    sparse_mqa_check_tensor(metadata, data, at::kByte, 1, "paged sparse metadata");
    TORCH_CHECK(metadata.is_contiguous() && metadata.numel() == paged_sparse_mqa_metadata_bytes(rows, capacity, block),
                "invalid paged sparse metadata shape or strides");

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(data.device());
    const auto props = sparse_mqa_device_properties(data.get_device());
    const bool use_fp8_mmac = std::string(props.gcnArchName).rfind("gfx938", 0) == 0;
    auto out = torch::empty({rows, capacity * block}, data.options().dtype(at::kFloat));
    PagedSparseMqaArgs a{};
    a.mapping.rows = rows;
    a.mapping.capacity = capacity;
    a.mapping.page = page;
    a.mapping.block = block;
    a.metadata = reinterpret_cast<const int64_t*>(metadata.data_ptr());
    if (!rows) {
        return out;
    }
    a.q = reinterpret_cast<const uint8_t*>(data.data_ptr());
    a.kv = kv.data_ptr<uint8_t>();
    a.scales = reinterpret_cast<const uint32_t*>(sf.data_ptr());
    a.weights = weights.data_ptr<float>();
    a.out = out.data_ptr<float>();
    a.q_row = data.stride(0);
    a.q_head = data.stride(-2);
    a.sf_row = sf.stride(0);
    a.sf_head = sf.stride(-1);
    a.weight_row = weights.stride(0);
    a.weight_head = weights.stride(1);
    a.kv_stride = kv.stride(0);
    a.pages = kv.size(0);
    a.out_row = out.stride(0);
    a.heads = heads;
    a.tiles_per_row = (capacity * block + kPagedSparseMqaTileTokens - 1) / kPagedSparseMqaTileTokens;
    TORCH_CHECK(uint64_t(rows) * a.tiles_per_row <= UINT_MAX, "sparse MQA grid is too large");
    const auto stream = at::hip::getCurrentHIPStream();
    const int page_shift = (page & (page - 1)) ? -1 : __builtin_ctz(unsigned(page));
    const PagedSparseMqaAddressArgs args{a, block == 8 ? 3 : 4, page_shift};
    if (use_fp8_mmac) {
#if defined(DEEPGEMM_ENABLE_GFX938)
        launch_paged_sparse_mqa_fp8(args, fp4, data.get_device(), stream);
#else
        TORCH_CHECK(false, "FP8 requires a gfx938 build");
#endif
    } else {
#if DEEPGEMM_HAS_GFX93X
        launch_paged_sparse_mqa_b16(args, fp4, data.get_device(), stream);
#else
        ::deepgemm::arch::unsupported("fp8_fp4_paged_sparse_mqa_logits");
#endif
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "paged sparse scorer launch failed");
    return out;
}

} // namespace deepgemm
