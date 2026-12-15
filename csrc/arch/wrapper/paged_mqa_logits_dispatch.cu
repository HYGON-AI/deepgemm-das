// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "arch_dispatch.h"

#include "paged_mqa_logits/dispatch.h"
#include "paged_mqa_logits/cta_schedule.h"
#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/paged_mqa_logits_prefill.h"
#include "paged_mqa_logits/paged_mqa_logits_sparse.h"

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <sstream>

namespace deepgemm {
namespace {

struct DeviceInfo {
    bool gfx936;
    bool gfx938;
    int compute_units;
};

const DeviceInfo& get_device_info(int device) {
    static thread_local int cached_device = -1;
    static thread_local DeviceInfo info{};
    if (cached_device != device) {
        hipDeviceProp_t prop{};
        TORCH_CHECK(hipGetDeviceProperties(&prop, device) == hipSuccess,
                    "paged_mqa_logits: cannot query HIP device");
        info = {std::strncmp(prop.gcnArchName, "gfx936", 6) == 0,
                std::strncmp(prop.gcnArchName, "gfx938", 6) == 0, prop.multiProcessorCount};
        cached_device = device;
    }
    return info;
}

bool is_one_of(int64_t value, std::initializer_list<int64_t> values) {
    for (const int64_t candidate : values) {
        if (value == candidate) {
            return true;
        }
    }
    return false;
}

void print_debug_info(const torch::Tensor& q,
                      const torch::Tensor& fused_kv_cache,
                      const torch::Tensor& weights,
                      const torch::Tensor& context_lens,
                      const torch::Tensor& block_table,
                      int64_t max_model_len,
                      const std::optional<torch::Tensor>& out,
                      bool clean_logits,
                      bool gfx936,
                      const char* strategy,
                      const char* mode = "paged_mqa_logits") {
    hipStreamCaptureStatus capture_status{};
    TORCH_CHECK(hipStreamIsCapturing(at::hip::getCurrentHIPStream(), &capture_status) == hipSuccess,
                "paged_mqa_logits: cannot query HIP stream capture status");
    const char* phase = capture_status == hipStreamCaptureStatusNone ? "eager" :
                        capture_status == hipStreamCaptureStatusActive ? "capture" : "capture_invalidated";
    std::ostringstream log;
    log << "[paged_mqa_logits] arch=" << (gfx936 ? "gfx936" : "gfx938")
        << " logical_device=" << static_cast<int>(q.get_device()) << " phase=" << phase << " mode=" << mode << '\n'
        << "  strategy=" << strategy << '\n';
    const auto print_tensor = [&log](const char* name, const torch::Tensor& tensor) {
        log << "  " << name << ": shape=" << tensor.sizes() << " dtype=" << tensor.scalar_type()
            << " stride=" << tensor.strides() << '\n';
    };
    print_tensor("q", q);
    print_tensor("fused_kv_cache", fused_kv_cache);
    print_tensor("weights", weights);
    print_tensor("context_lens", context_lens);
    print_tensor("block_table", block_table);
    if (out) {
        print_tensor("out", *out);
    } else {
        log << "  out: None\n";
    }
    // Debug-only blocking copy on the current stream. Never read device values
    // during capture; graph replay does not re-enter this host logging path.
    if (capture_status == hipStreamCaptureStatusNone) {
        const torch::Tensor lengths = context_lens.cpu();
        const int32_t* values = lengths.data_ptr<int32_t>();
        log << "  context_lens: values=[";
        for (int64_t i = 0; i < lengths.numel(); ++i) {
            if (i != 0) log << ", ";
            log << values[i];
        }
        if (lengths.numel() != 0) {
            const auto bounds = std::minmax_element(values, values + lengths.numel());
            log << "] min=" << *bounds.first << " max=" << *bounds.second << '\n';
        } else {
            log << "] min/max=<empty>\n";
        }
    } else {
        log << "  context_lens: values/min/max=<not read during capture>\n";
    }
    log << "  max_model_len=" << max_model_len << " clean_logits=" << (clean_logits ? "true" : "false") << '\n';
    std::fputs(log.str().c_str(), stderr);
}

}  // namespace

static torch::Tensor paged_mqa_logits_impl(const torch::Tensor& q,
                               const torch::Tensor& fused_kv_cache,
                               const torch::Tensor& weights,
                               const torch::Tensor& context_lens,
                               const torch::Tensor& block_table,
                               int64_t max_model_len,
                               bool is_prefill,
                               const std::optional<torch::Tensor>& schedule = std::nullopt) {
    if (is_prefill) {
        TORCH_CHECK(q.is_cuda(), "paged_mqa_logits: prefix prefill requires GPU tensors");
        const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(device_of(q));
        const auto& device = get_device_info(q.get_device());
        TORCH_CHECK(device.gfx936 || device.gfx938, "prefix prefill requires gfx936/gfx938");
#if defined(DEEPGEMM_ENABLE_GFX936) || defined(DEEPGEMM_ENABLE_GFX938)
        auto result = launch_paged_mqa_logits_prefill(
            q, fused_kv_cache, weights, context_lens, block_table, max_model_len);
        const char* debug = std::getenv("DEEPGEMM_PAGED_MQA_LOGITS_DEBUG");
        if (debug && std::strcmp(debug, "1") == 0) {
            print_debug_info(q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
                             std::nullopt, false, device.gfx936, "prefix", "prefill");
        }
        return result;
#else
        TORCH_CHECK(false, "paged_mqa_logits: prefix prefill was not built for gfx936/gfx938");
#endif
    }
    TORCH_CHECK(q.is_cuda() && q.dim() == 4 && q.size(0) > 0 && q.size(3) == 128,
                "paged_mqa_logits: Q must be GPU [B,R,H,128] with B>0");
    const int64_t batch = q.size(0), next_n = q.size(1), heads = q.size(2);
    const bool valid_batch = batch <= 65535 && q.numel() <= INT_MAX;
    TORCH_CHECK(valid_batch && is_one_of(heads, {8, 16, 32, 64}),
                "paged_mqa_logits: invalid batch or head count");
    TORCH_CHECK(max_model_len > 0 && max_model_len <= INT_MAX,
                "paged_mqa_logits: max_model_len must be a positive int32 width");
    TORCH_CHECK(fused_kv_cache.dim() == 4 && fused_kv_cache.size(0) > 0 && fused_kv_cache.size(2) == 1,
                "paged_mqa_logits: cache must be [P,S,1,D+scale]");
    TORCH_CHECK(weights.dim() == 2 && weights.size(0) == batch * next_n && weights.size(1) == heads &&
                weights.scalar_type() == at::kFloat,
                "paged_mqa_logits: weights must be FP32 [B*R,H]");
    TORCH_CHECK((context_lens.dim() == 1 ||
                 (context_lens.dim() == 2 && context_lens.size(1) == next_n)) &&
                context_lens.size(0) == batch &&
                context_lens.scalar_type() == at::kInt,
                "paged_mqa_logits: invalid int32 context_lens or prepared lengths layout");
    TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) == batch && block_table.size(1) > 0 &&
                block_table.scalar_type() == at::kInt,
                "paged_mqa_logits: block_table must be int32 [B,T]");
    for (const auto& tensor : {q, fused_kv_cache, weights, context_lens, block_table}) {
        TORCH_CHECK(tensor.is_cuda() && tensor.device() == q.device() && !tensor.requires_grad(),
                    "paged_mqa_logits: inputs must be inference tensors on the same GPU");
    }
    TORCH_CHECK(q.is_contiguous() && weights.is_contiguous() && context_lens.is_contiguous(),
                "paged_mqa_logits: Q, weights, and context_lens must be contiguous");
    TORCH_CHECK(fused_kv_cache.stride(3) == 1 &&
                fused_kv_cache.stride(2) == fused_kv_cache.size(3) &&
                fused_kv_cache.stride(1) == fused_kv_cache.size(3) &&
                fused_kv_cache.stride(0) % sizeof(float) == 0 && block_table.stride(1) == 1,
                "paged_mqa_logits: unsupported fused cache or page-table strides");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(device_of(q));
    const auto& device = get_device_info(q.get_device());
    const bool gfx936 = device.gfx936;
    const bool gfx938 = device.gfx938;
    TORCH_CHECK(gfx936 || gfx938, "paged_mqa_logits: this build supports gfx936/gfx938 only");

    const int64_t page_size = fused_kv_cache.size(1);
    const auto q_dtype = q.scalar_type(), cache_dtype = fused_kv_cache.scalar_type();
    const bool fp8_cache = cache_dtype == at::kByte && fused_kv_cache.size(3) == 132;
    const bool int8_cache = cache_dtype == at::kChar && fused_kv_cache.size(3) == 132;
    const bool half_cache = (cache_dtype == at::kHalf || cache_dtype == at::kBFloat16) &&
                            fused_kv_cache.size(3) == 128;
    const bool fp8_q = q_dtype == at::ScalarType::Float8_e4m3fn;
    const bool fp8 = fp8_q && fp8_cache;
    TORCH_CHECK(is_one_of(page_size, {4, 8, 16, 32, 64}) &&
                    (fp8 || (fp8_cache && q_dtype == at::kBFloat16) ||
                     (int8_cache && q_dtype == at::kChar) || (half_cache && q_dtype == cache_dtype)),
                "paged_mqa_logits: unsupported dtype, shape or tensor layout");

    const char* debug = std::getenv("DEEPGEMM_PAGED_MQA_LOGITS_DEBUG");
    if (debug && std::strcmp(debug, "1") == 0) {
        print_debug_info(q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
                         std::nullopt, false, gfx936, fp8 ? "fp8" : "standard");
    }
#if DEEPGEMM_HAS_GFX93X
#ifdef DEEPGEMM_ENABLE_GFX938
    const bool single_fp8_subpage = gfx938 && fp8 && page_size < 16 && heads <= 32 && next_n == 1;
#else
    constexpr bool single_fp8_subpage = false;
#endif
    if (next_n > 1 || single_fp8_subpage) {
        const auto plan = schedule ? *schedule : make_paged_mqa_plan(context_lens, int(next_n));
        return launch_paged_mqa_logits_scheduled(q, fused_kv_cache, weights, context_lens, block_table, plan,
                                      int(max_model_len), std::nullopt, gfx938);
    }
    if (fp8) {
        if (gfx936) {
#ifdef DEEPGEMM_ENABLE_GFX936
            return launch_paged_mqa_logits_fp8_gfx936(
                q, fused_kv_cache, weights, context_lens, block_table, max_model_len, std::nullopt);
#else
            ::deepgemm::arch::unsupported("paged_mqa_logits gfx936 FP8");
#endif
        }
#ifdef DEEPGEMM_ENABLE_GFX938
        return launch_paged_mqa_logits_fp8_gfx938(
            q, fused_kv_cache, weights, context_lens, block_table, max_model_len, std::nullopt);
#else
        ::deepgemm::arch::unsupported("paged_mqa_logits gfx938 FP8");
#endif
    }
    return launch_paged_mqa_logits(
        q, fused_kv_cache, weights, context_lens, block_table, max_model_len, std::nullopt);
#else
    ::deepgemm::arch::unsupported("paged_mqa_logits");
#endif
}

namespace {

std::vector<torch::Tensor> sparse_mqa_logits(
    const torch::Tensor& q, const torch::Tensor& cache, const torch::Tensor& weights,
    const torch::Tensor& context_lens, const torch::Tensor& block_table, int64_t max_model_len,
    bool clean_logits, int64_t num_warps, int64_t persistent_ctas, int64_t group_size,
    bool int8_kv, bool independent_rows) {
    TORCH_CHECK(q.is_cuda() && q.dim() == 4 && q.size(0) > 0 && q.size(0) <= INT_MAX,
                "sparse MQA: Q must be GPU [B,1,H,128] with positive int32 B");
    TORCH_CHECK(max_model_len > 0 && max_model_len <= INT_MAX && num_warps == 4 &&
                persistent_ctas >= 0 && persistent_ctas <= 4096 && is_one_of(group_size, {1, 3, 4, 5, 6}),
                "sparse MQA: invalid max_model_len, num_warps, persistent_ctas, or group_size");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(device_of(q));
    const auto& device = get_device_info(q.get_device());
    if (independent_rows) {
        TORCH_CHECK(cache.is_contiguous(), "sparse MQA: independent-row cache must be contiguous");
    }
    const bool legacy = independent_rows && device.gfx936 && device.compute_units == 80 &&
                        q.scalar_type() == at::kBFloat16 && cache.scalar_type() == at::kBFloat16 &&
                        is_one_of(q.size(0), {8, 40}) && q.size(2) == 64;
    const bool use_fp8_mmac = !int8_kv && device.gfx938 && is_one_of(device.compute_units, {64, 72}) &&
                            q.scalar_type() == at::ScalarType::Float8_e4m3fn &&
                            is_one_of(q.size(2), {8, 16, 32, 64}) &&
                            cache.scalar_type() == at::kByte;
    const bool fp8_q = q.scalar_type() == at::ScalarType::Float8_e4m3fn ||
                       q.scalar_type() == at::ScalarType::Float8_e4m3fnuz;
    const torch::Tensor compute_q = cache.scalar_type() == at::kByte && fp8_q && !use_fp8_mmac
                                       ? q.to(at::kBFloat16) : q;
    // Tuned for 32 heads at this batch; measured slower for 8, 16 and 64 heads.
    if (use_fp8_mmac && group_size == 6 && q.size(0) == 30 && q.size(2) == 32 && persistent_ctas == 0) {
        persistent_ctas = 128;
    }
    std::vector<torch::Tensor> result;
#if DEEPGEMM_HAS_GFX93X
    if (legacy) {
        result = launch_page_mqa_logits_sparse_mask(compute_q, cache, weights, context_lens, block_table,
                                                    max_model_len, clean_logits, num_warps, persistent_ctas);
    } else if (int8_kv) {
        result = launch_page_mqa_logits_sparse_mask_grouped_int8(
            compute_q, cache, weights, context_lens, block_table, max_model_len,
            clean_logits, num_warps, persistent_ctas, group_size);
    } else {
        result = launch_page_mqa_logits_sparse_mask_grouped(
            compute_q, cache, weights, context_lens, block_table, max_model_len,
            clean_logits, num_warps, persistent_ctas, group_size);
    }
#else
    ::deepgemm::arch::unsupported("page_mqa_logits_sparse_mask");
#endif
    const char* debug = std::getenv("DEEPGEMM_PAGED_MQA_LOGITS_DEBUG");
    if (debug && std::strcmp(debug, "1") == 0) {
        print_debug_info(q, cache, weights, context_lens, block_table, max_model_len,
                         std::nullopt, clean_logits, device.gfx936, "mask", "sparse");
    }
    return result;
}

}  // namespace

std::vector<torch::Tensor> page_mqa_logits_sparse_mask(
    const torch::Tensor& q, const torch::Tensor& fused_kv_cache, const torch::Tensor& weights,
    const torch::Tensor& context_lens, const torch::Tensor& block_table, int64_t max_model_len,
    bool clean_logits, int64_t num_warps, int64_t persistent_ctas) {
    return sparse_mqa_logits(q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
                             clean_logits, num_warps, persistent_ctas, 1, false, true);
}

std::vector<torch::Tensor> page_mqa_logits_sparse_mask_grouped(
    const torch::Tensor& q, const torch::Tensor& fused_kv_cache, const torch::Tensor& weights,
    const torch::Tensor& context_lens, const torch::Tensor& block_table, int64_t max_model_len,
    bool clean_logits, int64_t num_warps, int64_t persistent_ctas, int64_t group_size) {
    return sparse_mqa_logits(q, fused_kv_cache, weights, context_lens, block_table, max_model_len,
                             clean_logits, num_warps, persistent_ctas, group_size, false, false);
}

std::vector<torch::Tensor> page_mqa_logits_sparse_mask_grouped_int8(
    const torch::Tensor& q, const torch::Tensor& packed_kv_cache, const torch::Tensor& weights,
    const torch::Tensor& context_lens, const torch::Tensor& block_table, int64_t max_model_len,
    bool clean_logits, int64_t num_warps, int64_t persistent_ctas, int64_t group_size) {
    return sparse_mqa_logits(q, packed_kv_cache, weights, context_lens, block_table, max_model_len,
                             clean_logits, num_warps, persistent_ctas, group_size, true, false);
}

static torch::Tensor make_paged_mqa_fp4_plan(
    const torch::Tensor& lens, int ctas, const std::optional<torch::Tensor>& indices) {
    const int64_t rows = lens.numel();
    if (indices) {
        TORCH_CHECK(indices->device() == lens.device() && indices->scalar_type() == at::kInt &&
                        indices->dim() == 1 && indices->numel() == rows && indices->is_contiguous(),
                    "indices must be contiguous int32[B] on the input GPU");
    }
    auto plan = torch::empty({5 + 3 * rows + ctas}, lens.options().dtype(at::kLong));
#if DEEPGEMM_HAS_GFX93X
    launch_paged_mqa_fp4_metadata(lens.data_ptr<int>(), indices ? indices->data_ptr<int>() : nullptr,
                                 plan.data_ptr<int64_t>(), rows, ctas, at::hip::getCurrentHIPStream());
    TORCH_CHECK(hipGetLastError() == hipSuccess, "paged FP4 metadata launch failed");
    return plan;
#else
    ::deepgemm::arch::unsupported("get_paged_mqa_logits_metadata");
#endif
}

static torch::Tensor paged_mqa_fp4(
    const torch::Tensor& q, const torch::Tensor& sf, const torch::Tensor& kv,
    const torch::Tensor& weights, const torch::Tensor& lens, const torch::Tensor& table,
    const std::optional<torch::Tensor>& meta, int64_t width, const std::optional<torch::Tensor>& indices) {
    const int64_t rows = q.size(0), heads = q.size(2), block = kv.size(1);
    TORCH_CHECK(q.size(3) == 64 && q.is_contiguous() &&
                    (q.scalar_type() == at::kChar || q.scalar_type() == at::kByte),
                "q must be contiguous packed E2M1 [B,1,H,64]");
    TORCH_CHECK(is_one_of(heads, {16, 32, 64}) && rows <= 65535, "invalid heads or batch");
    for (const auto* tensor : {&sf, &kv, &weights, &table}) {
        TORCH_CHECK(tensor->device() == q.device(), "all tensors must share Q's GPU");
    }
    TORCH_CHECK(sf.scalar_type() == at::kInt && sf.is_contiguous() && sf.sizes() == q.sizes().slice(0, 3),
                "q_sf must be packed int32 [B,1,H]");
    TORCH_CHECK(is_one_of(block, {8, 64}) && kv.scalar_type() == at::kByte &&
                    kv.size(2) == 1 && kv.size(3) == 68 && kv.stride(1) == 68 && kv.stride(3) == 1,
                "KV must be packed uint8 [pages,block_kv,1,68] with block_kv=8 or 64");
    TORCH_CHECK(kv.stride(0) % 16 == 0 && reinterpret_cast<uintptr_t>(q.data_ptr()) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(kv.data_ptr()) % 16 == 0,
                "Q and KV pages must be 16-byte aligned");
    TORCH_CHECK(weights.scalar_type() == at::kFloat && weights.dim() == 2 && weights.size(0) == rows &&
                    weights.size(1) == heads && weights.stride(1) == 1, "weights must be FP32 [B,H]");
    TORCH_CHECK(table.scalar_type() == at::kInt && table.dim() == 2 && table.size(0) == rows && table.stride(1) == 1,
                "block_table must be int32 [B,blocks]");
    TORCH_CHECK(width >= 0 && width <= INT_MAX - 256, "invalid output width");
    if (indices) {
        TORCH_CHECK(indices->device() == q.device() && indices->scalar_type() == at::kInt &&
                        indices->dim() == 1 && indices->numel() == rows && indices->is_contiguous(),
                    "indices must be contiguous int32[B] on the input GPU");
    }

    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(q.device());
    const auto& device = get_device_info(q.get_device());
    TORCH_CHECK(device.gfx936 || device.gfx938, "paged FP4 requires gfx936/gfx938");
    const int ctas = paged_mqa_cta_count(PagedMqaCtaKind::dense_fp4, q.get_device());
    const bool has_plan = meta && meta->scalar_type() == at::kLong;
    auto lengths = lens;
    if (meta) {
        TORCH_CHECK(meta->device() == q.device() && meta->dim() == 1 && meta->is_contiguous(),
                    "invalid paged FP4 schedule_meta");
        if (has_plan) {
            TORCH_CHECK(meta->numel() == 5 + 3 * rows + ctas, "invalid paged FP4 schedule_meta size");
        } else {
            TORCH_CHECK(!indices && meta->scalar_type() == at::kInt && meta->numel() == rows,
                        "invalid paged FP4 extent vector");
            lengths = *meta;
        }
    }

    auto out = torch::empty({rows, (width + 255) / 256 * 256}, weights.options()).slice(1, 0, width);
    width = std::min(width, table.size(1) * block);
    if (rows == 0 || width == 0) {
        return out;
    }
    TORCH_CHECK(kv.size(0) > 0, "nonempty output requires KV pages");
    const uint64_t tasks = uint64_t(rows) * ((width + 255) / 256);
    // Estimate direct-grid work in 16-head tiles. On gfx936 the measured cost
    // of a grouped query saturates at a weight of two tiles.
    uint64_t head_tiles = 1;
    if (device.gfx938) {
        head_tiles = heads / 16;
    } else if ((indices || has_plan) && heads > 16) {
        head_tiles = 2;
    }
    const bool direct = tasks * head_tiles <= uint64_t(device.compute_units) * 16;
    // A single wave can schedule an extent vector of up to 64 independent rows.
    const bool needs_plan = !direct && (indices.has_value() || rows > 64);
    const auto plan = has_plan ? *meta : (needs_plan ? make_paged_mqa_fp4_plan(lengths, ctas, indices) : torch::Tensor());
    PagedMqaFp4Args args{
        reinterpret_cast<const uint8_t*>(q.data_ptr()), kv.data_ptr<uint8_t>(), sf.data_ptr<int>(),
        lengths.data_ptr<int>(), table.data_ptr<int>(), weights.data_ptr<float>(), out.data_ptr<float>(),
        kv.stride(0), weights.stride(0), table.stride(0), out.stride(0), int(heads), int(width),
        block == 64 ? 6 : 3, ctas, direct, int(rows), plan.defined() ? plan.data_ptr<int64_t>() : nullptr,
        indices ? indices->data_ptr<int>() : nullptr};
    const auto stream = at::hip::getCurrentHIPStream();
    if (device.gfx938) {
#if defined(DEEPGEMM_ENABLE_GFX938)
        launch_paged_mqa_fp4_fp8(args, stream);
#else
        ::deepgemm::arch::unsupported("paged FP4 gfx938");
#endif
    } else {
#if defined(DEEPGEMM_ENABLE_GFX936)
        launch_paged_mqa_fp4_fp16(args, stream);
#else
        ::deepgemm::arch::unsupported("paged FP4 gfx936");
#endif
    }
    TORCH_CHECK(hipGetLastError() == hipSuccess, "paged FP4 compute launch failed");
    return out;
}

torch::Tensor get_paged_mqa_logits_metadata(
    const torch::Tensor& context_lens, int64_t block_kv,
    const std::optional<torch::Tensor>& indices) {
    TORCH_CHECK(context_lens.is_cuda() && context_lens.scalar_type() == at::kInt &&
                    context_lens.dim() == 2 && context_lens.is_contiguous(),
                "context_lens must be contiguous GPU int32 [B,next_n]");
    const auto batch = context_lens.size(0), next_n = context_lens.size(1);
    // The smallest supported Q row has 8 heads of 128 elements.
    // Reject metadata shapes for which no valid Q can fit the int32 index range.
    TORCH_CHECK(batch > 0 && batch <= 65535 && next_n > 0 &&
                    context_lens.numel() <= INT_MAX / (8 * 128),
                "paged MQA: unsupported B or next_n");
    TORCH_CHECK(is_one_of(block_kv, {4, 8, 16, 32, 64}), "unsupported block_kv");
    const at::hip::OptionalHIPGuardMasqueradingAsCUDA guard(context_lens.device());
    const auto& device = get_device_info(context_lens.get_device());
    TORCH_CHECK(device.gfx936 || device.gfx938, "paged MQA requires gfx936/gfx938");
    if (indices) {
        TORCH_CHECK(next_n == 1 && is_one_of(block_kv, {8, 64}), "indices requires next_n=1 and block_kv=8 or 64");
        const int ctas = paged_mqa_cta_count(PagedMqaCtaKind::dense_fp4, context_lens.get_device());
        return make_paged_mqa_fp4_plan(context_lens, ctas, indices);
    }
    // With one query per request the extent vector is already the complete
    // fixed-layout plan. Keep it as a view for replay and small-case latency.
    if (next_n == 1) {
        return context_lens.view({batch});
    }
#if DEEPGEMM_HAS_GFX93X
    return make_paged_mqa_plan(context_lens, int(next_n));
#else
    ::deepgemm::arch::unsupported("get_paged_mqa_logits_metadata");
#endif
}

torch::Tensor fp8_fp4_paged_mqa_logits(
    const std::tuple<torch::Tensor, std::optional<torch::Tensor>>& q,
    const torch::Tensor& kv_cache, const torch::Tensor& weights, const torch::Tensor& context_lens,
    const torch::Tensor& block_table, const std::optional<torch::Tensor>& schedule_meta, int64_t max_context_len,
    const std::optional<torch::Tensor>& indices, bool is_prefill) {
    const auto& [payload, scales] = q;
    TORCH_CHECK(payload.is_cuda() && payload.dim() == 4, "q payload must be GPU [B,next_n,H,D]");
    const auto batch = payload.size(0), next_n = payload.size(1);
    TORCH_CHECK(!is_prefill || next_n == 1, "prefix prefill requires next_n=1");
    TORCH_CHECK(next_n > 0 && context_lens.sizes() == payload.sizes().slice(0, 2) &&
                    context_lens.scalar_type() == at::kInt && context_lens.is_contiguous() &&
                    context_lens.device() == payload.device(), "context_lens must be contiguous int32 [B,next_n] on Q's device");
    TORCH_CHECK(kv_cache.dim() == 4, "kv_cache must be [pages,block_kv,1,payload_with_scales]");
    if (scales) {
        TORCH_CHECK(!is_prefill && next_n == 1, "MXFP4 requires next_n=1");
        return paged_mqa_fp4(payload, *scales, kv_cache, weights, context_lens, block_table,
                             schedule_meta, max_context_len, indices);
    }
    TORCH_CHECK(!indices, "indices requires the MXFP4 paged layout");
    if (next_n > 1) {
        if (schedule_meta) {
            const auto& meta = *schedule_meta;
            const auto units = batch * ((next_n + 1) / 2);
            const bool prefix = meta.dim() == 1 && meta.scalar_type() == at::kLong &&
                                (meta.size(0) == 2 * (units + 1) ||
                                 meta.size(0) == paged_mqa_plan_size(batch, next_n));
            const bool inline_plan = units <= 64 && meta.sizes() == context_lens.sizes() &&
                                     meta.scalar_type() == at::kInt;
            TORCH_CHECK((prefix || inline_plan) &&
                            meta.device() == payload.device() && meta.is_contiguous(),
                        "invalid multi-query paged MQA schedule_meta");
        }
        return paged_mqa_logits_impl(payload, kv_cache, weights, context_lens, block_table, max_context_len,
                                     false, schedule_meta);
    }
    torch::Tensor plan;
    if (schedule_meta) {
        const auto& meta = *schedule_meta;
        TORCH_CHECK(meta.dim() == 1 && meta.size(0) == batch && meta.scalar_type() == at::kInt &&
                        meta.device() == payload.device() && meta.is_contiguous(),
                    "invalid fixed-layout paged MQA schedule_meta");
        plan = meta;
    } else {
        plan = context_lens.view({batch});
    }
    return paged_mqa_logits_impl(payload, kv_cache, weights, plan, block_table, max_context_len,
                                 is_prefill);
}

} // namespace deepgemm
