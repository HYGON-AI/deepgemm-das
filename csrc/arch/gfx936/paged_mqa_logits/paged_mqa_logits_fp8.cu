// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
#include <ATen/hip/HIPContext.h>

#include "paged_mqa_logits/paged_mqa_logits.h"
#include "paged_mqa_logits/paged_mqa_logits_impl.hpp"
#include <algorithm>

namespace deepgemm {
namespace {

__device__ __forceinline__ uint16_t fp8_as_half(uint8_t bits) {
    const unsigned magnitude = bits & 127;
    const unsigned sign = (bits & 128) << 8;
    if (magnitude >= 8)
        return sign | (magnitude == 127 ? 0x7fff : (magnitude << 7) + 0x2000);
    const __half value = __float2half(float(magnitude) * (1.0f / 512.0f));
    return sign | __builtin_bit_cast(uint16_t, value);
}

__global__ void convert_q(const uint8_t* src, uint16_t* dst, int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size)
        dst[i] = fp8_as_half(src[i]);
}

// The converted Q buffer is local to the current stream or capture pool.
void launch_packed_fp8_as_fp16(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context,
    const torch::Tensor& tables,
    torch::Tensor& output,
    int max_len,
    bool clean_logits) {
    const int batch = q.size(0), next = q.size(1), heads = q.size(2);
    const int table_width = tables.size(1);
    const int64_t launch_tokens = clean_logits ? max_len :
        std::min<int64_t>(max_len, int64_t(table_width) * 64);
    const auto stream = at::hip::getCurrentHIPStream();
    const auto* q_bytes = static_cast<const uint8_t*>(q.data_ptr());
    const auto* kv = cache.data_ptr<uint8_t>();
    auto qwork = torch::empty(q.sizes(), q.options().dtype(at::kHalf));
    hipLaunchKernelGGL(convert_q, dim3((q.numel() + 255) / 256), dim3(256), 0, stream, q_bytes,
                       reinterpret_cast<uint16_t*>(qwork.data_ptr()), static_cast<int>(q.numel()));

    const dim3 grid(((launch_tokens + 255) / 256) * next, batch), block(256);
    const auto* query = qwork.data_ptr<at::Half>();
    const auto* weight = weights.data_ptr<float>();
    const auto* lengths = context.data_ptr<int>();
    const auto* pages = tables.data_ptr<int>();
    auto* logits = output.data_ptr<float>();
    const auto launch = [&]<int H, int R>() {
        hipLaunchKernelGGL((paged_mqa_logits_fp8_kv<H, R>), grid, block, 0, stream,
                           reinterpret_cast<const uint16_t*>(query), kv, weight, lengths, pages,
                           logits, max_len, table_width, clean_logits);
    };
    const auto dispatch_next = [&]<int H>() {
        if (next == 1) {
            launch.template operator()<H, 1>();
        } else if (next == 2) {
            launch.template operator()<H, 2>();
        } else {
            launch.template operator()<H, 4>();
        }
    };
    if (heads == 32) {
        dispatch_next.template operator()<32>();
    } else {
        dispatch_next.template operator()<64>();
    }
}

} // namespace

torch::Tensor launch_paged_mqa_logits_fp8_gfx936(
    const torch::Tensor& q,
    const torch::Tensor& cache,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_table,
    int max_model_len,
    bool clean_logits,
    const std::optional<torch::Tensor>& out) {
    const auto next_n = q.size(1);
    const auto batch = q.size(0);
    const bool packed = paged_mqa_logits_has_packed_fp8_pages(q, cache, block_table);
    const bool regular = next_n == 1 || next_n == 2;
    TORCH_CHECK(packed || regular, "paged_mqa_logits: unsupported dtype, shape or tensor layout");

    if (packed) {
        const bool small_single = batch == 1 &&
            (next_n == 1 || cache.size(0) * 64 <= max_model_len / 2);
        const bool small_clean_grid = clean_logits && next_n == 1 && batch >= 2 && batch <= 8 &&
            max_model_len >= 8192 && max_model_len <= 16384 && max_model_len % 64 == 0 &&
            paged_mqa_logits_fp8_aligned(q, cache);
        if (!regular || small_single || small_clean_grid) {
            check_paged_mqa_logits_fp8_packed_layout(q, cache, block_table);
            auto logits = out ? *out :
                torch::empty({batch * next_n, max_model_len}, q.options().dtype(torch::kFloat));
            launch_packed_fp8_as_fp16(
                q, cache, weights, context_lens, block_table, logits, max_model_len, clean_logits);
            const auto error = hipGetLastError();
            TORCH_CHECK(error == hipSuccess, "paged_mqa_logits launch: ", hipGetErrorString(error));
            return logits;
        }
    }

    // Expand FP8 KV inside the BF16 kernel and convert only Q here.
    return launch_paged_mqa_logits(
        q.to(at::kBFloat16), cache, weights, context_lens, block_table, max_model_len, clean_logits, out);
}

} // namespace deepgemm
