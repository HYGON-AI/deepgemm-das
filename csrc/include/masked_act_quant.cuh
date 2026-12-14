#pragma once
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <hip/hip_runtime.h>

namespace deepgemm::masked_act_quant {
// One workgroup per row and 128-column group. Inactive rows are untouched.
template <typename Output, int QMax>
__global__ void quantize(const c10::BFloat16* input, Output* output,
                         float* scales, const int32_t* masked_m,
                         int64_t rows, int64_t columns, int64_t groups) {
    const int64_t group = blockIdx.x % groups;
    const int64_t row = blockIdx.x / groups;
    const int64_t expert = row / rows;
    if (row % rows >= masked_m[expert]) return;
    const int64_t column = group * 128 + threadIdx.x;
    const float value = column < columns ? float(input[row * columns + column]) : 0.0f;
    __shared__ float maxima[128];
    maxima[threadIdx.x] = fabsf(value);
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride)
            maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + stride]);
        __syncthreads();
    }
    // Match PyTorch scalar division, including FP32 rounding at FP8 midpoints.
    const float scale = fmaxf(maxima[0], 1.0e-4f) * (1.0f / QMax);
    if (threadIdx.x == 0) scales[row * groups + group] = scale;
    if (column < columns) {
        const float normalized = fminf(float(QMax), fmaxf(-float(QMax), value / scale));
        if constexpr (QMax == 127)
            output[row * columns + column] = static_cast<Output>(nearbyintf(normalized));
        else
            output[row * columns + column] = Output(normalized);
    }
}

inline void validate(torch::Tensor input, torch::Tensor mask,
                     torch::Tensor output, torch::Tensor scales, bool int8) {
    TORCH_CHECK(input.is_cuda() && output.is_cuda() && scales.is_cuda() && mask.is_cuda(),
                "quant tensors must be on GPU");
    TORCH_CHECK(input.device() == output.device() && input.device() == scales.device()
                && input.device() == mask.device(), "quant tensors must share a device");
    TORCH_CHECK(input.is_contiguous() && output.is_contiguous() && scales.is_contiguous()
                && mask.is_contiguous(), "quant tensors must be contiguous");
    TORCH_CHECK(input.dim() == 3 && input.scalar_type() == at::kBFloat16,
                "workspace must be BF16 [E,M,N]");
    TORCH_CHECK(input.size(2) > 0 && input.size(1) > 0, "M and N must be positive");
    TORCH_CHECK(output.sizes() == input.sizes(), "quant output must match workspace shape");
    TORCH_CHECK(output.scalar_type() == (int8 ? at::kChar : at::kFloat8_e4m3fn),
                "incorrect quant output dtype");
    TORCH_CHECK(scales.scalar_type() == at::kFloat && scales.dim() == 3 &&
                scales.size(0) == input.size(0) && scales.size(1) == input.size(1) &&
                scales.size(2) == (input.size(2) + 127) / 128,
                "output scales must be FP32 [E,M,ceil(N/128)]");
    TORCH_CHECK(mask.scalar_type() == at::kInt && mask.numel() == input.size(0),
                "masked_m must have E int32 elements");
    const int64_t blocks = input.size(0) * input.size(1) * scales.size(2);
    TORCH_CHECK(blocks <= 2147483647LL, "quant grid is too large");
}

inline void launch(torch::Tensor input, torch::Tensor mask,
                   torch::Tensor output, torch::Tensor scales, bool int8) {
    const c10::DeviceGuard guard(input.device());
    const int64_t groups = scales.size(2);
    const int64_t blocks = input.size(0) * input.size(1) * groups;
    if (!blocks) return;
    const hipStream_t stream = at::cuda::getCurrentHIPStream();
    if (int8) {
        hipLaunchKernelGGL((quantize<int8_t, 127>), dim3(blocks), dim3(128), 0, stream,
            input.data_ptr<c10::BFloat16>(), output.data_ptr<int8_t>(),
            scales.data_ptr<float>(), mask.data_ptr<int32_t>(), input.size(1), input.size(2), groups);
    } else {
        hipLaunchKernelGGL((quantize<c10::Float8_e4m3fn, 448>), dim3(blocks), dim3(128), 0, stream,
            input.data_ptr<c10::BFloat16>(), output.data_ptr<c10::Float8_e4m3fn>(),
            scales.data_ptr<float>(), mask.data_ptr<int32_t>(), input.size(1), input.size(2), groups);
    }
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "quant kernel launch failed: ", hipGetErrorString(error));
}
} // namespace deepgemm::masked_act_quant
