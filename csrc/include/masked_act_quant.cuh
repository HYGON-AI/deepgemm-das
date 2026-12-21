#pragma once
#include <torch/extension.h>
#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <hip/hip_runtime.h>

namespace deepgemm::masked_act_quant {
// One workgroup per token. All columns share one scale; padding is untouched.
// Keep each thread's values in registers across the row reduction.
template <typename Output, int QMax, int ValuesPerThread>
__global__ void quantize(const c10::BFloat16* input, Output* output,
                         float* scales, const int32_t* masked_m,
                         int64_t rows, int64_t columns) {
    const int64_t row = blockIdx.x;
    if (row % rows >= masked_m[row / rows]) return;
    float values[ValuesPerThread];
    float maximum = 0.0f;
    #pragma unroll
    for (int i = 0; i < ValuesPerThread; ++i) {
        const int64_t column = threadIdx.x + i * 256;
        values[i] = column < columns ? float(input[row * columns + column]) : 0.0f;
        maximum = fmaxf(maximum, fabsf(values[i]));
    }
    // Very wide rows use a second read only beyond the register tile.
    if constexpr (ValuesPerThread == 256) {
        for (int64_t column = threadIdx.x + 65536; column < columns; column += 256)
            maximum = fmaxf(maximum, fabsf(float(input[row * columns + column])));
    }
    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 64));
    __shared__ float wave_maxima[4];
    if ((threadIdx.x & 63) == 0) wave_maxima[threadIdx.x / 64] = maximum;
    __syncthreads();
    maximum = fmaxf(fmaxf(wave_maxima[0], wave_maxima[1]),
                    fmaxf(wave_maxima[2], wave_maxima[3]));
    const float scale = fmaxf(maximum, 1.0e-4f) * (1.0f / QMax);
    if (threadIdx.x == 0) scales[row] = scale;
    #pragma unroll
    for (int i = 0; i < ValuesPerThread; ++i) {
        const int64_t column = threadIdx.x + i * 256;
        if (column < columns) {
            const float normalized = fminf(float(QMax), fmaxf(-float(QMax), values[i] / scale));
            if constexpr (QMax == 127)
                output[row * columns + column] = static_cast<Output>(nearbyintf(normalized));
            else
                output[row * columns + column] = Output(normalized);
        }
    }
    if constexpr (ValuesPerThread == 256) {
        for (int64_t column = threadIdx.x + 65536; column < columns; column += 256) {
            const float value = float(input[row * columns + column]);
            const float normalized = fminf(float(QMax), fmaxf(-float(QMax), value / scale));
            if constexpr (QMax == 127)
                output[row * columns + column] = static_cast<Output>(nearbyintf(normalized));
            else
                output[row * columns + column] = Output(normalized);
        }
    }
}

// Usually four independent tokens per workgroup, with wave-local reduction.
// Very small grids use four waves per token to shorten the per-thread work.
// Adjacent BF16 values per lane enable 16-byte loads and 8-byte stores.
template <typename Output, int QMax, int Columns, int ThreadsPerRow = 64>
__global__ void quantize_wave(const c10::BFloat16* __restrict__ input,
                              Output* __restrict__ output, float* __restrict__ scales,
                              const int32_t* __restrict__ masked_m,
                              uint32_t rows, uint32_t total_rows, int rows_log2) {
    const uint32_t row = uint32_t(blockIdx.x) * (256 / ThreadsPerRow) + threadIdx.x / ThreadsPerRow;
    if (row >= total_rows) return;
    const uint32_t expert = rows_log2 >= 0 ? row >> rows_log2 : row / rows;
    const uint32_t token = rows_log2 >= 0 ? row & (rows - 1) : row % rows;
    if (int32_t(token) >= masked_m[expert]) return;
    const int lane = threadIdx.x & (ThreadsPerRow - 1);
    constexpr int Width = Columns / ThreadsPerRow >= 8 ? 8 : 4;
    constexpr int Packs = Columns / (ThreadsPerRow * Width);
    float values[Packs][Width];
    float maximum = 0.0f;
    using words = uint16_t __attribute__((ext_vector_type(Width)));
    #pragma unroll
    for (int i = 0; i < Packs; ++i) {
        const auto bits = *reinterpret_cast<const words*>(input + int64_t(row) * Columns + i * (ThreadsPerRow * Width) + lane * Width);
        #pragma unroll
        for (int j = 0; j < Width; ++j) {
            values[i][j] = __uint_as_float(uint32_t(bits[j]) << 16);
            maximum = fmaxf(maximum, fabsf(values[i][j]));
        }
    }
    #pragma unroll
    for (int offset = 32; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 64));
    if constexpr (ThreadsPerRow == 256) {
        __shared__ float wave_maxima[4];
        if ((lane & 63) == 0) wave_maxima[lane / 64] = maximum;
        __syncthreads();
        maximum = fmaxf(fmaxf(wave_maxima[0], wave_maxima[1]),
                        fmaxf(wave_maxima[2], wave_maxima[3]));
    }
    const float scale = fmaxf(maximum, 1.e-4f) * (1.f / QMax);
    if (!lane) scales[row] = scale;
    #pragma unroll
    for (int i = 0; i < Packs; ++i) {
        float v[Width];
        #pragma unroll
        for (int j = 0; j < Width; ++j)
            v[j] = fminf(float(QMax), fmaxf(-float(QMax), values[i][j] / scale));
        uint32_t packed[Width / 4] = {};
        #pragma unroll
        for (int group = 0; group < Width / 4; ++group) {
            if constexpr (QMax == 127) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    packed[group] |= uint32_t(uint8_t(int8_t(nearbyintf(v[group * 4 + j])))) << (j * 8);
            } else {
#if defined(__gfx938__) || defined(__gfx946__)
                packed[group] = __builtin_hcu_cvt_pk_fp8_f32(v[group * 4], v[group * 4 + 1], packed[group], false);
                packed[group] = __builtin_hcu_cvt_pk_fp8_f32(v[group * 4 + 2], v[group * 4 + 3], packed[group], true);
#else
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    packed[group] |= uint32_t(Output(v[group * 4 + j]).x) << (j * 8);
#endif
            }
        }
        auto* destination = output + int64_t(row) * Columns + i * (ThreadsPerRow * Width) + lane * Width;
        if constexpr (Width == 8)
            *reinterpret_cast<uint64_t*>(destination) = uint64_t(packed[0]) | (uint64_t(packed[1]) << 32);
        else
            *reinterpret_cast<uint32_t*>(destination) = packed[0];
    }
}

template <typename Output, int QMax, int Columns = 256>
inline bool launch_wave(torch::Tensor input, torch::Tensor mask, torch::Tensor output,
                        torch::Tensor scales, hipStream_t stream) {
    // Contiguous views may still have an unaligned storage offset.
    if ((reinterpret_cast<uintptr_t>(input.data_ptr()) & 15) ||
        (reinterpret_cast<uintptr_t>(output.data_ptr()) & 7)) return false;
    if (input.size(2) == Columns) {
        const uint32_t rows = input.size(1);
        const int rows_log2 = (rows & (rows - 1)) == 0 ? __builtin_ctz(rows) : -1;
        if constexpr (Columns >= 1024) {
            if (input.size(0) * input.size(1) <= 64) {
                hipLaunchKernelGGL((quantize_wave<Output, QMax, Columns, 256>),
                    dim3(input.size(0) * input.size(1)), dim3(256), 0, stream,
                    input.data_ptr<c10::BFloat16>(), output.data_ptr<Output>(), scales.data_ptr<float>(),
                    mask.data_ptr<int32_t>(), rows, input.size(0) * input.size(1), rows_log2);
                return true;
            }
        }
        hipLaunchKernelGGL((quantize_wave<Output, QMax, Columns>),
            dim3((input.size(0) * input.size(1) + 3) / 4), dim3(256), 0, stream,
            input.data_ptr<c10::BFloat16>(), output.data_ptr<Output>(), scales.data_ptr<float>(),
            mask.data_ptr<int32_t>(), rows, input.size(0) * input.size(1), rows_log2);
        return true;
    }
    if constexpr (Columns < 8192)
        return launch_wave<Output, QMax, Columns * 2>(input, mask, output, scales, stream);
    return false;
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
                scales.size(2) == 1,
                "output scales must be FP32 [E,M,1] (per-token)");
    TORCH_CHECK(mask.scalar_type() == at::kInt && mask.numel() == input.size(0),
                "masked_m must have E int32 elements");
    const int64_t blocks = input.size(0) * input.size(1);
    TORCH_CHECK(blocks <= 2147483647LL, "quant grid is too large");
}

template <typename Output, int QMax, int ValuesPerThread = 1>
inline void launch_typed(torch::Tensor input, torch::Tensor mask,
                         torch::Tensor output, torch::Tensor scales, hipStream_t stream) {
    if (input.size(2) > ValuesPerThread * 256) {
        if constexpr (ValuesPerThread < 256) {
            launch_typed<Output, QMax, ValuesPerThread * 2>(input, mask, output, scales, stream);
            return;
        }
    }
    hipLaunchKernelGGL((quantize<Output, QMax, ValuesPerThread>),
        dim3(input.size(0) * input.size(1)), dim3(256), 0, stream,
        input.data_ptr<c10::BFloat16>(), output.data_ptr<Output>(),
        scales.data_ptr<float>(), mask.data_ptr<int32_t>(), input.size(1), input.size(2));
}

inline void launch(torch::Tensor input, torch::Tensor mask,
                   torch::Tensor output, torch::Tensor scales, bool int8) {
    const c10::DeviceGuard guard(input.device());
    if (!input.size(0) || !input.size(1)) return;
    const hipStream_t stream = at::cuda::getCurrentHIPStream();
    if (int8) {
        if (!launch_wave<int8_t, 127>(input, mask, output, scales, stream))
            launch_typed<int8_t, 127>(input, mask, output, scales, stream);
    } else {
        if (!launch_wave<c10::Float8_e4m3fn, 448>(input, mask, output, scales, stream))
            launch_typed<c10::Float8_e4m3fn, 448>(input, mask, output, scales, stream);
    }
    const auto error = hipGetLastError();
    TORCH_CHECK(error == hipSuccess, "quant kernel launch failed: ", hipGetErrorString(error));
}
} // namespace deepgemm::masked_act_quant
