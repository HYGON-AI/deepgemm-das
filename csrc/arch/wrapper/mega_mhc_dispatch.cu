// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// 校验张量参数，并选择和发射 Mega-MHC 内核。

#include "arch_dispatch.h"

#include "mega_mhc.h"
#include "mega_mhc_launch_args.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace deepgemm::mega_mhc {

namespace {

constexpr int kMinHiddenHost = 32;
constexpr int kMaxHiddenHost = 32768;
constexpr int kMaxSlotsHost = 160;
// 每个 lane 用一条 16 字节加载指令读取打包记录。
constexpr int kPackedFnAlignment = kPackedFnLaneBytes;

constexpr int ceil_div(int a, int b) { return (a + b - 1) / b; }

// 打包与校验共用同一权重布局。
std::array<int64_t, 6> packed_fn_shape(int64_t hidden) {
  return {hidden / kChunkH, kNumRoutes, kPackedFnOperands,
          kPackedFnLanes, kPackedFnHalves, kPackedFnValuesPerHalf};
}

bool has_packed_fn_shape(const torch::Tensor& tensor, int64_t hidden) {
  const auto shape = packed_fn_shape(hidden);
  if (tensor.dim() != static_cast<int64_t>(shape.size())) return false;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (tensor.size(static_cast<int64_t>(i)) != shape[i]) return false;
  }
  return true;
}

// ---- 归约实例的形状约束 ----

constexpr int kStandardColsPerRound = kNumThreads * kReduceVectorWidth;
// Shifted 归约中由一个 wave 执行门控。
constexpr int kShiftedColsPerRound =
    (kNumThreads - kReduceGateThreads) * kReduceVectorWidth;
constexpr int kWideNormalColsPerRound = kWideReduceThreads * kReduceVectorWidth;
constexpr int kWideShiftedColsPerRound =
    (kWideReduceThreads - kReduceGateThreads) * kReduceVectorWidth;
constexpr int kWave4ColsPerRound = 64 * kReduceVectorWidth;

// 与 launch_standard_reduce 的实例保持一致。轮数为 0 时使用运行时循环。
constexpr int kNormalRoundsInstances = 5;
constexpr int kShiftedRoundsInstances = 5;

constexpr bool rounds_instance_available(int rounds, bool shifted) {
  const int limit = shifted ? kShiftedRoundsInstances : kNormalRoundsInstances;
  return rounds >= 2 && rounds <= limit;
}

constexpr int standard_rounds(int hidden, bool shifted) {
  return ceil_div(hidden, shifted ? kShiftedColsPerRound : kStandardColsPerRound);
}

// 每个分片应在一轮内处理完，并保留完整的 FP8 缩放分组。
constexpr bool split_h_fits(int hidden, bool emit_fp8) {
  if (hidden > kShiftedReduceSplits * kStandardColsPerRound) return false;
  if (hidden % (kShiftedReduceSplits * kReduceVectorWidth) != 0) return false;
  return !emit_fp8 || hidden % (kShiftedReduceSplits * 128) == 0;
}

// Wide Normal 提供一轮和两轮实例。
constexpr bool wide_normal_fits(int hidden) {
  return hidden <= 2 * kWideNormalColsPerRound;
}

// Wide Shifted 只在第二轮屏蔽越界元素，第一轮必须是完整块。
constexpr bool wide_shifted_fits(int hidden) {
  return hidden > kWideShiftedColsPerRound && hidden <= 2 * kWideShiftedColsPerRound;
}

// 每个 wave 处理完整轮次及对应的全部缩放分组。
constexpr bool wave4_fits(int hidden) { return hidden % kWave4ColsPerRound == 0; }

// ---- 分派阈值 ----

constexpr int kSplitHMinCols = 4096;
constexpr int kWideMinCtasPerCu = 1;
constexpr int kMediumBatchMaxTokens = 256;
constexpr int kWave4MinTokens = 8192;
constexpr int kUnrollMinTokens = 64;
constexpr int kResidencyLdsBytes = 8 * 1024;
constexpr int kResidencyMaxTokens = 8192;
constexpr int kMultiFrameSlots = 4;
constexpr int kMultiFrameMinTokens = 1025;

// 每个槽位包含至少两帧，且各槽位帧数相同。
int multi_frame_slots(int frames) {
  for (int slots = std::min(kMultiFrameSlots, frames / 2); slots >= 2; --slots)
    if (frames % slots == 0) return slots;
  return 0;
}

// 按 H32 块等分，使 CTA 数接近目标值。
int choose_splits(int hidden, int num_m_blocks, int num_sms) {
  const int total = hidden / kChunkH;
  const int target = std::max(1, (8 * num_sms + num_m_blocks - 1) / num_m_blocks);
  // token 网格较小时，提高目标 CTA 数以增加并行度。
  const int floor_splits = num_m_blocks <= 2 ? 80 : (num_m_blocks <= 64 ? 40 : 1);
  const int want = std::max(target, floor_splits);
  // 输入至少有两块时，每个 CTA 至少处理两块。
  const int cap = std::min(kMaxSlotsHost, std::max(1, total / 2));
  int best = 1;
  for (int d = 1; d <= total && d <= cap; ++d) {
    if (total % d != 0) continue;
    best = d;
    if (d >= want) break;
  }
  return best;
}

template <typename GridSize>
MainPlan select_main_plan(int num_tokens, int hidden, int num_sms, bool gfx936,
                          bool bw1101, bool bf16_only, bool m1_aligned,
                          const GridSize (&max_grid_size)[3]) {
  const int num_m_blocks = (num_tokens + kBlockM16 - 1) / kBlockM16;
  // 单帧 M16 CTA 处理 128 列。
  const int m16_frames = hidden % kFrameM16 == 0 ? hidden / kFrameM16 : 0;
  const bool main_m16 = gfx936 && m16_frames >= 1 && m16_frames <= kMaxSlotsHost;
  const int mf_slots = main_m16 ? multi_frame_slots(m16_frames) : 0;
  const bool multi_frame = mf_slots > 0 && num_tokens >= kMultiFrameMinTokens;
  int num_splits = multi_frame ? mf_slots
                              : (main_m16 ? m16_frames
                                          : choose_splits(hidden, num_m_blocks, num_sms));
  // M1/H64 的 LDS 向量加载要求缓冲区对齐，支持 32 列尾块。
  constexpr int kFrameM1H64Host = 64;
  const bool main_m1h64 = gfx936 && num_tokens == 1 && m1_aligned;
  if (main_m1h64)
    num_splits = (hidden + kFrameM1H64Host - 1) / kFrameM1H64Host;
  // 设备网格尺寸允许时，将 M16 CTA 按八个一组组织。
  const bool grouped = main_m16 && !main_m1h64 && !multi_frame &&
      num_splits >= 8 && num_splits % 8 == 0 && max_grid_size[0] >= 8 &&
      static_cast<int64_t>(max_grid_size[1]) >= num_m_blocks &&
      static_cast<int64_t>(max_grid_size[2]) >= num_splits / 8;
  bool compact_split = false;
  // BW1101 可选择分片更少的紧凑块，减少 M32 填充。
  const int64_t m32 = (int64_t(num_tokens) + kBlockM - 1) / kBlockM;
  const int64_t m16 = (int64_t(num_tokens) + kBlockM16 - 1) / kBlockM16;
  const int half = num_splits / 2;
  if (bw1101 &&
      bf16_only &&
      m32 < m16 && m16 < 2 * m32 && 3 * m16 <= 5 * m32 &&
      num_splits % 2 == 0 && half > 0 && hidden % (half * kChunkH) == 0 &&
      m32 * num_splits > 2 * num_sms && m16 * half > 2 * num_sms &&
      m16 * half <= 4 * num_sms) {
    compact_split = true;
    num_splits = half;
  }
  // BF16 网格较稀疏时，从合法的 H32 划分中联合选择块形状和分片数。
  if (bw1101 &&
      bf16_only &&
      m32 <= num_sms / 2) {
    const int chunks = hidden / kChunkH;
    const bool use_m16 = 3 * m16 <= 5 * m32;
    int cap = std::min(kMaxSlotsHost, chunks / 4);
    if (use_m16) cap = std::min<int64_t>(cap, 4 * num_sms / m16);
    const int want = use_m16 ? cap : std::max<int64_t>(16, (num_sms + m32 - 1) / m32);
    int selected = 0;
    for (int d = 1; d <= cap; ++d) {
      if (chunks % d != 0) continue;
      selected = d;
      if (d >= want) break;
    }
    if (selected > 0 && (use_m16 ? m16 : m32) * selected >= num_sms) {
      num_splits = selected;
      compact_split = use_m16;
    }
  }
  if (main_m1h64)
    return {MainTile::M1H64, num_splits, 1, num_splits, 1, 1, false, true};
  if (compact_split)
    return {MainTile::BW1101M16, num_splits, 1, num_m_blocks, num_splits, 1, false,
            num_tokens % kBlockM16 == 0};
  if (main_m16) {
    const int frames = m16_frames / num_splits;
    const bool full_tokens = num_tokens % kBlockM16 == 0;
    if (grouped)
      return {MainTile::M16, num_splits, frames, 8, num_m_blocks, num_splits / 8, true, full_tokens};
    return {MainTile::M16, num_splits, frames, num_m_blocks, num_splits, 1, false, full_tokens};
  }
  return {MainTile::M32, num_splits, 1, static_cast<int>(m32), num_splits, 1, false,
          num_tokens % kBlockM == 0};
}

constexpr int reduce_rounds(int hidden, int workers) {
  const int stride = workers * kReduceVectorWidth;
  return (hidden + stride - 1) / stride;
}

int small_grid_token_limit(int num_sms, bool gfx936) {
  return gfx936 ? num_sms : num_sms / 4;
}

// gfx936 的 Grouped 路径为部分输出模式预留 LDS，以限制驻留度。
bool grouped_wants_lds_reserve(int hidden, bool shifted, bool emit_fp8) {
  if (!(!emit_fp8 || shifted)) return false;
  return hidden != 5120 || (shifted && emit_fp8);
}

ReducePlan select_reduce_plan(int num_tokens, int hidden, int num_sms, int num_slots,
                              bool gfx936, bool shifted, bool emit_fp8, bool write_bf16,
                              bool vector_aligned) {
  const PartialMode partial =
      num_slots <= kMaxDirectSlots ? PartialMode::Direct : PartialMode::Grouped;
  const int small_grid = small_grid_token_limit(num_sms, gfx936);
  if (shifted && vector_aligned) {
    if (num_tokens <= small_grid && hidden >= kSplitHMinCols && split_h_fits(hidden, emit_fp8))
      return {ReduceTile::SplitH, partial, 0, 0, !write_bf16};
    if (gfx936 && num_tokens > kWideMinCtasPerCu * num_sms &&
        num_tokens <= kMediumBatchMaxTokens && partial == PartialMode::Grouped &&
        wide_shifted_fits(hidden))
      return {ReduceTile::Wide, partial,
              reduce_rounds(hidden, kWideReduceThreads - kReduceGateThreads), 0, !write_bf16};
    if (num_tokens >= kWave4MinTokens && wave4_fits(hidden) &&
        (emit_fp8 || partial == PartialMode::Direct))
      return {ReduceTile::Wave4, partial, 0, 0, !write_bf16};
  }
  if (!shifted && wide_normal_fits(hidden)) {
    const int wide_limit = gfx936 ? kMediumBatchMaxTokens : small_grid;
    const bool bw1101_h5120_fp8 = !gfx936 && hidden == 5120 && emit_fp8;
    if (!bw1101_h5120_fp8 && num_tokens <= wide_limit)
      return {ReduceTile::Wide, partial, reduce_rounds(hidden, kWideReduceThreads), 0, false};
  }
  const int std_rounds = standard_rounds(hidden, shifted);
  const bool unroll = rounds_instance_available(std_rounds, shifted) &&
      (num_tokens >= kUnrollMinTokens || (!shifted && std_rounds == 2));
  const int rounds = unroll ? std_rounds : 0;
  int lds_bytes = 0;
  if (gfx936 && rounds != 0) {
    const bool reserve = partial == PartialMode::Direct
        ? num_tokens < kResidencyMaxTokens
        : grouped_wants_lds_reserve(hidden, shifted, emit_fp8);
    if (reserve) lds_bytes = kResidencyLdsBytes;
  }
  const bool needs_bf16_scratch = !write_bf16 && (shifted || rounds == 0);
  return {ReduceTile::Standard, partial, rounds, lds_bytes, needs_bf16_scratch};
}

// 16 字节向量读写的对齐要求。
bool aligned_16b(const void* ptr) {
  return ptr == nullptr || (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

}  // namespace

void mega_mhc(const torch::Tensor& x,
              const torch::Tensor& residual,
              const std::optional<torch::Tensor>& shifted_prev_mix,
              const torch::Tensor& post_mix,
              const torch::Tensor& comb_res_mix,
              const torch::Tensor& fn,
              const torch::Tensor& mix_scales,
              const torch::Tensor& mix_bases,
              const int& hc_mult,
              const float& hc_norm_eps,
              const float& hc_pre_eps,
              const float& hc_post_scale,
              const float& sinkhorn_eps,
              const int& num_sinkhorn_iters,
              const torch::Tensor& rmsnorm_weight,
              const float& rmsnorm_eps,
              const float& rmsnorm_scale,
              const torch::Tensor& new_residual,
              const std::optional<torch::Tensor>& new_prev_mix,
              const torch::Tensor& new_post_mix,
              const torch::Tensor& new_comb_res_mix,
              const std::optional<torch::Tensor>& y_bf16,
              const std::optional<torch::Tensor>& y_fp8,
              const std::optional<torch::Tensor>& y_gemm_sf,
              const std::optional<torch::Tensor>& y_routed_sf,
              const std::optional<torch::Tensor>& y_shared_sf,
              const std::optional<torch::Tensor>& fn_packed,
              const int& shared_sf_block_m) {
  const bool is_shifted = shifted_prev_mix.has_value();
  TORCH_CHECK(is_shifted == new_prev_mix.has_value(),
              "mega_mhc: shifted_prev_mix and new_prev_mix must both be given or both be None");
  TORCH_CHECK(y_routed_sf.has_value() == y_shared_sf.has_value(),
              "mega_mhc: y_routed_sf and y_shared_sf must be given together");
  TORCH_CHECK(!(y_gemm_sf.has_value() && y_routed_sf.has_value()),
              "mega_mhc: supply either y_gemm_sf or (y_routed_sf, y_shared_sf)");
  TORCH_CHECK(y_bf16.has_value() || y_fp8.has_value(),
              "mega_mhc: at least one of y_bf16 / y_fp8 must be requested");
  TORCH_CHECK(y_fp8.has_value() == (y_gemm_sf.has_value() || y_routed_sf.has_value()),
              "mega_mhc: the FP8 output requires its scaling factors");
  TORCH_CHECK(y_shared_sf.has_value() ? shared_sf_block_m > 0 : shared_sf_block_m == 0,
              "mega_mhc: shared_sf_block_m must be > 0 exactly when y_shared_sf is given");

  const int num_tokens = static_cast<int>(x.size(0));
  const int hidden = static_cast<int>(x.size(1));
  TORCH_CHECK(x.is_cuda(), "mega_mhc: tensors must be on a HIP device");
  TORCH_CHECK(x.dim() == 2, "mega_mhc: x must be [T, H]");
  TORCH_CHECK(hidden > 0, "mega_mhc: H must be positive");
  if (num_tokens == 0) return;

  // 在输入所在设备上查询设备属性和当前流。
  const c10::cuda::CUDAGuard device_guard(x.device());

  TORCH_CHECK(hc_mult == kNumRoutes, "mega_mhc: hc_mult must be 4, got ", hc_mult);
  TORCH_CHECK(residual.dim() == 3 && residual.size(0) == num_tokens &&
                  residual.size(1) == hc_mult && residual.size(2) == hidden,
              "mega_mhc: residual must be [T, hc_mult, H] matching x");
  TORCH_CHECK(post_mix.sizes() == torch::IntArrayRef({num_tokens, hc_mult, 1}),
              "mega_mhc: post_mix must be [T, hc_mult, 1]");
  TORCH_CHECK(comb_res_mix.sizes() ==
                  torch::IntArrayRef({num_tokens, hc_mult, hc_mult}),
              "mega_mhc: comb_res_mix must be [T, hc_mult, hc_mult]");
  TORCH_CHECK(fn.sizes() == torch::IntArrayRef({kNumHCOutputs, kNumRoutes * hidden}),
              "mega_mhc: fn must be [hc_mult*(hc_mult+2), hc_mult*H]");
  TORCH_CHECK(mix_scales.numel() == 3, "mega_mhc: mix_scales must be [3]");
  TORCH_CHECK(mix_bases.numel() == kNumHCOutputs,
              "mega_mhc: mix_bases must be [hc_mult*(hc_mult+2)]");
  TORCH_CHECK(rmsnorm_weight.numel() == hidden, "mega_mhc: rmsnorm_weight must be [H]");
  TORCH_CHECK(num_sinkhorn_iters >= 1, "mega_mhc: num_sinkhorn_iters must be >= 1");
  TORCH_CHECK(hidden % kChunkH == 0,
              "mega_mhc: H must be a multiple of ", kChunkH, ", got ", hidden);
  TORCH_CHECK(hidden <= kMaxHiddenHost, "mega_mhc: H must be <= ", kMaxHiddenHost,
              " (sanity bound), got ", hidden);
  TORCH_CHECK(new_residual.sizes() == residual.sizes(),
              "mega_mhc: new_residual must have the residual shape");
  TORCH_CHECK(new_post_mix.sizes() == post_mix.sizes(),
              "mega_mhc: new_post_mix must have the post_mix shape");
  TORCH_CHECK(new_comb_res_mix.sizes() == comb_res_mix.sizes(),
              "mega_mhc: new_comb_res_mix must have the comb_res_mix shape");
  if (is_shifted) {
    const auto& prev = shifted_prev_mix.value();
    TORCH_CHECK(prev.dim() == 3 && prev.size(0) == num_tokens &&
                    prev.size(1) == hc_mult && prev.size(2) == 1,
                "mega_mhc: shifted_prev_mix must be [T, hc_mult, 1]");
    TORCH_CHECK(new_prev_mix->sizes() == prev.sizes(),
                "mega_mhc: new_prev_mix must have the shifted_prev_mix shape");
  }

  const auto device = x.device();
  const auto check_dense = [&](const torch::Tensor& tensor, const torch::ScalarType& dtype,
                               const char* name) {
    TORCH_CHECK(tensor.scalar_type() == dtype, "mega_mhc: ", name, " has the wrong dtype");
    TORCH_CHECK(tensor.is_contiguous(), "mega_mhc: ", name, " must be contiguous");
    TORCH_CHECK(tensor.device() == device, "mega_mhc: ", name, " is on another device");
  };
  check_dense(x, torch::kBFloat16, "x");
  check_dense(residual, torch::kBFloat16, "residual");
  check_dense(new_residual, torch::kBFloat16, "new_residual");
  check_dense(post_mix, torch::kFloat, "post_mix");
  check_dense(comb_res_mix, torch::kFloat, "comb_res_mix");
  check_dense(fn, torch::kFloat, "fn");
  check_dense(mix_scales, torch::kFloat, "mix_scales");
  check_dense(mix_bases, torch::kFloat, "mix_bases");
  check_dense(new_post_mix, torch::kFloat, "new_post_mix");
  check_dense(new_comb_res_mix, torch::kFloat, "new_comb_res_mix");
  check_dense(rmsnorm_weight, torch::kBFloat16, "rmsnorm_weight");
  if (is_shifted) {
    check_dense(shifted_prev_mix.value(), torch::kFloat, "shifted_prev_mix");
    check_dense(new_prev_mix.value(), torch::kFloat, "new_prev_mix");
  }
  if (y_bf16.has_value()) {
    TORCH_CHECK(y_bf16->sizes() == x.sizes(), "mega_mhc: y_bf16 must be [T, H]");
    check_dense(y_bf16.value(), torch::kBFloat16, "y_bf16");
  }
  if (y_fp8.has_value()) {
    TORCH_CHECK(y_fp8->sizes() == x.sizes(), "mega_mhc: y_fp8 must be [T, H]");
    check_dense(y_fp8.value(), torch::kFloat8_e4m3fn, "y_fp8");
    TORCH_CHECK(hidden % kNumThreads == 0 && hidden % 128 == 0,
                "mega_mhc: the FP8 path needs H divisible by 256 and 128, got ", hidden);
  }
  const auto check_sf = [&](const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.dim() == 2 && tensor.size(0) == num_tokens &&
                    tensor.size(1) == hidden / 128,
                "mega_mhc: ", name, " must be [T, H/128]");
    TORCH_CHECK(tensor.scalar_type() == torch::kInt, "mega_mhc: ", name, " must be int32");
    TORCH_CHECK(tensor.device() == device, "mega_mhc: ", name, " is on another device");
  };
  if (y_gemm_sf.has_value()) {
    check_sf(y_gemm_sf.value(), "y_gemm_sf");
    TORCH_CHECK(y_gemm_sf->stride(0) == 1 && y_gemm_sf->stride(1) >= num_tokens,
                "mega_mhc: y_gemm_sf must be column-major with stride(1) >= T");
  }
  if (y_routed_sf.has_value()) {
    check_sf(y_routed_sf.value(), "y_routed_sf");
    TORCH_CHECK(y_routed_sf->is_contiguous(), "mega_mhc: y_routed_sf must be contiguous");
  }
  int shared_sf_stride1 = 0;
  if (y_shared_sf.has_value()) {
    check_sf(y_shared_sf.value(), "y_shared_sf");
    const int64_t align_block = ((shared_sf_block_m + 127) / 128) * 128;
    const int64_t required_rows =
        ((num_tokens + shared_sf_block_m - 1) / shared_sf_block_m) * align_block;
    TORCH_CHECK(y_shared_sf->stride(0) == 1 && y_shared_sf->stride(1) >= required_rows,
                "mega_mhc: y_shared_sf must be column-major with stride(1) >= required rows (",
                required_rows, ")");
    const int64_t required_elements =
        y_shared_sf->storage_offset() + required_rows +
        (hidden / 128 - 1) * y_shared_sf->stride(1);
    TORCH_CHECK(static_cast<uint64_t>(required_elements) * y_shared_sf->element_size() <=
                    y_shared_sf->storage().nbytes(),
                "mega_mhc: y_shared_sf storage is too small for the shared SF layout");
    shared_sf_stride1 = static_cast<int>(y_shared_sf->stride(1));
  }

  if (fn_packed.has_value()) {
    const auto& packed = fn_packed.value();
    TORCH_CHECK(packed.device() == x.device(), "mega_mhc: fn_packed is on another device");
    TORCH_CHECK(packed.scalar_type() == torch::kBFloat16 && packed.is_contiguous() &&
                    has_packed_fn_shape(packed, hidden),
                "mega_mhc: invalid fn_packed; regenerate it with mega_mhc_prepare_fn");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(packed.data_ptr()) & (kPackedFnAlignment - 1)) == 0u,
                "mega_mhc: fn_packed must be 16-byte aligned; regenerate it with "
                "mega_mhc_prepare_fn");
  }

  // 校验输入后确定发射尺寸。
  const auto* device_prop = at::cuda::getCurrentDeviceProperties();
  const int num_sms = device_prop->multiProcessorCount;
  const auto dg_arch = ::deepgemm::arch::from_name(device_prop->gcnArchName);
  const bool gfx936 = dg_arch == ::deepgemm::arch::Arch::kGfx936;
  const bool gfx938 = dg_arch == ::deepgemm::arch::Arch::kGfx938;
  const bool bw1101 = gfx938 && num_sms == 64;

  bool m1_aligned = false;
  if (gfx936 && num_tokens == 1) {
    m1_aligned = aligned_16b(x.data_ptr()) && aligned_16b(residual.data_ptr()) &&
                 aligned_16b(new_residual.data_ptr()) && aligned_16b(post_mix.data_ptr()) &&
                 aligned_16b(comb_res_mix.data_ptr()) && aligned_16b(rmsnorm_weight.data_ptr());
    if (m1_aligned && is_shifted) m1_aligned = aligned_16b(shifted_prev_mix->data_ptr());
    if (m1_aligned && is_shifted && y_bf16.has_value())
      m1_aligned = aligned_16b(y_bf16->data_ptr());
  }
  const MainPlan main = select_main_plan(num_tokens, hidden, num_sms, gfx936, bw1101,
                                        y_bf16.has_value() && !y_fp8.has_value(), m1_aligned,
                                        device_prop->maxGridSize);
  // M1/H64 可在末尾使用 32 列分片。
  TORCH_CHECK(main.tile == MainTile::M1H64 || hidden % (main.num_splits * kChunkH) == 0,
              "mega_mhc: internal split selection produced an illegal split count");

  // ---- 临时工作区 ----
  const int num_slots = main.num_splits;
  const int64_t partial_bytes =
      static_cast<int64_t>(num_tokens) * num_slots * kSlotsPerToken * sizeof(float);
  // 临时工作区满足向量对齐。单独检查调用方提供的输出视图。
  const bool vector_aligned = aligned_16b(rmsnorm_weight.data_ptr()) &&
      (!y_bf16.has_value() || aligned_16b(y_bf16->data_ptr())) &&
      (!y_fp8.has_value() || (reinterpret_cast<uintptr_t>(y_fp8->data_ptr()) & 7) == 0);
  const ReducePlan reduce = select_reduce_plan(num_tokens, hidden, num_sms, num_slots, gfx936,
                                                is_shifted, y_fp8.has_value(), y_bf16.has_value(),
                                                vector_aligned);
  const int64_t bf16_scratch_bytes =
      reduce.needs_bf16_scratch ? static_cast<int64_t>(num_tokens) * hidden * kBf16Bytes : 0;
  // 只为逐次打包路径预留打包缓冲。
  const int64_t fn_packed_bytes = fn_packed.has_value()
      ? 0
      : (static_cast<int64_t>(hidden) / kChunkH) * kPackedFnChunkBytes;
  auto scratch = torch::empty({partial_bytes + bf16_scratch_bytes +
                              kPackedFnAlignment + fn_packed_bytes},
                             x.options().dtype(torch::kByte));
  void* partial_ptr = scratch.data_ptr();
  void* u_io_ptr = nullptr;
  if (y_bf16.has_value())
    u_io_ptr = y_bf16->data_ptr();
  else if (reduce.needs_bf16_scratch)
    u_io_ptr = static_cast<char*>(scratch.data_ptr()) + partial_bytes;

  MegaMhcLaunchArgs args{};
  args.x = x.data_ptr();
  args.residual = residual.data_ptr();
  args.prev_mix = is_shifted ? shifted_prev_mix->data_ptr() : nullptr;
  args.post_mix = post_mix.data_ptr();
  args.comb_mix = comb_res_mix.data_ptr();
  args.fn = fn.data_ptr();
  args.mix_scales = mix_scales.data_ptr();
  args.mix_bases = mix_bases.data_ptr();
  args.rmsnorm_weight = rmsnorm_weight.data_ptr();
  args.new_residual = new_residual.data_ptr();
  args.u_io = u_io_ptr;
  args.new_prev_mix = is_shifted ? new_prev_mix->data_ptr() : nullptr;
  args.new_post_mix = new_post_mix.data_ptr();
  args.new_comb_mix = new_comb_res_mix.data_ptr();
  args.y_fp8 = y_fp8.has_value() ? y_fp8->data_ptr() : nullptr;
  args.y_gemm_sf = y_gemm_sf.has_value() ? y_gemm_sf->data_ptr() : nullptr;
  args.y_routed_sf = y_routed_sf.has_value() ? y_routed_sf->data_ptr() : nullptr;
  args.y_shared_sf = y_shared_sf.has_value() ? y_shared_sf->data_ptr() : nullptr;
  const int64_t fn_off =
      ((partial_bytes + bf16_scratch_bytes + kPackedFnAlignment - 1) / kPackedFnAlignment) *
      kPackedFnAlignment;
  args.fn_packed = fn_packed.has_value()
                      ? const_cast<void*>(fn_packed->data_ptr())
                      : static_cast<void*>(static_cast<char*>(scratch.data_ptr()) + fn_off);
  args.pack_fn = fn_packed.has_value() ? 0 : 1;
  args.partial = partial_ptr;
  args.num_tokens = num_tokens;
  args.hidden = hidden;
  args.main = main;
  args.reduce = reduce;
  args.gemm_sf_stride1 = y_gemm_sf.has_value() ? static_cast<int>(y_gemm_sf->stride(1)) : 0;
  args.shared_sf_block_m = shared_sf_block_m;
  args.shared_sf_stride1 = shared_sf_stride1;
  args.num_sinkhorn_iters = num_sinkhorn_iters;
  args.hc_norm_eps = hc_norm_eps;
  args.hc_pre_eps = hc_pre_eps;
  args.hc_post_scale = hc_post_scale;
  args.sinkhorn_eps = sinkhorn_eps;
  args.rmsnorm_eps = rmsnorm_eps;
  args.rmsnorm_scale = rmsnorm_scale;
  args.is_shifted = is_shifted;
  args.flags = (y_fp8.has_value() ? kOutputFp8Flag : 0) |
               (y_bf16.has_value() ? kOutputBf16Flag : 0);
  args.stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();

#if defined(DEEPGEMM_ENABLE_GFX936)
  if (gfx936) {
    mega_mhc_launch_gfx936(args);
    return;
  }
#endif
#if defined(DEEPGEMM_ENABLE_GFX938)
  if (gfx938) {
    mega_mhc_launch_gfx938(args);
    return;
  }
#endif
  ::deepgemm::arch::unsupported("mega_mhc");
}

torch::Tensor mega_mhc_prepare_fn(const torch::Tensor& fn) {
  TORCH_CHECK(fn.is_cuda(), "mega_mhc_prepare_fn: fn must be on a HIP device");
  TORCH_CHECK(fn.scalar_type() == torch::kFloat && fn.is_contiguous(),
              "mega_mhc_prepare_fn: fn must be a contiguous float32 tensor");
  TORCH_CHECK(fn.dim() == 2 && fn.size(0) == kNumHCOutputs,
              "mega_mhc_prepare_fn: fn must be [", kNumHCOutputs, ", 4H]");
  TORCH_CHECK(fn.size(1) > 0 && fn.size(1) % kNumRoutes == 0,
              "mega_mhc_prepare_fn: fn.shape[1] must be 4H");
  const int64_t hidden64 = fn.size(1) / kNumRoutes;
  TORCH_CHECK(hidden64 >= kMinHiddenHost && hidden64 <= kMaxHiddenHost &&
                  hidden64 % kChunkH == 0,
              "mega_mhc_prepare_fn: H must be a multiple of ", kChunkH, " in [",
              kMinHiddenHost, ", ", kMaxHiddenHost, "], got ", hidden64);
  const int hidden = static_cast<int>(hidden64);
  const c10::cuda::CUDAGuard device_guard(fn.device());

  const auto shape = packed_fn_shape(hidden64);
  const std::vector<int64_t> shape_vec(shape.begin(), shape.end());
  auto packed = torch::empty(shape_vec, fn.options().dtype(torch::kBFloat16));
  MegaMhcLaunchArgs args{};
  args.fn = static_cast<const void*>(fn.data_ptr());
  args.fn_packed = static_cast<void*>(packed.data_ptr());
  args.hidden = hidden;
  args.pack_fn = 1;
  args.stream = at::cuda::getCurrentCUDAStream(fn.get_device()).stream();

#if defined(DEEPGEMM_ENABLE_GFX936) || defined(DEEPGEMM_ENABLE_GFX938)
  const auto dg_arch = ::deepgemm::arch::current();
#if defined(DEEPGEMM_ENABLE_GFX936)
  if (dg_arch == ::deepgemm::arch::Arch::kGfx936) {
    mega_mhc_pack_fn_gfx936(args);
    return packed;
  }
#endif
#if defined(DEEPGEMM_ENABLE_GFX938)
  if (dg_arch == ::deepgemm::arch::Arch::kGfx938) {
    mega_mhc_pack_fn_gfx938(args);
    return packed;
  }
#endif
#endif
  ::deepgemm::arch::unsupported("mega_mhc_prepare_fn");
}

}  // namespace deepgemm::mega_mhc
