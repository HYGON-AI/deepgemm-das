// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

#include <optional>

#include <torch/extension.h>

namespace deepgemm::mega_mhc {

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
              const int& shared_sf_block_m);

// 打包投影权重供后续调用复用。fn 变化后需重新打包。
torch::Tensor mega_mhc_prepare_fn(const torch::Tensor& fn);

}  // namespace deepgemm::mega_mhc

#define MEGA_MHC_PYBIND \
    m.def("mega_mhc", &deepgemm::mega_mhc::mega_mhc, "mega_mhc (Mega mHC seam)", \
        py::arg("x"), \
        py::arg("residual"), \
        py::arg("shifted_prev_mix"), \
        py::arg("post_mix"), \
        py::arg("comb_res_mix"), \
        py::arg("fn"), \
        py::arg("mix_scales"), \
        py::arg("mix_bases"), \
        py::arg("hc_mult"), \
        py::arg("hc_norm_eps"), \
        py::arg("hc_pre_eps"), \
        py::arg("hc_post_scale"), \
        py::arg("sinkhorn_eps"), \
        py::arg("num_sinkhorn_iters"), \
        py::arg("rmsnorm_weight"), \
        py::arg("rmsnorm_eps"), \
        py::arg("rmsnorm_scale"), \
        py::arg("new_residual"), \
        py::arg("new_prev_mix"), \
        py::arg("new_post_mix"), \
        py::arg("new_comb_res_mix"), \
        py::arg("y_bf16") = std::nullopt, \
        py::arg("y_fp8") = std::nullopt, \
        py::arg("y_gemm_sf") = std::nullopt, \
        py::arg("y_routed_sf") = std::nullopt, \
        py::arg("y_shared_sf") = std::nullopt, \
        py::arg("fn_packed") = std::nullopt, \
        py::arg("shared_sf_block_m") = 0); \
    m.def("mega_mhc_prepare_fn", &deepgemm::mega_mhc::mega_mhc_prepare_fn, \
        "pack mega_mhc projection weights once for reuse", \
        py::arg("fn"));
