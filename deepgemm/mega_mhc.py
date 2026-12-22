# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""DeepGEMM ``mega_mhc`` 算子的 Python 包装。

保持官方 DeepGEMM 的公开参数、可选输出与返回 ``None`` 的行为。
Split-K、workspace 与 scratch 的几何由内部实现按形状和设备选择。
main/reduce 的实例选择不属于接口保证。
所有输出仍由调用方预分配。

接口参考上游 DeepGEMM 的 ``csrc/apis/mega_mhc.hpp``，参考 Commit
``5081f8513af57e61696de4f4f04b0e707ffb503e``。该引用仅用于接口参考。
"""

from __future__ import annotations

import torch

from . import op


def mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    shifted_prev_mix,
    post_mix: torch.Tensor,
    comb_res_mix: torch.Tensor,
    fn: torch.Tensor,
    mix_scales: torch.Tensor,
    mix_bases: torch.Tensor,
    hc_mult: int,
    hc_norm_eps: float,
    hc_pre_eps: float,
    hc_post_scale: float,
    sinkhorn_eps: float,
    num_sinkhorn_iters: int,
    rmsnorm_weight: torch.Tensor,
    rmsnorm_eps: float,
    rmsnorm_scale: float,
    new_residual: torch.Tensor,
    new_prev_mix,
    new_post_mix: torch.Tensor,
    new_comb_res_mix: torch.Tensor,
    y_bf16=None,
    y_fp8=None,
    y_gemm_sf=None,
    y_routed_sf=None,
    y_shared_sf=None,
    shared_sf_block_m: int = 0,
    fn_packed=None,
):
    """执行 shifted 或 normal 的 mHC，输出下一组 mix 与 RMSNorm 结果。

    形状、dtype、可选输出、``fn_packed`` 格式与 SF 布局的校验都在 host 入口完成。
    本包装只转发参数并返回 ``None``。

    参数：
        x：``[T, H]`` BF16，子层输出。
        residual：``[T, 4, H]`` BF16，多路残差流。
        shifted_prev_mix：``[T, 4, 1]`` FP32，本接缝的 pre 门控。
            normal 模式传 ``None``。normal 用的是本次调用**生成**的 pre 门控。
        post_mix：``[T, 4, 1]`` FP32。
        comb_res_mix：``[T, 4, 4]`` FP32，输入路 i -> 输出路 j。
        fn：``[24, 4H]`` FP32，门控投影。张量必须连续。连续 offset view 也可接受。
        mix_scales：``[3]`` FP32。``mix_bases``：``[24]`` FP32。
        rmsnorm_weight：``[H]`` BF16。
        new_residual / new_post_mix / new_comb_res_mix / new_prev_mix：输出。
            由调用方预先分配。``new_prev_mix`` 与 ``shifted_prev_mix`` 同时给出或同为 ``None``。
        y_bf16：``[T, H]`` BF16 输出，或 ``None``。至少请求 ``y_bf16`` / ``y_fp8`` 之一。
        y_fp8：``[T, H]`` E4M3FN 输出或 ``None``。必须同时给对应的 SF。
        y_gemm_sf：``[T, H/128]`` int32，列主序，或 ``None``。
            列主序要求 ``stride(0) == 1`` 且 ``stride(1) >= T``。
        y_routed_sf / y_shared_sf：``[T, H/128]`` int32，分别为行主序 / 共享布局。
            ``y_shared_sf`` 要求 ``shared_sf_block_m > 0``，列主序且预留行数满足
            ``(ceil(T / shared_sf_block_m) * align(shared_sf_block_m, 128))``。
            底层 storage 必须覆盖该布局。两者必须同时给出。
        fn_packed：可选，来自 :func:`mega_mhc_prepare_fn` 的 BF16 packed buffer。
            形状为 ``(H/32, 4, 3, 64, 2, 4)``，连续，与 ``x`` 同设备，基址 16 B 对齐。
            给出有效的 ``fn_packed`` 时，本次调用直接复用该缓冲并跳过权重打包。
            该缓冲与这批权重值绑定。``fn`` 变化、换设备或打包格式更新后必须重新 prepare。
            旧版 flat buffer、其它形状或 dtype 会被拒绝。
            缓冲内容无法由算子校验。调用方须保留 prepare 返回的原样 tensor。

    内部打包与复用：
        每次调用都必须传入 ``fn``。
        不给 ``fn_packed`` 时，每次调用在内部打包一次 ``fn``。
        同一批权重可先调用 :func:`mega_mhc_prepare_fn` 打包一次，再在多次调用中复用。
        复用路径跳过打包 kernel 与临时打包区的分配。

    返回：
        ``None``。所有结果都写进调用方传入的张量。
    """
    return op.mega_mhc(
        x,
        residual,
        shifted_prev_mix,
        post_mix,
        comb_res_mix,
        fn,
        mix_scales,
        mix_bases,
        hc_mult,
        hc_norm_eps,
        hc_pre_eps,
        hc_post_scale,
        sinkhorn_eps,
        num_sinkhorn_iters,
        rmsnorm_weight,
        rmsnorm_eps,
        rmsnorm_scale,
        new_residual,
        new_prev_mix,
        new_post_mix,
        new_comb_res_mix,
        y_bf16=y_bf16,
        y_fp8=y_fp8,
        y_gemm_sf=y_gemm_sf,
        y_routed_sf=y_routed_sf,
        y_shared_sf=y_shared_sf,
        shared_sf_block_m=shared_sf_block_m,
        fn_packed=fn_packed,
    )


def mega_mhc_prepare_fn(fn: torch.Tensor) -> torch.Tensor:
    """把 ``fn`` 打包一次，供 :func:`mega_mhc` 的 ``fn_packed=`` 复用。

    在 ``fn`` 所在设备与当前 stream 上只启动打包 kernel。
    返回形状为 ``(H/32, 4, 3, 64, 2, 4)`` 的连续 BF16 tensor。
    ``H`` 必须是 32 的倍数，且落在 ``[32, 32768]`` 内。
    ``fn`` 本身仍是 ``[24, 4H]`` FP32 连续张量。连续 offset view 也可接受。

    失效是显式的。返回的缓冲只匹配这批权重值。
    ``fn`` 一旦变化就要再调用一次。
    算子自身从不做缓存。
    跨 stream 使用时的依赖与生命周期由调用方负责。
    """
    return op.mega_mhc_prepare_fn(fn)
