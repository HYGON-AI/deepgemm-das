# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""mega_mhc 的独立 Torch 参考：接口、布局、确定性与数值矩阵。

不依赖已加载的 native 扩展，因此也是扩展缺失时仍可运行的参考门。"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mega_mhc_reference as ref  # noqa: E402
from mega_mhc_test_utils import empty_cache, fast_matrix, needs_cuda, now  # noqa: E402


@needs_cuda
def test_reference_environment_identity():
    """记录运行环境与设备标识，不改变设备状态。"""
    info = ref.describe_environment()
    print('\n' + '\n'.join(f'  {k}: {v}' for k, v in info.items()))
    assert info['torch_version']
    assert info['cuda_available'], 'reference requires a visible device'
    assert info['multi_processor_count'] > 0
    gcn = str(info['gcn_arch_name'])
    assert gcn.startswith('gfx'), gcn
    # 只读记录设备频率，不修改设备状态。
    print(f"  device={info['device_name']} arch={gcn} "
          f"CU={info['multi_processor_count']}")
    precision = ref.matmul_precision_report()
    print('  matmul precision knobs: '
          + ', '.join(f'{k}={v}' for k, v in precision.items()))
    assert 'allow_tf32' in precision


@needs_cuda
@pytest.mark.parametrize('hidden', [4096, 5120, 7168])
def test_reference_input_output_contract(hidden):
    """检查 BF16 与两组 SF 布局的形状、类型和步长契约。"""
    num_tokens = 200
    for is_shifted in (False, True):
        inputs, duplicates = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
        assert inputs['x'].shape == (num_tokens, hidden)
        assert inputs['residual'].shape == (num_tokens, 4, hidden)
        assert inputs['fn'].shape == (24, 4 * hidden)
        assert inputs['post_mix'].shape == (num_tokens, 4, 1)
        assert inputs['comb_res_mix'].shape == (num_tokens, 4, 4)
        assert (inputs['shifted_prev_mix'] is not None) == is_shifted
        # make_inputs 执行三轮行、列归一化，最后一步为列归一化。
        # 因此应检查 sum_i comb[i,j]=1，即每个输出流是输入流的凸组合。
        # 行和仅近似为1，不能用严格的双随机条件替代列和检查。

        col = inputs['comb_res_mix'].sum(-2)
        roww = inputs['comb_res_mix'].sum(-1)
        assert torch.allclose(col, torch.ones_like(col), atol=1e-5)
        print(f'  comb row-sum max deviation: '
              f'{float((roww - 1).abs().max()):.3e} (diagnostic, not a gate)')

        for sf_layout in ('bf16', 'col', 'extra'):
            outputs = ref.make_outputs(inputs, sf_layout)
            assert outputs['new_residual'].dtype == torch.bfloat16
            if is_shifted:
                assert outputs['new_prev_mix'] is not None
            else:
                assert outputs['new_prev_mix'] is None
            assert outputs['new_post_mix'].shape == (num_tokens, 4, 1)
            assert outputs['y_bf16'].shape == (num_tokens, hidden)
            if sf_layout == 'bf16':
                assert 'y_fp8' not in outputs
                continue
            assert outputs['y_fp8'].dtype == torch.float8_e4m3fn
            assert outputs['y_fp8'].shape == (num_tokens, hidden)
            sf_shape = (num_tokens, hidden // 128)
            if sf_layout == 'col':
                sf = outputs['y_gemm_sf']
                assert sf.shape == sf_shape and sf.dtype == torch.int32
                # 列主序存储中，每列的 token 维按4对齐。
                assert sf.stride() == (1, ref.align(num_tokens, 4)), sf.stride()
            else:
                sf = outputs['y_routed_sf']
                assert sf.shape == sf_shape and sf.dtype == torch.int32
                assert sf.is_contiguous(), sf.stride()
                storage = outputs['y_shared_sf_storage']
                block_m = outputs['shared_sf_block_m']
                assert block_m == 224
                num_rows = ((num_tokens + block_m - 1) // block_m
                            * ref.align(block_m, 128))
                assert storage.shape == (num_rows, hidden // 128)
                assert storage.stride() == (1, num_rows)
                assert outputs['y_shared_sf'].shape == sf_shape
                assert outputs['y_shared_sf'].data_ptr() == storage.data_ptr()
                # 行置换必须单射到预留存储行，且不越界。
                rows = ref.extra_sf_rows(outputs['y_bf16'], block_m)
                assert rows.min() >= 0 and rows.max() < num_rows
                assert len(torch.unique(rows)) == num_tokens
        del inputs, outputs
    empty_cache()


@needs_cuda
def test_reference_shared_sf_row_permutation_matches_storage_view():
    """通过 extra_sf_rows 读取 y_shared_sf 的逻辑行置换。"""
    num_tokens, hidden, block_m = 700, 4096, 224
    inputs, _ = ref.make_inputs(num_tokens, hidden, 7, False)
    outputs = ref.make_outputs(inputs, 'extra', shared_sf_block_m=block_m)
    storage = outputs['y_shared_sf_storage']
    storage.zero_()                  # empty_strided 返回未初始化的存储。
    sf = torch.arange(num_tokens * (hidden // 128), device='cuda',
                      dtype=torch.int32).view(num_tokens, hidden // 128)
    outputs['y_routed_sf'].copy_(sf)
    rows = ref.extra_sf_rows(outputs['y_bf16'], block_m)
    storage.index_copy_(0, rows, sf)
    assert torch.equal(storage[rows], sf)
    # 逻辑读取使用 storage[extra_sf_rows(...)]；y_shared_sf 只是 storage[:T] 的别名。
    # 该视图的原始行序不等于逻辑置换行序。
    assert outputs['y_shared_sf'].data_ptr() == storage.data_ptr()
    # 置换范围之外的存储不得被修改。
    touched = torch.zeros_like(storage, dtype=torch.bool)
    touched[rows] = True
    assert storage[~touched].eq(0).all()
    empty_cache()


@needs_cuda
def test_reference_fp8_scale_contract():
    """检查 UE8M0 打包、amax 下限及 E4M3FN 编码契约。"""
    torch.manual_seed(0)
    m, n = 5, 128
    x = torch.randn((m, n), device='cuda', dtype=torch.float32).bfloat16()
    x[0] = 0.0                                  # 全零分组的 amax 使用1e-4下限。
    x[1, :32] = 1e-6                            # 低于 amax 下限的输入。
    y_fp8, sf_packed = ref.per_token_cast_to_fp8(
        x, use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
    assert y_fp8.dtype == torch.float8_e4m3fn
    assert sf_packed.dtype == torch.int32
    assert sf_packed.shape == (m, n // 128)
    # 每个 int32 打包4个指数，UE8M0 指数范围为[1,254]。
    exponents = sf_packed.view(torch.uint8).view(m, -1)
    assert exponents.shape == (m, n // 32)
    assert int(exponents.min()) >= 1 and int(exponents.max()) <= 254
    unpacked = ref.unpack_ue8m0_from_int(sf_packed)
    assert torch.equal(
        unpacked.view(torch.int) >> 23, exponents.to(torch.int))
    # 全零组的缩放因子为 ceil_ue8m0(1e-4/448)=2^-22。
    floor_sf = ref.ceil_to_ue8m0(torch.tensor([1e-4 / 448.0], device='cuda'))
    expected_exp = int((floor_sf.view(torch.int) >> 23) & 0xFF)
    assert int(exponents[0, 0]) == expected_exp, (int(exponents[0, 0]), expected_exp)
    assert float(floor_sf.item()) == 2.0 ** (-22)
    # 未饱和区间的 E4M3 往返转换有3位尾数，相对误差不超过2^-4。
    scale = unpacked.repeat_interleave(32, dim=1)
    deq = y_fp8.float() * scale
    err = (deq - x.float()).abs()
    bound = (2.0 ** -4) * x.float().abs() + 1e-30
    assert bool((err <= bound).all()), (err.max().item(), bound.max().item())
    empty_cache()


@needs_cuda
@pytest.mark.parametrize('is_shifted', [False, True])
def test_reference_repeatability(is_shifted):
    """相同输入配合新分配的输出，逻辑输出应逐字节一致。"""
    num_tokens, hidden = 200, 4096
    inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
    kwargs = dict(inputs, sf_layout='extra', shared_sf_block_m=224)
    first = ref.mhc_reference(**kwargs)
    second = ref.mhc_reference(**kwargs)
    first_logical = ref.logical_outputs(first, 224)
    second_logical = ref.logical_outputs(second, 224)
    for name, tensor in first_logical.items():
        ref.assert_bitwise_equal(tensor, second_logical[name], name)


@needs_cuda
@pytest.mark.parametrize('is_shifted', [False, True])
def test_reference_duplicate_tokens(is_shifted):
    """重复的输入行应产生逐字节一致的输出行。"""
    num_tokens, hidden = 513, 4096
    inputs, duplicates = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
    assert duplicates, 'make_inputs must produce duplicate rows for T=513'
    out = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
    for name, tensor in ref.logical_outputs(out).items():
        for token_idx in duplicates:
            ref.assert_bitwise_equal(tensor[token_idx], tensor[0], f'{name}, token={token_idx}')


@needs_cuda
def test_reference_diagnostics_are_consistent():
    """分段中间值应准确重现最终参考输出。"""
    num_tokens, hidden = 65, 4096
    for is_shifted in (False, True):
        inputs, _ = ref.make_inputs(num_tokens, hidden, 11, is_shifted)
        out, diag = ref.mhc_reference(
            **dict(inputs, sf_layout='extra', shared_sf_block_m=224),
            with_diagnostics=True)
        ref.assert_bitwise_equal(diag['z_bf16'], out['new_residual'], 'diag z')
        ref.assert_bitwise_equal(diag['y_bf16'], out['y_bf16'], 'diag y')
        ref.assert_bitwise_equal(diag['new_post_mix'], out['new_post_mix'], 'diag post')
        ref.assert_bitwise_equal(diag['new_comb_res_mix'], out['new_comb_res_mix'], 'diag comb')
        if is_shifted:
            ref.assert_bitwise_equal(diag['new_prev_mix'], out['new_prev_mix'], 'diag pre')
        # 投影消费的是按 BF16 舍入后的 Z，中间张量必须保持这一数据依赖。
        # 不得把舍入前的 FP32 值直接用于投影。

        z16 = diag['z_bf16'].float()
        assert torch.allclose(diag['proj'],
                              ref._exact_matmul(z16.flatten(1), inputs['fn'].mT),
                              rtol=2e-3, atol=2e-3)
        exact = ref._exact_matmul(z16.flatten(1).double(), inputs['fn'].mT.double())
        assert torch.allclose(diag['proj'].double(), exact, rtol=5e-6, atol=5e-6), \
            'reference projection must be IEEE fp32 (allow_tf32 disabled), not TF32'
        assert torch.allclose(diag['hc_sqr_sum'], z16.square().sum((1, 2)), rtol=1e-4)
        assert torch.allclose(diag['y_fp32'], out['y_bf16'].float(),
                              rtol=1e-2, atol=1e-2)
        report = ref.compare_diagnostics(diag, diag)
        assert all(v['calc_diff'] < 1e-12 for v in report.values())


@needs_cuda
@pytest.mark.parametrize('num_tokens', [1, 64, 65, 200, 1025])
@pytest.mark.parametrize('is_shifted', [False, True])
def test_reference_numeric_matrix_small(num_tokens, is_shifted):
    """独立运行两种模式、两种 H 和三组输出的参考计算。"""
    for hidden in (4096, 7168):
        for sf_layout in ('bf16', 'col', 'extra'):
            inputs, _ = ref.make_inputs(num_tokens, hidden, 2026 + num_tokens, is_shifted)
            outputs = ref.make_outputs(inputs, sf_layout)
            result = ref.mhc_reference(
                **dict(inputs, sf_layout=sf_layout,
                       shared_sf_block_m=outputs.get('shared_sf_block_m', 0)))
            logical = ref.logical_outputs(result, outputs.get('shared_sf_block_m'))
            for name, tensor in logical.items():
                assert torch.isfinite(tensor.float()).all(), f'{name} non-finite'
            assert logical['y_bf16'].shape == (num_tokens, hidden)
            if sf_layout != 'bf16':
                assert 'y_fp8' in logical
            del inputs, outputs, result, logical
        empty_cache()


@needs_cuda
@pytest.mark.parametrize('hidden', ref.OFFICIAL_HIDDENS)
def test_reference_numeric_matrix_large(hidden):
    """运行完整矩阵中的大 token 形状，检查参考计算。"""
    tokens = (4096,) if fast_matrix() else (4096, 32768)
    for num_tokens in tokens:
        for is_shifted in (False, True):
            start = now()
            inputs, _ = ref.make_inputs(num_tokens, hidden, 99, is_shifted)
            outputs = ref.make_outputs(inputs, 'col')
            result = ref.mhc_reference(
                **dict(inputs, sf_layout='col'))
            logical = ref.logical_outputs(result)
            for name, tensor in logical.items():
                assert torch.isfinite(tensor.float()).all(), f'{name} non-finite'
            peak = torch.cuda.max_memory_allocated() / 2**30
            print(f'  reference T={num_tokens:6} H={hidden} '
                  f'{"shifted" if is_shifted else "normal "}: '
                  f'{now() - start:.2f}s peak_alloc={peak:.2f}GiB')
            del inputs, outputs, result, logical
            empty_cache()
            torch.cuda.reset_peak_memory_stats()
