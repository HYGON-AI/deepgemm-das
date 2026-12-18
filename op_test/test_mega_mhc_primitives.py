# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""mega_mhc 的矩阵片段布局与数值转换契约。"""

from __future__ import annotations

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mega_mhc_reference as ref  # noqa: E402
from mega_mhc_test_utils import empty_cache, needs_cuda  # noqa: E402


def _mmac_column_owner(tile: int, lane: int, element: int) -> int:
    """计算 HCU 映射下由 tile、lane 和元素下标共同确定的逻辑输出列。"""
    return tile * 16 + element * 4 + (lane // 16)


def test_primitives_mmac_c_mapping_differs_from_amd_contiguous_n():
    """HCU 的 C 分片为 n=e*4+lane/16；AMD 形式为 n=4*(lane/16)+e。"""
    lanes = range(64)
    differing = 0
    for lane in lanes:
        for element in range(4):
            hcu = (lane % 16, element * 4 + (lane // 16))
            amd = (lane % 16, (lane // 16) * 4 + element)
            assert 0 <= hcu[0] < 16 and 0 <= hcu[1] < 16
            if hcu != amd:
                differing += 1
    # 256个 lane/元素组合中有192个落在不同列；错误映射会静默置换输出列。
    # 仅 e=lane/16 时两种解释一致。

    assert differing == 192, differing
    # 两种解释覆盖相同的16×16位置集合，但对应关系不同。
    hcu_cells = sorted((lane % 16, e * 4 + lane // 16) for lane in lanes for e in range(4))
    amd_cells = sorted((lane % 16, (lane // 16) * 4 + e) for lane in lanes for e in range(4))
    assert hcu_cells == amd_cells == sorted((m, n) for m in range(16) for n in range(16))
    # 24个有效输出由第0个 tile 的16列与第1个 tile 的前8列构成。
    tile1_cols = sorted({_mmac_column_owner(1, lane, e) for lane in lanes
                         for e in range(4)})
    assert tile1_cols == list(range(16, 32))
    used_elements = sorted({e for lane in lanes for e in range(4)
                            if _mmac_column_owner(1, lane, e) < 24})
    # 第1个 tile 的有效列 n=0..7 对应各 lane 的累加器元素 e=0/1。
    # 四组 lane 都参与，但只使用第1个 tile 的一半累加器元素。
    assert used_elements == [0, 1], used_elements


@needs_cuda
def test_primitives_fp32_fn_precision_routes():
    """比较FP32、BF16 hi/lo、BF16与TF32投影权重表示的端到端输出误差。"""
    hidden, num_tokens = 4096, 200
    inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, True)
    fn = inputs['fn']

    hi = fn.bfloat16()
    lo = (fn - hi.float()).bfloat16()
    tf32_bits = fn.view(torch.int32) & -8192          # 保留10位尾数。
    routes = {
        'fp32': fn,
        'bf16_hilo': hi.float() + lo.float(),
        'bf16': hi.float(),
        'tf32': tf32_bits.view(torch.float32),
    }

    baseline = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
    base_logical = ref.logical_outputs(baseline)
    hilo_worst = None
    print(f'  {"route":10} {"proj max_abs":>14} {"proj calc_diff":>15} '
          f'{"y_bf16 calc_diff":>17} {"worse_output":>14}')
    for name, route_fn in routes.items():
        diag_kwargs = dict(inputs, sf_layout='bf16', with_diagnostics=True)
        diag_kwargs['fn'] = route_fn
        result, diag = ref.mhc_reference(**diag_kwargs)
        report = ref.diagnose_outputs(ref.logical_outputs(result), base_logical,
                                      (name, 'bf16', num_tokens, hidden))
        worst_name = max(report, key=lambda k: report[k]['calc_diff'])
        worst = report[worst_name]
        proj_exact = ref._exact_matmul(
            diag['z_bf16'].float().flatten(1).double(), fn.double().mT)
        proj_max_abs = float((diag['proj'].double() - proj_exact).abs().max())
        print(f'  {name:10} {proj_max_abs:14.3e} '
              f'{float(ref.calc_diff(diag["proj"].double(), proj_exact)):15.3e} '
              f'{report["y_bf16"]["calc_diff"]:17.3e} {worst_name:>14}')
        # 各种权重表示的全部输出均应满足误差门限。
        assert worst['calc_diff'] < worst['limit'], (name, worst_name, worst)
        if name == 'bf16_hilo':
            hilo_worst = worst['calc_diff']
    # BF16 hi/lo 路径的输出误差应低于门限的一半。
    assert hilo_worst is not None and hilo_worst < 5e-5 * 0.5, hilo_worst
    del inputs, baseline
    empty_cache()


@needs_cuda
def test_primitives_bf16_rounding_is_rne_not_truncation():
    """FP32转BF16采用RNE舍入，与截断结果区分。"""
    torch.manual_seed(0)
    x = (torch.randn(4096, device='cuda', dtype=torch.float32)
         * torch.exp2(torch.randint(-8, 8, (4096,), device='cuda').float()))
    rne = x.bfloat16()
    trunc_bits = (x.view(torch.int32) & ~torch.tensor(0xFFFF, dtype=torch.int32,
                                                      device='cuda'))
    trunc = trunc_bits.view(torch.float32).bfloat16()
    differing = int((rne.view(torch.uint8) != trunc.view(torch.uint8)).sum().item())
    print(f'  RNE vs truncation differ on {differing}/{x.numel()} elements')
    assert differing > 0
    # Torch 的 BF16 转换采用 RNE，参考计算按相同位置舍入。
    assert torch.equal(rne, x.to(torch.bfloat16))


def test_primitives_padded_columns_contribute_nothing():
    """N=32 的 tile 中，24至31列必须补零，不参与有效输出。"""
    hidden = 4096
    fn = torch.randn((24, 4 * hidden), dtype=torch.float32) * 1e-2
    z = torch.randn((8, 4, hidden), dtype=torch.bfloat16).float()
    real = ref._exact_matmul(z.flatten(1).double(), fn.double().mT)
    padded = torch.zeros((32, 4 * hidden), dtype=torch.float32)
    padded[:24] = fn
    out = ref._exact_matmul(z.flatten(1).double(), padded.double().mT)
    assert torch.equal(out[:, :24], real)
    assert torch.count_nonzero(out[:, 24:]) == 0
