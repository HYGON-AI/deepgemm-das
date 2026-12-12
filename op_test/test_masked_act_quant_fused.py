"""Two-kernel masked GEMM + activation + per-token quantization regression.

Run normally against the built package, or set DEEPGEMM_ACT_QUANT_TEST_EXTENSION_DIR
for an isolated aicc extension exporting the same six C++ entry points.
"""
import ast
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional

import torch

ROOT = Path(__file__).resolve().parents[1]
ACTIVATIONS = ('none', 'silu', 'gelu', 'gelu_tanh', 'swiglu', 'geglu',
               'swiglustep', 'swiglu_gpt_oss')


def load_api():
    directory = os.environ.get('DEEPGEMM_ACT_QUANT_TEST_EXTENSION_DIR')
    if not directory:
        import deepgemm
        from deepgemm import group_gemm_weight_pack
        return deepgemm, deepgemm.op, group_gemm_weight_pack
    sys.path.insert(0, directory)
    import masked_act_quant_validation as extension
    print('Extension:', extension.__file__, flush=True)
    source = ROOT / 'deepgemm/m_group_gemm_nt_masked.py'
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name.endswith(('_act_fused', '_act_quant_fused'))]
    functions += [node for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id.endswith('_actop_fused')
                          for target in node.targets)]
    scope = dict(torch=torch, Optional=Optional, Dict=Dict, Any=Any, op=extension)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), scope)
    source = ROOT / 'deepgemm/group_gemm_weight_pack.py'
    tree = ast.parse(source.read_text())
    tree.body = [node for node in tree.body
                 if not isinstance(node, ast.ImportFrom) or not node.level]
    packing = {}
    exec(compile(tree, str(source), 'exec'), packing)
    return types.SimpleNamespace(**scope), extension, types.SimpleNamespace(**packing)


def activation_reference(x, kind, alpha, limit):
    f = torch.nn.functional
    if kind == 0: return x
    if kind == 1: return f.silu(x)
    if kind == 2: return f.gelu(x)
    if kind == 3: return f.gelu(x, approximate='tanh')
    gate, up = x.chunk(2, dim=-1)
    if kind == 4: return f.silu(gate) * up
    if kind == 5: return f.gelu(gate) * up
    if kind == 6: return f.silu(gate).clamp(max=limit) * up.clamp(-limit, limit)
    gate = gate.clamp(max=limit)
    return gate * torch.sigmoid(alpha * gate) * (up.clamp(-limit, limit) + 1)


def run_case(api, op, packing, kind, mode, m, n, k, counts):
    e = len(counts)
    dtype = torch.int8 if kind == 'int8' else torch.float8_e4m3fn
    if kind == 'fp8':
        a = (torch.randn(e, m, k, device='cuda') * .2).to(dtype)
        weight = (torch.randn(e, n, k, device='cuda') * .2).to(dtype)
        packed = packing.pack_fp8_weight_pair32_v2(weight)
    else:
        a = torch.randint(-8, 8, (e, m, k), device='cuda', dtype=torch.int8)
        weight = torch.randint(-8, 8, (e, n, k), device='cuda', dtype=torch.int8)
        if kind == 'int8':
            packed = packing.pack_i8_weight_pair32(weight)
        else:
            packed = packing.pack_w4a8_moe_hipc_weight(
                packing.pack_w4a8_weight_k_contiguous(weight & 15))
    # Include an active all-zero row, including FP8 where fill_ is unsupported.
    a.view(torch.int8)[-1, 0].zero_()
    sa = torch.rand(e, m, 1, device='cuda') * .02 + .01
    sb = torch.rand(e, n, 1, device='cuda') * .02 + .01
    if kind == 'w4a8':
        sb /= 16
    mask = torch.tensor(counts, device='cuda', dtype=torch.int32)
    gemm_ref = (torch.bmm(a.float(), weight.float().transpose(1, 2)) * sa *
                sb.transpose(1, 2) * (16 if kind == 'w4a8' else 1)).bfloat16().float()
    old = getattr(op, f'm_grouped_{kind}_gemm_nt_masked_act_fused')
    new = getattr(api, f'm_grouped_{kind}_gemm_nt_masked_act_quant_fused')
    for activation_id, activation in enumerate(ACTIVATIONS):
        columns = n // 2 if activation_id >= 4 else n
        shape = (e, m, columns)
        workspace = torch.full(shape, float('nan'), dtype=torch.bfloat16, device='cuda')
        ref = torch.full_like(workspace, float('nan'))
        output = torch.full(shape, -11., device='cuda').to(dtype)
        scales = torch.full((e, m, 1), -1., device='cuda')
        params = {'alpha': 1.7, 'limit': .2} if activation_id == 7 else (
            {'limit': .2} if activation_id == 6 else None)
        old(a, packed, sa, sb, mask, ref, False, None, mode, activation_id, 1.7, .2)
        expected_act = activation_reference(gemm_ref, activation_id, 1.7, .2).bfloat16()
        for ex, count in enumerate(counts):
            torch.testing.assert_close(ref[ex, :count], expected_act[ex, :count], rtol=.03, atol=.01)
        result = new((a, sa), (packed, sb), (output, scales), mask, max(counts),
                     config={'MODE': mode}, workspace=workspace,
                     activation=activation, activation_params=params)
        assert result == ((128, n // 256) if mode == 1001 else (64, 2 * (n // 256)))
        for ex, count in enumerate(counts):
            torch.testing.assert_close(workspace[ex, :count], ref[ex, :count], rtol=0, atol=0)
            grouped = ref[ex, :count].float().reshape(count, 1, columns)
            qmax = 127 if kind == 'int8' else 448
            expected_scale = grouped.abs().amax(-1).clamp_min(1e-4) / qmax
            expected = (grouped / expected_scale.unsqueeze(-1)).clamp(-qmax, qmax)
            if kind == 'int8':
                expected = expected.round()
            expected = expected.to(dtype).float().reshape(count, columns)
            torch.testing.assert_close(scales[ex, :count], expected_scale, rtol=1e-6, atol=0)
            torch.testing.assert_close(output[ex, :count].float(), expected, rtol=0, atol=0)
            assert torch.isnan(workspace[ex, count:]).all()
            assert (output[ex, count:].float() == -11).all()
            assert (scales[ex, count:] == -1).all()
        if activation_id == 0:
            # The old Python name is the same callable and still executes correctly.
            primary = getattr(api, f'm_grouped_{kind}_gemm_nt_masked_act_fused')
            legacy = getattr(api, f'm_grouped_{kind}_gemm_nt_masked_actop_fused')
            assert primary is legacy
            assert legacy((a, sa), (packed, sb), ref, mask, max(counts),
                          config={'MODE': mode}) == result
            torch.testing.assert_close(ref, workspace, rtol=0, atol=0, equal_nan=True)
            # Optional workspace allocation, and rejection before any work is launched.
            new((a, sa), (packed, sb), (output, scales), mask, max(counts), config={'MODE': mode})
            try:
                new((a, sa), (packed, sb), (output, scales), mask, max(counts), enable_overlap=True)
            except ValueError:
                pass
            else:
                raise AssertionError('overlap must be rejected')
            try:
                new((a, sa), (packed, sb), (output, scales[..., :0]), mask, max(counts),
                    config={'MODE': mode}, workspace=workspace)
            except RuntimeError:
                pass
            else:
                raise AssertionError('invalid scale shape must be rejected')
        # Act-only overlap uses M128 slots for BM128 and M64 slots for BM32.
        batch, threshold = result
        signal = torch.zeros(e, (m + batch - 1) // batch, device='cuda', dtype=torch.int32)
        notified = torch.full_like(ref, float('nan'))
        old(a, packed, sa, sb, mask, notified, True, signal, mode, activation_id, 1.7, .2)
        torch.testing.assert_close(notified, ref, rtol=0, atol=0, equal_nan=True)
        expected_signal = torch.zeros_like(signal)
        for ex, count in enumerate(counts):
            expected_signal[ex, :(count + batch - 1) // batch] = threshold
        torch.testing.assert_close(signal, expected_signal, rtol=0, atol=0)
        print('PASS', kind, mode, m, n, k, activation, counts, flush=True)
    return a, packed, sa, sb, mask, workspace, output, scales


def main():
    torch.manual_seed(20261204)
    api, op, packing = load_api()
    for kind in ('fp8', 'int8', 'w4a8'):
        for mode in (1001, 1002):
            for m, n, k, counts in ((65, 512, 128, [0, 1, 65]), (17, 256, 384, [9, 17])):
                args = run_case(api, op, packing, kind, mode, m, n, k, counts)
            if mode == 1001:
                # All eight M16 dispatch arms, loader-wave boundaries and a
                # second/third persistent M128 tile; odd/even K pipelines.
                for i, m in enumerate((1, 33, 49, 81, 97, 113, 128, 129, 257)):
                    run_case(api, op, packing, kind, mode, m, 512,
                             (128, 256, 384, 768, 896)[i % 5], [0, max(1, m - 7), m])
            # Check the promised two-kernel sequence independently of Python allocations.
            new = getattr(api, f'm_grouped_{kind}_gemm_nt_masked_act_quant_fused')
            a, packed, sa, sb, mask, workspace, output, scales = args
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                    torch.profiler.ProfilerActivity.CUDA]) as prof:
                new((a, sa), (packed, sb), (output, scales), mask, 17,
                    config={'MODE': mode}, workspace=workspace, activation='swiglu_gpt_oss',
                    activation_params={'alpha': 1.7, 'limit': .2})
                torch.cuda.synchronize()
            kernels = [event for event in prof.events()
                       if event.device_type == torch.autograd.DeviceType.CUDA]
            assert len(kernels) == 2, [event.name for event in kernels]
            assert 'quantize' in kernels[-1].name
            print('TWO_KERNELS', kind, mode, [event.name for event in kernels], flush=True)
    print('ALL_PASS', flush=True)


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
