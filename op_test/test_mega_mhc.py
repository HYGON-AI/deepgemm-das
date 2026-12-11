# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""mega_mhc 的 native 数值与行为测试（独立参考见 test_mega_mhc_reference.py）。

``mega_mhc_prepare_fn`` 返回形状 ``(H / 32, 4, 3, 64, 2, 4)`` 的连续 BF16 缓冲，
作为不透明对象传给 ``fn_packed=`` 复用；旧版 flat 缓冲、错误形状 / dtype / 设备
都在使用前拒绝。``fn`` 始终是必需入参，仍参与输入契约校验。
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mega_mhc_reference as ref  # noqa: E402
from mega_mhc_test_utils import (  # noqa: E402
    call_native,
    count_kernel,
    empty_cache,
    fast_matrix,
    kernel_counts,
    needs_cuda,
    requires_native,
)


def _offset_view(t: torch.Tensor, offset: int = 1) -> torch.Tensor:
    """同 shape 的连续 view，基址后移 offset 个元素。"""
    flat = torch.empty(t.numel() + offset, dtype=t.dtype, device=t.device)
    flat[offset:].copy_(t.reshape(-1))
    return flat[offset:].view(t.shape)


# ---------------------------------------------------------------------------
# prepare_fn 的 packed 格式与拒绝规则
# ---------------------------------------------------------------------------


@requires_native
@needs_cuda
def test_native_prepare_fn_layout():
    """prepare_fn 返回 (H/32, 4, 3, 64, 2, 4) 的连续 BF16 缓冲。

    旧版返回扁平 192H 向量；本用例在旧版上于形状断言处失败。"""
    import deepgemm

    hidden = 96
    inputs, _ = ref.make_inputs(2, hidden, 2026, is_shifted=False)
    packed = deepgemm.mega_mhc_prepare_fn(inputs['fn'])
    assert tuple(packed.shape) == (hidden // 32, 4, 3, 64, 2, 4)
    assert packed.dtype == torch.bfloat16
    assert packed.device == inputs['fn'].device
    assert packed.is_contiguous()
    assert packed.numel() == 2 * 24 * 4 * hidden


@requires_native
@needs_cuda
def test_native_rejects_flat_packed_fn():
    """旧版 flat 缓冲必须被拒绝，并提示重新调用 mega_mhc_prepare_fn。

    旧版把 flat 缓冲当成合法输入；本用例在旧版上于 ``pytest.raises`` 处失败。"""
    import deepgemm

    inputs, _ = ref.make_inputs(2, 96, 2026, is_shifted=False)
    outputs = ref.make_outputs(inputs, 'bf16')
    flat = deepgemm.mega_mhc_prepare_fn(inputs['fn']).reshape(-1)
    with pytest.raises(RuntimeError, match='mega_mhc_prepare_fn'):
        call_native(deepgemm, inputs, outputs, fn_packed=flat)


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', [33, 32800])
def test_native_prepare_fn_rejects_invalid_hidden(hidden):
    """H 必须是 32 的倍数且落在 [32, 32768]；非法 H 在分配和发射前拒绝。"""
    import deepgemm

    bad = torch.zeros((24, 4 * hidden), dtype=torch.float32, device='cuda')
    with pytest.raises(RuntimeError, match=r'(?i)(hidden|\bH\b)'):
        deepgemm.mega_mhc_prepare_fn(bad)


@requires_native
@needs_cuda
def test_native_prepare_fn_accepts_unaligned_fn_view():
    """连续但基址非 16 B 对齐的 Fn view 应走标量读取，打包字节与对齐输入一致。"""
    import deepgemm

    hidden = 4096
    inputs, _ = ref.make_inputs(65, hidden, 2026, True)
    moved = _offset_view(inputs['fn'])
    assert moved.is_contiguous() and moved.data_ptr() % 16 != 0

    packed_ref = deepgemm.mega_mhc_prepare_fn(inputs['fn'])
    packed = deepgemm.mega_mhc_prepare_fn(moved)
    ref.assert_bitwise_equal(packed, packed_ref, 'prepare unaligned fn')

    aligned_out = ref.make_outputs(inputs, 'bf16')
    call_native(deepgemm, inputs, aligned_out)
    moved_inputs = {**inputs, 'fn': moved}
    moved_out = ref.make_outputs(inputs, 'bf16')
    call_native(deepgemm, moved_inputs, moved_out, fn_packed=packed)
    for name, tensor in ref.logical_outputs(moved_out).items():
        ref.assert_bitwise_equal(tensor, ref.logical_outputs(aligned_out)[name],
                                 f'unaligned fn {name}')


@requires_native
@needs_cuda
def test_native_rejects_invalid_packed_fn():
    """错误 shape、dtype、非连续、未对齐和跨设备 packed 都在使用前拒绝。"""
    import deepgemm

    hidden = 96
    inputs, _ = ref.make_inputs(2, hidden, 2026, False)
    outputs = ref.make_outputs(inputs, 'bf16')
    packed = deepgemm.mega_mhc_prepare_fn(inputs['fn'])

    bad_shape = packed[:-1]
    # 元素数相同但维度顺序不同：必须比较完整形状，不能只比 numel。
    bad_perm = packed.view(4, 3, 64, 2, 4, hidden // 32)
    bad_dtype = packed.to(torch.float32)
    padded = torch.empty((hidden // 32, 4, 3, 64, 2, 8),
                         dtype=torch.bfloat16, device='cuda')
    bad_stride = padded[..., :4]
    bad_align = _offset_view(packed, 1)
    assert tuple(bad_shape.shape) != tuple(packed.shape)
    assert bad_perm.numel() == packed.numel()
    assert tuple(bad_perm.shape) != tuple(packed.shape)
    assert bad_dtype.dtype != packed.dtype
    assert not bad_stride.is_contiguous()
    assert bad_align.is_contiguous() and bad_align.data_ptr() % 16 != 0

    for bad in (bad_shape, bad_perm, bad_dtype, bad_stride, bad_align, packed.cpu()):
        with pytest.raises(RuntimeError, match=r'(?i)(mega_mhc_prepare_fn|device|align)'):
            call_native(deepgemm, inputs, outputs, fn_packed=bad)


@requires_native
@needs_cuda
def test_native_prepare_fn_matches_per_call_packing():
    """显式预打包与逐次打包的全部可见输出应逐字节一致。

    覆盖 normal/shifted、BF16-only、FP8-only 与 dual + 两种 SF 布局。每种形状
    使用各自独立分配的输出。权重变化后必须重新 prepare，新缓冲与旧值不同。"""
    import deepgemm

    cases = (
        (1, 4096, True, 'bf16', True),
        (200, 4096, False, 'bf16', True),
        (200, 4096, True, 'col', True),      # dual 输出 + 列主序 SF
        (65, 4096, False, 'extra', True),    # dual 输出 + 共享布局 SF
        (200, 5120, True, 'col', False),     # FP8-only
    )
    for num_tokens, hidden, is_shifted, sf_layout, emit_bf16 in cases:
        inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
        extra = {} if emit_bf16 else {'y_bf16': None}
        per_call = ref.make_outputs(inputs, sf_layout)
        if not emit_bf16:
            # FP8-only 时 y_bf16 不应被写入；用哨兵值检查调用前后不变。
            per_call['y_bf16'].fill_(0.5)
        call_native(deepgemm, inputs, per_call, **extra)
        per_call_logical = {n: t.clone()
                            for n, t in ref.logical_outputs(per_call).items()}

        packed = deepgemm.mega_mhc_prepare_fn(inputs['fn'])
        assert tuple(packed.shape) == (hidden // 32, 4, 3, 64, 2, 4)
        assert packed.dtype == torch.bfloat16 and packed.is_contiguous()
        assert packed.device == inputs['fn'].device
        assert packed.numel() == 2 * 24 * 4 * hidden
        once = ref.make_outputs(inputs, sf_layout)
        if not emit_bf16:
            once['y_bf16'].fill_(0.5)
        call_native(deepgemm, inputs, once, fn_packed=packed, **extra)
        if not emit_bf16:
            assert torch.equal(once['y_bf16'],
                               torch.full_like(once['y_bf16'], 0.5)), \
                'FP8-only 调用不得写入 y_bf16'
        for name, tensor in ref.logical_outputs(once).items():
            if not emit_bf16 and name == 'y_bf16':
                continue
            ref.assert_bitwise_equal(tensor, per_call_logical[name], name)
        for _ in range(2):                       # 多次复用预打包缓冲的结果应保持一致。
            call_native(deepgemm, inputs, once, fn_packed=packed, **extra)
            for name, tensor in ref.logical_outputs(once).items():
                if not emit_bf16 and name == 'y_bf16':
                    continue
                ref.assert_bitwise_equal(tensor, per_call_logical[name], name)
        with pytest.raises(RuntimeError):
            call_native(deepgemm, inputs, ref.make_outputs(inputs, sf_layout),
                        fn_packed=packed[:-1])
        del inputs, per_call, once, packed, per_call_logical
        empty_cache()

    # 复用失效：权重变化后必须重新 prepare。单个 BF16 形状，不扩矩阵。
    num_tokens, hidden = 65, 4096
    inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, False)
    newer, _ = ref.make_inputs(num_tokens, hidden, 2027, False)
    new_fn = newer['fn']
    assert not torch.equal(new_fn, inputs['fn'])
    old_packed = deepgemm.mega_mhc_prepare_fn(inputs['fn'])
    new_packed = deepgemm.mega_mhc_prepare_fn(new_fn)
    assert not torch.equal(new_packed, old_packed), 'packed 必须随权重变化'

    new_inputs = {**inputs, 'fn': new_fn}
    per_call = ref.make_outputs(new_inputs, 'bf16')
    call_native(deepgemm, new_inputs, per_call)
    once = ref.make_outputs(new_inputs, 'bf16')
    call_native(deepgemm, new_inputs, once, fn_packed=new_packed)
    per_call_logical = ref.logical_outputs(per_call)
    for name, tensor in ref.logical_outputs(once).items():
        ref.assert_bitwise_equal(tensor, per_call_logical[name], f'reprepared {name}')
    del inputs, newer, new_inputs, per_call, once, old_packed, new_packed
    empty_cache()


@requires_native
@needs_cuda
def test_native_pack_launch_accounting():
    """逐次打包每次调用发射一次 pack。复用同一 packed 时计数为零。

    独立 prepare 每次只发射 pack。prepare 在计数区间之外完成，记录的是纯执行区间的发射次数。"""
    import deepgemm

    num_tokens, hidden = 200, 4096
    inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, True)
    outputs = ref.make_outputs(inputs, 'bf16')
    reps = 3

    per_call = {**inputs, **outputs}
    per_call.pop('y_shared_sf_storage', None)
    counts = kernel_counts(lambda: deepgemm.mega_mhc(**per_call), reps)
    assert count_kernel(counts, 'pack_fn_kernel') == reps, counts
    assert count_kernel(counts, 'mega_mhc_main') == reps, counts

    packed = deepgemm.mega_mhc_prepare_fn(inputs['fn'])
    torch.cuda.synchronize()                     # prepare 不在被测区间内。
    once = {**per_call, 'fn_packed': packed}
    counts = kernel_counts(lambda: deepgemm.mega_mhc(**once), reps)
    assert count_kernel(counts, 'pack_fn_kernel') == 0, counts
    assert count_kernel(counts, 'mega_mhc_main') == reps, counts

    # 独立 prepare 入口：每次只发射一次 pack，不发射 main/reduce。
    # 计数区间只调用 prepare，返回的缓冲只作临时输出。
    counts = kernel_counts(lambda: deepgemm.mega_mhc_prepare_fn(inputs['fn']), reps)
    assert count_kernel(counts, 'pack_fn_kernel') == reps, counts
    assert count_kernel(counts, 'mega_mhc_main') == 0, counts
    assert count_kernel(counts, 'mega_mhc_reduce') == 0, counts


# ---------------------------------------------------------------------------
# FP8 数值与输出组合
# ---------------------------------------------------------------------------


@requires_native
@needs_cuda
@pytest.mark.parametrize('sf_layout', ['col', 'extra'])
@pytest.mark.parametrize('is_shifted', [False, True])
def test_fp8_native_matches_reference(sf_layout, is_shifted):
    """检查 FP8/UE8M0 的逻辑数值、SF 字节和写入范围。

    SF 字节要求完全一致，或仅在 amax 的二次幂边界处相差一个 UE8M0 指数步长，
    差异数量不超过每百万字节两个。该边界允许 collapse 舍入相差一个 ULP。
    y_fp8 另有对应的差异预算，因为 BF16 源值相差一个 ULP 可能改变 E4M3FN 舍入。
    数值误差和字节差异分别检查。"""
    import deepgemm
    tokens = (1, 65, 200) if fast_matrix() else ref.OFFICIAL_TOKEN_COUNTS
    for num_tokens in tokens:
        for hidden in ref.OFFICIAL_HIDDENS:
            inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
            outputs = ref.make_outputs(inputs, sf_layout)
            block_m = outputs.get('shared_sf_block_m', 0)
            if sf_layout == 'extra':
                # 用确定的初值检查未被写入的行。
                outputs['y_shared_sf_storage'].zero_()
                before = outputs['y_shared_sf_storage'].clone()
            call_native(deepgemm, inputs, outputs)
            expected = ref.mhc_reference(**dict(inputs, sf_layout=sf_layout,
                                                shared_sf_block_m=block_m))
            actual_logical = ref.logical_outputs(outputs)
            ref_logical = ref.logical_outputs(expected, block_m)
            report = ref.diagnose_outputs(actual_logical, ref_logical,
                                          ('fp8', sf_layout, num_tokens, hidden, is_shifted))
            worst = max(report, key=lambda k: report[k]['calc_diff'])
            print(f'  fp8 {sf_layout:5} T={num_tokens:6} H={hidden} '
                  f'{"shifted" if is_shifted else "normal "}: '
                  f'worst {worst} calc_diff={report[worst]["calc_diff"]:.3e} '
                  f'(limit {report[worst]["limit"]:.0e})')
            ref.check_correctness(actual_logical, ref_logical,
                                  ('fp8', sf_layout, num_tokens, hidden, is_shifted))
            # 比较 SF 的字节、布局、指数打包与分组 amax。
            # 字节差异单独检查，不能仅依赖整体数值误差。
            sf_checked = 0
            want_sf_map = ref.logical_outputs(expected, block_m)
            for sf_name in ('y_gemm_sf', 'y_routed_sf', 'y_shared_sf'):
                # y_shared_sf 是 storage[:T] 的别名；比较时通过逻辑输出应用行置换。
                # 两侧均使用 logical_outputs 读取。
                tensor = actual_logical.get(sf_name)
                want_sf = want_sf_map.get(sf_name)
                if not isinstance(tensor, torch.Tensor) or want_sf is None:
                    continue
                got_bytes = tensor.detach().contiguous().view(torch.uint8)
                want_bytes = want_sf.detach().contiguous().view(torch.uint8)
                assert got_bytes.shape == want_bytes.shape, (sf_name, got_bytes.shape,
                                                             want_bytes.shape)
                neq = got_bytes != want_bytes
                diff = int(neq.sum())
                if diff:
                    # collapse 相差一个 ULP 时，可能跨过二次幂 amax 边界并改变 ceil_to_ue8m0。
                    # 允许的指数差异必须恰好为一个步长。
                    # 任意更大的差异均不属于该舍入边界容差。

                    deltas = torch.unique(
                        (got_bytes.to(torch.int16) - want_bytes.to(torch.int16))[neq])
                    assert int(deltas.abs().max()) == 1, (
                        f'{sf_name}: {diff} bytes differ with deltas {deltas.tolist()} '
                        f'(T={num_tokens}, H={hidden})')
                    assert diff * 500000 <= got_bytes.numel(), (
                        f'{sf_name}: {diff}/{got_bytes.numel()} bytes differ, over the '
                        f'2-per-million budget (T={num_tokens}, H={hidden})')
                    print(f'  SF note: {sf_name} {diff}/{got_bytes.numel()} bytes differ '
                          f'by one exponent step (amax boundary)')
                sf_checked += 1
            assert sf_checked >= 1, 'no SF tensor was compared against torch'
            # y_fp8 的容差仅适用于 BF16 源值相差一个 ULP 的元素。
            got_fp8 = actual_logical['y_fp8'].detach().contiguous().view(torch.uint8)
            want_fp8 = ref_logical['y_fp8'].detach().contiguous().view(torch.uint8)
            fp8_diff = int((got_fp8 != want_fp8).sum())
            budget = max(64, got_fp8.numel() // 20000)
            assert fp8_diff <= budget, (
                f'y_fp8: {fp8_diff} bytes differ from torch, budget {budget} '
                f'(T={num_tokens}, H={hidden})')
            if sf_layout == 'extra':
                storage = outputs['y_shared_sf_storage']
                rows = ref.extra_sf_rows(outputs['y_bf16'], block_m)
                touched = torch.zeros_like(storage, dtype=torch.bool)
                touched[rows] = True
                assert torch.equal(storage[~touched], before[~touched]), \
                    'the shared SF write must not touch rows outside the permutation'
            del inputs, outputs, expected
            empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', [4096, 5120, 7168, 4352])
@pytest.mark.parametrize('sf_layout', ['col', 'extra'])
def test_fp8_only_matches_dual_output(hidden, sf_layout):
    """仅 FP8 输出与 BF16/FP8 双输出调用应产生相同的 FP8 字节。"""
    import deepgemm
    num_tokens = 200
    for is_shifted in (False, True):
        inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
        dual = ref.make_outputs(inputs, sf_layout)
        call_native(deepgemm, inputs, dual)
        fp8_only = ref.make_outputs(inputs, sf_layout)
        call_native(deepgemm, inputs, fp8_only, y_bf16=None)
        dual_outputs = ref.logical_outputs(dual)
        fp8_outputs = ref.logical_outputs(fp8_only)
        for name in ('y_fp8', 'y_gemm_sf', 'y_routed_sf', 'y_shared_sf'):
            if name in dual_outputs:
                ref.assert_bitwise_equal(fp8_outputs[name], dual_outputs[name], name)
        del dual_outputs, fp8_outputs
        del inputs, dual, fp8_only
        empty_cache()


# ---------------------------------------------------------------------------
# 输入契约、空输入与状态
# ---------------------------------------------------------------------------


@requires_native
@needs_cuda
def test_native_shape_contract_errors():
    """非法输入组合应在 host 入口明确报错，不交给 kernel 处理。"""
    import deepgemm
    num_tokens, hidden = 65, 4096
    inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, False)
    outputs = ref.make_outputs(inputs, 'bf16')

    def expect_error(**overrides):
        with pytest.raises(Exception):
            call_native(deepgemm, inputs, outputs, **overrides)

    # shifted 输入和输出必须成对提供。
    expect_error(new_prev_mix=torch.zeros((num_tokens, 4, 1), dtype=torch.float,
                                          device='cuda'))
    # 至少请求一种 Y 输出。
    expect_error(y_bf16=None)
    # FP8 输出必须配套缩放因子。
    fp8_out = torch.empty((num_tokens, hidden), dtype=torch.float8_e4m3fn, device='cuda')
    expect_error(y_fp8=fp8_out)
    # hidden 维度不满足分块整除约束。
    bad, _ = ref.make_inputs(num_tokens, 4096 + 8, 2026, False)
    with pytest.raises(Exception):
        call_native(deepgemm, bad, outputs)
    # 路由数必须为4。
    expect_error(hc_mult=2)
    # CPU 张量应在 host 入口被拒绝，不能作为 GPU 指针使用。
    cpu = {name: (value.cpu() if isinstance(value, torch.Tensor) else value)
           for name, value in inputs.items()}
    with pytest.raises(Exception, match='HIP device'):
        call_native(deepgemm, cpu, outputs)
    # 所有输入都必须与主输入位于同一 GPU 设备。
    mixed = dict(inputs)
    mixed['rmsnorm_weight'] = inputs['rmsnorm_weight'].cpu()
    with pytest.raises(Exception):
        call_native(deepgemm, mixed, outputs)
    # H=0 必须被拒绝，不能仅检查整除关系。
    empty = {name: (value[:, :0] if isinstance(value, torch.Tensor) and value.dim() == 2
                    and value.shape[1] == hidden else value)
             for name, value in inputs.items()}
    with pytest.raises(Exception):
        call_native(deepgemm, empty, outputs)
    del inputs, outputs, bad, cpu, mixed, empty
    empty_cache()


@requires_native
@needs_cuda
def test_native_empty_input():
    """T=0 时不发射 kernel，直接返回且不修改输出。"""
    import deepgemm
    hidden = 4096
    inputs, _ = ref.make_inputs(1, hidden, 2026, False)
    zero = {}
    for name, value in inputs.items():
        if isinstance(value, torch.Tensor):
            zero[name] = value[:0]
        else:
            zero[name] = value
    outputs = dict(
        new_residual=torch.empty((0, 4, hidden), dtype=torch.bfloat16, device='cuda'),
        new_prev_mix=None,
        new_post_mix=torch.empty((0, 4, 1), dtype=torch.float, device='cuda'),
        new_comb_res_mix=torch.empty((0, 4, 4), dtype=torch.float, device='cuda'),
        y_bf16=torch.empty((0, hidden), dtype=torch.bfloat16, device='cuda'),
    )
    before = {n: t.clone() for n, t in outputs.items() if isinstance(t, torch.Tensor)}
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        deepgemm.mega_mhc(**{**zero, **outputs})
        torch.cuda.synchronize()
    launched = [evt.key for evt in prof.key_averages() if 'mega_mhc' in evt.key]
    assert not launched, launched
    for name, tensor in outputs.items():
        if isinstance(tensor, torch.Tensor):
            assert tensor.numel() == 0
            ref.assert_bitwise_equal(tensor, before[name], name)
    empty_cache()


@requires_native
@needs_cuda
def test_native_multi_stream_isolation():
    """不同 stream 的并发调用不得共享 workspace 或输出状态。"""
    import deepgemm
    num_tokens, hidden = 200, 4096
    inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, True)
    reference = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
    expected = ref.logical_outputs(reference)

    # 默认 stream 上的结果先通过独立参考的数值门限。
    # 跨 stream 的逐字节比较以同实现结果为基准。
    # 不同累加顺序或 FMA 可能使 native 与 Torch 的 Z 在个别位置相差一个 BF16 ULP。
    # native 与参考采用数值误差门，stream 隔离则采用同实现的字节一致性门。

    base = ref.make_outputs(inputs, 'bf16')
    call_native(deepgemm, inputs, base)
    ref.check_correctness(ref.logical_outputs(base), expected, ('multi_stream', num_tokens))
    base_logical = {n: t.clone() for n, t in ref.logical_outputs(base).items()}

    streams = (torch.cuda.Stream(), torch.cuda.Stream())
    outs = []
    for stream in streams:
        with torch.cuda.stream(stream):
            o = ref.make_outputs(inputs, 'bf16')
            call_native(deepgemm, inputs, o)
            outs.append(o)
    for stream in streams:
        stream.synchronize()
    for idx, o in enumerate(outs):
        for name, tensor in ref.logical_outputs(o).items():
            ref.assert_bitwise_equal(tensor, base_logical[name], f'stream {idx}: {name}')
    del inputs, base, outs, reference, base_logical
    empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('prepack', [False, True])
def test_native_graph_capture_and_replay(prepack):
    """完成预热后捕获 Graph，重放结果应逐字节一致。

    prepack 为 True 时 prepare 在捕获之前完成，捕获与重放只引用同一 packed
    缓冲的地址。"""
    import deepgemm
    num_tokens, hidden = 200, 4096
    inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, True)
    packed = deepgemm.mega_mhc_prepare_fn(inputs['fn']) if prepack else None
    torch.cuda.synchronize()
    capture_stream = torch.cuda.Stream()

    def kwargs(outputs):
        kw = {**inputs, **outputs}
        kw.pop('y_shared_sf_storage', None)
        if packed is not None:
            kw['fn_packed'] = packed
        return kw

    # 捕获前先在目标 stream 上预热。
    with torch.cuda.stream(capture_stream):
        warm = ref.make_outputs(inputs, 'bf16')
        deepgemm.mega_mhc(**kwargs(warm))
    capture_stream.synchronize()
    expected = ref.logical_outputs(warm)
    expected = {k: v.clone() for k, v in expected.items()}

    graph = torch.cuda.CUDAGraph()
    graph_out = ref.make_outputs(inputs, 'bf16')
    with torch.cuda.stream(capture_stream):
        with torch.cuda.graph(graph, stream=capture_stream):
            deepgemm.mega_mhc(**kwargs(graph_out))
    graph.replay()
    capture_stream.synchronize()
    for name, tensor in ref.logical_outputs(graph_out).items():
        ref.assert_bitwise_equal(tensor, expected[name], f'graph replay: {name}')

    # 再次重放应产生相同字节，不得消费残留的计数器或 scratch。
    graph_out['new_prev_mix'].zero_()
    graph.replay()
    capture_stream.synchronize()
    for name, tensor in ref.logical_outputs(graph_out).items():
        ref.assert_bitwise_equal(tensor, expected[name], f'graph replay 2: {name}')
    del inputs, warm, graph_out, packed
    empty_cache()


@requires_native
@needs_cuda
def test_native_interleaved_sizes_reuse_workspace():
    """插入不同尺寸的调用不得污染下一次相同尺寸调用的结果。"""
    import deepgemm
    hidden = 4096
    big, _ = ref.make_inputs(256, hidden, 2026, True)
    small, _ = ref.make_inputs(17, hidden, 2027, True)
    big_out = ref.make_outputs(big, 'bf16')
    call_native(deepgemm, big, big_out)
    first = {n: t.clone() for n, t in ref.logical_outputs(big_out).items()}
    small_out = ref.make_outputs(small, 'bf16')
    call_native(deepgemm, small, small_out)
    call_native(deepgemm, big, big_out)
    for name, tensor in ref.logical_outputs(big_out).items():
        ref.assert_bitwise_equal(tensor, first[name], name)
    del big, small, big_out, small_out, first
    empty_cache()


# ---------------------------------------------------------------------------
# BF16 数值矩阵与形状覆盖
# ---------------------------------------------------------------------------


@requires_native
@needs_cuda
@pytest.mark.parametrize('is_shifted', [False, True])
def test_bf16_native_matches_reference(is_shifted):
    """运行两种 H 和完整 token 数矩阵的 native BF16 对拍。"""
    import deepgemm
    tokens = (1, 64, 65, 200, 1025) if fast_matrix() else ref.OFFICIAL_TOKEN_COUNTS
    worst = 0.0
    for num_tokens in tokens:
        for hidden in ref.OFFICIAL_HIDDENS:
            inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
            outputs = ref.make_outputs(inputs, 'bf16')
            call_native(deepgemm, inputs, outputs)
            expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
            actual = ref.logical_outputs(outputs)
            report = ref.diagnose_outputs(actual, ref.logical_outputs(expected),
                                          ('bf16', num_tokens, hidden, is_shifted))
            worst_name = max(report, key=lambda k: report[k]['calc_diff'])
            worst = max(worst, report[worst_name]['calc_diff'])
            print(f'  bf16 T={num_tokens:6} H={hidden} '
                  f'{"shifted" if is_shifted else "normal "}: '
                  f'worst {worst_name} calc_diff={report[worst_name]["calc_diff"]:.3e}')
            ref.check_correctness(actual, ref.logical_outputs(expected),
                                  ('bf16', num_tokens, hidden, is_shifted))
            del inputs, outputs, expected
            empty_cache()
    assert worst < 5e-5


@requires_native
@needs_cuda
@pytest.mark.parametrize('num_tokens', [1, 35, 64])
@pytest.mark.parametrize('is_shifted', [False, True])
def test_bf16_native_h5120(num_tokens, is_shifted):
    """覆盖 H=5120 的 main+reduce 数值（normal/shifted、尾块）。"""
    import deepgemm
    inputs, _ = ref.make_inputs(num_tokens, 5120, 2026, is_shifted)
    outputs = ref.make_outputs(inputs, 'bf16')
    call_native(deepgemm, inputs, outputs)
    expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
    ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                          ('h5120', num_tokens, is_shifted))
    del inputs, outputs, expected
    empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('sf_layout', ['col', 'extra'])
def test_fp8_native_h5120_shifted(sf_layout):
    """H=5120 shifted 的 FP8 两种 SF 布局走 main+reduce 并与参考一致。"""
    import deepgemm
    inputs, _ = ref.make_inputs(35, 5120, 2026, True)
    outputs = ref.make_outputs(inputs, sf_layout)
    block_m = outputs.get('shared_sf_block_m', 0)
    call_native(deepgemm, inputs, outputs)
    expected = ref.mhc_reference(**dict(inputs, sf_layout=sf_layout,
                                        shared_sf_block_m=block_m))
    ref.check_correctness(ref.logical_outputs(outputs),
                          ref.logical_outputs(expected, block_m),
                          ('h5120-fp8', sf_layout))
    del inputs, outputs, expected
    empty_cache()


# 分派按"实例容量 + 批量"选路径，下列 H 各自命中一条只有在泛化后才可达的分支：
#   2048/3072  -> Shifted 的 2 轮 reduce 实例（1536 < H <= 3072）
#   6144/8192  -> 多帧 main（H/128 能被 4 整除，H 不在调优集合里）+ Wide 两条
#   9216/10240 -> Normal 的 5 轮 reduce 实例（8192 < H <= 10240）
#   12288      -> 6 轮，回落到 rounds == 0 的动态循环
# 这些形状以前落不进任何实例，出错时表现为"输出停在初值"，所以用参考对拍兜住。
GENERALIZED_HIDDENS = (2048, 3072, 6144, 8192, 9216, 10240, 12288)


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', GENERALIZED_HIDDENS)
@pytest.mark.parametrize('num_tokens', [65, 1025])
@pytest.mark.parametrize('is_shifted', [False, True])
def test_bf16_generalized_shapes(hidden, num_tokens, is_shifted):
    """泛化后的 reduce/main 路线在每个代表性 H 上与参考一致。"""
    import deepgemm
    inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
    outputs = ref.make_outputs(inputs, 'bf16')
    call_native(deepgemm, inputs, outputs)
    expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
    ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                          ('generalized', num_tokens, hidden, is_shifted))
    del inputs, outputs, expected
    empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', [2048, 6144, 9216, 12288])
@pytest.mark.parametrize('num_tokens', [65, 1025])
def test_fp8_generalized_shapes(hidden, num_tokens):
    """FP8 输出在泛化形状上的量化与 SF 写回与参考一致（Shifted + SplitH/Wide 边界）。"""
    import deepgemm
    inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, True)
    outputs = ref.make_outputs(inputs, 'col')
    call_native(deepgemm, inputs, outputs)
    expected = ref.mhc_reference(**dict(inputs, sf_layout='col'))
    ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                          ('generalized-fp8', num_tokens, hidden))
    del inputs, outputs, expected
    empty_cache()


@requires_native
@needs_cuda
def test_bf16_native_repeatability():
    """复用同一组缓冲重复调用，输出应逐字节一致。"""
    import deepgemm
    num_tokens, hidden = 200, 4096
    for is_shifted in (False, True):
        inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
        outputs = ref.make_outputs(inputs, 'bf16')
        kwargs = {**inputs, **outputs}
        call_native(deepgemm, inputs, outputs)
        first = {name: t.clone() for name, t in ref.logical_outputs(outputs).items()}
        for _ in range(3):
            deepgemm.mega_mhc(**kwargs)
            for name, tensor in ref.logical_outputs(outputs).items():
                ref.assert_bitwise_equal(tensor, first[name], name)
        del inputs, outputs, first
        empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('is_shifted', [False, True])
def test_bf16_native_duplicate_tokens(is_shifted):
    """重复的输入行经 native kernel 后应产生逐字节一致的输出行。"""
    import deepgemm
    num_tokens, hidden = 513, 4096
    inputs, duplicates = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
    assert duplicates
    outputs = ref.make_outputs(inputs, 'bf16')
    call_native(deepgemm, inputs, outputs)
    for name, tensor in ref.logical_outputs(outputs).items():
        for token_idx in duplicates:
            ref.assert_bitwise_equal(tensor[token_idx], tensor[0],
                                     f'{name}, token={token_idx}')
    del inputs, outputs
    empty_cache()


@requires_native
@needs_cuda
def test_bf16_native_tail_shapes():
    """检查 token 分块边界附近的尾块形状。"""
    import deepgemm
    hidden = 4096
    for num_tokens in (1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 79, 80):
        for is_shifted in (False, True):
            inputs, _ = ref.make_inputs(num_tokens, hidden, 7, is_shifted)
            outputs = ref.make_outputs(inputs, 'bf16')
            call_native(deepgemm, inputs, outputs)
            expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
            ref.check_correctness(ref.logical_outputs(outputs),
                                  ref.logical_outputs(expected),
                                  ('tail', num_tokens, hidden, is_shifted))
            del inputs, outputs, expected
            empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', [4096, 5120, 7168])
@pytest.mark.parametrize('is_shifted', [False, True])
@pytest.mark.parametrize('prepack', [False, True])
def test_native_h128_tail_boundaries(hidden, is_shifted, prepack):
    """M16/H128（每 CTA 16 token × 128 列）的尾块与有效行边界回归。

    gfx936 上满足 ``H % 128 == 0`` 且 ``1 <= H/128 <= 160`` 的输入自动走这条 main，
    因此本用例不需要环境开关；在 gfx938 上同一形状走 M32 路径，数值门同样成立。
    token 集合覆盖完整块、尾块与多块；``prepack`` 覆盖 ``fn_packed`` 复用与逐次打包。
    每个形状先对参考做数值门，再重复调用检查同输入同结果（自比较）。"""
    import deepgemm

    tokens = (1, 3, 16, 17, 33, 35, 65) if fast_matrix() else (
        1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 35, 48, 64, 65, 128, 256, 1024, 1025)
    repeats = 3 if fast_matrix() else 10
    for num_tokens in tokens:
        inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
        outputs = ref.make_outputs(inputs, 'bf16')
        packed = deepgemm.mega_mhc_prepare_fn(inputs['fn']) if prepack else None
        call_native(deepgemm, inputs, outputs, fn_packed=packed)
        actual = ref.logical_outputs(outputs)
        expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
        case = ('h128', num_tokens, hidden, is_shifted, prepack)
        ref.check_correctness(actual, ref.logical_outputs(expected), case)
        snapshot = {name: value.clone() for name, value in actual.items()
                    if isinstance(value, torch.Tensor)}
        for _ in range(repeats):
            call_native(deepgemm, inputs, outputs, fn_packed=packed)
            repeated = ref.logical_outputs(outputs)
            for name, value in snapshot.items():
                assert torch.equal(repeated[name], value), (case, name)
        del inputs, outputs, expected, packed
        empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', [512, 4352])
@pytest.mark.parametrize('is_shifted', [False, True])
def test_native_h128_linear_grid(hidden, is_shifted):
    """``S = H/128`` 不能八分组时的线性 grid 回落（H=512 → S=4、H=4352 → S=34）。

    八分组要求 ``S >= 8`` 且 ``S % 8 == 0``；这两个形状在 gfx936 上走 ``(M, S, 1)``，
    数值门应与参考一致。"""
    import deepgemm

    for num_tokens in (1, 16, 17, 35):
        inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, is_shifted)
        outputs = ref.make_outputs(inputs, 'bf16')
        call_native(deepgemm, inputs, outputs)
        expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
        ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                              ('h128-linear', num_tokens, hidden, is_shifted))
        del inputs, outputs, expected
        empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', [4160, 4128])
def test_native_h128_shape_fallback(hidden):
    """``H`` 不是 128 的倍数（或 H/128 超出 split 上限）时回落 32-token tile 路径。

    这两个 H 满足默认路径的 32 列整除要求、但不满足 M16 的 128 列约束，
    因此自动选择走到 M32，数值门仍与参考一致。"""
    import deepgemm

    for num_tokens in (1, 17, 35, 64, 65):
        inputs, _ = ref.make_inputs(num_tokens, hidden, 2026, False)
        outputs = ref.make_outputs(inputs, 'bf16')
        call_native(deepgemm, inputs, outputs)
        expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
        ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                              ('h128-fallback', num_tokens, hidden))
        del inputs, outputs, expected
        empty_cache()
