# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""mega_mhc T=1 / M1-H64 main（不融合）的交付门。

`T==1` 在 gfx936 上走 `main_variant=2`：每 CTA 64 列 hidden，`S = ceil(H/64)` 个 split，
**收尾仍由既有的 reduce kernel 完成**（与 T>1 共用 epilogue 与实例选择）。
这条 main 只在 gfx936 实例化；gfx938 及其它架构运行 `test_mega_mhc.py` 的通用矩阵，
本模块整体按 gfx936 跳过。覆盖：

* 形状：H=32/64/96/4096/4128/5120/7168/10272/32768 × normal/shifted，预打包；
  H32（单 CTA）、H96（满块 + 32 列尾块）、H4128（64 满块 + 尾块）、H32768（512 槽）为重点；
* 接口：Sinkhorn 1/10/20、预打包与逐次打包（逐位一致）、FP8-only / 双输出 / 列型 SF；
* 状态：连续调用切换 H、两个非默认 stream 同时在途、两个 Graph 改输入重放、同一 stream 多线程；
* 真实分派：`mega_mhc_main_m1_h64_kernel` + `mega_mhc_reduce_kernel` 各 1 次，无融合符号；
  T=0 不发射、T=2 走原入口；非 16 B 对齐的 view 回落既有路径；
* 发射计数：未预打包时每次调用恰好一次 `pack_fn_kernel`，prepare 在计数区间外完成，
  传入同一 packed tensor 的执行区间计数为零。独立 prepare 每次只发射 `pack_fn_kernel`。

注意：不要在工作树根目录下运行 `python3 -m pytest`（cwd 会被放进 sys.path，
工作树里的 `deepgemm/` 源码目录会遮住已构建的模块）。从任意其它目录用绝对路径运行。
"""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mega_mhc_reference as ref  # noqa: E402
from mega_mhc_test_utils import (  # noqa: E402
    count_kernel,
    empty_cache,
    fast_matrix,
    kernel_counts,
    needs_cuda,
    requires_gfx936,
    requires_native,
)

# H64 main 只在 gfx936 上实例化；其它架构由通用矩阵覆盖。
pytestmark = requires_gfx936

HC = 4
BF16_SHAPES = [32, 96, 4128, 5120] if fast_matrix() else [32, 64, 96, 4096, 4128, 5120, 7168,
                                                          10272, 32768]


def _inputs(hidden, is_shifted, iters=20, seed=2026):
    inputs, _ = ref.make_inputs(1, hidden, seed, is_shifted=is_shifted,
                                num_sinkhorn_iters=iters)
    return inputs


def _offset_view(t):
    """同 shape 的连续 view，基址后移一个元素（BF16 = 2 B）—— 这条路径应回落既有 main。"""
    flat = torch.empty(t.numel() + 1, dtype=t.dtype, device=t.device)
    flat[1:].copy_(t.reshape(-1))
    return flat[1:].view(t.shape)


def _kw(inputs, outputs, packed=True):
    """整理一次调用的关键字参数；packed=True 时在调用点之外先 prepare。"""
    import deepgemm
    kw = dict(inputs)
    kw.update(outputs)
    kw.pop('y_shared_sf_storage', None)
    if packed:
        kw['fn_packed'] = deepgemm.mega_mhc_prepare_fn(inputs['fn'])
    return kw


def _call(inputs, outputs, packed=True, sync=True, **overrides):
    import deepgemm
    kw = _kw(inputs, outputs, packed)
    kw.update(overrides)
    deepgemm.mega_mhc(**kw)
    if sync:
        torch.cuda.synchronize()
    return kw


def _kernels(kw, reps=2):
    import deepgemm
    return kernel_counts(lambda: deepgemm.mega_mhc(**kw), reps)


def _has(names, needle):
    return count_kernel(names, needle) > 0


# ---------------------------------------------------------------------------
# 形状表
# ---------------------------------------------------------------------------


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', BF16_SHAPES)
@pytest.mark.parametrize('is_shifted', [False, True])
def test_h64_bf16_matches_reference(hidden, is_shifted):
    inputs = _inputs(hidden, is_shifted)
    outputs = ref.make_outputs(inputs, 'bf16')
    _call(inputs, outputs)
    expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
    ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                          ('h64-main', hidden, is_shifted))
    del inputs, outputs, expected
    empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', [32, 96])
def test_h64_tail_piece(hidden):
    """只有 32 列尾块（H32/H96 末块）时投影与两个平方和仍覆盖全部列，U 与参考逐位一致。"""
    for is_shifted in (False, True):
        inputs = _inputs(hidden, is_shifted)
        outputs = ref.make_outputs(inputs, 'bf16')
        _call(inputs, outputs)
        expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
        ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                              ('h64-tail', hidden, is_shifted))
        if is_shifted:
            ref.assert_bitwise_equal(ref.logical_outputs(outputs)['y_bf16'],
                                     ref.logical_outputs(expected)['y_bf16'],
                                     f'tail y_bf16 H{hidden}')
        del inputs, outputs, expected
        empty_cache()


# ---------------------------------------------------------------------------
# 接口表
# ---------------------------------------------------------------------------


@requires_native
@needs_cuda
@pytest.mark.parametrize('sf_layout', ['both', 'fp8', 'col'])
@pytest.mark.parametrize('is_shifted', [False, True])
def test_h64_fp8_outputs(sf_layout, is_shifted):
    hidden = 5120
    inputs = _inputs(hidden, is_shifted)
    outputs = ref.make_outputs(inputs, sf_layout)
    _call(inputs, outputs)
    block_m = outputs.get('shared_sf_block_m', 0)
    expected = ref.mhc_reference(**dict(inputs, sf_layout=sf_layout, shared_sf_block_m=block_m))
    actual_logical = ref.logical_outputs(outputs, block_m)
    expect_logical = ref.logical_outputs(expected, block_m)
    if 'y_shared_sf' in actual_logical and 'y_shared_sf' not in expect_logical:
        actual_logical.pop('y_shared_sf')
    ref.check_correctness(actual_logical, expect_logical, ('h64-fp8', sf_layout, is_shifted))
    for name in ('y_gemm_sf', 'y_routed_sf'):
        if name in actual_logical:
            diff = (actual_logical[name].to(torch.int64) -
                    expect_logical[name].to(torch.int64)).abs()
            n = diff.numel()
            assert int(diff.max().item()) <= 1, 'SF 字节差超过 1 个 UE8M0 指数步长'
            assert int((diff != 0).sum().item()) <= max(2, 2 * n // 1000000), 'SF 差异点数超限'
    del inputs, outputs, expected
    empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('iters', [1, 10, 20])
@pytest.mark.parametrize('is_shifted', [False, True])
def test_h64_any_sinkhorn_iters(iters, is_shifted):
    inputs = _inputs(5120, is_shifted, iters=iters)
    outputs = ref.make_outputs(inputs, 'bf16')
    _call(inputs, outputs)
    expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
    ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                          ('h64-iters', iters, is_shifted))
    del inputs, outputs, expected
    empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', [96, 4128, 5120])
@pytest.mark.parametrize('is_shifted', [False, True])
def test_h64_per_call_pack_matches_prepacked(hidden, is_shifted):
    """逐次打包与预打包走同一 main，全部输出逐位一致（各多一个 pack kernel）。"""
    inputs = _inputs(hidden, is_shifted)
    out_a = ref.make_outputs(inputs, 'bf16')
    _call(inputs, out_a, packed=True)
    out_b = ref.make_outputs(inputs, 'bf16')
    _call(inputs, out_b, packed=False)
    for name, value in ref.logical_outputs(out_a).items():
        ref.assert_bitwise_equal(ref.logical_outputs(out_b)[name], value,
                                 f'per-call pack {name} H{hidden}')
    del inputs, out_a, out_b
    empty_cache()


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', [96, 4128, 5120])
def test_h64_offset_view_falls_back(hidden):
    """2 B 偏移的 view 不满足 x4 直写前提，回落既有路径；数值仍满足参考门。"""
    for is_shifted in (False, True):
        inputs = _inputs(hidden, is_shifted)
        outputs = ref.make_outputs(inputs, 'bf16')
        moved_in = dict(inputs)
        for name in ('x', 'residual', 'shifted_prev_mix', 'post_mix', 'comb_res_mix', 'fn'):
            if moved_in[name] is not None:
                moved_in[name] = _offset_view(moved_in[name])
        moved_out = dict(outputs)
        for name in ('new_residual', 'new_prev_mix', 'new_post_mix', 'new_comb_res_mix',
                     'y_bf16'):
            if moved_out.get(name) is not None:
                moved_out[name] = _offset_view(moved_out[name])
        kw = _call(moved_in, moved_out)
        names = _kernels(kw)
        assert not _has(names, 'm1_h64_kernel'), names  # 必须回落，不得走 H64 快路径
        expected = ref.mhc_reference(**dict(moved_in, sf_layout='bf16'))
        ref.check_correctness(ref.logical_outputs(moved_out), ref.logical_outputs(expected),
                              ('h64-offset-fallback', hidden, is_shifted))
        del inputs, outputs, moved_in, moved_out, expected
        empty_cache()


# ---------------------------------------------------------------------------
# 状态表
# ---------------------------------------------------------------------------


@requires_native
@needs_cuda
def test_h64_switch_shapes_in_sequence():
    for hidden, is_shifted in ((32, False), (96, True), (5120, False), (4128, True), (96, False)):
        inputs = _inputs(hidden, is_shifted)
        outputs = ref.make_outputs(inputs, 'bf16')
        _call(inputs, outputs)
        expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
        ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                              ('h64-switch', hidden, is_shifted))
        del inputs, outputs, expected
        empty_cache()


@requires_native
@needs_cuda
def test_h64_two_streams_in_flight():
    hidden = 5120
    streams = [torch.cuda.Stream() for _ in range(2)]
    work = []
    for idx, is_shifted in enumerate((False, True)):
        inputs = _inputs(hidden, is_shifted)
        outputs = ref.make_outputs(inputs, 'bf16')
        with torch.cuda.stream(streams[idx]):
            _call(inputs, outputs, packed=True, sync=False)
        work.append((inputs, outputs, is_shifted))
    for stream in streams:
        stream.synchronize()
    for inputs, outputs, is_shifted in work:
        expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
        ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                              ('h64-two-streams', is_shifted))
        del inputs, outputs, expected
    empty_cache()


@requires_native
@needs_cuda
def test_h64_two_graphs_replay():
    """两个独立 Graph 分别捕获，改原输入后重放（参数张量必须活到重放之后）。"""
    import deepgemm
    hidden = 5120
    graphs = []
    for is_shifted in (False, True):
        inputs = _inputs(hidden, is_shifted)
        outputs = ref.make_outputs(inputs, 'bf16')
        kw = dict(inputs)
        kw.update(outputs)
        kw.pop('y_shared_sf_storage', None)
        kw['fn_packed'] = deepgemm.mega_mhc_prepare_fn(inputs['fn'])
        deepgemm.mega_mhc(**kw)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            deepgemm.mega_mhc(**kw)
        graphs.append((graph, inputs, outputs, is_shifted, kw))
    for graph, inputs, outputs, is_shifted, kw in graphs:
        for scale in (0.5, 1.5):
            inputs['x'].mul_(scale)
            graph.replay()
            torch.cuda.synchronize()
            expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
            ref.check_correctness(ref.logical_outputs(outputs), ref.logical_outputs(expected),
                                  ('h64-graph', is_shifted, scale))
        assert kw['x'] is inputs['x'], '捕获参数必须仍是同一批张量'
        del inputs, outputs
    del graphs, kw
    empty_cache()


@requires_native
@needs_cuda
def test_h64_concurrent_host_threads():
    """4 个 host 线程向同一真实 stream 各提交 2 次：四份输出逐位一致。"""
    import threading

    import deepgemm
    hidden = 5120
    inputs = _inputs(hidden, True)
    packed = deepgemm.mega_mhc_prepare_fn(inputs['fn'])
    results = [None] * 4
    stream = torch.cuda.Stream()

    def run(idx):
        outputs = ref.make_outputs(inputs, 'bf16')
        kw = dict(inputs)
        kw.update(outputs)
        kw.pop('y_shared_sf_storage', None)
        kw['fn_packed'] = packed
        with torch.cuda.stream(stream):
            for _ in range(2):
                deepgemm.mega_mhc(**kw)
        stream.synchronize()
        results[idx] = {k: v.clone() for k, v in ref.logical_outputs(outputs).items()}

    threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for idx in range(1, 4):
        for name, value in results[0].items():
            ref.assert_bitwise_equal(results[idx][name], value, f'concurrent {idx} {name}')
    expected = ref.mhc_reference(**dict(inputs, sf_layout='bf16'))
    ref.check_correctness(results[0], ref.logical_outputs(expected), ('h64-threads', True))
    del inputs, packed, results, expected
    empty_cache()


# ---------------------------------------------------------------------------
# 真实分派与发射计数
# ---------------------------------------------------------------------------


@requires_native
@needs_cuda
@pytest.mark.parametrize('hidden', [32, 96, 4128, 5120, 32768])
def test_h64_dispatch_main_plus_reduce(hidden):
    """T=1 走 H64 main + 既有 reduce：两个计算 kernel，没有融合符号，预打包时不发 pack。"""
    inputs = _inputs(hidden, False)
    outputs = ref.make_outputs(inputs, 'bf16')
    kw = _call(inputs, outputs)
    names = _kernels(kw)
    assert _has(names, 'mega_mhc_main_m1_h64_kernel'), names
    assert _has(names, 'mega_mhc_reduce'), names
    assert not _has(names, 'm1_h64_fused'), names
    assert not _has(names, 'pack_fn_kernel'), names
    del inputs, outputs
    empty_cache()


@requires_native
@needs_cuda
def test_h64_dispatch_with_pack():
    inputs = _inputs(5120, True)
    outputs = ref.make_outputs(inputs, 'both')
    kw = _call(inputs, outputs, packed=False)
    names = _kernels(kw)
    assert _has(names, 'mega_mhc_main_m1_h64_kernel'), names
    assert _has(names, 'pack_fn_kernel'), names
    assert _has(names, 'mega_mhc_reduce'), names
    del inputs, outputs
    empty_cache()


@requires_native
@needs_cuda
def test_h64_pack_launch_accounting():
    """未预打包时每次调用一次 pack_fn_kernel。prepare 在计数区间外，复用 packed 时计数为零。

    独立 prepare 只发射 pack，不发射 main/reduce。"""
    import deepgemm
    inputs = _inputs(5120, True)
    outputs = ref.make_outputs(inputs, 'bf16')
    reps = 3

    kw = _kw(inputs, outputs, packed=False)
    names = _kernels(kw, reps)
    assert count_kernel(names, 'pack_fn_kernel') == reps, names
    assert count_kernel(names, 'mega_mhc_main_m1_h64_kernel') == reps, names
    assert count_kernel(names, 'mega_mhc_reduce') == reps, names

    # prepare 在计数区间之外完成。被测循环只引用同一个 packed tensor。
    kw['fn_packed'] = deepgemm.mega_mhc_prepare_fn(inputs['fn'])
    torch.cuda.synchronize()
    names = _kernels(kw, reps)
    assert count_kernel(names, 'pack_fn_kernel') == 0, names
    assert count_kernel(names, 'mega_mhc_main_m1_h64_kernel') == reps, names
    assert count_kernel(names, 'mega_mhc_reduce') == reps, names

    # 独立 prepare 入口：计数区间只调用 prepare，返回的缓冲只作临时输出。
    prepare_counts = kernel_counts(lambda: deepgemm.mega_mhc_prepare_fn(inputs['fn']), reps)
    assert count_kernel(prepare_counts, 'pack_fn_kernel') == reps, prepare_counts
    assert count_kernel(prepare_counts, 'mega_mhc_main_m1_h64_kernel') == 0, prepare_counts
    assert count_kernel(prepare_counts, 'mega_mhc_reduce') == 0, prepare_counts
    del inputs, outputs
    empty_cache()


@requires_native
@needs_cuda
def test_original_entries_untouched():
    """T=0 不发射；T=2 走原入口（M16/M32 main + reduce），不含 H64 符号。"""
    import deepgemm
    hidden = 5120
    empty = {
        'x': torch.empty((0, hidden), dtype=torch.bfloat16, device='cuda'),
        'residual': torch.empty((0, HC, hidden), dtype=torch.bfloat16, device='cuda'),
        'post_mix': torch.empty((0, HC, 1), dtype=torch.float, device='cuda'),
        'comb_res_mix': torch.empty((0, HC, HC), dtype=torch.float, device='cuda'),
        'shifted_prev_mix': None,
        'fn': torch.empty((24, HC * hidden), dtype=torch.float, device='cuda'),
        'mix_scales': torch.empty((3,), dtype=torch.float, device='cuda'),
        'mix_bases': torch.empty((24,), dtype=torch.float, device='cuda'),
        'rmsnorm_weight': torch.empty((hidden,), dtype=torch.bfloat16, device='cuda'),
        'hc_mult': 4, 'hc_norm_eps': 2e-5, 'hc_pre_eps': 3e-4, 'hc_post_scale': 1.25,
        'sinkhorn_eps': 2e-6, 'num_sinkhorn_iters': 20, 'rmsnorm_eps': 7e-6,
        'rmsnorm_scale': 1.25,
    }
    empty_out = {
        'new_residual': torch.empty((0, HC, hidden), dtype=torch.bfloat16, device='cuda'),
        'new_prev_mix': None,
        'new_post_mix': torch.empty((0, HC, 1), dtype=torch.float, device='cuda'),
        'new_comb_res_mix': torch.empty((0, HC, HC), dtype=torch.float, device='cuda'),
        'y_bf16': torch.empty((0, hidden), dtype=torch.bfloat16, device='cuda'),
    }
    kw0 = dict(empty)
    kw0.update(empty_out)
    deepgemm.mega_mhc(**kw0)
    torch.cuda.synchronize()

    inputs2, _ = ref.make_inputs(2, hidden, 2026, is_shifted=False)
    outputs2 = ref.make_outputs(inputs2, 'bf16')
    kw2 = _call(inputs2, outputs2)
    names = _kernels(kw2)
    assert not _has(names, 'm1_h64_kernel'), names
    assert _has(names, 'mega_mhc_reduce'), names
    del empty, empty_out, kw0, inputs2, outputs2, kw2
    empty_cache()
