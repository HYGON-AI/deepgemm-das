# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""mega_mhc 测试共用的设备判断、调用整理与 kernel 发射计数。"""

from __future__ import annotations

import os
import time

import pytest
import torch


def cuda_available() -> bool:
    return torch.cuda.is_available()


needs_cuda = pytest.mark.skipif(not cuda_available(), reason='no CUDA/HIP device')


def gcn_arch_name() -> str:
    """返回当前设备的 gcn 架构名；没有设备或查询失败时为空串。"""
    if not cuda_available():
        return ''
    try:
        return str(getattr(torch.cuda.get_device_properties(0), 'gcnArchName', ''))
    except Exception:                                    # pragma: no cover
        return ''


#: T=1 的 M1/H64 main 只在 gfx936 上实例化；其它架构运行 test_mega_mhc.py 的通用矩阵。
requires_gfx936 = pytest.mark.skipif(
    not gcn_arch_name().startswith('gfx936'),
    reason='the T=1 M1/H64 main is instantiated on gfx936 only')


def fast_matrix() -> bool:
    """选择缩小的测试矩阵；默认使用完整矩阵。"""
    return os.environ.get('MEGA_MHC_TEST_FAST', '0') == '1'


def empty_cache() -> None:
    if cuda_available():
        torch.cuda.empty_cache()


def now() -> float:
    """同步设备后返回计时起点，用于大矩阵用例的耗时打印。"""
    if cuda_available():
        torch.cuda.synchronize()
    return time.perf_counter()


def native_available() -> bool:
    try:
        import deepgemm
        return hasattr(deepgemm, 'mega_mhc')
    except Exception:
        return False


requires_native = pytest.mark.skipif(
    not native_available(),
    reason='deepgemm.mega_mhc is unavailable in the loaded extension; '
           'reference/primitives gates do not depend on it')


def call_native(deepgemm, inputs, outputs, **overrides):
    """调用 native 算子，并剔除仅供测试读取布局的存储元数据。

    make_outputs 中的 y_shared_sf_storage 用于保存底层存储，
    算子只接收它的 y_shared_sf 视图，因此不将该元数据传入接口。"""
    kwargs = {**inputs, **outputs}
    kwargs.pop('y_shared_sf_storage', None)
    kwargs.update(overrides)
    return deepgemm.mega_mhc(**kwargs)


def kernel_counts(call, reps: int = 2):
    """在 CUDA activity profiler 下重复 call，按 kernel 名累计设备发射次数。

    预热在计数区间之外；只有产生了设备时间的 kernel 才计入。"""
    from torch.profiler import ProfilerActivity, profile

    call()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(reps):
            call()
        torch.cuda.synchronize()
    counts = {}
    for ev in prof.key_averages():
        if ev.device_time_total > 0:
            counts[ev.key] = counts.get(ev.key, 0) + int(ev.count)
    return counts


def count_kernel(counts, needle: str) -> int:
    """把名字里含 needle 的 kernel 发射次数相加（兼容模板修饰后的名字）。"""
    return sum(count for name, count in counts.items() if needle in name)
