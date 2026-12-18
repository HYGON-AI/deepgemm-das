# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Standalone CI tests for paged MQA correctness, Graph replay and timing.

    python3 op_test/ci_test/test_paged_mqa_logits.py --acc
    python3 op_test/ci_test/test_paged_mqa_logits.py --per

--per exports CSV timings beside this script. All test implementations and
references are included here; no other operator test script is required.
"""
import argparse
import csv
import json
from pathlib import Path
import itertools
import random
from functools import partial
import torch
import deepgemm as dg
D, SEED = 128, 20260914
BATCHES, HEADS, LENGTHS, WIDTH = (1, 4, 8, 16, 32, 64), (16, 32, 64), (4096, 72000), 111000
FP8, FNUZ, BF16, INT32, CUDA = torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.bfloat16, torch.int32, "cuda"

def ceil_div(n, d):
    return (n + d - 1) // d

def device_info():
    props = torch.cuda.get_device_properties(0)
    return props.gcnArchName.split(":")[0], props.multi_processor_count

def context_lengths(batch, next_n, heads, mean):
    rng = torch.Generator().manual_seed(SEED + batch + next_n + heads + mean)
    return (mean,) if batch == 1 else tuple(torch.randint(int(.9 * mean), int(1.1 * mean), (batch,), generator=rng).tolist())

def pack_cache(kv, scale, dtype):
    pages, block, _, dim = kv.shape
    return torch.cat((kv.reshape(pages, -1).view(dtype), scale.contiguous().view(dtype).reshape(pages, -1)), 1).view(pages, block, 1, dim + 4)

def make_dense(mode, n, h, block, lengths, width, shared=False, pattern="random"):
    rng = torch.Generator(device=CUDA).manual_seed(SEED)
    counts = [ceil_div(length, block) for length in lengths]
    pages = (max(counts) if shared else sum(counts)) + 11
    order = torch.randperm(pages, generator=rng, device=CUDA, dtype=INT32)
    table = torch.zeros(len(lengths), ceil_div(max(width, max(lengths)), block), device=CUDA, dtype=INT32)
    for row, (end, count) in enumerate(zip(itertools.accumulate(counts), counts)):
        table[row, :count] = order[:count] if shared else order[end-count:end]
    q_shape, kv_shape = (len(lengths), n, h, D), (pages, block, 1, D)
    if mode == "int8":
        q, k = (torch.randint(-127, 128, shape, generator=rng, device=CUDA, dtype=torch.int8) for shape in (q_shape, kv_shape))
        kv = pack_cache(k, torch.rand((pages, block), generator=rng, device=CUDA)*.09+.01, torch.int8)
    elif pattern == "fp8_subnormal":
        q, t = torch.ones(q_shape, device=CUDA), torch.arange(block, device=CUDA)
        q[:, 1::2].neg_()
        q[..., 0] = 0
        k = ((t%8) | ((t//8%2)<<7)).byte()[None, :, None, None].expand(kv_shape).clone()
        k[..., 0] = 0x7e
        q, kv = q.to(FP8), pack_cache(k, torch.ones(pages, block, device=CUDA), torch.uint8)
    else:
        dtype = torch.float16 if mode == "fp16" else BF16
        q, kv = (torch.randn(shape, generator=rng, device=CUDA, dtype=dtype) for shape in (q_shape, kv_shape))
        q = q.to({"fp8": FP8, "e5m2": torch.float8_e5m2}.get(mode, dtype))
        if mode in ("fp8", "mixed", "e5m2"):
            scale = kv.abs().float().amax(3, keepdim=True).clamp_min(1e-4) / 448
            kv = pack_cache((kv * scale.reciprocal()).to(FP8), scale, torch.uint8)
    weights = torch.randn(len(lengths) * n, h, generator=rng, device=CUDA)
    return q, kv, weights, torch.tensor(lengths, device=CUDA, dtype=INT32), table

def pad_rows(x, extra):
    flat = x.flatten(1)
    storage = torch.empty(x.size(0), flat.size(1) + extra, device=x.device, dtype=x.dtype)
    storage[:, :flat.size(1)].copy_(flat)
    return storage[:, :flat.size(1)].view(x.shape)

def extents(lens, n):
    return (lens[:, None] - torch.arange(n - 1, -1, -1, device=CUDA, dtype=INT32)).clamp_min_(0)

def dense_call(inputs, width, *, prefill=False, metadata=True):
    q, kv, weights, lens, table = inputs
    lengths = extents(lens, q.size(1)) if lens.dim() == 1 and not prefill else lens.reshape(q.shape[:2])
    plan = dg.get_paged_mqa_logits_metadata(lengths, kv.size(1)) if metadata else None
    return dg.fp8_fp4_paged_mqa_logits((q, None), kv, weights, lengths, table, plan, width, is_prefill=prefill)

def kv_values(kv, mode):
    if kv.dtype not in (torch.uint8, torch.int8):
        return kv[:, :, 0].float(), None
    pages, block = kv.shape[:2]
    raw = kv.flatten(1)
    dtype = torch.int8 if mode == "int8" else FP8
    keys = raw[:, :block * D].contiguous().view(dtype).view(pages, block, D).float()
    scales = raw[:, block * D:].contiguous().view(torch.float32)
    return keys, scales

def dense_reference(q, kv, weights, lens, table, width, scales=None):
    batch, n = q.shape[:2]
    block = kv.size(1)
    ends = (extents(lens, n) if lens.dim() == 1 else lens).clamp(0, min(width, table.size(1) * block))
    output = torch.zeros(batch * n, width, device=CUDA)
    for b, length in enumerate(ends.amax(1).tolist()):
        pages = table[b, :ceil_div(length, block)].long()
        keys = kv[pages].flatten(0, 1)[:length]
        if scales is not None:
            keys = dequantize_mx(keys, scales[pages].flatten()[:length], "mxfp4")
        dots = q[b].float() @ keys.float().T
        output[b*n:(b+1)*n, :length] = (dots.relu() * weights[b*n:(b+1)*n, :, None]).sum(1)
    return output, torch.arange(width, device=CUDA)[None] < ends.reshape(-1, 1)

def check_dense(actual, reference, valid):
    assert actual.dtype == torch.float32 and actual.shape == reference.shape
    got, want = actual[valid], reference[valid]
    error = float((got - want).double().norm() / want.double().norm().clamp_min(1e-30))
    assert error <= 2e-5, f"relative L2 {error}"
    return error

def bench(call):
    for _ in range(10):
        call()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(100):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 10

def capture(call, stream=None):
    stream = stream or torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        call()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        output = call()
    return graph, output

def expect_error(call, message):
    try:
        call()
    except (RuntimeError, TypeError) as error:
        assert message in str(error), str(error)
    else:
        raise AssertionError(f"expected rejection containing {message!r}")

def dense_extra_cases(mode):
    cases = {
        "fp8": [
            (4, 64, 64, (4093, 4096, 4101, 4111), 8192), (1, 32, 64, (64,), 257), (2, 64, 64, (67, 129, 191, 257), 320, True),
            (1, 32, 64, (65, 127, 193, 255, 257, 319, 385, 511), 513),
            (2, 64, 64, tuple(64*(2+i%8) for i in range(16)), 1025, True), (1, 32, 64, tuple(1025+i*17 for i in range(32)), 2049),
            (2, 64, 64, tuple(1024 - i % 8 * 17 for i in range(64)), 1088, True),
            (1, 64, 64, tuple(513 + i % 16 * 31 for i in range(128)), 1025),
            (1, 8, 4, (16, 31, 64, 67), 96), (2, 16, 8, (17, 24, 33, 64, 79, 96, 127, 145), 160, True),
            (1, 8, 16, (16, 31, 64, 67), 96), (2, 16, 32, (32, 63, 96, 129), 160),
            (2, 8, 64, (64, 65, 127, 129), 160), (4, 64, 64, (192, 257), 320),
            (2, 32, 64, (72000,), WIDTH), (1, 32, 64, (4079, 4096, 4111, 4137), 8192),
        ],
        "bf16": [(1, 32, 16, tuple(257 + i % 8 * 31 for i in range(16)), 544)],
        "fp16": [(2, 64, 32, tuple(513 + i % 16 * 29 for i in range(32)), 1088, True)],
        "int8": [(1, 8, 64, tuple(257+i%16*17 for i in range(64)), 640), (2, 32, 8, (129, 192, 255, 287), 320, True)],
        "mixed": [(2, 16, 16, tuple(3584+i*64 for i in range(8)), 4097),
                  (2, 16, 8, (17, 24, 33, 64, 79, 96, 127, 145), 160), (1, 64, 4, (16, 31, 64, 67), 96)],
    }
    yield from cases[mode]
    if mode == "fp8":
        for (b, n), h, length in itertools.product(((1, 1), (1, 2), (64, 1), (64, 2), (128, 1)), (32, 64), LENGTHS):
            yield n, h, 64, context_lengths(b, n, h, length), WIDTH
        shapes = [(4, 1, 8), (4, 2, 16), (8, 1, 16), (8, 2, 8), (16, 1, 8),
                  (16, 2, 16), (32, 1, 16), (32, 2, 8), (64, 1, 8), (64, 2, 16)]
    elif mode == "mixed":
        shapes = [(4, 1, 8), (4, 2, 16), (8, 1, 16), (8, 2, 8), (16, 1, 32),
                  (16, 2, 16), (32, 1, 64), (32, 2, 8), (64, 1, 32), (64, 2, 64)]
    else:
        shapes = [(4, 1, 8), (4, 5, 64), (8, 2, 16), (8, 4, 32), (16, 3, 8),
                  (16, 4, 16), (32, 2, 64), (32, 5, 16), (64, 1, 32), (64, 3, 64),
                  (32, 2, 16), (32, 4, 32), (64, 5, 64)]
    for block_kv, next_n, heads in shapes:
        batch = 4 if next_n >= 3 else 8
        lengths = tuple(16 * block_kv + (i * 13) % block_kv for i in range(batch))
        yield next_n, heads, block_kv, lengths, 17 * block_kv + 3
    next_n, heads, block_kv = dict(fp8=(2, 8, 16), mixed=(2, 16, 32), bf16=(3, 8, 32),
                                   fp16=(4, 16, 64), int8=(5, 8, 64))[mode]
    yield next_n, heads, block_kv, (71903, 72011, 72079, 72007), 111000

def test_dense(benchmark=True):
    defaults = ("bf16", "fp8", "int8") if device_info()[0] == "gfx936" else ("fp8",)
    for dtype in dict.fromkeys(defaults + ("bf16", "fp16", "fp8", "mixed", "int8")):
        cases = list(dense_extra_cases(dtype))
        if dtype in defaults:
            cases[:0] = [(n, h, 64, context_lengths(b, n, h, mean), WIDTH)
                         for n, b, h, mean in itertools.product((1, 2, 4), BATCHES, HEADS, LENGTHS)]
        if dtype in ("fp8", "bf16", "int8"):
            cases.append((1, 32, 64, (0, 1, 63, 64, 65, 255, 256, 257), 513))
        if dtype == "fp8":
            cases += [(2, h, 64, (72000,), WIDTH, False, False, "fp8_subnormal") for h in (32, 64)]
            cases += [(1, 32, 64, (15360,) * 32, 16384, True), (2, 64, 64, (67, 129, 191, 257), 320, True, True)]
            cases += [(1, 32, p, (67, 129, 256, 257), 320, False, True) for p in (4, 8)]
        cases = dict.fromkeys(row + (False, False, "random")[len(row)-5:] for row in cases)
        for case in cases:
            n, h, block, lengths, width, shared, strided, pattern = case
            q, kv, w, lens, table = make_dense(dtype, n, h, block, lengths, width, shared, pattern)
            if strided:
                kv, table = pad_rows(kv, 8), pad_rows(table, 3)
            inputs = q, kv, w, lens, table
            keys, scales = kv_values(kv, dtype)
            reference, valid = dense_reference(q, keys if scales is None else keys*scales[..., None], w, lens, table, width)
            score = partial(dense_call, inputs, width)
            error = check_dense(score(), reference, valid)
            print(f"Dense {dtype} (N,H,P,lengths,width,shared,strided,pattern)={case} seed={SEED} L2={error:.3e}", flush=True)
            if benchmark:
                tokens = [min(length, width) for length in lengths]
                size = q.nbytes + w.nbytes + len(lens)*n*4 + int(valid.sum())*4
                size += sum(ceil_div(t, block)*4 + t*kv.size(3)*kv.element_size() for t in tokens)
                us = bench(score)
                print(f"  {us:.2f} us e2e, {size/us/1e3:.2f} GB/s effective")

def replay_updates(inputs, width, mode, *, prefill=False, grouped=False):
    q, kv, w, lens, table = inputs
    yield
    if q.dtype == FP8:
        q.view(torch.uint8).bitwise_xor_(128)
    else:
        q.copy_((q.float() * (-1 if q.dtype in (FNUZ, torch.int8) else -.5 if grouped else -.75)).to(q.dtype))
    yield
    raw = kv.flatten(1) if kv.dtype in (torch.uint8, torch.int8) else None
    if raw is None:
        kv.mul_(-.5)
    elif mode == "int8":
        raw[:, :kv.size(1)*D].view(torch.int8).neg_()
    else:
        raw[:, :kv.size(1)*D].bitwise_xor_(128)
    yield
    if raw is not None:
        raw[:, kv.size(1)*D:].view(torch.float32).mul_(1.125)
    w.mul_(-.75 if grouped else -.5)
    if grouped or prefill and not lens[0]:
        lens.copy_(torch.arange(len(lens), device=CUDA, dtype=INT32)*7 + (257 if grouped else 0))
    else:
        lens.sub_(1).clamp_min_(0)
    selected = slice(None) if prefill else lens > kv.size(1)
    table[selected, :2] = table[selected, :2].flip(1)
    yield
    lens.fill_(min(width, table.size(1)*kv.size(1)))
    yield

def replay_dense(inputs, width, mode, *, prefill=False, alternating=False, metadata=True):
    q, kv, w, lens, table = inputs
    if alternating:
        lens[::2] = 0
    run = partial(dense_call, inputs, width, prefill=prefill, metadata=metadata)
    graph, got = capture(run)
    print(f"Dense Graph {mode} Q={q.shape} KV={kv.shape} width={width} prefill={prefill} meta={metadata} alternating={alternating} seed={SEED} lengths={lens.tolist()}", flush=True)
    for _ in replay_updates(inputs, width, mode, prefill=prefill):
        got.fill_(float("nan"))
        graph.replay()
        valid = torch.arange(width, device=CUDA) < extents(lens, q.size(1)).reshape(-1, 1)
        if prefill:
            check_prefill(got, inputs, width)
        else:
            keys, sf = kv_values(kv, mode)
            check_dense(got, *dense_reference(q, keys if sf is None else keys*sf[..., None], w, lens, table, width))
        assert torch.isnan(got[~valid]).all() and torch.equal(got[valid], run()[valid])

def test_dense_graph():
    cases = [
        ("fp8", 2, 64, 64, (67, 129, 191, 257), 320, True, False), ("fp8", 1, 8, 4, (16, 31, 64, 67), 96, False, True),
        ("bf16", 1, 32, 16, tuple(257 + i%8*31 for i in range(16)), 544, False, True),
        ("fp8", 2, 32, 64, (72000,), WIDTH, False, False), ("int8", 5, 64, 4, (64, 65, 66, 67), 71, False, False),
        ("bf16", 3, 8, 16, tuple(256 + i*13%16 for i in range(4)), 275, False, True),
        ("int8", 5, 64, 64, tuple(1024 + i*13%64 for i in range(4)), 1091, False, False),
        ("fp8", 1, 32, 64, (15360,) * 32, 16384, True, False), ("fp8", 1, 32, 64, (4079, 4096, 4111, 4137), 8192, False, True),
        ("fp8", 1, 32, 64, (65, 127, 193, 255), 257, False, True),
        *((mode, n, h, 32, tuple(512+i*13%32 for i in range(b)), 547, False, meta)
          for mode, n, h, b, meta in (("fp8", 2, 8, 8, True), ("bf16", 2, 16, 8, False), ("fp16", 4, 32, 4, True))),
    ]
    cases += [(mode, n, 32, 64, context_lengths(4, n, 32, 4096), WIDTH, False, True)
              for mode, n in itertools.product(("fp8", "bf16", "int8"), (1, 2))]
    cases += [("fp8", 1, 32, 64, context_lengths(32, 1, 32, 4096), WIDTH, shared, False) for shared in (False, True)]
    cases += [("fp8", 1, 32, 64, (mean,) * 32, WIDTH, True, False) for mean in LENGTHS]
    for mode, n, h, p, lens, width, shared, meta in cases:
        replay_dense(make_dense(mode, n, h, p, lens, width, shared), width, mode, metadata=meta)
    for h in (32, 64):
        replay_dense(make_dense("fp8", 2, h, 64, (72000,), WIDTH, pattern="fp8_subnormal"), WIDTH, "fp8", metadata=False)
    for page in (4, 8):
        q, kv, w, lens, table = make_dense("fp8", 1, 32, page, (67, 129, 256, 257), 320)
        replay_dense((q, pad_rows(kv, 8), w, lens, pad_rows(table, 3)), 320, "fp8")

def check_prefill(result, inputs, width):
    q, kv, w, lens, table = inputs
    assert result.shape == (q.size(0), width) and result.dtype == torch.float32
    length = min(int(lens.max().clamp_min(0)), width) if lens.numel() else 0
    if length == 0:
        return
    keys, scales = kv_values(kv, "int8" if kv.dtype == torch.int8 else "fp8")
    ids = table[0, :ceil_div(length, kv.size(1))].long()
    keys, scales = keys[ids].flatten(0, 1)[:length], scales[ids].flatten()[:length].double()
    pos = torch.arange(length, device=CUDA)
    errors = torch.zeros(4, device=CUDA, dtype=torch.float64)
    for row in range(0, len(q), 32):
        dots = q[row:row+32, 0].float() @ keys.T
        want = ((dots.double().relu() * w[row:row+32, :, None].double()).sum(1) * scales)[pos < lens[row:row+32, None]]
        got = result[row:row+32, :length][pos < lens[row:row+32, None]].double()
        if want.numel():
            delta = got - want
            errors[:2] += torch.stack((delta.square().sum(), want.square().sum()))
            errors[2:] = torch.maximum(errors[2:], torch.stack((delta.abs().max(), want.abs().max())))
    assert (errors[0] / errors[1].clamp_min(1e-30)).sqrt() <= 2e-5
    assert errors[2] / errors[3].clamp_min(1) < 2e-5

def prefill_inputs(mode, h, page, lengths, width, pattern="random"):
    inputs = make_dense(mode, 1, h, page, lengths, width, True, pattern)
    inputs[-1].copy_(inputs[-1][lengths.index(max(lengths))].clone())
    return inputs

def prefill_chunk(chunk, mode):
    tokens, heads, block_kv, pages, width = 4096, 64, 64, 1161, chunk*8192
    generator = torch.Generator(device="cuda").manual_seed(SEED)
    kv = torch.randint(-128, 128, (pages, block_kv, 1, D),
                       dtype=torch.int8, device="cuda", generator=generator)
    scales = torch.rand((pages, block_kv), dtype=torch.float32,
                        device="cuda", generator=generator) * 0.09 + 0.01
    shared_pages = torch.randperm(pages, device="cuda", generator=generator)[:512].int()
    table = shared_pages[:width // block_kv].repeat(tokens, 1)
    generator.manual_seed(SEED + chunk)
    q = torch.randint(-128, 128, (tokens, 1, heads, D), dtype=torch.int8,
                      device="cuda", generator=generator)
    weights = torch.randn((tokens, heads), dtype=torch.float32,
                          device="cuda", generator=generator)
    weights *= torch.rand((tokens, heads), device=CUDA, generator=generator)*.09+.01
    context = torch.arange(tokens, dtype=torch.int32, device="cuda") * 2 + (chunk - 1) * 8192
    if mode == "fp8":
        q, kv = q.to(FP8), kv.to(FP8)
    cache = pack_cache(kv, scales, torch.uint8 if mode == "fp8" else torch.int8)
    return (q, cache, weights, context, table), width

def test_prefill(benchmark=True):
    pages = (4, 8, 16, 32, 64)
    aligned = ((8, 4), (16, 8), (32, 16), (32, 32), (64, 64))
    for mode in ("int8", "fp8") if device_info()[0] == "gfx938" else ("int8",):
        def check(inputs, width, timed=False):
            run = partial(dense_call, inputs, width, prefill=True, metadata=False)
            print(f"Prefill {mode} Q={inputs[0].shape} P={inputs[1].size(1)} width={width} seed={SEED} lengths={inputs[3].tolist()}", flush=True)
            check_prefill(run(), inputs, width)
            if timed and benchmark:
                us = bench(run)
                print(f"  {us:.2f} us e2e, {2*D*inputs[0].size(2)*int(inputs[3].clamp(0,width).sum())/us/1e6:.2f} TFLOPS")
        shapes = list(itertools.product(BATCHES, HEADS, (64,), LENGTHS))
        shapes += [(4, h, p, mean) for h, p, mean in itertools.product((8, *HEADS), pages, LENGTHS) if p != 64 or h == 8]
        for b, h, p, mean in shapes:
            check(prefill_inputs(mode, h, p, context_lengths(b, 1, h, mean), WIDTH), WIDTH, timed=True)
        edges = [(b, h, p, p*3+1) for (h, b), p in itertools.product(((8, 1), (16, 31), (32, 32), (64, 33)), pages)]
        tails = itertools.product((65, 127, 129), (255, 256, 257), (8, *HEADS), (16, 32, 64))
        if mode == "int8":
            tails = ((b, width, h, p) for b, width, (h, p) in itertools.product((31, 32, 33), (255, 256, 257), aligned))
        edges += [(b, h, p, width) for b, width, h, p in tails]
        for b, h, p, width in edges:
            inputs = prefill_inputs(mode, h, p, (width,) * b, width)
            lengths = (width, 0, p-1, p, p+1)
            inputs[3].copy_(torch.tensor([lengths[row % 5] for row in range(b)], device=CUDA, dtype=INT32))
            check(inputs, width)
        for chunk in (1, 2, 3, 4):
            check(*prefill_chunk(chunk, mode), timed=True)
        if mode == "fp8":
            for p in pages:
                check(prefill_inputs(mode, 64, p, (p*3+1,) * 33, p*3+1, "fp8_subnormal"), p*3+1)
            codes = torch.arange(256, device=CUDA, dtype=torch.uint8)
            q = codes[:, None, None, None].expand(256, 1, 8, D).contiguous().view(FP8)
            w = torch.full((256, 8), 1 / 8, device=CUDA)
            lens = torch.full((256,), 256, device=CUDA, dtype=INT32)
            values = codes.view(FP8).float()
            want = torch.fmax(values[:, None] * values[None, :] * D, torch.zeros_like(values))
            for p in (16, 32, 64):
                k = codes[:, None].expand(256, D).reshape(-1, p, 1, D)
                kv = pack_cache(k, torch.ones(256 // p, p, device=CUDA), torch.uint8)
                table = torch.arange(256 // p, device=CUDA, dtype=INT32).repeat(256, 1)
                got = dense_call((q, kv, w, lens, table), 256, prefill=True, metadata=False)
                assert torch.equal(got.view(INT32), want.view(INT32))
                print(f"Prefill FP8 all byte pairs B=256 N=1 H=8 P={p} width=256 PASS")
        inputs = prefill_inputs(mode, 32, 64, context_lengths(4, 1, 32, 4096), WIDTH)
        replay_dense(inputs, WIDTH, mode, prefill=True, metadata=False)
        shapes = ((33, 257), (64, 257), (33, 256), (64, 256)) if mode == "fp8" else ((33, 257),)
        for (b, width), (h, p) in itertools.product(shapes, aligned):
            replay_dense(prefill_inputs(mode, h, p, (width,) * b, width), width, mode,
                         prefill=True, alternating=True, metadata=False)
        q, kv, w, lens, table = inputs
        call = partial(dense_call, width=WIDTH, prefill=True, metadata=False)
        expect_error(lambda: call((q.to(BF16), kv, w, lens, table)), "prefix prefill Q must be INT8 or E4M3FN FP8")
        expect_error(lambda: call((q, kv.view(torch.uint8 if mode == "int8" else torch.int8), w, lens, table)),
                     "prefix prefill requires packed")
        expect_error(lambda: call((q.repeat(1, 2, 1, 1), kv, w, lens[:, None].expand(-1, 2).contiguous(), table)),
                     "prefix prefill requires next_n=1")
        expect_error(lambda: call((q, kv, w, lens, table[:, :-1])), "page table does not cover")
        q, kv, w, lens, table = prefill_inputs(mode, 8, 4, (8,), 8)
        for data, width, shape in (((q[:0], kv, w[:0], lens[:0], table[:0]), 8, (0, 8)), ((q, kv, w, lens, table), 0, (1, 0))):
            got = dense_call(data, width, prefill=True, metadata=False)
            assert got.shape == shape and got.dtype == torch.float32

def test_group_sparse_mask(benchmark=True):
    graphs = (("bf16", 1, 64, None), ("mixed", 3, 8, None), ("fp8", 6, 32, None),
              ("fp8", 3, 8, None), ("fp8", 5, 16, None), ("fp8", 4, 64, None), ("fp8", 1, 16, None),
              ("int8", 5, 16, None), ("int8", 3, 8, FP8), ("int8", 4, 64, FNUZ))
    groups = (1, 3, 4, 5, 6)
    cases = [(mode, g, h, dtype, 4096, 1, 0, False, False) for mode, g, h in
             itertools.product(("bf16", "mixed", "fp8", "fp8_fnuz", "int8"), groups, (8, *HEADS))
             for dtype in ((None, FP8, FNUZ) if mode == "int8" else (None,))]
    cases += [(mode, g, h, None, 320, 5, ctas, True, False) for mode, g, ctas in
              itertools.product(("bf16", "mixed", "fp8", "int8"), groups, (0, 1, 32))
              for h in ((8, *HEADS) if mode == "fp8" else (32,))]
    cases += [("fp8", 4, h, None, 4096, 1, 0, False, True) for h in (8, *HEADS)]
    cases.append(("bf16", 1, 64, None, 320, 40, 0, False, False))
    for mode, group, h, dtype, width, requests, ctas, strided, subnormal, graph in (
            [(*case, False) for case in cases] + [(*case, 320, 1, 0, False, False, True) for case in graphs]):
        b = 8 if group == requests == 1 else group * requests
        q, kv, w, lens, table = make_dense("fp8" if mode == "fp8_fnuz" else mode, 1, h, 64, (width,) * b, width,
                                           group != 1, "fp8_subnormal" if subnormal else "random")
        lens.sub_(torch.arange(b, device=CUDA, dtype=INT32) * 3).clamp_min_(0)
        if group > 1:
            table.copy_(torch.stack([table[0].roll(r) for r in range(requests)]).repeat_interleave(group, dim=0))
        if mode == "int8":
            q, kv = q.to(dtype or BF16), kv.view(torch.uint8)
        elif mode == "fp8_fnuz":
            q = q.float().to(FNUZ)
        if strided:
            kv.flatten(1)[:, :16*D].zero_()
            kv, table = pad_rows(kv, 16), pad_rows(table, 3)
            endpoints = (-1, 0, 1, 15, 16, 63, 64, 319, 320, 321)
            lens.copy_(torch.tensor([endpoints[i % len(endpoints)] for i in range(b)], device=CUDA, dtype=INT32))
        options = dict(persistent_ctas=ctas)
        score = dg.page_mqa_logits_sparse_mask
        if mode == "int8" or group != 1 or strided:
            score = dg.page_mqa_logits_sparse_mask_grouped_int8 if mode == "int8" else dg.page_mqa_logits_sparse_mask_grouped
            options["group_size"] = group
        run = partial(score, q, kv, w, lens, table, width, **options)
        print(f"Sparse mask {mode} Q={tuple(q.shape)} {q.dtype} width={width} group={group} requests={requests} "
              f"ctas={ctas} strided={strided} subnormal={subnormal} graph={graph} seed={SEED} lengths={lens.tolist()}", flush=True)
        def check(output):
            values, mask = output
            assert values.shape == (b, width) and values.dtype == torch.float32
            assert mask.shape == (b, ceil_div(width, 16)) and mask.dtype == torch.int16
            pos = torch.arange(width, device=CUDA)
            valid = pos < lens[:, None].clamp(0, width)
            bits = (((mask.int()[:, pos // 16] >> (pos % 16)) & 1) != 0) & valid
            keys, scales = kv_values(kv, mode)
            if mode == "int8":
                keys, scales = (keys * scales[..., None]).bfloat16().float(), None
            for row, length in enumerate(lens.clamp(0, width).tolist()):
                ids = table[row, :ceil_div(length, 64)].long()
                dots = q[row, 0].float() @ keys[ids].reshape(-1, D)[:length].T
                want = (dots.double().relu() * w[row, :, None].double()).sum(0)
                if scales is not None:
                    want *= scales[ids].flatten()[:length].double()
                got = torch.where(bits[row, :length], values[row, :length], 0).double()
                assert (got - want).norm() <= 2e-5 * want.norm().clamp_min(1e-30)
            return bits
        if not graph:
            check(run())
            if benchmark and not strided and not subnormal and dtype is None and width == 4096 and h == (32 if device_info()[0] == "gfx938" else 64):
                print(f"  {bench(run):.2f} us")
            if mode == "bf16" and requests == 40:
                expect_error(lambda: run(clean_logits=False), "clean_logits=True")
                expect_error(lambda: dg.page_mqa_logits_sparse_mask_grouped(q, kv, w, lens, table, width, group_size=2), "invalid")
            continue
        lens[::2] = 0
        replay, out = capture(run)
        for _ in replay_updates((q, kv, w, lens, table), width, mode, grouped=True):
            replay.replay()
            bits = check(out)
            eager = run()
            assert torch.equal(bits, check(eager)) and torch.equal(eager[0][bits], out[0][bits])

def quantize_mx(x, fmt):
    groups = x.reshape(-1, 4, 32).float()
    scales = groups.abs().amax(-1).clamp_min(1e-4) / (6 if fmt == "mxfp4" else 448)
    bits = scales.contiguous().view(torch.int32)
    exponents = ((bits >> 23) + ((bits & 0x7fffff) != 0).int()).clamp(1, 254)
    scales = (exponents << 23).contiguous().view(torch.float32)
    values = (groups * (1.0 / scales[..., None])).flatten(1)
    if fmt == "mxfp8":
        payload = values.to(FP8)
    else:
        codes = torch.zeros_like(values, dtype=torch.uint8)
        for boundary, inclusive in zip((.25, .75, 1.25, 1.75, 2.5, 3.5, 5),
                                       (False, True, False, True, False, True, False)):
            codes += (values.abs() >= boundary if inclusive else values.abs() > boundary).byte()
        codes |= ((values < 0) & (codes != 0)).byte() << 3
        payload = (codes[:, ::2] | (codes[:, 1::2] << 4)).view(torch.int8)
    return payload, exponents.byte().contiguous().view(INT32).flatten()

def dequantize_mx(payload, scales, fmt, exact=False):
    if fmt == "mxfp4":
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device=CUDA)
        values = lut[torch.stack((payload.byte() & 15, payload.byte() >> 4), -1).flatten(-2).long()]
    else:
        values = payload.view(torch.float8_e4m3fn).float()
    exponents = torch.stack([(scales.long() >> (8 * g)) & 255 for g in range(4)], -1).int() - 127
    decoded = torch.ldexp((values.double() if exact else values).unflatten(-1, (4, 32)), exponents[..., None])
    if exact:
        decoded = decoded.masked_fill((exponents == 128)[..., None] | (decoded.abs() >= 2.**128), 0)
    return decoded.flatten(-2)

def sample_candidates(lengths, indices, block, capacity, seed):
    rng, previous, request = random.Random(seed), [], None
    rows = []
    for length, owner in zip(lengths, indices):
        available = ceil_div(length, block)
        count = min(available, capacity)
        if available <= capacity:
            picks = list(range(available))
        elif owner != request:
            picks = rng.sample(range(available), count)
        else:
            eligible = [b for b in previous if b < available]
            picks = rng.sample(eligible, min(round(count*.8), len(eligible)))
            picked = set(picks)
            while len(picked) < count:
                picked.add(rng.randrange(available))
            picks = sorted(picked)
        previous, request = sorted(picks), owner
        rows.append(previous + [previous[-1] if previous else 0] * (capacity-count))
    return torch.tensor(rows, device=CUDA, dtype=INT32)

def sparse_cases():
    for fmt, m, length, h in itertools.product(("mxfp4", "mxfp8"), (2048, 1024, 512),
            (4096, 8192, 16384, 32768, 65536, 131072, 262144), (8, 12, 20, 32)):
        yield h, fmt, 512, length, 8, m, 64, None
    _, cus = device_info()
    edges = ((1, 64, 16, 8), (3, 64, 16, 8), (cus-1, 16387, 16, 1024), (cus+1, 16387, 16, 1024),
             (2*cus+1, 16387, 16, 1024), (3, 1048576, 8, 2048))
    for (rows, length, block, m), h in itertools.product(edges, (8, 12, 20, 32)):
        yield h, "mxfp4", rows, length, block, m, 64, None
    yield from ((h, "mxfp8", 3, 64, 16, 8, 64, None) for h in (8, 12, 20, 32))
    # LightOp geometries. Omitted request specs use one request with a fixed context.
    lightop = (
        (4, 2, 79, 8, 8, 64), *((h, 3, 4099, 8, 32, 64) for h in range(4, 32, 4)),
        (32, 1, 31, 8, 4, 64), (32, 2, 0, 8, 8, 64), (32, 2, 65, 8, 8, 64),
        *((32, 3, length, 8, 128, 64) for length in (1, 7, 8, 9)), (32, 3, 79, 8, 8, 64),
        *((32, 3, length, 8, 32, 64) for length in (1027, 2051, 3073, 4099)),
        *((32, 3, length, 8, 128, 64, (1, True, 1, 0, 0)) for length in (65535, 65536, 65537)),
        (32, 3, 65539, 16, 8, 16), (32, 3, 65539, 16, 128, 64), (32, 3, 65539, 16, 2052, 256),
        *((32, 3, 131072, 8, m, 64) for m in (4, 8, 12, 32, 64, 128)),
        (32, 3, 131072, 8, 128, 64, (1, True, 1, 0, 0)), *((32, 3, 131072, 8, m, 64) for m in (256, 512, 1024, 2044, 2048, 2052, 4096)),
        (32, 3, 1048576, 8, 128, 64, (1, True, 1, 0, 0)), (32, 4, 1024, 8, 4, 64), (32, 8, 65, 8, 8, 64, (2, True, 1, 0, 0)),
        *((32, 8, 2049, 8, 32, page, (2, True, 1, 0, 0)) for page in (8, 16, 32, 64, 128, 256)),
        (32, 8, 4097, 8, 128, 64, (2, True, 1, 0, 0)), (32, 8, 65537, 8, 128, 64, (2, False, 1, 0, 0)),
        (32, 32, 8191, 8, 128, 64, (2, True, 1, 0, 0)), (32, 64, 4096, 8, 2048, 64),
        *((32, 64, length, 8, 2048, 64, (1, True, 1, 0, 0)) for length in (32768, 65536, 98304, 131072)),
        (32, 128, 65535, 8, 32, 64, (2, True, 1, 0, 0)), (32, 512, 257, 8, 8, 64, (2, True, 1, 0, 0)),
        (32, 512, 4096, 8, 2048, 64, (1, True, 8, 0, 0)), (32, 1024, 257, 8, 8, 64, (2, True, 1, 0, 0)),
        (32, 2048, 16384, 8, 2048, 64, (1, True, 8, 0, 0)), (32, 4096, 257, 8, 8, 64, (2, True, 1, 0, 0)),
        *((32, 4096, length, 8, 2048, 64, (1, True, 8, 0, length-32768)) for length in (32768, 65536, 131072)),
    )
    yield from ((h, "mxfp4", r, length, b, m, p, *spec) if spec else
                (h, "mxfp4", r, length, b, m, p, (1, False, 1, 0, 0)) for h, r, length, b, m, p, *spec in lightop)

def mx_cache(pages, page, fmt, padding, dtype=BF16, source=None):
    dim = 64 if fmt == "mxfp4" else 128
    storage = torch.empty(pages, page * (dim + 4) + padding, device=CUDA, dtype=torch.uint8)
    for begin in range(0, pages, 16384):
        end = min(begin + 16384, pages)
        values = source[begin*page:end*page] if source is not None else torch.randn((end-begin)*page, D, device=CUDA, dtype=dtype)
        p, sf = quantize_mx(values, fmt)
        storage[begin:end, :page*dim] = p.view(torch.uint8).reshape(end-begin, -1)
        storage[begin:end, page*dim:page*(dim+4)] = sf.view(torch.uint8).reshape(end-begin, -1)
    return storage[:, :page*(dim+4)].view(pages, page, 1, dim+4)

def sparse_reference(q, kv, weights, lens, table, candidates, block, fmt, got):
    page, dim = kv.size(1), kv.size(3) - 4
    raw = kv.flatten(1)
    keys, sf = raw[:, :page*dim].view(-1, page, dim), raw[:, page*dim:].contiguous().view(INT32)
    q_ref = dequantize_mx(q[0][:, 0], q[1][:, 0], fmt)
    active = torch.arange(got.size(1), device=CUDA) < ceil_div(lens.clamp_min(0), block)[:, None] * block
    for begin in range(0, len(lens), 8):
        rows = slice(begin, begin+8)
        tokens = (candidates[rows, :, None].long() * block + torch.arange(block, device=CUDA)).flatten(1)
        physical = table[rows].gather(1, tokens // page).long()
        k_ref = dequantize_mx(keys[physical, tokens % page], sf[physical, tokens % page], fmt)
        want = ((q_ref[rows] @ k_ref.transpose(1, 2)).relu() * weights[rows, :, None]).sum(1)
        torch.testing.assert_close(got[rows][active[rows]], want[active[rows]], atol=1e-3, rtol=5e-6)
    return active

def test_sparse(benchmark=True):
    torch.manual_seed(0)
    for h, fmt, rows, length, block, capacity, page, spec in sparse_cases():
        rng = random.Random(rows * 1000000 + length + block)
        if spec is None:
            sizes = []
            while sum(sizes) < rows:
                sizes.append(min(rng.randint(2, 6), rows - sum(sizes)))
            base = [rng.randint(int(.7*length)//block, int(1.3*length)//block)*block for _ in sizes]
            lengths = [start + j for start, size in zip(base, sizes) for j in range(size)]
        else:
            requests, causal, cp, rank, prefix = spec
            sizes = [rows // requests] * requests
            sizes[-1] += rows % requests
            lengths = [max(0, (prefix + rank + 1 + cp*j if cp > 1 else length - (size-1-j if causal else 0)) - r*(page+3))
                       for r, size in enumerate(sizes) for j in range(size)]
        ids = [r for r, size in enumerate(sizes) for _ in range(size)]
        counts = [max(1, ceil_div(max(lengths[end-size:end]), page)) for end, size in zip(itertools.accumulate(sizes), sizes)]
        p, sf = quantize_mx(torch.randn(rows*h, D, device=CUDA, dtype=BF16), fmt)
        q, w = (p.view(rows, 1, h, -1), sf.view(rows, 1, h)), torch.randn(rows, h, device=CUDA, dtype=BF16).float()
        candidates = sample_candidates(lengths, ids, block, capacity, length)
        pad = (-page * (p.size(-1) + 4)) % 128
        kv = mx_cache(sum(counts), page, fmt, pad)
        lens, indices = (torch.tensor(x, device=CUDA, dtype=INT32) for x in (lengths, ids))
        order = torch.randperm(len(kv), device=CUDA, dtype=INT32)
        tables = torch.zeros(len(counts), max(counts), device=CUDA, dtype=INT32)
        for r, (end, count) in enumerate(zip(itertools.accumulate(counts), counts)):
            tables[r, :count] = order[end-count:end]
        table = tables[indices.long()]
        plan = partial(dg.get_paged_sparse_mqa_logits_metadata, lens, table, indices, page, candidates, p.dtype, block)
        meta = plan()
        run = partial(dg.fp8_fp4_paged_sparse_mqa_logits, q, kv, w, meta, capacity, block)
        print(f"Sparse {fmt} R={rows} H={h} C={length} P={page} B={block} M={capacity} requests={spec} seed=0", flush=True)
        got = run()
        live = sparse_reference(q, kv, w, lens, table, candidates, block, fmt, got)
        assert all(torch.equal(run()[live], got[live]) for _ in range(30))
        if benchmark:
            us, written = bench(run), int(live.sum())
            physical = table.gather(1, candidates.long() * block // page).long() * (page // block) + candidates % (page // block)
            union = (indices[:, None].long() * (len(kv) * page // block) + physical)[live[:, ::block]].unique().numel()
            byte_count = p.nbytes + sf.nbytes + w.nbytes + meta.nbytes + written * 4 + union * block * kv.size(3)
            print(f"  {bench(plan):.2f} us meta, {us:.2f} us compute, {2*written*h*D/us/1e6:.2f} TFLOPS, {byte_count/us/1e3:.2f} GB/s")

def test_sparse_graph():
    for fmt, h in itertools.product(("mxfp4", "mxfp8"), (12, 32)):
        rows, page, block, m = 3, 64, 16, 8
        dim, one, two, dtype = (64, 0x22, 0x44, torch.int8) if fmt == "mxfp4" else (128, 0x38, 0x40, FP8)
        p = torch.full((rows, 1, h, dim+1), one, device=CUDA, dtype=torch.uint8)[..., :dim].view(dtype)
        sf = torch.full((rows, 1, h+1), 0x7f7f7f7f, device=CUDA, dtype=INT32)[..., :h]
        raw = torch.full((2, page*(dim+4)+1), 127, device=CUDA, dtype=torch.uint8)
        raw[0, :page*dim], raw[1, :page*dim] = one, two
        kv = raw[:, :-1].view(2, page, 1, dim+4)
        w = torch.empty(rows, h+2, device=CUDA)[:, :h].copy_(.50005 + torch.arange(h, device=CUDA)*.00002)
        lens = torch.full((rows,), page, device=CUDA, dtype=INT32)
        table, ids = torch.zeros(rows, 1, device=CUDA, dtype=INT32), torch.arange(rows, device=CUDA, dtype=INT32)
        candidates = torch.arange(m, device=CUDA, dtype=INT32).clamp_max(3).repeat(rows, 1)
        def run():
            plan = dg.get_paged_sparse_mqa_logits_metadata(lens, table, ids, page, candidates, dtype, block)
            return dg.fp8_fp4_paged_sparse_mqa_logits((p, sf), kv, w, plan, m, block)
        graph, got = capture(run)
        for qe, ke in ((127, 127), (254, 0), (0, 254), (0, 127), (95, 159), (96, 158), (160, 94), (161, 93)):
            sf.view(torch.uint8).fill_(qe)
            raw[:, page*dim:-1].fill_(ke)
            table.fill_(1 - int(table[0, 0]))
            got.fill_(float("nan"))
            graph.replay()
            want = w.sum(1) * (D*(1+int(table[0, 0]))) * 2.**(qe+ke-254)
            torch.testing.assert_close(got[:, :page], want[:, None].expand(-1, page), atol=0, rtol=5e-6)
            assert torch.isnan(got[:, page:]).all()
            print(f"Sparse Graph {fmt} R=3 H={h} P=64 B=16 M=8 qe={qe} ke={ke} PASS")
        ids.zero_()
        table.zero_()
        raw[:, :page*dim].fill_(one)
        edges = [([127]*4, [127]*4, one, weight) for weight in (2.**-60, 2.**60)]
        edges.append(([127, 115]*2, [115, 127]*2, one, .50005))
        if fmt == "mxfp8":
            edges += [([127]*4, [127]*4, code, .50005) for code in (1, 0x7e, 0x7f)]
        for qe, ke, code, weight in edges:
            sf.view(torch.uint8).copy_(torch.tensor(qe*h, device=CUDA, dtype=torch.uint8))
            raw[:, page*dim:-1].copy_(torch.tensor(ke*page, device=CUDA, dtype=torch.uint8))
            p.view(torch.uint8).fill_(code)
            w.fill_(weight)
            graph.replay()
            key = torch.exp2(torch.tensor(ke, device=CUDA).float() - 127).repeat_interleave(32)
            want = ((dequantize_mx(p[:, 0], sf[:, 0], fmt) * key).sum(-1).relu() * w).sum(-1)
            torch.testing.assert_close(got[:, :page], want[:, None].expand(-1, page), atol=0, rtol=5e-6, equal_nan=True)
            print(f"Sparse Graph {fmt} R=3 H={h} P=64 B=16 M=8 qe={qe} ke={ke} code={code} w={weight} PASS")
        p.view(torch.uint8).fill_(one)
        w.fill_(.50005)
        raw[:, page*dim:-1].fill_(127)
        for exponents in ((127, 180, 70), (180, 127, 180)):
            sf.view(torch.uint8).copy_(torch.tensor(exponents, device=CUDA, dtype=torch.uint8)[:, None, None])
            graph.replay()
            want = (dequantize_mx(p[:, 0], sf[:, 0], fmt).sum(-1).relu() * w).sum(-1)
            torch.testing.assert_close(got[:, :page], want[:, None].expand(-1, page), atol=0, rtol=5e-6)
        lens.zero_()
        table.fill_(len(kv))
        got.fill_(float("nan"))
        graph.replay()
        assert torch.isnan(got).all()

def test_sparse_indices():
    torch.manual_seed(17)
    formats, stream = ("mxfp4", "mxfp8"), torch.cuda.Stream()
    cases = [(*x, [1, 3, 2, 5], 16, 1021) for x in itertools.product(formats, (4, 12, 32), (64, 96), (0, 50, 80, 100), (False, True))]
    cases += [(fmt, 4, 64, 80, False, counts, 16, 1021) for fmt, counts in itertools.product(formats, ([65, 3, 1, 193, 5, 2], [1031]))]
    cases += [(fmt, 4, 64, 80, True, counts, 16, 1021) for fmt, counts in itertools.product(formats, ([63], [64], [65]))]
    cases += [(fmt, 4, 64, 50, True, [1, 3, 2, 5], m, 1021) for fmt, m in itertools.product(formats, (32, 36))]
    cases += [(fmt, 32, p, overlap, different, [1, 3, 2, 5], 160, 4093)
              for fmt, p, overlap, different in itertools.product(formats, (64, 96), (0, 50, 80, 100), (False, True))]
    cases += [(fmt, 4, 64, 80, False, [1031], 160, 4093) for fmt in formats]
    for fmt, h, page, overlap, different, counts, m, width in cases:
        rows, block, pages = sum(counts), 8, ceil_div(width, page)
        p, sf = quantize_mx(torch.randn(rows*h, D, device=CUDA), fmt)
        q, kv = (p.view(rows, 1, h, -1), sf.view(rows, 1, h)), mx_cache(pages, page, fmt, 16, dtype=torch.float32)
        w = torch.randn(rows, h+3, device=CUDA)[:, :h]
        table = torch.arange(pages, device=CUDA, dtype=INT32).repeat(rows, 1)
        if different:
            table[1::2] = table[1::2].flip(1)
        ids = torch.tensor([(7, -9, 7, 31)[i%4] for i, length in enumerate(counts) for _ in range(length)], device=CUDA, dtype=INT32)
        pattern = (0, 1021, 7, 129, 513, 255, 1, 1001, 65, 8, 1021)
        lens = torch.tensor([pattern[r % len(pattern)] for r in range(rows)], device=CUDA, dtype=INT32)
        shared = round(m * overlap / 100)
        candidates = torch.tensor([list(range(shared)) + list(range(m+r%2*(m-shared), m+(r%2+1)*(m-shared)))
                                   for r in range(rows)], device=CUDA, dtype=INT32)
        def run():
            meta = dg.get_paged_sparse_mqa_logits_metadata(lens[:, None], table, ids, page, candidates, p.dtype, block)
            return meta, dg.fp8_fp4_paged_sparse_mqa_logits(q, kv, w, meta, m, block)
        print(f"Sparse indices {(fmt,h,page,overlap,different,counts,m,width)} block=8 seed=17", flush=True)
        graph, (meta, got) = capture(run, stream)
        chunks, union = ceil_div(m*block, 1024), []
        for replay in range(3):
            if replay:
                ids.copy_(torch.arange(rows, device=CUDA, dtype=INT32) if replay == 1 else torch.zeros_like(ids))
                lens.fill_(width)
                table.copy_(table.flip(1))
                candidates.add_(1)
            got.fill_(float("nan"))
            graph.replay()
            active = sparse_reference(q, kv, w, lens, table, candidates, block, fmt, got)
            assert torch.isnan(got[~active]).all()
            words, start = meta.view(torch.int64), 4 + rows
            runs = start + rows * chunks
            assert int(words[2]) == (len(counts), rows, 1)[replay]
            if replay == 0:
                begins = [end-count for end, count in zip(itertools.accumulate(counts), counts) for _ in range(count)]
                assert words[runs:runs+rows].tolist() == begins
            sizes = words[runs+2*rows:runs+3*rows]
            union.append(int(sizes.sum()))
            if chunks > 1:
                ends = [0] * rows
                task_count = int(words[0])
                assert task_count <= rows * chunks
                for desc in words[start:start+task_count].tolist():
                    row, first, last = desc & 0xffffffff, (desc >> 32) & 65535, desc >> 48
                    assert first == ends[row] and first < last
                    ends[row] = last
                assert ends == [ceil_div(size * block, 64) for size in sizes.tolist()]
        assert not overlap or different or union[2] < union[1]

def fp4_call(q, kv, w, lens, table, width, ids=None):
    plan = dg.get_paged_mqa_logits_metadata(lens, kv.size(1), indices=ids)
    return plan, dg.fp8_fp4_paged_mqa_logits(q, kv, w, lens, table, plan, width, ids)

def mx_diff(got, want):
    x, y = got.double(), want.double()
    return float((x-y).square().sum() / (x.square() + y.square()).sum().clamp_min(1e-30))

def test_fp4(benchmark=True):
    torch.manual_seed(0)
    cases = [(r, n, h, mean, 64, True) for r, n, h, mean in
             itertools.product((64, 256), (6, 8), HEADS, (8192, 65536, 262144)) if r*mean <= 32*1024*1024]
    cases += [(3, 1, h, mean, p, False) for h, (p, mean) in itertools.product(HEADS, ((64, 1), (64, 63), (64, 257), (8, 1), (8, 63), (8, 4097)))]
    cases += [(1, 1, h, mean, 64, False) for h, mean in itertools.product((16, 32), (2049, 49152))]
    for requests, n, h, mean, page, official in cases:
        counts = torch.randint(1, n+1, (requests,), device=CUDA, dtype=INT32) if official else torch.ones(requests, device=CUDA, dtype=INT32)
        ids = torch.arange(requests, device=CUDA, dtype=INT32).repeat_interleave(counts)
        rows = ids.numel()
        q_float, w = torch.randn(rows, 1, h, D, device=CUDA, dtype=BF16), torch.randn(rows, h, device=CUDA)
        base = torch.randint(int(.7*mean), int(1.3*mean), (requests,), device=CUDA, dtype=INT32) if official else torch.full_like(counts, mean)
        offsets = torch.cat([torch.arange(count, device=CUDA, dtype=INT32) for count in counts.tolist()])
        lens = (base[ids.long()] + offsets)[:, None]
        sizes = ceil_div(base + counts - 1, page)
        width, pages = int(sizes.max())*page, int(sizes.sum())
        k_float = torch.randn(ceil_div(pages*page, 64)*64, D, device=CUDA, dtype=BF16)
        table = torch.zeros(requests, width//page, device=CUDA, dtype=INT32)
        order = torch.randperm(pages, device=CUDA, dtype=INT32)
        sizes = sizes.tolist()
        for r, (end, size) in enumerate(zip(itertools.accumulate(sizes), sizes)):
            table[r, :size] = order[end-size:end]
        table = table[ids.long()]
        p, sf = quantize_mx(q_float, "mxfp4")
        q = p.view(rows, 1, h, 64), sf.view(rows, 1, h)
        kv = mx_cache(len(k_float)//page, page, "mxfp4", 0, source=k_float)
        raw = kv.flatten(1)
        kernel = partial(dg.fp8_fp4_paged_mqa_logits, q, kv, w, lens, table)
        plan = partial(dg.get_paged_mqa_logits_metadata, lens, page, indices=ids)
        print(f"FP4 R={rows} requests={requests} N_max={n} H={h} P={page} mean={mean} width={width} NV={official} seed=0", flush=True)
        reference, valid = dense_reference(q_float, k_float.view(-1, page, D), w, lens, table, width)
        q_ref = dequantize_mx(p, sf, "mxfp4").view_as(q_float)
        keys, ks = raw[:, :page*64].view(-1, page, 64), raw[:, page*64:].view(INT32)
        simulated, _ = dense_reference(q_ref, keys, w, lens, table, width, scales=ks)
        run = partial(kernel, plan(), width, ids)
        got = run()[valid]
        assert not official or mx_diff(got, reference[valid]) < .02
        assert mx_diff(got, simulated[valid]) < 3e-5
        assert mx_diff(kernel(None, width, ids)[valid], simulated[valid]) < 3e-5
        assert all(torch.equal(run()[valid], got) for _ in range(20))
        if benchmark:
            us, tokens = bench(run), int(valid.sum())
            size = p.nbytes + sf.nbytes + w.nbytes + int(base.sum())*68 + tokens*4
            print(f"  {bench(plan):.2f} us meta, {us:.2f} us compute, {2*tokens*h*D/us/1e6:.2f} TFLOPS, {size/us/1e3:.2f} GB/s")
        del k_float, keys, ks, kv, raw, reference, simulated, got, valid, run, kernel, _

def fp4_fixture(rows, h, width, page=64):
    pages = ceil_div(width, page) + 64//page
    q = (torch.randint(256, (rows, 1, h, 64), device=CUDA, dtype=torch.uint8),
         torch.full((rows, 1, h), 0x7f7f7f7f, device=CUDA, dtype=INT32))
    k = torch.empty(pages, page*68+16, device=CUDA, dtype=torch.uint8)
    k[:, :page*64].random_()
    k[:, page*64:page*68].random_(118, 138)
    w = torch.randn(rows, h+8, device=CUDA)[:, :h]
    lens = torch.full((rows, 1), width, device=CUDA, dtype=INT32)
    table = torch.arange(ceil_div(width, page), device=CUDA, dtype=INT32).repeat(rows, 1)
    return q, k[:, :page*68].view(pages, page, 1, 68), w, lens, table

def check_fp4(got, q, kv, w, lens, table, width):
    page = kv.size(1)
    raw = kv.flatten(1)
    keys = dequantize_mx(raw[:, :page*64].view(-1, page, 64), raw[:, page*64:].contiguous().view(INT32), "mxfp4", exact=True)
    queries = dequantize_mx(*q, "mxfp4", exact=True)[:, 0]
    for row, length in enumerate(lens.flatten().clamp(0, min(width, page*table.size(1))).tolist()):
        key = keys[table[row, :ceil_div(length, page)].long()].reshape(-1, D)[:length]
        weight, query = w[row].double()[:, None], queries[row]
        want = ((query @ key.T).relu() * weight).sum(0)
        bound = ((query.abs() @ key.abs().T) * weight.abs()).sum(0)
        assert torch.isfinite(got[row, :length]).all()
        assert ((got[row, :length].double()-want).abs() <= 4*(D+w.size(1))*2**-24*bound + 2**-148).all()

def test_fp4_extreme_scales():
    torch.manual_seed(17)
    def check(x):
        q, kv, w, lens, table = x
        width = int(lens.max())
        check_fp4(fp4_call(*x, width)[1], *x, width)
    for rows, h, length, qe, k_range, w_exp in (
            [(2, h, 1025, (100, 110), (0, 4), 0) for h in HEADS]
            + [(2, 32, 257, (140, 141), (110, 111), e) for e in (-64, -48, 48, 64)]
            + [(2, 32, 4097, None, pair, 0) for pair in ((110, 146), (120, 133), (100, 156))]):
        x = fp4_fixture(rows, h, length)
        if qe is not None:
            x[0][1].view(torch.uint8).random_(*qe)
        x[1].flatten(1)[:, 4096:].random_(*k_range)
        x[2].mul_(2.**w_exp)
        check(x)
    for span, group, sign in itertools.product((0, 1, 5, 6, 10, 11, 12), range(4), (2, 10)):
        x = fp4_fixture(1, 16, 64)
        (p, sf), kv, w, _, _ = x
        p.zero_()
        p[0, 0, 0, group*16] = sign
        sf.view(torch.uint8).view(1, 16, 4).fill_(127+span)[:, :, group] = 127
        raw = kv.flatten(1)
        raw[:, :4096].zero_().view(-1, 64, 64)[0, :, group*16] = torch.arange(64, device=CUDA, dtype=torch.uint8) % 16
        raw[:, 4096:].fill_(127+span).view(-1, 64, 4)[:, :, group] = 127
        w.zero_()[0, 0] = 1
        check(x)
    for h in (16, 32):
        x = fp4_fixture(1, h, 4096)
        (p, _), kv, w, _, _ = x
        codes = torch.arange(4096, device=CUDA).view(64, 64)
        p.zero_()[0, 0, 0, 0] = 2
        kv.flatten(1)[:64, :4096].zero_().view(64, 64, 64)[:, :, 0] = codes % 16
        kv.flatten(1)[:64, 4096:] = (codes // 16).byte().repeat_interleave(4, dim=1)
        w.zero_()[0, 0] = 1
        check(x)
    for rows, width in ((1, 128), (2, 257)):
        q, kv, w, lens, table = fp4_fixture(rows, 16, width)
        check((q, kv[:1].expand_as(kv) if rows == 2 else kv, w, lens, table[:, :1] if rows == 1 else table))
    x = fp4_fixture(1, 16, 1)
    (p, sf), kv, w, _, _ = x
    p.zero_()[0, 0, 0, ::16] = torch.tensor([2, 1, 10, 0], device=CUDA, dtype=torch.uint8)
    sf.view(torch.uint8)[0, 0, :4] = torch.tensor([147, 120, 147, 127], device=CUDA, dtype=torch.uint8)
    kv.flatten(1)[:, :4096].fill_(0x22)
    kv.flatten(1)[:, 4096:].fill_(127)
    w.zero_()[0, 0] = 1
    check(x)

def test_fp4_graph():
    torch.manual_seed(17)
    arch, sms = device_info()
    cases = [([n]*r, h, 64, False, 2049) for r, n, h in itertools.product((4, 8), (2, 3, 4, 6, 7), (16, 32))]
    cases += [([1, 1, 1], 32, p, False, 4097) for p in (8, 64)]
    cases += [(*case, 513) for case in itertools.product(([1, 3, 2, 5], [3, 1, 7, 2], [35]), HEADS, (8, 64), (False, True))]
    boundary = sms * 16 // (6 if arch == "gfx938" else 3)
    cases += [([r], 32, 64, True, 513) for r in (63, 64, 65, boundary-1, boundary, boundary+1)]
    stream = torch.cuda.Stream()
    for counts, h, page, different, width in cases:
        rows = sum(counts)
        q, kv, w, lens, table = x = fp4_fixture(rows, h, width, page)
        pattern = [8, -3, 8, 91] if width == 513 else list(range(len(counts)))
        ids = torch.tensor([v for v, count in zip(pattern, counts) for _ in range(count)], device=CUDA, dtype=INT32)
        if width == 513:
            initial = (0, 513, 3, 127, 1, 512, 65)
            lens[:, 0] = torch.tensor([initial[i%7] for i in range(rows)], device=CUDA, dtype=INT32)
            if different:
                table[1::2] = table[1::2].flip(1)
        print(f"FP4 Graph H={h} P={page} width={width} counts={counts} different={different} seed=17", flush=True)
        run = partial(fp4_call, *x, width, ids)
        graph, (plan, output) = capture(run, stream)
        padded = output.as_strided((rows, output.stride(0)), output.stride())
        for replay in range(3):
            if replay:
                i = replay - 1
                if width == 513:
                    ids.copy_(torch.zeros_like(ids) if i == 0 else torch.arange(rows, device=CUDA, dtype=INT32))
                    lens[:, 0] = (torch.arange(rows, device=CUDA, dtype=INT32)*73+i) % (width+1)
                else:
                    lens[:, 0] = (torch.arange(rows, device=CUDA, dtype=INT32)*521+i*257) % width
                    q[0].bitwise_xor_(0x88)
                    kv.flatten(1)[:, :page*64].bitwise_xor_(0x11)
                    w.neg_()
                table.copy_(table.flip(1))
                q[1].view(torch.uint8).fill_(127 if i == 0 else 100)
                if i and width != 513:
                    q[1].view(torch.uint8).view(rows, h, 4).copy_(torch.tensor([100, 112, 100, 112], device=CUDA))
                kv.flatten(1)[:, page*64:].fill_(127 if i == 0 else 150)
            padded.fill_(float("nan"))
            graph.replay()
            check_fp4(output, *x, width)
            valid = torch.arange(width, device=CUDA) < lens
            assert torch.equal(output[valid], run()[1][valid]) and torch.isnan(output[~valid]).all()
            assert torch.isnan(padded[:, width:]).all()
            if width == 513:
                assert int(plan[1]) == (len(counts), 1, rows)[replay]
                assert int(plan[2]) == (sum(ceil_div(v, 2) for v in counts), ceil_div(rows, 2), rows)[replay]

def test_dense_boundaries():
    cases = [("fp8", 1, 32, 64), ("fp8", 2, 64, 64), ("fp8", 4, 32, 64), ("mixed", 2, 64, 16),
             ("bf16", 2, 32, 64), ("fp16", 5, 16, 8), ("int8", 3, 32, 64), ("int8", 2, 16, 8),
             ("fp8", 3, 16, 4), ("fp8", 7, 8, 64), ("mixed", 6, 16, 16), ("int8", 8, 8, 32), ("fp16", 9, 16, 8)]
    for mode, n, h, page, misaligned in ([(*case, False) for case in cases] +
            [(mode, 2, 16, page, True) for mode, page in (("fp8", 16), ("int8", 8), ("bf16", 16))]):
        width = 257
        q, kv, w, _, table = make_dense(mode, n, h, page, (width,) * 3, width)
        lens = torch.tensor([[257, 0, 1, 255, 192, 129, 76, 0, 65], [0, 65, 112, 8, 251, 4, 0, 32, 251],
                             [64, 257, 7, 1, 256, 31, 192, 14, 43]], device=CUDA, dtype=INT32)[:, :n].contiguous()
        if misaligned:
            view = torch.empty(q.numel()+1, device=CUDA, dtype=q.dtype)[1:].view_as(q)
            q, kv = view.copy_(q), pad_rows(kv, 4)
        keys, scales = kv_values(kv, mode)
        def check(out):
            return check_dense(out, *dense_reference(q, keys if scales is None else keys*scales[..., None], w, lens, table, width))
        run = partial(dense_call, (q, kv, w, lens, table), width)
        print(f"Dense lengths {mode} B=3 N={n} H={h} P={page} width=257 misaligned={misaligned} seed={SEED} lengths={lens.tolist()}", flush=True)
        check(run())
        check(run(metadata=False))
        if n == 2 and mode in ("fp8", "int8"):
            graph, got = capture(run)
            lens.copy_(lens.flip(0).flip(1))
            got.fill_(float("nan"))
            graph.replay()
            check(got)
            assert torch.isnan(got[torch.arange(width, device=CUDA) >= lens.reshape(-1, 1)]).all()
    for mode, page, lengths, width in (("e5m2", 16, (129, 192, 255, 287), 320), ("fp8", 1, (96, 128), 129)):
        expect_error(partial(dense_call, make_dense(mode, 1, 32, page, lengths, width), width, metadata=False), "unsupported dtype")

def test_dense_variable_work():
    arch = device_info()[0]
    cases = [(5, 8, 137, False), (9, 8, 137, False)]
    if arch == "gfx938":
        cases.extend((1, p, w, True) for p, w in itertools.product((4, 8), (773, 300)))
    for n, page, width, fp8 in cases:
        b, h = (1, 32) if width == 300 else (263, 8)
        q, kv = torch.ones(b, n, h, D, device=CUDA, dtype=BF16), torch.ones(2, page, 1, D, device=CUDA, dtype=BF16)
        kv[1].mul_(2)
        if fp8:
            q, kv = q.to(FP8), pack_cache(kv.to(FP8), torch.ones(2, page, device=CUDA), torch.uint8)
        r, nq = torch.arange(b, device=CUDA, dtype=INT32)[:, None], torch.arange(n, device=CUDA, dtype=INT32)
        table = (r % 2).repeat(1, ceil_div(max(width, 319) if b == 1 else width, page))
        lens = ((r*7 + nq*31) % (width+1)).masked_fill(r % 5 == 0, 0)
        w = torch.ones(b*n, h, device=CUDA)
        graph, got = capture(partial(dense_call, (q, kv, w, lens, table), width))
        print(f"Dense variable work B={b} N={n} H={h} P={page} width={width} fp8={fp8} analytical", flush=True)
        padded = got.as_strided((b*n, got.stride(0)), got.stride())
        for step in range(3):
            if b == 1:
                lens.fill_((290, 319, 0)[step])
            elif step == 1:
                lens.zero_()
            elif step == 2:
                lens.copy_((r*19+(n-nq)*17) % (width+1))
                table.bitwise_xor_(1)
            padded.fill_(float("nan"))
            graph.replay()
            valid = torch.arange(width, device=CUDA) < lens.reshape(-1, 1)
            expected = ((table[:, 0] + 1) * (h*D)).repeat_interleave(n)[:, None].expand_as(got).float()
            assert torch.equal(got[valid], expected[valid])
            assert torch.isnan(got[~valid]).all() and torch.isnan(padded[:, width:]).all()
    if arch == "gfx936":
        q = torch.full((2, 1, 32, D), 448., device=CUDA).to(FP8)
        kv = pack_cache(q[:, :, :1].expand(2, 64, 1, D), torch.zeros(2, 64, device=CUDA), torch.uint8)
        bits = kv.flatten(1)[:, 64*D:].view(INT32)
        bits.fill_(1 << 9)
        lens, table = torch.ones(2, 1, device=CUDA, dtype=INT32), torch.arange(2, device=CUDA, dtype=INT32)[:, None]
        run = partial(dense_call, (q, kv, torch.ones(2, 32, device=CUDA), lens, table), 8192)
        expected = 32*D*448**2*2.**-140
        assert (run()[:, 0] == expected).all()
        graph, got = capture(run)
        bits.fill_(1 << 10)
        graph.replay()
        assert (got[:, 0] == 2*expected).all()

def run_tests(benchmark=True):
    """Run all paged MQA checks against the current public API."""
    torch.backends.cuda.matmul.allow_tf32 = False
    for test in (test_dense_boundaries, test_dense_variable_work, test_dense_graph):
        test()
    for test in (test_fp4, test_dense, test_prefill, test_group_sparse_mask, test_sparse):
        test(benchmark)
    for test in (test_sparse_graph, test_sparse_indices, test_fp4_extreme_scales, test_fp4_graph):
        test()
    print("\nAll paged_mqa_logits tests passed.", flush=True)



def _layout(value):
    if isinstance(value, torch.Tensor):
        return dict(shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype))
    if isinstance(value, (tuple, list)):
        return [_layout(item) for item in value]
    if isinstance(value, dict):
        return {key: _layout(item) for key, item in value.items()}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--acc", action="store_true", help="correctness and Graph checks without timing")
    group.add_argument("--per", action="store_true", help="correctness, Graph checks and CSV timings")
    args = parser.parse_args()
    rows = []
    global bench
    original_bench = bench

    def record_bench(call):
        latency = original_bench(call)
        function = call.func if isinstance(call, partial) else call
        name = getattr(function, "__name__", type(function).__name__)
        rows.append({
            "case": len(rows),
            "call": name,
            "timing": "metadata" if "metadata" in name else "compute",
            "latency(us)": latency,
            "args": json.dumps(_layout(call.args if isinstance(call, partial) else ())),
            "kwargs": json.dumps(_layout(call.keywords if isinstance(call, partial) else {})),
        })
        return latency

    if args.per:
        bench = record_bench
    try:
        run_tests(benchmark=args.per)
    finally:
        bench = original_bench
    if args.per:
        assert rows, "No performance results collected"
        out_path = Path(__file__).resolve().with_suffix(".csv")
        with out_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
