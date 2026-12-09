# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Public API correctness and optional timing for gfx938 fused FP8 GEMM.

Example: python op_test/test_m_grouped_fp8_gemm_nt_masked_actop_fused.py --bench
"""

import argparse
import csv
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F
import deepgemm
from deepgemm import (
    m_grouped_fp8_gemm_nt_masked_actop_fused,
    pack_fp8_weight_pair32_v2,
)


ACTIVATIONS = (
    "none", "silu", "gelu", "gelu_tanh", "swiglu", "geglu",
    "swiglustep", "swiglu_gpt_oss",
)
CASES = (
    ("boundaries", 129, 512, 128, [0, 1, 17, 31, 32, 33, 49, 64, 65, 81, 97, 113, 128, 129]),
    ("up", 257, 3072, 4096, [0, 56, 112, 257]),
    ("down", 129, 4096, 1536, [14, 64, 129]),
)


def activation_reference(x, activation, alpha, limit):
    if activation == "none":
        return x
    if activation == "silu":
        return F.silu(x)
    if activation == "gelu":
        return F.gelu(x)
    if activation == "gelu_tanh":
        return F.gelu(x, approximate="tanh")
    gate, up = x.chunk(2, dim=-1)
    if activation == "swiglu":
        return F.silu(gate) * up
    if activation == "geglu":
        return F.gelu(gate) * up
    if activation == "swiglustep":
        return F.silu(gate).clamp(max=limit) * up.clamp(-limit, limit)
    if activation == "swiglu_gpt_oss":
        gate = gate.clamp(max=limit)
        return gate * torch.sigmoid(alpha * gate) * (up.clamp(-limit, limit) + 1)
    raise ValueError(activation)


def benchmark(fn, repeat, iters):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iters):
            fn()
    times = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / iters)
    return statistics.median(times)


def run_case(case, args):
    name, m, n, k, masks = case
    e = len(masks)
    a = (torch.randn(e, m, k, device="cuda") * .2).to(torch.float8_e4m3fn)
    weight = (torch.randn(e, n, k, device="cuda") * .2).to(torch.float8_e4m3fn)
    a_scale = torch.rand(e, m, 1, device="cuda") + .5
    b_scale = torch.rand(e, n, 1, device="cuda") + .5
    packed = pack_fp8_weight_pair32_v2(weight)
    mask = torch.tensor(masks, device="cuda", dtype=torch.int32)
    # Activation consumes a BF16-rounded GEMM result, converted back to FP32.
    refs = [
        ((a[x, :v].float() @ weight[x].float().T)
         * a_scale[x, :v] * b_scale[x].T).bfloat16().float()
        for x, v in enumerate(masks)
    ]
    rows = []
    for activation in args.activations:
        params = ({"alpha": args.alpha, "limit": args.limit}
                  if activation == "swiglu_gpt_oss" else
                  {"limit": args.limit} if activation == "swiglustep" else {})
        gated = activation in ACTIVATIONS[4:]
        expected_outputs = [activation_reference(r, activation, args.alpha, args.limit).bfloat16()
                            for r in refs]
        for mode in args.modes:
            batch_m = 128 if mode == 1001 else 64
            threshold = (n // 256) * (1 if mode == 1001 else 2)
            for overlap in args.overlap:
                output = torch.full((e, m, n // 2 if gated else n), float("nan"),
                                    device="cuda", dtype=torch.bfloat16)
                signal = torch.zeros(e, (m + batch_m - 1) // batch_m,
                                     device="cuda", dtype=torch.int32)

                def launch():
                    return m_grouped_fp8_gemm_nt_masked_actop_fused(
                        (a, a_scale), (packed, b_scale), output, mask,
                        max(masks), overlap, signal if overlap else None,
                        config={"MODE": mode}, activation=activation,
                        activation_params=params,
                    )

                result = launch()
                torch.cuda.synchronize()
                assert tuple(result) == (batch_m, threshold), result
                max_error = 0.0
                for x, v in enumerate(masks):
                    torch.testing.assert_close(output[x, :v], expected_outputs[x],
                                               atol=.05, rtol=.03)
                    if v:
                        max_error = max(max_error, (output[x, :v].float()
                                        - expected_outputs[x].float()).abs().max().item())
                    assert torch.isnan(output[x, v:]).all().item(), "masked rows were overwritten"
                    expected_signal = torch.zeros_like(signal[x])
                    if overlap:
                        expected_signal[:(v + batch_m - 1) // batch_m] = threshold
                    assert torch.equal(signal[x], expected_signal), (signal[x], expected_signal)
                median_us = benchmark(launch, args.repeat, args.iters) if args.bench else ""
                row = dict(case=name, E=e, M=m, N=n, K=k, masked_m=str(masks),
                           activation=activation, alpha=params.get("alpha", ""),
                           limit=params.get("limit", ""), mode=mode, overlap=overlap,
                           batch_m=batch_m, threshold=threshold, max_error=max_error,
                           median_us=median_us, status="PASS")
                rows.append(row)
                timing = f" {median_us:.2f} us" if args.bench else ""
                print(f"PASS {name} {activation} mode={mode} overlap={overlap}{timing}", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=[c[0] for c in CASES],
                        default=[c[0] for c in CASES])
    parser.add_argument("--activations", nargs="+", choices=ACTIVATIONS, default=list(ACTIVATIONS))
    parser.add_argument("--modes", nargs="+", type=int, choices=[1001, 1002], default=[1001, 1002])
    parser.add_argument("--overlap", choices=["both", "on", "off"], default="both")
    parser.add_argument("--alpha", type=float, default=1.5)
    parser.add_argument("--limit", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--repeat", type=int, default=15)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--csv", type=Path, default=Path(__file__).with_suffix(".csv"))
    args = parser.parse_args()
    if args.repeat < 1 or args.iters < 1:
        parser.error("--repeat and --iters must be positive")
    args.overlap = {"both": [False, True], "on": [True], "off": [False]}[args.overlap]
    if not torch.cuda.is_available():
        raise RuntimeError("A gfx938 GPU is required")
    properties = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not properties.gcnArchName.startswith("gfx938"):
        raise RuntimeError(f"Expected gfx938, got {properties.gcnArchName}")
    print(f"device: {properties}\ndeepgemm: {deepgemm.__file__}", flush=True)
    torch.manual_seed(args.seed)
    rows = []
    for case in CASES:
        if case[0] in args.cases:
            rows.extend(run_case(case, args))
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"ALL PASS: {len(rows)} checks; saved {args.csv}")


if __name__ == "__main__":
    main()
