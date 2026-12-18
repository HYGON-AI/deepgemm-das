"""W8A8 grouped GEMM accuracy and performance tests."""
import argparse
import csv
from pathlib import Path
from typing import Optional

import torch
import pytest
from deepgemm import m_grouped_fp8_gemm_nt_masked, marlin_fp8_masked_weight

from masked_cases import CASES


MODES = (1001, 1002)


def _bench(fn, repeat=9, iters=30):
    values = []
    for _ in range(20):
        fn()
    torch.cuda.synchronize()

    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn()
        end.record()
        torch.cuda.synchronize()
        values.append(start.elapsed_time(end) * 1000.0 / iters)

    values.sort()
    return values[0], values[len(values) // 2]


def _bytes_per_case(experts: int, size_m: int, size_n: int, size_k: int, active_m: int) -> int:
    # a: fp8 = 1 byte, weight: fp8 = 1 byte, output: bf16 = 2 bytes
    return experts * (active_m * size_k + size_n * size_k + active_m * size_n * 2)


def _tflops(experts: int, size_n: int, size_k: int, active_m: int, latency_us: float) -> float:
    flops = 2 * experts * active_m * size_n * size_k
    return flops / (latency_us * 1e-6) / 1e12


def _reference_matmul(a, weight, a_scale, weight_scale, out_dtype):
    A = a.float()
    B = weight.float()
    C = torch.bmm(A, B.transpose(1, 2))
    C = a_scale * C * weight_scale.transpose(1, 2)
    return C.to(out_dtype)


def run_case(name, experts, size_m, size_n, size_k, active_m, seed, mode=1000, accuracy=True):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    out_dtype = torch.bfloat16
    enable_overlap = False

    a = torch.randint(-4, 5, (experts, size_m, size_k), device="cuda").to(torch.float8_e4m3fn)
    a_scale = torch.rand((experts, size_m, 1), device="cuda", dtype=torch.float32).mul_(0.02).add_(0.001)
    weight = torch.randint(-4, 5, (experts, size_n, size_k), device="cuda").to(torch.float8_e4m3fn)
    weight_scale = torch.rand((experts, size_n, 1), device="cuda", dtype=torch.float32).mul_(0.02).add_(0.001)

    masked_m = torch.full((experts,), active_m, device="cuda", dtype=torch.int32)
    output = torch.zeros(experts, size_m, size_n, device="cuda", dtype=out_dtype)

    ref = _reference_matmul(a, weight, a_scale, weight_scale, out_dtype) if accuracy else None

    packed_weight = marlin_fp8_masked_weight(weight)

    signal: Optional[torch.Tensor] = None

    m_grouped_fp8_gemm_nt_masked(
        (a, a_scale),
        (packed_weight, weight_scale),
        output,
        masked_m,
        active_m,
        enable_overlap,
        signal=signal,
        config={"MODE": mode},
    )
    torch.cuda.synchronize()


    if accuracy:
        max_err = 0.0
        for expert in range(experts):
            diff = (output[expert, :active_m].float() - ref[expert, :active_m].float()).abs().max().item()
            max_err = max(max_err, diff)
            assert torch.allclose(output[expert, :active_m], ref[expert, :active_m], rtol=1e-2, atol=1e-2), (
                f"{name} MODE={mode} E={experts} M={size_m} N={size_n} K={size_k} "
                f"active_m={active_m} expert={expert}: max_err={diff}"
            )

    if accuracy:
        print(f"PASS {name} MODE={mode} max_err={max_err:.6f}")
        return

    _, median_us = _bench(
        lambda: m_grouped_fp8_gemm_nt_masked(
            (a, a_scale),
            (packed_weight, weight_scale),
            output,
            masked_m,
            active_m,
            enable_overlap,
            signal=signal,
            config={"MODE": mode},
        )
    )
    bytes_moved = _bytes_per_case(experts, size_m, size_n, size_k, active_m)
    tflops = _tflops(experts, size_n, size_k, active_m, median_us)
    bandwidth = bytes_moved / (median_us * 1e-6) / 1e9


    print("------------------------------------------------------")
    print("test cases: e: {} m: {} n: {} k: {} masked_m: {}".format(experts, size_m, size_n, size_k, active_m))
    print("latency: {:.2f} us, {:.2f} TFlops".format(median_us, tflops))
    print("bandwidth: {:.2f} GB/s".format(bandwidth))
    print("------------------------------------------------------")
    return {
        "case": name,
        "mode": mode,
        "E": experts,
        "M": size_m,
        "N": size_n,
        "K": size_k,
        "masked_m": active_m,
        "variant": "small_m" if active_m <= 64 else "prefetch",
        "latency(us)": f"{median_us:.2f}",
        "Bandwidth(GB/s)": f"{bandwidth:.2f}",
    }


def main():
    parser = argparse.ArgumentParser(description="W8A8 grouped GEMM accuracy/performance test")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--acc", action="store_true", help="assert accuracy, including large-buffer regressions")
    group.add_argument("--per", action="store_true", help="benchmark and write a CSV alongside this script")
    args = parser.parse_args()
    rows = []
    for mode in MODES:
        for idx, case in enumerate(CASES):
            row = run_case(*case, seed=20260811 + idx, mode=mode, accuracy=args.acc)
            if args.per:
                rows.append(row)
    if args.per:
        out_path = Path(__file__).resolve().with_suffix(".csv")
        with out_path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"saved {out_path}")


@pytest.mark.parametrize("case", CASES, ids=lambda case: "_".join(map(str, case)))
@pytest.mark.parametrize("mode", MODES)
def test_m_grouped_gemm(case, mode):
    if not torch.cuda.is_available():
        pytest.skip("requires a GPU")
    run_case(*case, seed=20260811, mode=mode)


if __name__ == "__main__":
    main()
