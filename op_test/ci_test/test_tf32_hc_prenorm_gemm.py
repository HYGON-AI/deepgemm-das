"""TF32 prenorm GEMM: embedded cases, accuracy diagnostics and event timing."""
import argparse
import csv
from pathlib import Path

import torch
from deepgemm import tf32_hc_prenorm_gemm

CASES = [(9, 32, 128, 2)]


def run_case(case, accuracy):
    m, n, k, splits = case
    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((n, k), dtype=torch.float32, device="cuda")
    d = torch.empty((splits, m, n), dtype=torch.float32, device="cuda")
    s = torch.empty((splits, m), dtype=torch.float32, device="cuda")

    def call():
        tf32_hc_prenorm_gemm(a, b, d, s, num_splits=splits)

    if accuracy:
        call()
        reference_d = a.float() @ b.T
        reference_s = a.float().square().sum(-1)
        # torch.testing.assert_close(d.sum(0), reference_d, atol=1e-3, rtol=1e-3)
        # torch.testing.assert_close(s.sum(0), reference_s, atol=1e-5, rtol=1e-5)
        print(f"RUN M={m} N={n} K={k} num_splits={splits} assertions=disabled "
              f"d_max_diff={(d.sum(0)-reference_d).abs().max().item():.8g} "
              f"s_max_diff={(s.sum(0)-reference_s).abs().max().item():.8g}", flush=True)
        return
    for _ in range(20):
        call()
    samples = []
    for _ in range(9):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(30):
            call()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 30)
    latency = sorted(samples)[len(samples)//2]
    row = dict(M=m, N=n, K=k, num_splits=splits,
               **{"latency(us)": latency, "TFlops": 2*m*n*k/latency/1e6,
                  "Bandwidth(GB/s)": sum(t.numel()*t.element_size() for t in (a,b,d,s))/latency/1e3})
    print(row, flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--acc", action="store_true")
    group.add_argument("--per", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    rows = [run_case(case, args.acc) for case in CASES]
    if args.per:
        out_path = Path(__file__).resolve().with_suffix(".csv")
        with out_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(
                {key: f"{value:.2f}" if isinstance(value, float) else value
                 for key, value in row.items()} for row in rows
            )
        print(f"saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
