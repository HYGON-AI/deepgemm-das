from pathlib import Path

import pytest
import pandas as pd
import torch

import triton

from deepgemm import m_grouped_i8_gemm_nt_contiguous, marlin_i8_contiguous_weight
from contiguous_w8a8_int8_common import (
    check_w8a8_precision,
    generate_m_grouped_contiguous,
    iter_contiguous_w8a8_int8_cases,
    torch_gemm,
)

SHUFFLE_UNIQUE = 1


def run_contiguous_w8a8_int8_shuffle_unique():
    rows = []
    for num_groups, expected_m_per_group, n, k in iter_contiguous_w8a8_int8_cases():
        m, a, b, m_indices, d, ref_d = generate_m_grouped_contiguous(
            num_groups, expected_m_per_group, n, k
        )
        a_int8, a_scale = a
        b_int8, b_scale = b

        ref_d = torch_gemm(
            a_int8, b_int8, ref_d, a_scale, b_scale, 1.0, 0.0, m_index_h=m_indices
        )

        packed_b = marlin_i8_contiguous_weight(
            b_int8,
            shuffle_unique=SHUFFLE_UNIQUE,
        )
        b = [packed_b, b_scale]

        # m_grouped_i8_gemm_nt_contiguous(
        #     a,
        #     b,
        #     d,
        #     m_indices,
        #     shuffle_unique=SHUFFLE_UNIQUE,
        # )
        # torch.cuda.synchronize()


        cost_us = triton.testing.do_bench(
            lambda: m_grouped_i8_gemm_nt_contiguous(
                a,
                b,
                d,
                m_indices,
                shuffle_unique=SHUFFLE_UNIQUE,
            ),
            warmup=20,
            rep=100,
            quantiles=None,
            return_mode="mean",
        ) * 1000


        ok = check_w8a8_precision(ref_d, d, m_indices, rtol=1e-2, atol=5e-2)
        status = "PASS" if ok else "FAILED"
        print(f"[{status}] W8A8 contiguous int8 shuffle_unique: M={m}, N={n}, K={k}")
        valid_m = int((m_indices >= 0).sum().item())
        computes = 2 * valid_m * n * k
        tflops = computes / (cost_us / 1e6) / 1e12
        weight_bytes = num_groups * n * k // 2
        data_bytes = valid_m * k + weight_bytes + valid_m * n * d.element_size()
        bandwidth = data_bytes / (cost_us / 1e6) / 1e9
        rows.append({
            "num_groups": num_groups,
            "expected_m_per_group": expected_m_per_group,
            "m": m,
            "valid_m": valid_m,
            "n": n,
            "k": k,
            "shuffle_unique": SHUFFLE_UNIQUE,
            "tflops": tflops,
            "bandwidth": bandwidth,
            "cost_us": int(cost_us),
            "status": status,
        })
        pd.DataFrame(rows).to_csv(Path(__file__).parent / "test_deepgemm_contiguous_w8a8_int8_shuffle_unique.csv", index=False)
        if not ok:
            print("精度检查不合格！！！")
            continue
        print("精度检查合格！！！")
        print(
            f"W8A8 contiguous int8 shuffle_unique passed: "
            f"M={m}, N={n}, K={k}, shuffle_unique={SHUFFLE_UNIQUE}"
        )
        print("valid_m:", valid_m)
        print("------------------------------------------------------")
        print(f"cost: {cost_us:.2f} us, {tflops:.2f} TFlops")
        print(f"bandwidth: {bandwidth:.2f} GB/s")
        print("------------------------------------------------------")
    if any(row["status"] == "FAILED" for row in rows):
        raise AssertionError("W8A8 contiguous shuffle_unique has failed cases")


def test_m_grouped_gemm_contiguous_shuffle_unique():
    run_contiguous_w8a8_int8_shuffle_unique()


@pytest.mark.parametrize("boundary", ["a_4gib", "b_4gib"])
def test_pair32_addressing_int8(boundary):
    """Regress aggregate A >4 GiB and B >2/4 GiB without a huge CPU GEMM.

    Each expert's packed weight is constant, so packing permutations preserve
    its contents. Expert-specific values also detect wrapped expert addresses.
    Run alone with: python -m pytest <this_file> -k pair32_addressing -v -s
    Requires approximately 10 GiB of free GPU memory per case.
    """
    if not torch.cuda.is_available():
        pytest.skip("pair32 addressing requires a GPU")
    arch = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName.split(":")[0]
    if arch not in ("gfx936", "gfx938"):
        pytest.skip(f"pair32 int8 addressing regression is unsupported on {arch}")
    mode = 1000

    n, k = 1536, 6144  # N supports both BN256 and BN384.
    experts, capacity, valid_rows = (144, 4864, 4779) if boundary == "a_4gib" else (512, 256, 86)
    required = experts * (capacity * k + n * k + capacity * n * 2)
    torch.cuda.empty_cache()
    free, _ = torch.cuda.mem_get_info()
    if free < required + (2 << 30):
        pytest.skip(f"needs {required / (1 << 30) + 2:.1f} GiB free GPU memory")
    a = torch.ones((experts, capacity, k), device="cuda", dtype=torch.int8)
    packed_b = torch.empty((experts, k // 64, n // 32, 2, 4, 16, 16),
                           device="cuda", dtype=torch.int8)
    values = (torch.arange(experts, device="cuda") % 7 + 1).float()
    packed_b.view(experts, -1).copy_(values[:, None])
    sa = torch.ones((experts, capacity), device="cuda")
    sb = torch.ones((experts, n), device="cuda")
    ids = torch.arange(experts, device="cuda", dtype=torch.int32)[:, None].expand(experts, capacity).clone()
    ids[:, valid_rows:] = -1

    def check(start, stop, label):
        local_ids = torch.where(ids[start:stop] >= 0, ids[start:stop] - start, -1)
        output = torch.full((stop - start, capacity, n), float("nan"),
                            device="cuda", dtype=torch.bfloat16)
        m_grouped_i8_gemm_nt_contiguous(
            (a[start:stop].flatten(0, 1), sa[start:stop].flatten()),
            (packed_b[start:stop], sb[start:stop]), output.flatten(0, 1),
            local_ids.flatten(), config={"MODE": mode}, shuffle_unique=SHUFFLE_UNIQUE)
        # A samples straddle producer slabs and include the final valid row;
        # B checks all valid rows. Both check every expert and every column.
        actual = (output[:, [0, 1376, 1408, 1440, 2000, 4778], :]
                  if boundary == "a_4gib" else output[:, :valid_rows, :])
        expected = (values[start:stop] * k).bfloat16()[:, None, None]
        bad = int((actual != expected).sum().item())
        print(f"{arch} int8 MODE={mode} {boundary} {label} "
              f"A_bytes={(stop-start)*capacity*k} B_bytes={(stop-start)*n*k} "
              f"bad={bad}/{actual.numel()}", flush=True)
        assert bad == 0, f"{boundary} {label} MODE={mode}: {bad} incorrect elements"

    if boundary == "a_4gib":
        assert 143 * capacity * k < (1 << 32) < experts * capacity * k
        check(0, 143, "below_4GiB")
        check(136, 144, "rebased_slice")
        check(0, 144, "above_4GiB")
    else:
        assert 227 * n * k < (1 << 31) < 256 * n * k < (1 << 32) < experts * n * k
        check(0, 227, "below_2GiB")
        check(224, 240, "rebased_slice_2GiB")
        check(448, 464, "rebased_slice_4GiB")
        check(0, 256, "above_2GiB")
        check(0, 512, "above_4GiB")


if __name__ == "__main__":
    import sys
    if "--addressing-only" in sys.argv:
        raise SystemExit(pytest.main([__file__, "-k", "pair32_addressing", "-v", "-s"]))
    run_contiguous_w8a8_int8_shuffle_unique()
