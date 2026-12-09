# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""Reference dump for the W4A8 MegaMoE port: runs the **mega-moe** build.

Used only to prove the port is bit-exact. Both this script and
``op_test/test_mega_moe_w4a8.py`` regenerate the same inputs from
``torch.manual_seed(rank + 1)`` in the same order, so the two fused kernels
must produce identical bytes.

Run (mega-moe build in front of PYTHONPATH):

    PYTHONPATH=/path/to/mega-moe/megamoe \
      HIP_VISIBLE_DEVICES=1,3,4,5 \
      python op_test/reference_w4a8_megamoe.py 4 512 --dump /tmp/w4a8_ref

Then compare against the deepgemm dump:

    python op_test/reference_w4a8_megamoe.py --compare /tmp/w4a8_ref /tmp/w4a8_new

mega-moe's V4.1 subset requires W4A8_L2_PREEMPT_TAIL=48 and W4A8_SPIN_TRAP=0;
this script sets them if the caller did not.
"""

import argparse
import os
import sys

os.environ.setdefault("W4A8_L2_PREEMPT_TAIL", "48")
os.environ.setdefault("W4A8_SPIN_TRAP", "0")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import deepgemm_megamoe as megamoe


def gen_inputs(rank_idx, tokens_local, num_experts, num_topk, hidden, intermediate_hidden,
               num_local_experts):
    """Same order/seed as mega-moe tests/test_mega_moe_w4a8_ep.py."""
    device = torch.cuda.current_device()
    torch.manual_seed(rank_idx + 1)
    torch.cuda.manual_seed(rank_idx + 1)

    x_local = torch.rand(tokens_local, hidden, device=device, dtype=torch.bfloat16)
    score = torch.softmax(
        torch.rand(tokens_local, num_experts, device=device, dtype=torch.float32), dim=-1
    )
    topk_weights, topk_ids = torch.topk(score, num_topk)
    topk_ids = topk_ids.to(torch.int64).contiguous()
    topk_weights = topk_weights.to(torch.float32).contiguous()
    del score

    w13_u4 = torch.randint(
        0, 15, (num_local_experts, 2 * intermediate_hidden, hidden),
        device=device, dtype=torch.int8,
    )
    w2_u4 = torch.randint(
        0, 15, (num_local_experts, hidden, intermediate_hidden),
        device=device, dtype=torch.int8,
    )
    w13_scale = torch.rand(
        num_local_experts, 2 * intermediate_hidden, device=device, dtype=torch.float32
    ).mul_(0.02).add_(0.001)
    w2_scale = torch.rand(
        num_local_experts, hidden, device=device, dtype=torch.float32
    ).mul_(0.02).add_(0.001)
    return x_local, topk_ids, topk_weights, w13_u4, w2_u4, w13_scale, w2_scale


def run(rank_idx, num_ranks, tokens_local, num_topk, hidden, intermediate_hidden,
        num_local_experts, dump_dir):
    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = os.environ.get("MASTER_PORT", "29500")
    dist.init_process_group("nccl", rank=rank_idx, world_size=num_ranks)
    torch.cuda.set_device(rank_idx)
    group = dist.group.WORLD

    num_experts = num_ranks * num_local_experts
    (x_local, topk_ids, topk_weights,
     w13_u4, w2_u4, w13_scale, w2_scale) = gen_inputs(
        rank_idx, tokens_local, num_experts, num_topk, hidden, intermediate_hidden,
        num_local_experts)

    # mega-moe's own packers: [E, N, K] u4 -> HIPC N32 [E, N, K/2] int8.
    l1_packed = megamoe.pack_w4a8_moe_hipc_weight_n32(megamoe.tile256_gate_up(w13_u4))
    l1_sf = megamoe.tile256_gate_up(w13_scale)
    l2_packed = megamoe.pack_w4a8_moe_hipc_weight_n32(w2_u4)
    del w13_u4, w2_u4
    torch.cuda.empty_cache()

    sym = megamoe.get_symm_buffer_for_mega_moe(
        group, num_experts, tokens_local, num_topk, hidden, intermediate_hidden
    )
    y = torch.zeros(tokens_local, hidden, device=torch.cuda.current_device(),
                    dtype=torch.bfloat16)

    def once():
        megamoe.mega_moe_preprocess_int8(
            x_local, topk_ids, topk_weights, sym, tokens_local)
        megamoe.w4a8_mega_moe(
            y, l1_packed, l2_packed, l1_sf, w2_scale, sym, num_experts, num_topk)
        return y

    for _ in range(2):
        once()
    torch.cuda.synchronize()
    once()
    torch.cuda.synchronize()

    if dump_dir:
        os.makedirs(dump_dir, exist_ok=True)
        torch.save(
            {
                "rank": rank_idx,
                "y": y.detach().cpu(),
                "x": x_local.detach().cpu(),
                "topk_idx": topk_ids.detach().cpu(),
                "topk_weights": topk_weights.detach().cpu(),
                "tokens_local": tokens_local,
            },
            os.path.join(dump_dir, f"w4a8_rank{rank_idx}.pt"),
        )
        print(f"[rank {rank_idx}] dumped -> {dump_dir}", flush=True)

    sym.destroy()
    dist.barrier()
    dist.destroy_process_group()


def compare(ref_dir, new_dir):
    ref_files = sorted(f for f in os.listdir(ref_dir) if f.startswith("w4a8_rank"))
    if not ref_files:
        raise SystemExit(f"no w4a8_rank*.pt under {ref_dir}")
    worst = 0.0
    for name in ref_files:
        ref = torch.load(os.path.join(ref_dir, name), map_location="cpu")
        new = torch.load(os.path.join(new_dir, name), map_location="cpu")
        for key in ("x", "topk_idx", "topk_weights"):
            if not torch.equal(ref[key], new[key]):
                raise SystemExit(f"{name}: input '{key}' differs between builds")
        dy = (ref["y"].float() - new["y"].float()).abs()
        mx = dy.max().item() if dy.numel() else 0.0
        worst = max(worst, mx)
        print(f"{name}: max|dy|={mx:.6e} y_ref[{ref['y'].min().item():.6f},"
              f"{ref['y'].max().item():.6f}] y_new[{new['y'].min().item():.6f},"
              f"{new['y'].max().item():.6f}]", flush=True)
    print(f"BITEXACT {'PASS' if worst == 0.0 else 'FAIL'} (worst max|dy|={worst:.6e})")
    return 0 if worst == 0.0 else 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("num_ranks", nargs="?", type=int, default=0)
    parser.add_argument("tokens", nargs="?", type=int, default=512)
    parser.add_argument("--dump", default="")
    parser.add_argument("--compare", nargs=2, default=None,
                        metavar=("REF_DIR", "NEW_DIR"))
    parser.add_argument("--local-experts", type=int,
                        default=int(os.environ.get("DG_LOCAL_EXPERTS", "48")))
    parser.add_argument("--hidden", type=int, default=5120)
    parser.add_argument("--intermediate-hidden", type=int, default=2304)
    parser.add_argument("--topk", type=int, default=6)
    args = parser.parse_args()

    if args.compare:
        sys.exit(compare(args.compare[0], args.compare[1]))

    if args.num_ranks <= 0:
        parser.error("num_ranks is required unless --compare is used")
    assert args.hidden == 5120 and args.intermediate_hidden == 2304, \
        "mega-moe W4A8 build is V4.1 only (5120/2304)"
    mp.spawn(
        run,
        args=(args.num_ranks, args.tokens, args.topk, args.hidden,
              args.intermediate_hidden, args.local_experts, args.dump),
        nprocs=args.num_ranks,
        join=True,
    )


if __name__ == "__main__":
    main()
