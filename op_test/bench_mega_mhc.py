# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT

"""在 HIP 流上测量一次完整的 Mega-MHC 调用。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import torch


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError('must be nonnegative')
    return number


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def _bench(call, warmup: int, tests: int, reps: int, flush_l2: bool = False) -> list[float]:
    cache = None
    if flush_l2:
        cache = torch.zeros(256_000_000 // 4, dtype=torch.int32, device='cuda')
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()

    samples = []
    for _ in range(reps):
        for _ in range(warmup):
            call()
        if cache is not None:
            cache.sum()
        start.record()
        for _ in range(tests):
            call()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / tests)
    return samples


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=_positive_int, default=1)
    parser.add_argument('--hidden', type=_positive_int, default=5120)
    parser.add_argument('--shifted', action='store_true')
    parser.add_argument('--sf', choices=('bf16', 'fp8', 'both', 'col'), default='bf16',
                        help='BF16 only, FP8 only, dual output with routed/shared SF, or dual with column SF')
    parser.add_argument('--iters', type=_positive_int, default=20, help='Sinkhorn iterations')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--per-call-pack', action='store_true',
                        help='include on-demand Fn packing in every timed call')
    parser.add_argument('--warmup', type=_nonnegative_int, default=5, help='warmup calls per sample')
    parser.add_argument('--tests', type=_positive_int, default=10, help='calls per event window')
    parser.add_argument('--reps', type=_positive_int, default=1, help='number of event windows')
    parser.add_argument('--flush-l2', action='store_true',
                        help='read a 256 MB buffer once before each timed window')
    parser.add_argument('--json', type=Path, help='also write the result to this path')
    args = parser.parse_args(argv)

    import mega_mhc_reference as ref

    try:
        ref.check_hidden(args.hidden)
    except AssertionError as error:
        parser.error(str(error))
    if args.sf != 'bf16' and args.hidden % 256 != 0:
        parser.error('FP8 output requires --hidden to be divisible by 256')
    if torch.version.hip is None or not torch.cuda.is_available():
        parser.error('a HIP device is required')

    import deepgemm

    if not hasattr(deepgemm.op, 'mega_mhc'):
        parser.error('the loaded deepgemm.op has no mega_mhc binding')
    if not args.per_call_pack and not hasattr(deepgemm.op, 'mega_mhc_prepare_fn'):
        parser.error('the loaded deepgemm.op has no mega_mhc_prepare_fn binding')

    inputs, _ = ref.make_inputs(args.tokens, args.hidden, args.seed, args.shifted,
                                num_sinkhorn_iters=args.iters)
    sf_layout = 'extra' if args.sf in ('fp8', 'both') else args.sf
    outputs = ref.make_outputs(inputs, sf_layout)
    if args.sf == 'fp8':
        outputs['y_bf16'] = None

    kwargs = {**inputs, **outputs}
    kwargs.pop('y_shared_sf_storage', None)
    if not args.per_call_pack:
        kwargs['fn_packed'] = deepgemm.mega_mhc_prepare_fn(inputs['fn'])

    def call():
        deepgemm.mega_mhc(**kwargs)

    samples = _bench(call, args.warmup, args.tests, args.reps, flush_l2=args.flush_l2)
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    result = dict(
        tokens=args.tokens,
        hidden=args.hidden,
        shifted=args.shifted,
        sf=args.sf,
        iters=args.iters,
        seed=args.seed,
        per_call_pack=args.per_call_pack,
        flush_l2=args.flush_l2,
        warmup=args.warmup,
        tests=args.tests,
        reps=args.reps,
        e2e_us=median(samples),
        samples_us=samples,
        device=device.name,
        arch=getattr(device, 'gcnArchName', ''),
        torch_version=str(torch.__version__),
        hip_version=torch.version.hip,
        op_file=str(Path(deepgemm.op.__file__).resolve()),
    )
    print(json.dumps(result))
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
