"""Compare preallocated act_fused and two-kernel act_quant latency using GPU graphs.

Example:
 DEEPGEMM_ACT_QUANT_TEST_EXTENSION_DIR=build/act_quant_validation \
 python op_test/bench_masked_act_quant_fused.py --output build/act_quant_perf
"""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import torch
from test_masked_act_quant_fused import load_api


def measure(function, iterations, repeats):
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(iterations):
            function()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / iterations)
    return statistics.median(samples), min(samples), max(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--experts', type=int, default=32)
    parser.add_argument('--n', type=int, default=4096, help='GEMM N; SwiGLU output N/2')
    parser.add_argument('--k', type=int, default=6144)
    parser.add_argument('--ms', type=int, nargs='+', default=[1, 8, 32, 128])
    parser.add_argument('--kinds', nargs='+', choices=['fp8', 'int8', 'w4a8'],
                        default=['fp8', 'int8', 'w4a8'])
    parser.add_argument('--modes', type=int, nargs='+', choices=[1001, 1002], default=[1001, 1002])
    parser.add_argument('--iterations', type=int, default=50)
    parser.add_argument('--repeats', type=int, default=9)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261204)
    api, op, packing = load_api()
    props = torch.cuda.get_device_properties(0)
    metadata = dict(torch=torch.__version__, gpu=str(props), extension=getattr(op, '__file__', None),
                    method='GPU graph replay, preallocated workspace/output, median GPU event latency',
                    activation='swiglu', **{k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()})
    root = Path(__file__).resolve().parents[1]
    sources = [root / 'deepgemm/m_group_gemm_nt_masked.py', root / 'csrc/include/masked_act_quant.cuh']
    sources += [root / f'csrc/arch/gfx936_gfx938_shared/m_grouped_{kind}_gemm_nt_masked_fused/act_fused/bm128_bn256_bk128.inc.cuh'
                for kind in ('int8', 'w4a8')]
    if getattr(op, '__file__', None):
        sources.append(Path(op.__file__))
    metadata['sha256'] = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources}
    (args.output/'metadata.json').write_text(json.dumps(metadata, indent=2)+'\n')
    print(json.dumps(metadata, indent=2), flush=True)
    rows = []
    for kind in args.kinds:
        e, n, k = args.experts, args.n, args.k
        qdtype = torch.int8 if kind == 'int8' else torch.float8_e4m3fn
        if kind == 'fp8':
            weight = (torch.randn(e, n, k, device='cuda')*.2).to(qdtype)
            packed = packing.pack_fp8_weight_pair32_v2(weight)
        else:
            weight = torch.randint(-8,8,(e,n,k),device='cuda',dtype=torch.int8)
            if kind == 'int8':
                packed = packing.pack_i8_weight_pair32(weight)
            else:
                packed = packing.pack_w4a8_moe_hipc_weight(packing.pack_w4a8_weight_k_contiguous(weight & 15))
        del weight
        sb = torch.rand(e,n,1,device='cuda')*.02+.01
        if kind == 'w4a8':
            sb /= 16
        for m in args.ms:
            if kind == 'fp8':
                a = (torch.randn(e,m,k,device='cuda')*.2).to(qdtype)
            else:
                a = torch.randint(-8,8,(e,m,k),device='cuda',dtype=torch.int8)
            sa = torch.rand(e,m,1,device='cuda')*.02+.01
            mask = torch.full((e,),m,device='cuda',dtype=torch.int32)
            workspace = torch.empty(e,m,n//2,device='cuda',dtype=torch.bfloat16)
            baseline = torch.empty_like(workspace)
            output = torch.empty(e,m,n//2,device='cuda',dtype=qdtype)
            scales = torch.empty(e,m,1,device='cuda')
            old = getattr(op,f'm_grouped_{kind}_gemm_nt_masked_act_fused')
            new = getattr(api,f'm_grouped_{kind}_gemm_nt_masked_act_quant_fused')
            for mode in args.modes:
                def launch_old():
                    return old(a,packed,sa,sb,mask,baseline,False,None,mode,4,1.,7.)
                def launch_new():
                    return new((a,sa),(packed,sb),(output,scales),mask,m,
                               config={'MODE':mode},workspace=workspace,activation='swiglu')
                launch_old()
                launch_new()
                torch.testing.assert_close(workspace,baseline,rtol=0,atol=0)
                grouped = baseline.float().reshape(e,m,1,n//2)
                qmax = 127 if kind == 'int8' else 448
                expected_scale = grouped.abs().amax(-1).clamp_min(1e-4)/qmax
                expected = (grouped/expected_scale.unsqueeze(-1)).clamp(-qmax,qmax)
                if kind == 'int8':
                    expected = expected.round()
                torch.testing.assert_close(scales,expected_scale,rtol=1e-6,atol=0)
                torch.testing.assert_close(output.float(),expected.to(qdtype).float().reshape_as(output),rtol=0,atol=0)
                reference_baseline = baseline
                baseline = workspace  # Match the BF16 addresses for timed paths.
                old_us, old_min, old_max = measure(launch_old,args.iterations,args.repeats)
                new_us, new_min, new_max = measure(launch_new,args.iterations,args.repeats)
                baseline = reference_baseline
                row = dict(kind=kind,E=e,M=m,N=n,K=k,output_N=n//2,mode=mode,activation='swiglu',
                           act_fused_us=old_us,act_quant_us=new_us,extra_us=new_us-old_us,
                           extra_pct=(new_us/old_us-1)*100,act_fused_min_us=old_min,act_fused_max_us=old_max,
                           act_quant_min_us=new_min,act_quant_max_us=new_max,status='PASS')
                rows.append(row)
                with (args.output/'results.csv').open('w',newline='') as file:
                    writer=csv.DictWriter(file,fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                print(f'{kind:4} E{e} M{m:3} N{n} K{k} mode={mode}: act_fused={old_us:.3f} us act_quant={new_us:.3f} us extra={new_us-old_us:.3f} us ({row["extra_pct"]:.1f}%) PASS',flush=True)
        del packed
    print('ALL_PASS',flush=True)


if __name__ == '__main__':
    main()
