"""W4A8 BM32 fused activation correctness, masking, and overlap checks.

Tests the public repository Python API and overlap notification contract.
"""
import os
import sys
from pathlib import Path
import torch
import torch.nn.functional as F

from deepgemm import m_grouped_w4a8_gemm_nt_masked_actop_fused
from deepgemm.group_gemm_weight_pack import pack_w4a8_moe_hipc_weight, pack_w4a8_weight_k_contiguous

def pack_i8_weight_pair32(w):
    return pack_w4a8_moe_hipc_weight(pack_w4a8_weight_k_contiguous(w & 15))

def run(a,b,sa,sb,*args):
    mask,d,overlap,signal,mode,kind,alpha,limit=args
    names=['none','silu','gelu','gelu_tanh','swiglu','geglu','swiglustep','swiglu_gpt_oss']
    if kind not in range(8):
        raise ValueError('unsupported activation type')
    params={'alpha':alpha,'limit':limit} if kind==7 else {'limit':limit} if kind==6 else None
    return m_grouped_w4a8_gemm_nt_masked_actop_fused(
        (a,sa),(b,sb/16),d,mask,int(mask.max().item()),overlap,signal,
        {'MODE':mode},activation=names[kind],activation_params=params)


def reference(x, kind, alpha, limit):
    x = x.bfloat16().float()
    if kind == 0: return x.bfloat16()
    if kind == 1: return F.silu(x).bfloat16()
    if kind == 2: return F.gelu(x).bfloat16()
    if kind == 3: return F.gelu(x, approximate='tanh').bfloat16()
    g, u = x.chunk(2, dim=-1)
    if kind == 4: y = F.silu(g)*u
    elif kind == 5: y = F.gelu(g)*u
    elif kind == 6: y = F.silu(g).clamp(max=limit)*u.clamp(-limit,limit)
    else:
        g=g.clamp(max=limit)
        y=g*torch.sigmoid(alpha*g)*(u.clamp(-limit,limit)+1)
    return y.bfloat16()


def run_case(m,n,k,counts,kinds):
    e=len(counts)
    a=torch.randint(-8,8,(e,m,k),device='cuda',dtype=torch.int8)
    w=torch.randint(-8,8,(e,n,k),device='cuda',dtype=torch.int8)
    sa=torch.rand(e,m,1,device='cuda')*.02+.01
    sb=torch.rand(e,n,1,device='cuda')*.02+.01
    b=pack_i8_weight_pair32(w)
    mask=torch.tensor(counts,device='cuda',dtype=torch.int32)
    x=torch.bmm(a.float(),w.float().transpose(1,2))*sa*sb.transpose(1,2)
    for kind in kinds:
        output_n=n//2 if kind>=4 else n
        d=torch.full((e,m,output_n),float('nan'),device='cuda',dtype=torch.bfloat16)
        signal=torch.zeros((e,(m+63)//64),device='cuda',dtype=torch.int32)
        result=run(a,b,sa,sb,mask,d,True,signal,1002,kind,1.7,.2)
        assert result==(64,2*(n//256)),result
        ref=reference(x,kind,1.7,.2)
        for ex,count in enumerate(counts):
            torch.testing.assert_close(d[ex,:count],ref[ex,:count],rtol=.03,atol=.01)
            assert torch.isnan(d[ex,count:]).all()
            batches=(count+63)//64
            assert (signal[ex,:batches]==2*(n//256)).all(),signal
            assert (signal[ex,batches:]==0).all(),signal
        print('PASS',m,n,k,counts,'activation',kind,flush=True)
    # Host dispatch must reject unsupported configurations.
    for mode,kind in [(1001,0),(1002,99)]:
        try: run(a,b,sa,sb,mask,d,False,None,mode,kind,1.,7.)
        except (RuntimeError, ValueError): pass
        else: raise AssertionError((mode,kind))


def main():
    torch.manual_seed(20261204)
    for m,n,k,counts in [(1,256,128,[0,1]),(17,512,384,[9,17]),
                         (65,512,768,[33,65])]:
        run_case(m,n,k,counts,range(8))
    run_case(128,3072,4096,[16]*8,[0,4])
    print('ALL_PASS',flush=True)

if __name__=='__main__': main()
