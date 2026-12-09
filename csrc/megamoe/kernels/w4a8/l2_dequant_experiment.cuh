// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// KA-W4A8-L2-EXPERIMENT: retained A/B candidates, selected at build time.
// 0=baseline; bits: 1=uniform, 2=scale prefetch, 4=LDS ratio cache,
// 8=tail predicate, 16=continuous K pipeline, 32=buffer scale loads.
// setup.py uses -1 for V4.1 shape selection: NG1=20, NG3=35, others=0.
#ifndef DG_W4A8_L2_OPT
#define DG_W4A8_L2_OPT 0
#endif

namespace deep_gemm::mega::w4a8 {
template <class T>
__device__ __forceinline__ T* l2_uniform_pointer(T* p) {
    const uint64_t u=reinterpret_cast<uint64_t>(p);
    const uint32_t lo=__builtin_amdgcn_readfirstlane(uint32_t(u));
    const uint32_t hi=__builtin_amdgcn_readfirstlane(uint32_t(u>>32));
    return reinterpret_cast<T*>((uint64_t(hi)<<32)|lo);
}

template<int Opt>
__device__ __forceinline__ float2 l2_scale_pair(const float* p,int row,int groups,int group) {
    if constexpr (Opt & 32) {
    hipc_w4a8::intx4 descriptor;
    const uint64_t base=reinterpret_cast<uint64_t>(l2_uniform_pointer(p));
    descriptor[0]=uint32_t(base);descriptor[1]=uint32_t(base>>32)+0x00800000;
    descriptor[2]=0x80000000;descriptor[3]=0x00020000;
    float2 value;
    const int v_offset=row*groups*4;
    const int s_offset=(__builtin_amdgcn_readfirstlane(uint32_t(group))-1)*4;
    asm volatile("buffer_load_dwordx2 %0, %1, %2, %3 offen offset:0"
        : "=v"(value) : "v"(v_offset),"s"(descriptor),"s"(s_offset) : "memory");
    if constexpr (!(Opt & 2)) {
    asm volatile("s_waitcnt vmcnt(0)" : "+v"(value) :: "memory");
    }
    return value;
    } else {
    return make_float2(p[row*groups+group-1],p[row*groups+group]);
    }
}

template<int Groups,int MParts,int NLoops,int NParts,int Opt=DG_W4A8_L2_OPT>
__device__ __forceinline__ void l2_rescale_experiment(
    hipc_w4a8::intx4 (&c)[NLoops][MParts*NParts],const float* scales,
    float* shared,int group,int valid_m,int row_id) {
    float2 pairs[MParts];
    if constexpr ((Opt & 2) && !(Opt & 4)) {
    #pragma unroll
    for(int m=0;m<MParts;++m) {
        const int row=m*16+row_id;
        pairs[m]=row<valid_m?l2_scale_pair<Opt>(scales,row,Groups,group):make_float2(1.f,1.f);
    }
    // Convert in place before consuming the outstanding scale loads. The
    // empty asm fixes this scheduling point without adding device work.
    #pragma unroll
    for(int m=0;m<MParts;++m) {
        if ((Opt&8) && m*16+row_id>=valid_m) continue;
        #pragma unroll
        for(int n=0;n<NLoops;++n) {
            #pragma unroll
            for(int p=0;p<NParts;++p) {
                const int t=m*NParts+p;
                #pragma unroll
                for(int r=0;r<4;++r)c[n][t][r]=__float_as_int(float(c[n][t][r]));
                asm volatile("" : "+v"(c[n][t]) :: "memory");
            }
        }
    }
    if constexpr (Opt & 32) {
    static_assert(MParts==4,"prefetch barrier binds all four scale pairs");
    asm volatile("s_waitcnt vmcnt(0)" : "+v"(pairs[0]),"+v"(pairs[1]),
                 "+v"(pairs[2]),"+v"(pairs[3]) :: "memory");
    }
    }
    #pragma unroll
    for(int m=0;m<MParts;++m) {
        const int row=m*16+row_id;
        if ((Opt&8) && row>=valid_m) continue;
        float ratio=1.f;
    if constexpr (Opt & 4) {
        ratio=shared[group*64+row];
    } else {
        if(row<valid_m) {
const float2 pair = (Opt & 2) ? pairs[m] : l2_scale_pair<Opt>(scales,row,Groups,group);
            ratio=pair.x*__frcp_rn(pair.y);
        }
    }
        const float2 ratio2=make_float2(ratio,ratio);
        #pragma unroll
        for(int n=0;n<NLoops;++n) {
            #pragma unroll
            for(int p=0;p<NParts;++p) {
                const int t=m*NParts+p;
                #pragma unroll
                for(int r=0;r<4;r+=2) {
float2 a;
    if constexpr ((Opt & 2) && !(Opt & 4)) {
                    a=make_float2(__int_as_float(c[n][t][r]),__int_as_float(c[n][t][r+1]));
    } else {
                    a=make_float2(float(c[n][t][r]),float(c[n][t][r+1]));
    }
                    asm volatile("v_pk_mul_f32 %0, %0, %1" : "+v"(a) : "v"(ratio2));
                    c[n][t][r]=__float2int_rn(a.x);c[n][t][r+1]=__float2int_rn(a.y);
                }
            }
        }
    }
}
} // namespace deep_gemm::mega::w4a8
