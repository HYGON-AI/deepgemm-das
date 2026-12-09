// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// Included inside hipc_w4a8 after w4a8_intrinsics.h. Opt-in BM64/4-wave
// experiments; the production default remains the original HIPC body.
#ifndef DG_W4A8_L1_OPT
#define DG_W4A8_L1_OPT 0
#endif

namespace l1_experiment {

__device__ __forceinline__ vec4_uint a_resource(const char* p, int stride, int rows) {
    const uint64_t ptr = reinterpret_cast<uint64_t>(p);
    vec4_uint r = {uint32_t(ptr), uint32_t(ptr >> 32), uint32_t(rows*stride), 0x00020000u};
    // Same descriptor policy as golden MODE1006; K=5120 enables swizzle.
    if (((stride ^ (stride-1)) == 0) || ((stride & 128) == 0))
        r[1] |= (1u << 30) | ((uint32_t(stride) & 0x3fffu) << 16);
    return r;
}

__device__ __forceinline__ void load_a_x4(
    char* lds, vec4_uint resource, int valid_m, int size_k, int k, int buf, int wave) {
    const int tid = threadIdx.x;
    const int dst_row = tid / 4;
    const int src_row = min(dst_row, valid_m-1);
    const uint32_t vaddr = uint32_t(src_row*size_k + (((tid&3) ^ (dst_row&3))*16));
    const uint32_t m0 = uint32_t(reinterpret_cast<uintptr_t>(lds)) + buf*4096 + wave*1024;
    asm volatile("s_mov_b32 m0,%1\n\tbuffer_load_dwordx4 %0,%2,%3 offen lds\n"
                 : : "v"(vaddr), "s"(m0), "s"(resource), "s"(k) : "m0", "memory");
    __builtin_amdgcn_sched_barrier(0);
}

__device__ __forceinline__ void barrier() {
    __builtin_amdgcn_sched_barrier(0);
    asm volatile("s_barrier" ::: "memory");
    __builtin_amdgcn_sched_barrier(0);
}

// Golden K64 pipeline adapted to Mega's unchanged output register mapping:
// C[n_loop][m16*2+n16], N32 columns = wave*32 + n_loop*128.
__device__ __forceinline__ void gemm_bm64(
    const char* matrix_a, const char* matrix_b, char* lds, int valid_m,
    int size_k, int size_n, int wave, intx4 c[4][8]) {
    const int lane = threadIdx.x & 63;
    const int row = lane & 15, cg = lane >> 4;
    const auto ar = a_resource(matrix_a, size_k, valid_m);
    auto br = tcp_cache_swizzle_func_b8<128,char>(matrix_b);
    const uint32_t bv = uint32_t(cg*256 + row*16);
    const uint32_t aoff = uint32_t(reinterpret_cast<uintptr_t>(lds)) + row*64 + ((cg^(row&3))*16);
    intx4 packed[2][4];
    union AReg { intx4 d; vec<char,8> v[2]; } a[4];
    union BReg { vec<int,2> d; vec<char,8> v; } b[4];
    auto load_a = [&](int stage) {
        load_a_x4(lds,ar,valid_m,size_k,stage*64,stage&1,wave);
    };
    auto load_b = [&]<int BUF>(int stage) {
        const uint32_t soff = __builtin_amdgcn_readfirstlane(uint32_t(stage*32*size_n + wave*1024));
        auto* r = packed[BUF];
        asm volatile("buffer_load_dwordx4 %0,%4,%5,%6 offen\n\t"
                     "buffer_load_dwordx4 %1,%4,%5,%7 offen\n\t"
                     "buffer_load_dwordx4 %2,%4,%5,%8 offen\n\t"
                     "buffer_load_dwordx4 %3,%4,%5,%9 offen\n"
                     : "=&v"(r[0]),"=&v"(r[1]),"=&v"(r[2]),"=&v"(r[3])
                     : "v"(bv),"s"(br),"s"(soff),"s"(soff+4096),"s"(soff+8192),"s"(soff+12288) : "memory");
        __builtin_amdgcn_sched_barrier(0);
    };
    auto wait_b = [&]<int BUF>() {
        auto* r = packed[BUF];
        asm volatile("s_waitcnt vmcnt(0)" : "+v"(r[0]),"+v"(r[1]),"+v"(r[2]),"+v"(r[3]) : : "memory");
        __builtin_amdgcn_sched_barrier(0);
    };
    auto read_a = [&]<int BUF>() {
        const uint32_t off = aoff + BUF*4096;
        auto* r = a;
        asm volatile("ds_read_b128 %0,%4 offset:0\n\t"
                     "ds_read_b128 %1,%4 offset:1024\n\t"
                     "ds_read_b128 %2,%4 offset:2048\n\t"
                     "ds_read_b128 %3,%4 offset:3072\n"
                     : "=&v"(r[0].d),"=&v"(r[1].d),"=&v"(r[2].d),"=&v"(r[3].d)
                     : "v"(off) : "memory");
    };
    auto decode = [&]<int BUF,int N>() {
        #pragma unroll
        for (int nt=0;nt<2;++nt) {
            const uint32_t lo=uint32_t(packed[BUF][N][nt*2]);
            const uint32_t hi=uint32_t(packed[BUF][N][nt*2+1]);
            b[nt*2].d = {int(lo&0xf0f0f0f0u),int((lo<<4)&0xf0f0f0f0u)};
            b[nt*2+1].d = {int(hi&0xf0f0f0f0u),int((hi<<4)&0xf0f0f0f0u)};
        }
    };
    auto mma = [&]<int N,int G,bool FIRST>() {
        #pragma unroll
        for (int mi=G*2;mi<(G+1)*2;++mi) {
            #pragma unroll
            for (int nt=0;nt<2;++nt) {
                if constexpr (FIRST) {
                    intx4 zero={};
                    c[N][mi*2+nt]=mmac<char>(a[mi].v[0],b[nt*2].v,zero);
                } else {
                    c[N][mi*2+nt]=mmac<char>(a[mi].v[0],b[nt*2].v,c[N][mi*2+nt]);
                }
                c[N][mi*2+nt]=mmac<char>(a[mi].v[1],b[nt*2+1].v,c[N][mi*2+nt]);
            }
        }
    };
    const int stages=size_k/64;
    load_a(0);load_b.template operator()<0>(0);wait_b.template operator()<0>();barrier();
    auto step = [&]<int CUR,bool FIRST>(int stage) {
        auto* ar = a;
        read_a.template operator()<CUR>();
        wait_b.template operator()<CUR>();
        decode.template operator()<CUR,0>();
        asm volatile("s_waitcnt lgkmcnt(2)" : "+v"(ar[0].d),"+v"(ar[1].d) : : "memory");
        __builtin_amdgcn_sched_barrier(0);
        if (stage+1<stages) {load_a(stage+1);load_b.template operator()<CUR^1>(stage+1);}
        mma.template operator()<0,0,FIRST>();
        asm volatile("s_waitcnt lgkmcnt(0)" : "+v"(ar[2].d),"+v"(ar[3].d) : : "memory");
        __builtin_amdgcn_sched_barrier(0);
        mma.template operator()<0,1,FIRST>();
        decode.template operator()<CUR,1>();mma.template operator()<1,0,FIRST>();mma.template operator()<1,1,FIRST>();
        decode.template operator()<CUR,2>();mma.template operator()<2,0,FIRST>();mma.template operator()<2,1,FIRST>();
        decode.template operator()<CUR,3>();mma.template operator()<3,0,FIRST>();mma.template operator()<3,1,FIRST>();
        // Four newer B loads may remain; older A-to-LDS must have completed.
        if (stage+1<stages) asm volatile("s_waitcnt vmcnt(4) lgkmcnt(0)" ::: "memory");
        barrier();
    };
    step.template operator()<0,true>(0);
    #pragma unroll 1
    for (int stage=1;stage<stages;stage+=2) {
        step.template operator()<1,false>(stage);
        if (stage+1<stages) step.template operator()<0,false>(stage+1);
    }
}
} // namespace l1_experiment
