// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include "params_wfp4a8.h"

namespace deep_gemm::mega::wfp4a8 {
// Only this GPU accesses these fields. Peer-visible workspace offsets stay
// fixed; the BM64 control arrays are appended to regular hipMalloc memory.
struct W4A8LocalControl {
    uint8_t* base;
    uint32_t blocks;
    __host__ __device__ W4A8LocalControl(void* ptr,uint32_t n)
        : base(static_cast<uint8_t*>(ptr)),blocks(n) {}
    __host__ __device__ static uint64_t mask_offset(uint32_t n) {
        return align_u64(uint64_t(n)*sizeof(uint32_t),128);
    }
    __host__ __device__ static uint64_t ticket_offset(uint32_t n) {
        return align_u64(mask_offset(n)+uint64_t(n)*sizeof(uint64_t),128);
    }
    __host__ __device__ static uint64_t num_bytes(uint32_t n) {
        return align_u64(ticket_offset(n)+28,256);
    }
    __host__ __device__ uint32_t* l1_arrival(uint32_t i=0) const {
        return reinterpret_cast<uint32_t*>(base)+i;
    }
    __host__ __device__ uint64_t* l2_mask(uint32_t i=0) const {
        return reinterpret_cast<uint64_t*>(base+mask_offset(blocks))+i;
    }
    __host__ __device__ uint32_t* l2_ticket() const {
        return reinterpret_cast<uint32_t*>(base+ticket_offset(blocks));
    }
    __host__ __device__ uint32_t* l1_ticket() const { return l2_ticket()+2; }
    __host__ __device__ uint32_t* grid_sync(uint32_t i) const { return l2_ticket()+4+i; }
};
} // namespace deep_gemm::mega::wfp4a8
