// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>

namespace deep_gemm::mega::wfp4a8 {
// Per-workspace, per-wave records: concurrent independent SymmBuffers do not
// overwrite each other. Reserved even when kWatchdog=false to keep buffer ABI.
constexpr uint32_t kWatchdogBlocks = 240;
constexpr uint32_t kWatchdogWarps = 16;
constexpr uint32_t kWatchdogWords = 16;
constexpr uint64_t kWatchdogBytes = kWatchdogBlocks * kWatchdogWarps * kWatchdogWords * 4ull;
// Words: version, wave-local launch, site, BM, a,b,c,reserved,
//        wait pointer (u64), expected (u64), clock (u64), grid, warps.
// Odd versions denote an in-progress write. Each wave has exactly one writer.
// Sites: 1 entry, 2 rank barrier, 3 grid barrier, 4 count pull, 5 L1 wait,
//        6 L2 wait, 7 SiLU wait, 10 token pull, 20 L1, 30 L2,
//        40 cleanup/combine, 50 finished.
template <bool Enabled>
__device__ __forceinline__ void watchdog_mark(
    uint32_t* records, uint32_t site, uint32_t a=0, uint32_t b=0, uint32_t c=0,
    const volatile void* wait_ptr=nullptr, uint64_t expected=0) {
    if constexpr (Enabled) {
        if ((threadIdx.x & 63) != 0) return;
        volatile uint32_t* r = records +
            (blockIdx.x * kWatchdogWarps + threadIdx.x / 64) * kWatchdogWords;
        const uint32_t version = r[0];
        r[0] = version + 1;
        __threadfence_system();
        if (site == 1) {
            r[1] = r[1] + 1; // increment on device, including graph replays
            r[3] = a;
            r[14] = gridDim.x;
            r[15] = blockDim.x / 64;
        }
        r[2] = site; r[4] = a; r[5] = b; r[6] = c; r[7] = 0;
        const uint64_t ptr = reinterpret_cast<uint64_t>(wait_ptr);
        r[8] = ptr; r[9] = ptr >> 32;
        r[10] = expected; r[11] = expected >> 32;
        const uint64_t clk = clock64();
        r[12] = clk; r[13] = clk >> 32;
        __threadfence_system();
        r[0] = version + 2;
    }
}
} // namespace deep_gemm::mega::wfp4a8
