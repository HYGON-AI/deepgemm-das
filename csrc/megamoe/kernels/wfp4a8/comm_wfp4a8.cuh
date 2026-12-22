// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

#pragma once

// IPC rank barriers and GPU-local work completion.

#include <cstdint>
#include <hip/hip_runtime.h>
#include "warp_reduce_wfp4a8.cuh"
#include "watchdog_wfp4a8.cuh"
#include "params_wfp4a8.h"  // for DG_DBUG_PRINTF macro

namespace deep_gemm::mega::wfp4a8 {

static constexpr int kBarrierFinishedTag = 1024;
// gfx938 shader clock ~1.7 GHz，20 秒墙钟。自旋超过这个周期就打印 site 并 trap。
static constexpr long long kSpinTrapCycles = 34000000000ll;

// 超时定位。printf 之后先空转约 1 秒，让设备 printf 缓冲写回，再 trap 让 host 收到错误。
// 字段含义写在调用点。KA-W4A8-SPIN-TRAP
__device__ static void mega_spin_trap(const char* site,
                                      uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                                      unsigned long long e, unsigned long long f) {
    printf("SPIN-TRAP site=%s blk=%d tid=%d a=%u b=%u c=%u d=%u e=%llu f=%llu\n",
           site, static_cast<int>(blockIdx.x), static_cast<int>(threadIdx.x),
           a, b, c, d, e, f);
    const auto t0 = clock64();
    while (clock64() - t0 < 2000000000ll)
        __builtin_amdgcn_s_sleep(127);
    __builtin_trap();
}

__device__ static inline int load_signal_system(const volatile int* ptr) {
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Only the logical leader calls this, with its entire CTA synchronized.
// Each parity owns two independent num_ranks-wide signal rows, one for
// dispatch and one for L2 completion. The caller rejoins all waves on return.
template <uint32_t kSpinTrap = 1, bool kWatchdog = false>
__device__ static inline void rank_barrier(int** signal_buffers, const int rank_idx,
                                          const int num_ranks, const int barrier_id,
                                          uint32_t* watchdog = nullptr) {
    watchdog_mark<kWatchdog>(watchdog, 2, barrier_id, rank_idx, num_ranks);
    const int thread_id = static_cast<int>(threadIdx.x);
    const int slot = barrier_id * num_ranks;
    auto* my_signals = signal_buffers[rank_idx];
    __threadfence_system();

    if (thread_id < num_ranks) {
        auto* peer_signals = signal_buffers[thread_id];
        atomicAdd_system(my_signals + slot + thread_id, kBarrierFinishedTag);
        atomicSub_system(peer_signals + slot + rank_idx, kBarrierFinishedTag);
    }

    long long start_time = 0;
    if constexpr (kSpinTrap != 0)
        start_time = clock64();
    while (true) {
        int value = 0;
        if (thread_id < num_ranks) {
            volatile int* signal = reinterpret_cast<volatile int*>(my_signals + slot + thread_id);
            value = load_signal_system(signal);
        }
        // Check if all lanes see value <= 0
        value = warp_reduce_max(value);
        if (value <= 0)
            break;
        if constexpr (kSpinTrap != 0) {
            if (clock64() - start_time > kSpinTrapCycles) {
                // 整个 wave 一起离开，避免 lane 0 在 trap 里时其它 lane 再进 warp_reduce。
                // a=barrier_id b=rank c=thread d=value。2*slot=pre-pull 2*slot+1=pre-combine
                if (thread_id == 0)
                    mega_spin_trap("rank_barrier", static_cast<uint32_t>(barrier_id),
                                   static_cast<uint32_t>(rank_idx), static_cast<uint32_t>(thread_id),
                                   static_cast<uint32_t>(value), 0, 0);
                else
                    while (true) __builtin_amdgcn_s_sleep(127);
            }
        } else {
            (void)start_time;
        }
    }
}

// ============================================================================
// A single CTA may complete the entire phase. Empty phases need no special
// producer. Acquire also observes all writers chained through acq_rel adds.
__device__ __forceinline__ void wait_for_work(uint32_t* done, uint32_t total) {
    if (threadIdx.x == 0) {
        while (__hip_atomic_load(done, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < total)
            __builtin_amdgcn_s_sleep(1);
    }
    __syncthreads();
}

} // namespace deep_gemm::mega::wfp4a8
