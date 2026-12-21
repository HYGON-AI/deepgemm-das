#include "activation.inc.cuh"
// W4A8 HIPC N32 GEMM + activation; optimized buffer-to-LDS A and scalar B offsets.
// BF16 intermediate rounding matches standalone INT8 GEMM followed by activation.
// Output: BF16 [E,M,N], consecutive columns. K%128=0, N%256=0, K>0.
#include <torch/extension.h>

#include <ATen/hip/HIPContext.h>
#include <ATen/hip/impl/HIPGuardImplMasqueradingAsCUDA.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <c10/core/DeviceGuard.h>
#include <c10/hip/HIPException.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <type_traits>

namespace gfx936_gfx938_shared::w4a8_act_fused_bm128 {

using int8x8 = int8_t __attribute__((ext_vector_type(8)));
using int32x4 = int32_t __attribute__((ext_vector_type(4)));
using uint32x4 = uint32_t __attribute__((ext_vector_type(4)));
using floatx4 = float __attribute__((ext_vector_type(4)));
using bf16x8 = uint16_t __attribute__((ext_vector_type(8)));

constexpr int kBlockM = 128;
constexpr int kOverlapBatchM = 128;
static_assert(kOverlapBatchM == kBlockM);
constexpr int kBlockN = 256;
constexpr int kBlockK = 128;
constexpr int kConsumerWaves = kBlockN / 32;
constexpr int kALoaderWaves = 4;
constexpr int kWaveSize = 64;
constexpr int kThreads = kConsumerWaves * kWaveSize;
constexpr int kProducerRows = kBlockM / kALoaderWaves;
constexpr int kMSubtiles = kBlockM / 16;
constexpr int kAStageBytes = kBlockM * kBlockK;
constexpr int kASlabBytes = kProducerRows * kBlockK;
constexpr int kActivationStages = 2;
// A staging, scales, and gated up values have disjoint lifetimes.
constexpr int kScaleOffset = 0;
constexpr int kSharedBytes = kActivationStages * kAStageBytes;
static_assert(kBlockM * (kBlockN / 2) * sizeof(uint16_t) <= kSharedBytes);

static_assert(kALoaderWaves <= kConsumerWaves);
static_assert(kSharedBytes <= 65536);
static_assert((kBlockM + kBlockN) * sizeof(float) <= kAStageBytes);

union Int8Fragment {
    int8x8 i8[2];
    int32x4 words;
};

struct BPacket {
    uint32x4 raw[2];
};

struct Params {
    const int8_t* inputs;
    const int8_t* weights;
    const float* a_scale;
    const float* b_scale;
    const int32_t* masked_m;
    uint16_t* output;
    int experts;
    int size_m;
    int size_k;
    int size_n;
    int32_t* signal;
    int signal_batches_per_expert;
    bool enable_overlap;
    w4actop::Params activation;
};

__device__ __forceinline__ void block_barrier() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_barrier\n" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

__device__ __forceinline__ void wait_global() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

__device__ __forceinline__ void wait_lds() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(0)\n" ::: "memory");
    __builtin_hcu_sched_barrier(0);
}

template <int Pending>
__device__ __forceinline__ void wait_lds_pending() {
    __builtin_hcu_sched_barrier(0);
    asm volatile("s_waitcnt lgkmcnt(%0)\n" :: "n"(Pending) : "memory");
    __builtin_hcu_sched_barrier(0);
}

__device__ __forceinline__ uint32x4 buffer_resource(const void* pointer,
                                                    uint32_t size_bytes) {
    const uint64_t address = reinterpret_cast<uint64_t>(pointer);
    return uint32x4{static_cast<uint32_t>(address),
                    static_cast<uint32_t>(address >> 32),
                    size_bytes, 0x00020000u};
}

// Fixed lane address is hoisted out of the K loop; round offsets use SGPRs.
__device__ __forceinline__ void load_a_stage(
    int8_t* shared, const uint32x4& resource,
    const uint32_t (&lane_offsets)[kProducerRows / 8], int stage_id, int valid_rows, int loader_id) {
  const uint32_t stage_offset = (stage_id & 1) * kAStageBytes;
#pragma unroll
  for (int panel = 0; panel < kProducerRows / 8; ++panel) {
    if (panel * 8 >= valid_rows) break;
    const uint32_t scalar_offset = static_cast<uint32_t>(stage_id) * kBlockK;
    const uint32_t destination = static_cast<uint32_t>(
        reinterpret_cast<uintptr_t>(shared)) + stage_offset +
        loader_id * kASlabBytes + panel * 1024;
    asm volatile("s_mov_b32 m0, %0\n\t"
                 "buffer_load_dwordx4 %1, %2, %3 offen lds\n"
                 :: "s"(destination), "v"(lane_offsets[panel]), "s"(resource),
                    "s"(scalar_offset) : "memory");
  }
}

template <int StageOffset, int kActiveM, int Index = 0>
__device__ __forceinline__ void read_a_half(uint32_t base, Int8Fragment (&fragments)[kMSubtiles]) {
  if constexpr (Index < kActiveM) {
    asm volatile("ds_read_b128 %0, %1 offset:%c2\n"
                 : "=&v"(fragments[Index].words)
                 : "v"(base), "n"(StageOffset + Index * 2048)
                 : "memory");
    read_a_half<StageOffset, kActiveM, Index + 1>(base, fragments);
  }
}

// int4 -> int8：HIPC layout 里每字节高 nibble 是前 4 个 k，低 nibble 是后 4 个 k。
// nibble 左移到字节高位后被解释为有符号 int8，等价于 signed(u4) * 16，
// 因此 host 侧需要把 b_scale 除以 16。
__device__ __forceinline__ void unpack_w4_fragment(
    Int8Fragment& fragment, uint32_t first, uint32_t second) {
  constexpr uint32_t kHighNibble = 0xf0f0f0f0u;
  fragment.words[0] = static_cast<int32_t>(first & kHighNibble);
  fragment.words[1] = static_cast<int32_t>((first << 4) & kHighNibble);
  fragment.words[2] = static_cast<int32_t>(second & kHighNibble);
  fragment.words[3] = static_cast<int32_t>((second << 4) & kHighNibble);
}

// 一次解包一个 dwordx4，得到 pair=0/1 两个 fragment。
__device__ __forceinline__ void unpack_w4_packet(
    Int8Fragment (&weights)[2], const uint32x4& raw) {
  unpack_w4_fragment(weights[0], raw[0], raw[1]);
  unpack_w4_fragment(weights[1], raw[2], raw[3]);
}

// Precompute lane swizzle once. Each dwordx4 holds both N-parity fragments.
__device__ __forceinline__ void load_b_packet(
    BPacket& packet, const uint32x4& resource, uint32_t lane_offset,
    uint32_t stage_offset, uint32_t half_stride) {
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint32_t stripe = stage_offset + half * half_stride;
        asm volatile("buffer_load_dwordx4 %0, %1, %2, %3 offen offset:0\n"
            : "=v"(packet.raw[half])
            : "v"(lane_offset), "s"(resource), "s"(stripe) : "memory");
    }
}

template <int Begin = 0, int End = kMSubtiles>
__device__ __forceinline__ void accumulate_half(
    int32x4 (&accumulators)[kMSubtiles][2],
    const Int8Fragment (&a_fragments)[kMSubtiles],
    const Int8Fragment (&weights)[2]) {
    #pragma unroll
    for (int subtile = Begin; subtile < End; ++subtile) {
        {
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const Int8Fragment& weight = weights[pair];
                accumulators[subtile][pair] = __builtin_hcu_mmac_i32_16x16x32_i8(
                    a_fragments[subtile].i8[0], weight.i8[0],
                    accumulators[subtile][pair]);
                accumulators[subtile][pair] = __builtin_hcu_mmac_i32_16x16x32_i8(
                    a_fragments[subtile].i8[1], weight.i8[1],
                    accumulators[subtile][pair]);
            }
        }
    }
}

__device__ __forceinline__ uint16_t bf16_bits(float value) {
    union FloatBits {
        float floating;
        uint32_t bits;
    } converted;
    converted.floating = value;
    converted.bits += 0x7fffu + ((converted.bits >> 16) & 1u);
    return static_cast<uint16_t>(converted.bits >> 16);
}

template <typename Activation>
__device__ __forceinline__ int output_column(int col_base,int tile_col,int gemm_n) {
    if constexpr (Activation::kGated)
        return col_base/2 + tile_col%128 + (tile_col/128)*(gemm_n/2);
    return col_base+tile_col;
}
__device__ __forceinline__ float from_bf16_bits(uint16_t bits) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(bits)<<16);
}

template <typename Activation, int kActiveM>
__device__ __forceinline__ void consumer_body(
    const Params& params, int8_t* shared, int expert, int row_base,
    int col_base, int valid_m, int consumer_id, int lane_id) {
    const int row_in_tile = lane_id & 15;
    const int col_group = lane_id >> 4;
    const int size_k = params.size_k;
    const int size_n = params.size_n;
    const int stage_count = static_cast<uint32_t>(size_k) / kBlockK;
    const int valid_rows = min(kBlockM, valid_m - row_base);
    int32x4 accumulators[kMSubtiles][2] = {};
    constexpr int weight_packets = 3;
    BPacket b_packets[weight_packets];
    Int8Fragment unpacked_weights[2];
    const uint32x4 weight_resource = buffer_resource(
        params.weights + static_cast<int64_t>(expert) * size_n * (size_k / 2),
        static_cast<uint32_t>(size_n * (size_k / 2)));
    const uint32_t b_lane_offset = static_cast<uint32_t>(
        ((lane_id >> 4) * 32 + 8 * ((lane_id & 15) >> 2) + 2 * (lane_id & 3)) * 8);
    const uint32_t b_tile_offset = static_cast<uint32_t>(__builtin_hcu_readfirstlane(
        output_column<Activation>(col_base, consumer_id * 32, size_n))) * 32u;
    const uint32_t b_half_stride = static_cast<uint32_t>(__builtin_hcu_readfirstlane(size_n)) * 32u;
    auto load_weights = [&](BPacket& packet, int stage) {
        load_b_packet(packet, weight_resource, b_lane_offset,
            b_tile_offset + static_cast<uint32_t>(stage) * (2u * b_half_stride), b_half_stride);
    };
    Int8Fragment a_fragments[kMSubtiles];
    const uint32_t shared_base = static_cast<uint32_t>(
        reinterpret_cast<uintptr_t>(shared));
    const int64_t a_offset =
        (static_cast<int64_t>(expert) * params.size_m + row_base) * params.size_k;
    const int8_t* a_base = params.inputs + a_offset;
    const uint32_t a_base_first = shared_base + row_in_tile * kBlockK +
        ((col_group ^ (row_in_tile & 7)) * 16);
    const uint32_t a_base_second = shared_base + row_in_tile * kBlockK +
        (((col_group + 4) ^ (row_in_tile & 7)) * 16);
    const uint32_t a_lane_offset = (lane_id >> 3) * static_cast<uint32_t>(size_k)
        + (((lane_id & 7) ^ (lane_id >> 3)) * 16u);
    uint32_t a_lane_offsets[kProducerRows / 8];
    #pragma unroll
    for (int panel = 0; panel < kProducerRows / 8; ++panel)
        a_lane_offsets[panel] = a_lane_offset +
            (consumer_id * kProducerRows + panel * 8u) * size_k;
    const uint32x4 a_resource = buffer_resource(a_base, static_cast<uint32_t>(valid_rows * size_k));
    auto load_next_a = [&](int stage) {
        if (consumer_id < kALoaderWaves && consumer_id * kProducerRows < valid_rows)
            load_a_stage(shared, a_resource, a_lane_offsets, stage,
                         valid_rows - consumer_id * kProducerRows, consumer_id);
    };
    load_next_a(0);
    load_weights(b_packets[0], 0);
    if (stage_count > 1)
        load_weights(b_packets[1], 1);
    wait_global();
    block_barrier();
    auto stage_cooperative = [&](auto slot, int stage_id) {
        constexpr int Current = decltype(slot)::value;
        constexpr int activation_slot = Current % kActivationStages;
        constexpr int weight_slot = Current % weight_packets;
        if (stage_id + 1 < stage_count) {
            load_next_a(stage_id + 1);
        }
        read_a_half<activation_slot * kAStageBytes, kActiveM>(a_base_first, a_fragments);
        unpack_w4_packet(unpacked_weights, b_packets[weight_slot].raw[0]);
        wait_lds_pending<(kActiveM > 4 ? kActiveM - 4 : 0)>();
        accumulate_half<0, (kActiveM < 4 ? kActiveM : 4)>(accumulators, a_fragments, unpacked_weights);
        wait_lds();
        accumulate_half<4, kActiveM>(accumulators, a_fragments, unpacked_weights);
        read_a_half<activation_slot * kAStageBytes, kActiveM>(a_base_second, a_fragments);
        unpack_w4_packet(unpacked_weights, b_packets[weight_slot].raw[1]);
        wait_lds_pending<(kActiveM > 4 ? kActiveM - 4 : 0)>();
        accumulate_half<0, (kActiveM < 4 ? kActiveM : 4)>(accumulators, a_fragments, unpacked_weights);
        wait_lds();
        accumulate_half<4, kActiveM>(accumulators, a_fragments, unpacked_weights);
        wait_global();
        // The next activation tile is ready for the workgroup barrier.
        // Issue the more distant weight load to overlap the next stage.
        if (stage_id + 2 < stage_count) {
            constexpr int future_slot = (weight_slot + 2) % weight_packets;
            load_weights(b_packets[future_slot], stage_id + 2);
        }
        block_barrier();
    };
    #pragma unroll 1
    for (int stage = 0; stage < stage_count; stage += 6) {
        stage_cooperative(std::integral_constant<int, 0>{}, stage);
        if (stage + 1 < stage_count) stage_cooperative(std::integral_constant<int, 1>{}, stage + 1);
        if (stage + 2 < stage_count) stage_cooperative(std::integral_constant<int, 2>{}, stage + 2);
        if (stage + 3 < stage_count) stage_cooperative(std::integral_constant<int, 3>{}, stage + 3);
        if (stage + 4 < stage_count) stage_cooperative(std::integral_constant<int, 4>{}, stage + 4);
        if (stage + 5 < stage_count) stage_cooperative(std::integral_constant<int, 5>{}, stage + 5);
    }
    float* scale_destination = reinterpret_cast<float*>(
        shared + kScaleOffset);
    const int consumer_thread = consumer_id * kWaveSize + lane_id;
    if (consumer_thread < kBlockM) {
        const int row = row_base + consumer_thread;
        scale_destination[consumer_thread] = row < valid_m
            ? params.a_scale[static_cast<int64_t>(expert) * params.size_m + row]
            : 0.0f;
    }
    if (consumer_thread < kBlockN) {
        scale_destination[kBlockM + consumer_thread] = params.b_scale[
            static_cast<int64_t>(expert) * size_n + output_column<Activation>(col_base, consumer_thread, size_n)];
    }
    wait_global();
    wait_lds();
    block_barrier();
    const float* scales = reinterpret_cast<const float*>(
        shared + kScaleOffset);
    const int local_col = consumer_id * 32 + col_group * 8;
    // One wave-uniform output resource for all M16 stores in this tile.
    const int output_n = params.size_n / (Activation::kGated ? 2 : 1);
    const int output_col_base = col_base / (Activation::kGated ? 2 : 1);
    uint16_t* const output_tile = params.output +
        (static_cast<int64_t>(expert) * params.size_m + row_base) * output_n + output_col_base;
    const uint64_t output_stride = static_cast<uint64_t>(output_n) * sizeof(uint16_t);
    const bool output_buffer_fits = static_cast<uint64_t>(kBlockM) * output_stride <= 0xffffffffull;
    const uint64_t output_address = reinterpret_cast<uint64_t>(output_tile);
    uint32x4 output_resource{static_cast<uint32_t>(output_address),
        static_cast<uint32_t>(output_address >> 32), 0xffffffffu, 0x00020000u};
    const uint32_t output_byte_stride = static_cast<uint32_t>(output_stride);
    output_resource[1] |= (1u << 30) | ((output_byte_stride & 0x3fffu) << 16);
    const int output_local_col = Activation::kGated ? local_col % (kBlockN / 2) : local_col;
    const uint32_t output_lane_offset = static_cast<uint32_t>(row_in_tile) * output_byte_stride +
        static_cast<uint32_t>(output_local_col) * sizeof(uint16_t);
    const uint32_t output_m16_step = 16u * output_byte_stride;
    float weight_scales[8];
    #pragma unroll
    for (int column = 0; column < 8; ++column) {
        weight_scales[column] = scales[kBlockM + local_col + column];
    }
    if constexpr (Activation::kGated) {
    // Cache every scale before any wave overwrites its LDS storage with up.
    float row_scales[kMSubtiles]{};
    #pragma unroll
    for (int subtile = 0; subtile < kMSubtiles; ++subtile) {
        const int local_row = subtile * 16 + row_in_tile;
        if (local_row < valid_rows) row_scales[subtile] = scales[local_row];
    }
    wait_lds();
    block_barrier();
    constexpr int half_tile = kBlockN / 2;
    const int half_col = local_col % half_tile;
    auto* up_tiles = reinterpret_cast<uint16_t*>(shared);
    bf16x8 gate_tiles[kMSubtiles]{};
    #pragma unroll
    for (int subtile = 0; subtile < kMSubtiles; ++subtile) {
        const int local_row = subtile * 16 + row_in_tile;
        if (local_row < valid_rows) {
            const float row_scale = row_scales[subtile];
            bf16x8 result;
            #pragma unroll
            for (int column = 0; column < 4; ++column) {
                result[column * 2] = bf16_bits(
                    accumulators[subtile][0][column] *
                    row_scale * weight_scales[column * 2]);
                result[column * 2 + 1] = bf16_bits(
                    accumulators[subtile][1][column] *
                    row_scale * weight_scales[column * 2 + 1]);
            }
            if (local_col < half_tile) {
                gate_tiles[subtile] = result;
            } else {
                *reinterpret_cast<bf16x8*>(up_tiles + local_row * half_tile + half_col) = result;
            }
        }
    }
    wait_lds();
    block_barrier();
    if (local_col < half_tile) {
        #pragma unroll
        for (int subtile = 0; subtile < kMSubtiles; ++subtile) {
            const int local_row = subtile * 16 + row_in_tile;
            if (local_row < valid_rows) {
                const auto up = *reinterpret_cast<const bf16x8*>(up_tiles + local_row * half_tile + half_col);
                bf16x8 activated;
                #pragma unroll
                for (int column = 0; column < 8; ++column) {
                    activated[column] = bf16_bits(Activation::apply(from_bf16_bits(gate_tiles[subtile][column]), from_bf16_bits(up[column]), params.activation));
                }
                if (output_buffer_fits) {
                    const uint32x4 packed_output = __builtin_bit_cast(uint32x4, activated);
                    const uint32_t output_tile_offset = static_cast<uint32_t>(subtile) * output_m16_step;
                    asm volatile("buffer_store_dwordx4 %0,%1,%2,%3 offen offset:0\n"
                        :: "v"(packed_output), "v"(output_lane_offset), "s"(output_resource),
                           "s"(output_tile_offset) : "memory");
                } else {
                    *reinterpret_cast<bf16x8*>(output_tile + static_cast<int64_t>(local_row) * output_n + output_local_col) = activated;
                }
            }
        }
    }
    // The next persistent tile reuses these LDS addresses.
    block_barrier();
    } else {
    #pragma unroll
    for (int subtile = 0; subtile < kMSubtiles; ++subtile) {
        const int local_row = subtile * 16 + row_in_tile;
        if (local_row < valid_rows) {
            const float row_scale = scales[local_row];
            bf16x8 result;
            #pragma unroll
            for (int column = 0; column < 4; ++column) {
                result[column * 2] = bf16_bits(
                    accumulators[subtile][0][column] * row_scale * weight_scales[column * 2]);
                result[column * 2 + 1] = bf16_bits(
                    accumulators[subtile][1][column] * row_scale * weight_scales[column * 2 + 1]);
            }
            if constexpr (!Activation::kIdentity) {
                #pragma unroll
                for (int c=0;c<8;++c) result[c]=bf16_bits(Activation::apply(from_bf16_bits(result[c]),0.0f,params.activation));
            }
            if (output_buffer_fits) {
                const uint32x4 packed_output = __builtin_bit_cast(uint32x4, result);
                const uint32_t output_tile_offset = static_cast<uint32_t>(subtile) * output_m16_step;
                asm volatile("buffer_store_dwordx4 %0,%1,%2,%3 offen offset:0\n"
                    :: "v"(packed_output), "v"(output_lane_offset), "s"(output_resource),
                       "s"(output_tile_offset) : "memory");
            } else {
                *reinterpret_cast<bf16x8*>(output_tile + static_cast<int64_t>(local_row) * output_n + output_local_col) = result;
            }
        }
    }

    }

}

template <typename Activation>
__device__ __forceinline__ void process_tile(
    const Params& params, int8_t* shared, int expert, int valid_m,
    int row_base, int col_base, int wave_id, int lane_id) {
    // Dispatch once per tile, keeping M16 bounds out of the K loop.
    switch ((min(kBlockM, valid_m - row_base) + 15) / 16) {
    case 1:
        consumer_body<Activation, 1>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    case 2:
        consumer_body<Activation, 2>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    case 3:
        consumer_body<Activation, 3>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    case 4:
        consumer_body<Activation, 4>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    case 5:
        consumer_body<Activation, 5>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    case 6:
        consumer_body<Activation, 6>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    case 7:
        consumer_body<Activation, 7>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    case 8:
        consumer_body<Activation, 8>(params, shared, expert, row_base, col_base, valid_m, wave_id, lane_id);
        break;
    }
    block_barrier();
}

template <typename Activation>
__global__ __launch_bounds__(kThreads, 1)
void w4a8_int8_actop_masked_bm128_bn256_expert_group(Params params) {
    extern __shared__ int8_t shared[];
    const int wave_id = __builtin_hcu_readfirstlane(threadIdx.x / kWaveSize);
    const int lane_id = threadIdx.x & (kWaveSize - 1);
    int task_id = blockIdx.x;
    int expert_task_begin = 0;
    const int n_tiles = static_cast<uint32_t>(params.size_n) / kBlockN;
    for (int expert = 0; expert < params.experts; ++expert) {
        int valid_m = __builtin_hcu_readfirstlane(params.masked_m[expert]);
        valid_m = max(0, min(valid_m, params.size_m));
        const int m_tiles = valid_m / kBlockM + (valid_m % kBlockM != 0);
        const int expert_task_end = expert_task_begin + m_tiles * n_tiles;
        while (task_id >= expert_task_begin && task_id < expert_task_end) {
            const int local_task = task_id - expert_task_begin;
            const int local_m_tile = local_task / n_tiles;
            const int row_base = local_m_tile * kBlockM;
            const int col_base = (local_task % n_tiles) * kBlockN;
            process_tile<Activation>(params, shared, expert, valid_m,
                         row_base, col_base, wave_id, lane_id);
            if (params.enable_overlap) {
                wait_global();
                block_barrier();
                if (threadIdx.x == 0) {
                    // One notification per N tile after the M128 result is visible.
                    atomicAdd(params.signal + expert * params.signal_batches_per_expert +
                              local_m_tile, 1);
                }
            }
            task_id += gridDim.x;
        }
        expert_task_begin = expert_task_end;
    }
}

template <typename Activation>
void launch(torch::Tensor inputs, torch::Tensor packed_b,
            torch::Tensor a_scale, torch::Tensor b_scale,
            torch::Tensor masked_m, bool enable_overlap, torch::Tensor signal, torch::Tensor output, w4actop::Params activation) {
    TORCH_CHECK(inputs.is_cuda(), "inputs must be a HIP tensor");
    const c10::hip::HIPGuardMasqueradingAsCUDA guard(inputs.device());
    for (const auto& tensor : {inputs, packed_b, a_scale, b_scale, masked_m, output}) {
        TORCH_CHECK(tensor.device() == inputs.device(), "all tensors must share inputs device");
        TORCH_CHECK(tensor.is_contiguous(), "all tensors must be contiguous");
    }
    TORCH_CHECK(inputs.scalar_type() == at::kChar &&
                    packed_b.scalar_type() == at::kChar,
                "inputs and packed_b must be int8");
    TORCH_CHECK(a_scale.scalar_type() == at::kFloat &&
                    b_scale.scalar_type() == at::kFloat, "scales must be float32");
    TORCH_CHECK(masked_m.scalar_type() == at::kInt, "masked_m must be int32");
    TORCH_CHECK(output.scalar_type() == at::kBFloat16, "output must be bfloat16");
    TORCH_CHECK(inputs.dim() == 3, "inputs must be [E,M,K]");
    TORCH_CHECK(packed_b.dim() == 3, "packed_b must be HIPC int4 bytes [E,N,K/2]");
    TORCH_CHECK(a_scale.dim() == 2 || (a_scale.dim() == 3 && a_scale.size(-1) == 1), "a_scale must be [E,M] or [E,M,1]");
    TORCH_CHECK(b_scale.dim() == 2 || (b_scale.dim() == 3 && b_scale.size(-1) == 1), "b_scale must be [E,N] or [E,N,1]");
    TORCH_CHECK(output.dim() == 3, "output must be [E,M,N]");
    TORCH_CHECK(masked_m.dim() == 1, "masked_m must be [E]");
    const int64_t experts = inputs.size(0);
    const int64_t size_m = inputs.size(1);
    const int64_t size_k = inputs.size(2);
    const int64_t size_n = output.size(2) * (Activation::kGated ? 2 : 1);
    TORCH_CHECK(size_k > 0, "K must be positive");
    TORCH_CHECK(size_m <= INT_MAX && size_n <= INT_MAX && size_k <= INT_MAX / kBlockM,
                "dimensions exceed kernel indexing limits");
    TORCH_CHECK(size_k % kBlockK == 0 && size_n % kBlockN == 0,
                "K must be divisible by ", kBlockK, " and N by ", kBlockN);
    TORCH_CHECK(size_n * size_k <= INT_MAX, "one packed expert exceeds buffer range");
    TORCH_CHECK(output.size(0) == experts && output.size(1) == size_m, "output shape mismatch");
    TORCH_CHECK(packed_b.size(0) == experts && packed_b.size(1) == size_n &&
                packed_b.size(2) == size_k / 2, "packed_b shape mismatch");
    TORCH_CHECK(a_scale.size(0) == experts && a_scale.size(1) == size_m &&
                    b_scale.size(0) == experts && b_scale.size(1) == size_n &&
                    masked_m.numel() == experts, "scale or mask shape mismatch");
    if (experts == 0 || size_m == 0 || size_n == 0) {
        return;
    }
    int device = 0;
    C10_HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t properties{};
    C10_HIP_CHECK(hipGetDeviceProperties(&properties, device));
    TORCH_CHECK(std::string(properties.gcnArchName).find("gfx938") == 0 ||
                std::string(properties.gcnArchName).find("gfx936") == 0,
                "this cooperative kernel is compiled for gfx936/gfx938");
    int32_t* signal_ptr = nullptr;
    if (enable_overlap) {
        TORCH_CHECK(signal.is_cuda() && signal.device() == inputs.device() &&
                    signal.scalar_type() == at::kInt && signal.is_contiguous(),
                    "signal must be a contiguous device int32 tensor");
        TORCH_CHECK(signal.numel() >= experts * ((size_m + kOverlapBatchM - 1) / kOverlapBatchM),
                    "signal must have at least E * ceil(M/128) elements");
        signal_ptr = signal.data_ptr<int32_t>();
    }
    int blocks_per_cu = 2;
    const char* env = std::getenv("W8A8_MASKED_BLOCKS_PER_CU");
    if (!env) env = std::getenv("W8A8_INT8_MASKED_BM128_BLOCKS_PER_CU");
    if (env) {
        const int parsed = std::atoi(env);
        if (parsed > 0) {
            blocks_per_cu = parsed;
        }
    }
    TORCH_CHECK(blocks_per_cu > 0 &&
                    blocks_per_cu <= INT_MAX / properties.multiProcessorCount,
                "invalid blocks_per_cu");
    const int64_t max_m_tiles = size_m / kBlockM + (size_m % kBlockM != 0);
    const int64_t grid_blocks =
        static_cast<int64_t>(properties.multiProcessorCount) * blocks_per_cu;
    TORCH_CHECK(experts <= (INT_MAX - grid_blocks) / max_m_tiles / (size_n / kBlockN),
                "persistent task count exceeds int32 indexing range");
    Params params{
        static_cast<const int8_t*>(inputs.data_ptr()),
        static_cast<const int8_t*>(packed_b.data_ptr()),
        a_scale.data_ptr<float>(), b_scale.data_ptr<float>(),
        masked_m.data_ptr<int32_t>(),
        reinterpret_cast<uint16_t*>(output.data_ptr()),
        static_cast<int>(experts), static_cast<int>(size_m), static_cast<int>(size_k), static_cast<int>(size_n), signal_ptr,
        static_cast<int>((size_m + kOverlapBatchM - 1) / kOverlapBatchM), enable_overlap, activation};
    const dim3 grid(grid_blocks);
    const dim3 block(kThreads);
    const hipStream_t stream = at::cuda::getCurrentHIPStream();
    hipLaunchKernelGGL((w4a8_int8_actop_masked_bm128_bn256_expert_group<Activation>),
                       grid, block, kSharedBytes, stream, params);
    C10_HIP_CHECK(hipGetLastError());
}

}  // namespace gfx936_gfx938_shared::w4a8_act_fused_bm128
