// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT
#include "paged_mqa_logits/paged_sparse_mqa_impl.hpp"
#include "paged_mqa_logits/paged_mqa_logits_fp4_impl.hpp"
#include <climits>

namespace deepgemm {
// gfx936's normal MXFP4 values embed exactly in FP16. Reuse the established
// dense permute conversion; all wider scales retain the BF16 raw fallback.
struct SparseMqaFp16 : SparseMqaBf16 {
    using Fragment = PagedFp4Fp16::Fragment;
    __device__ static bool normal(unsigned sf) { return PagedFp4Fp16::normal(sf); }

    template <bool FP4>
    __device__ static Fragment convert(SparseMqaUint4 lo, SparseMqaUint4, int step, unsigned sf, int) {
        static_assert(FP4, "FP16 normal conversion applies to MXFP4 only");
        const int group = (threadIdx.x & 63) >> 4;
        return PagedFp4Fp16::convert(lo, step, (sf >> (8 * group)) & 255);
    }

    __device__ static SparseMqaFloat4 mma(Fragment k, Fragment q, SparseMqaFloat4 c) {
        return PagedFp4Fp16::mma(k, q, c);
    }
};

// For at most one wave of rows and one half-wave of candidates, registers
// hold the first sorted row. The other three waves have no matching items;
// the CTA is still launched with the same fixed 256 threads.
__global__ void meta_small(PagedSparseMqaMapping m, int64_t* plan) {
    const int row = blockIdx.x, tid = threadIdx.x;
    if (tid >= 64) {
        return;
    }
    const int lane = tid;
    int begin = row;
    if (m.indices) {
        const int previous = row - 1 - lane;
        const int id = m.indices[int64_t(row) * m.indices_stride];
        const uint64_t different = __ballot(previous < 0 || m.indices[int64_t(previous) * m.indices_stride] != id);
        begin = row - (__ffsll(static_cast<unsigned long long>(different)) - 1);
    }
    const int count = (row - begin) % 2 ? 0 : (m.indices && row + 1 < m.rows &&
        m.indices[int64_t(row) * m.indices_stride] == m.indices[int64_t(row + 1) * m.indices_stride] ? 2 : 1);
    auto* extra = plan + sparse_mqa_span_offset(m);
    const int first_count = sparse_mqa_live_tokens(m, row) / m.block;
    const int second_count = count == 2 ? sparse_mqa_live_tokens(m, row + 1) / m.block : 0;
    if (!lane) {
        plan[4 + row] = first_count * m.block;
        extra[row] = begin;
        extra[m.rows + row] = count;
        extra[2 * m.rows + row] = 0;
    }
    if (!row) {
        const bool start = lane < m.rows && (!m.indices || !lane ||
            m.indices[int64_t(lane) * m.indices_stride] != m.indices[int64_t(lane - 1) * m.indices_stride]);
        const int requests = __popcll(__ballot(start));
        if (!lane) {
            plan[0] = m.rows;
            plan[1] = 16;
            plan[2] = requests;
            plan[3] = 5;
        }
    }
    if (!count) {
        return;
    }
    auto* physical = extra + 3 * m.rows + int64_t(row) * m.capacity;
    auto* refs = physical + int64_t(m.rows) * m.capacity;
    const int key = lane < first_count ? m.candidates[int64_t(row) * m.candidate_stride + lane] : INT_MAX;
    const int64_t address = lane < first_count ? sparse_mqa_physical_block(m, row, lane) : 0;
    if (lane < first_count) {
        physical[lane] = address;
        refs[lane] = (uint64_t(UINT32_MAX) << 32) | unsigned(lane);
    }
    __syncwarp();
    const int other_key = lane < second_count ?
        m.candidates[int64_t(row + 1) * m.candidate_stride + lane] : INT_MAX;
    int lo = 0, hi = first_count;
    // All lanes execute every shuffle, including source lanes that do not
    // represent a second-row item. Six iterations cover first_count <= 32.
#pragma unroll
    for (int step = 0; step < 6; ++step) {
        const int mid = lo < hi ? (lo + hi) / 2 : 0;
        const int middle_key = __shfl(key, mid, 64);
        if (lo < hi) {
            if (middle_key < other_key) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
    }
    const int64_t other_address = lane < second_count ? sparse_mqa_physical_block(m, row + 1, lane) : 0;
    const uint64_t matched_address = uint64_t(__shfl(unsigned(address), lo, 64)) |
        (uint64_t(__shfl(unsigned(uint64_t(address) >> 32), lo, 64)) << 32);
    const int matched_key = __shfl(key, lo, 64);
    const bool shared = lane < second_count && lo < first_count && matched_key == other_key &&
        matched_address == uint64_t(other_address);
    if (shared) {
        refs[lo] = (uint64_t(unsigned(lane)) << 32) | unsigned(lo);
    }
    const bool unique = lane < second_count && !shared;
    const uint64_t selected = __ballot(unique);
    const int append = first_count + __popcll(selected);
    if (unique) {
        const int slot = first_count + __popcll(selected & ((uint64_t(1) << lane) - 1));
        physical[slot] = other_address;
        refs[slot] = (uint64_t(unsigned(lane)) << 32) | UINT32_MAX;
    }
    if (!lane) {
        extra[2 * m.rows + row] = append;
    }
    const int tiles = (append * m.block + 63) / 64;
    if (lane < count) {
        const int first = min(lane * 16, tiles), last = min(first + 16, tiles);
        plan[4 + m.rows + row + lane] = uint64_t(unsigned(row)) | (uint64_t(first) << 32) | (uint64_t(last) << 48);
    }
}

// For more than 1024 rows, scan request starts before building each span union.
__global__ void meta_request_starts(PagedSparseMqaMapping m, int64_t* plan) {
    auto* header = plan;
    auto* extra = plan + sparse_mqa_span_offset(m);
    __shared__ int last[4], carry, requests;
    __shared__ int counts[4];
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    if (!tid) {
        carry = 0;
        requests = 0;
    }
    __syncthreads();
    for (int base = 0; base < m.rows; base += 256) {
        const int row = base + tid;
        const bool start = row < m.rows && (!m.indices || !row ||
            m.indices[int64_t(row) * m.indices_stride] != m.indices[int64_t(row - 1) * m.indices_stride]);
        int begin = start ? row : carry;
#pragma unroll
        for (int delta = 1; delta < 64; delta <<= 1) {
            const int other = __shfl_up(begin, delta, 64);
            if (lane >= delta) {
                begin = max(begin, other);
            }
        }
        if (lane == 63) {
            last[wave] = begin;
        }
        const int count = __popcll(__ballot(start));
        if (!lane) {
            counts[wave] = count;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wave) {
                begin = max(begin, last[w]);
            }
        }
        if (row < m.rows) {
            extra[row] = begin;
            const bool span = (row - begin) % 2 == 0;
            extra[m.rows + row] = span ? (m.indices && row + 1 < m.rows &&
                m.indices[int64_t(row) * m.indices_stride] == m.indices[int64_t(row + 1) * m.indices_stride] ? 2 : 1) : 0;
            extra[2 * m.rows + row] = 0;
            header[4 + row] = sparse_mqa_live_tokens(m, row);
        }
        __syncthreads();
        if (!tid) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                carry = max(carry, last[w]);
                requests += counts[w];
            }
        }
        __syncthreads();
    }
    if (!tid) {
        header[0] = int64_t(m.rows) * ((m.capacity * m.block + 1023) / 1024);
        header[1] = 16;
        header[2] = requests;
        header[3] = 5;
    }
}

// Merge physical blocks and retain the original slots. For at most 1024 rows, also find request starts.
template <bool Fused>
__global__ void meta_union(PagedSparseMqaMapping m, int64_t* plan) {
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    auto* header = plan;
    auto* extra = plan + sparse_mqa_span_offset(m);
    int count;
    if constexpr (Fused) {
        __shared__ int run_begin, request_counts[4];
        if (!wave) {
            int begin = row;
            if (m.indices) {
                const int id = m.indices[int64_t(row) * m.indices_stride];
                for (int base = row - 1; ; base -= 64) {
                    const int previous = base - lane;
                    const uint64_t different = __ballot(previous < 0 || m.indices[int64_t(previous) * m.indices_stride] != id);
                    if (different) {
                        begin = base - (__ffsll(static_cast<unsigned long long>(different)) - 1) + 1;
                        break;
                    }
                }
            }
            if (!lane) {
                run_begin = begin;
            }
        }
        if (!row) {
            int requests = 0;
            for (int base = 0; base < m.rows; base += 256) {
                const int index = base + tid;
                requests += __popcll(__ballot(index < m.rows && (!m.indices || !index ||
                    m.indices[int64_t(index) * m.indices_stride] != m.indices[int64_t(index - 1) * m.indices_stride])));
            }
            if (!lane) {
                request_counts[wave] = requests;
            }
        }
        __syncthreads();
        count = (row - run_begin) % 2 ? 0 : (m.indices && row + 1 < m.rows &&
            m.indices[int64_t(row) * m.indices_stride] == m.indices[int64_t(row + 1) * m.indices_stride] ? 2 : 1);
        if (!tid) {
            header[4 + row] = sparse_mqa_live_tokens(m, row);
            extra[row] = run_begin;
            extra[m.rows + row] = count;
            extra[2 * m.rows + row] = 0;
            if (!row) {
                header[0] = int64_t(m.rows) * ((m.capacity * m.block + 1023) / 1024);
                header[1] = 16;
                header[2] = request_counts[0] + request_counts[1] + request_counts[2] + request_counts[3];
                header[3] = 5;
            }
        }
    } else {
        count = extra[m.rows + row];
    }
    if (!count) {
        return;
    }
    // The fused producer has no grid barrier; obtain the other row's length
    // from its live input rather than another CTA's output.
    const int first_count = sparse_mqa_live_tokens(m, row) / m.block;
    const int second_count = count == 2 ? sparse_mqa_live_tokens(m, row + 1) / m.block : 0;
    auto* physical = extra + 3 * m.rows + int64_t(row) * m.capacity;
    auto* refs = physical + int64_t(m.rows) * m.capacity;
    // Cache the sorted search keys in LDS. Physical addresses are materialized
    // only in the union; no unused per-query physical map is written.
    extern __shared__ int first_keys[];
    for (int slot = tid; slot < first_count; slot += 256) {
        first_keys[slot] = m.candidates[int64_t(row) * m.candidate_stride + slot];
        physical[slot] = sparse_mqa_physical_block(m, row, slot);
        refs[slot] = (uint64_t(UINT32_MAX) << 32) | unsigned(slot);
    }
    __shared__ int append, totals[4];
    if (!tid) {
        append = first_count;
    }
    __syncthreads();
    // Each second-row item searches the sorted first row. Equal logical IDs
    // only merge when their actual row-table physical addresses also match.
    for (int base = 0; base < second_count; base += 256) {
        const int slot = base + tid;
        bool unique = false;
        int64_t address = -1;
        if (slot < second_count) {
            const int key = m.candidates[int64_t(row + 1) * m.candidate_stride + slot];
            int lo = 0, hi = first_count;
            while (lo < hi) {
                const int mid = (lo + hi) / 2;
                if (first_keys[mid] < key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            address = sparse_mqa_physical_block(m, row + 1, slot);
            const bool shared = lo < first_count &&
                first_keys[lo] == key && physical[lo] == address;
            if (shared) {
                refs[lo] = (uint64_t(unsigned(slot)) << 32) | unsigned(lo);
            } else {
                unique = true;
            }
        }
        int prefix = unique;
#pragma unroll
        for (int delta = 1; delta < 64; delta <<= 1) {
            const int other = __shfl_up(prefix, delta, 64);
            if (lane >= delta) {
                prefix += other;
            }
        }
        if (lane == 63) {
            totals[wave] = prefix;
        }
        __syncthreads();
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wave) {
                prefix += totals[w];
            }
        }
        if (unique) {
            physical[append + prefix - 1] = address;
            refs[append + prefix - 1] = (uint64_t(unsigned(slot)) << 32) | UINT32_MAX;
        }
        __syncthreads();
        if (!tid) {
            append += totals[0] + totals[1] + totals[2] + totals[3];
        }
        __syncthreads();
    }
    if (!tid) {
        extra[2 * m.rows + row] = append;
    }
    // For longer spans the compaction kernel builds the entire queue.
    if (m.capacity * m.block <= 1024 && tid < count) {
        const int tiles = (append * m.block + 63) / 64;
        const int first = min(tid * 16, tiles), last = min(first + 16, tiles);
        header[4 + m.rows + int64_t(row) + tid] =
            uint64_t(unsigned(row)) | (uint64_t(first) << 32) | (uint64_t(last) << 48);
    }
}

// When M*B exceeds 1024, compact each span's nonempty tile ranges in place.
// R*ceil(M*B/1024) bounds the queue without extra metadata storage.
__global__ void meta_compact(PagedSparseMqaMapping m, int64_t* plan) {
    const int tid = threadIdx.x, lane = tid & 63, wave = tid >> 6;
    const auto* extra = plan + sparse_mqa_span_offset(m);
    auto* tasks = plan + 4 + m.rows;
    __shared__ uint64_t totals[4], carry;
    if (!tid) {
        carry = 0;
    }
    __syncthreads();
    for (int base = 0; base < m.rows; base += 256) {
        const int row = base + tid;
        const int tokens = row < m.rows ? int(extra[2 * m.rows + row]) * m.block : 0;
        const int tiles = (tokens + 63) / 64, count = (tiles + 15) / 16;
        uint64_t prefix = count;
#pragma unroll
        for (int delta = 1; delta < 64; delta <<= 1) {
            const uint64_t other = __shfl_up(prefix, delta, 64);
            if (lane >= delta) {
                prefix += other;
            }
        }
        if (lane == 63) {
            totals[wave] = prefix;
        }
        __syncthreads();
        uint64_t start = carry + prefix - count;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < wave) {
                start += totals[w];
            }
        }
        for (int chunk = 0; chunk < count; ++chunk) {
            const int first = chunk * 16, last = min(first + 16, tiles);
            tasks[start + chunk] = uint64_t(unsigned(row)) | (uint64_t(first) << 32) | (uint64_t(last) << 48);
        }
        __syncthreads();
        if (!tid) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                carry += totals[w];
            }
        }
        __syncthreads();
    }
    if (!tid) {
        plan[0] = carry;
    }
}

void launch_paged_sparse_mqa_metadata(const PagedSparseMqaMapping& m, int64_t* plan, hipStream_t stream) {
    // Bounded scans fuse the common small-row plan into one launch. Large
    // batches retain the linear scan, including arbitrarily long requests.
    if (m.rows <= 64 && m.capacity <= 32) {
        meta_small<<<m.rows, 256, 0, stream>>>(m, plan);
        return;
    }
    if (m.rows <= 1024) {
        meta_union<true><<<m.rows, 256, m.capacity * sizeof(int), stream>>>(m, plan);
    } else {
        meta_request_starts<<<1, 256, 0, stream>>>(m, plan);
        meta_union<false><<<m.rows, 256, m.capacity * sizeof(int), stream>>>(m, plan);
    }
    if (m.capacity * m.block > 1024) {
        meta_compact<<<1, 256, 0, stream>>>(m, plan);
    }
}

void launch_paged_sparse_mqa_b16(PagedSparseMqaAddressArgs args, bool fp4, int device, hipStream_t stream) {
    if (fp4) {
        if (args.base.heads <= 16) {
            launch_sparse_mqa<SparseMqaFp16, true, 1>(args, device, stream);
        } else {
            launch_sparse_mqa<SparseMqaFp16, true, 2>(args, device, stream);
        }
    } else {
        if (args.base.heads <= 16) {
            launch_sparse_mqa<SparseMqaBf16, false, 1>(args, device, stream);
        } else {
            launch_sparse_mqa<SparseMqaBf16, false, 2>(args, device, stream);
        }
    }
}
} // namespace deepgemm
