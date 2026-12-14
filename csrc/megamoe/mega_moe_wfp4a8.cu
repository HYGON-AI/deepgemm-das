// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: MIT

// Host launch and Python bindings for WFP4A8 MegaMoE.

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx938__)
#error "WFP4A8 MegaMoE requires the gfx938 device target"
#endif

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

#include <torch/python.h>
#include <ATen/cuda/CUDAContext.h>
#include <hip/hip_runtime.h>

#include "kernels/wfp4a8/mega_moe_kernel_wfp4a8_bm64.cuh"
#include "kernels/wfp4a8/mega_moe_preprocess_fp8.cuh"

namespace deep_gemm::mega::wfp4a8 {

#ifndef DG_W4A8_WATCHDOG
#define DG_W4A8_WATCHDOG 1
#endif
static constexpr bool kWfp4a8Watchdog = DG_W4A8_WATCHDOG != 0;

// Grid and dispatch are runtime launch parameters. Scratch is sized for
// the largest supported grid; occupancy is checked for the selected kernel.
static constexpr int kWfp4a8CtasPerCu = 3;
static constexpr int kWfp4a8MaxNumSMs = kW4A8Bm64L2TileCtas;
static constexpr int kWfp4a8L2PreemptTail = 48;
// KA-W4A8-L1-PREPULL: E (pre-pull segment boundary) and P (pull-group CTA
// count) are runtime kernel arguments, so no compile-time value or instance
// whitelist lives here. See wfp4a8_prepull_from_env().

static void require_wfp4a8_gfx938() {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const std::string_view arch = props ? props->gcnArchName : "";
    TORCH_CHECK(arch.substr(0, arch.find(':')) == "gfx938",
                "WFP4A8 MegaMoE requires gfx938, got ", arch);
}

static int wfp4a8_env_int(const char* name, int def) {
    if (const char* env = std::getenv(name)) {
        if (env[0] != '\0') return std::atoi(env);
    }
    return def;
}

// Cached control is the BM64 default. The legacy live CPU watchdog
// directly dereferences IPC state, so retain its IPC mode while sampling.
static bool wfp4a8_cached_control_enabled() {
    const char* sampler=std::getenv("DG_HANG_WATCHDOG_S");
    if (sampler && std::atof(sampler)>0.0) return false;
    return wfp4a8_env_int("W4A8_LOCAL_CONTROL_CACHED",1)!=0;
}

static int wfp4a8_num_dispatch_sms(int default_dispatch_ctas = 48) {
    return wfp4a8_env_int("W4A8_NDISP", default_dispatch_ctas);
}

// Default to three CTAs per CU; W4A8_GRID permits a runtime grid sweep.
struct Wfp4a8GridPlan {
    int grid;
    int num_cus;
    int ctas_per_cu;
};

static Wfp4a8GridPlan wfp4a8_grid_plan(int default_ctas_per_cu = kWfp4a8CtasPerCu) {
    const auto* props = at::cuda::getCurrentDeviceProperties();
    TORCH_CHECK(props != nullptr, "WFP4A8: device properties unavailable");
    const int num_cus = static_cast<int>(props->multiProcessorCount);
    TORCH_CHECK(num_cus > 0, "WFP4A8: invalid device CU count");
    const int grid = wfp4a8_env_int("W4A8_GRID", num_cus * default_ctas_per_cu);
    TORCH_CHECK(grid > 0 && grid <= kWfp4a8MaxNumSMs,
                "W4A8_GRID must be in [1, ", kWfp4a8MaxNumSMs,
                "] to fit the per-CTA scratch, got ", grid);
    return {grid, num_cus, (grid + num_cus - 1) / num_cus};
}

// Returns (E, P). Both zero = legacy full pull. E/P are runtime kernel args,
// so any valid value is accepted and no template instance is needed. The
// shape/grid dependent upper bounds are checked in wfp4a8_mega_moe_launch().
static void wfp4a8_prepull_from_env(int* out_e, int* out_p, int num_tokens,
                                  int grid, int experts_per_rank,
                                  bool shape_v41, int num_ranks,
                                  int l1_ngroup, bool packed_ep4_prefill,
                                  bool bf8_ep8_prefill) {
    const char* e_env = std::getenv("W4A8_L1_PREPULL_EXPERTS");
    const char* p_env = std::getenv("W4A8_L1_PULL_SMS");
    const bool e_set = (e_env != nullptr && e_env[0] != '\0');
    const bool p_set = (p_env != nullptr && p_env[0] != '\0');
    int e = 0, p = 0;
    if (e_set || p_set) {
        e = e_set ? wfp4a8_env_int("W4A8_L1_PREPULL_EXPERTS", 0) : 0;
        p = p_set ? wfp4a8_env_int("W4A8_L1_PULL_SMS", 0) : 0;
    } else if (bf8_ep8_prefill) {
        // EP8 BF8 with 8 waves, grid128 and 24 dispatch CTAs.
        switch (num_tokens) {
            case 256:
                e = 4;
                p = 6;
                break;
            case 512:
            case 1024:
                e = 2;
                p = 14;
                break;
            case 2048:
                e = 2;
                p = 18;
                break;
            case 4096:
                e = 3;
                p = 18;
                break;
            case 8192:
                e = 2;
                p = 22;
                break;
            default:
                break;
        }
    } else if (packed_ep4_prefill) {
        // Keep L1 and the remaining token transfer overlapped at each EP4 size.
        e = 2;
        p = num_tokens == 512 ? 20 : (num_tokens == 1024 ? 28 : 32);
    } else if (shape_v41 && num_ranks == 8 && experts_per_rank == 48 &&
               l1_ngroup == 3 && grid == 240 && num_tokens >= 1024 &&
               wfp4a8_cached_control_enabled()) {
        // Measured cached-control NG3 prefill policy: two fixed buckets.
        // Explicit E/P (including 0/0) above always takes precedence.
        e = num_tokens >= 4096 ? 8 : 16;
        p = num_tokens >= 4096 ? 16 : 24;
    } else if (!shape_v41 && num_tokens >= 256) {
        // Heuristic default (no env vars). Every CTA pulls the first E experts,
        // then P CTAs keep pulling while the rest go straight to L1 GEMM, which
        // is what creates the pull/L1 overlap.
        // The split width is token dependent (16 rank, 192-CTA grid, random
        // routing, 12-config sweep at 512/1024 plus the earlier 512..8192 sweep):
        //   <= 1024 tokens: P = grid/12 = 16 (512: 3.90 vs 4.43 ms for P=32,
        //                   1024: 5.17 vs 5.34; both NG1)
        //   >= 2048 tokens: P = grid/6  = 32 (2048: 7.65 vs 8.47 ms for P=16)
        // E=2 wins or ties everywhere, so it stays constant.
        e = std::min(2, experts_per_rank);
        const int p_div = (num_tokens <= 1024) ? 12 : 6;
        p = std::max(8, std::min(48, grid / p_div));
        p = std::min(p, grid - 1);
    }
    TORCH_CHECK(e >= 0 && p >= 0,
                "W4A8_L1_PREPULL_EXPERTS and W4A8_L1_PULL_SMS must be >= 0, "
                "got E=", e, " P=", p);
    TORCH_CHECK((e == 0) == (p == 0),
                "W4A8_L1_PREPULL_EXPERTS and W4A8_L1_PULL_SMS must both be 0 "
                "or both be > 0, got E=", e, " P=", p);
    *out_e = e;
    *out_p = p;
}

// ============================================================================
// Runtime debug level — set from DG_DBUG_LEVEL env var (WFP4A8 tree only)
// ============================================================================
#if DG_MEGAMOE_DBUG
static void init_dbug_level_from_env() {
    const char* env = std::getenv("DG_DBUG_LEVEL");
    dg_dbug_level_wfp4a8 = env ? static_cast<int>(std::atoi(env)) : 2;
    printf("[HOST] WFP4A8 DG_DBUG_LEVEL=%d\n", dg_dbug_level_wfp4a8);
    fflush(stdout);
}
#else
static void init_dbug_level_from_env() {}
#endif

// Keep the IPC header and the eleven Python slice positions compatible.
static std::tuple<int64_t, int64_t, pybind11::object>
get_symm_buffer_size_for_wfp4a8_mega_moe(
    int num_ranks, int num_experts,
    int num_max_tokens_per_rank, int num_topk,
    int hidden, int intermediate_hidden) {
    TORCH_CHECK(num_experts % num_ranks == 0, "num_experts must be divisible by num_ranks");
    const bool shape_v41 = (hidden == 5120 && intermediate_hidden == 2304);
    const bool shape_v42 = (hidden == 6144 && intermediate_hidden == 2048);
    TORCH_CHECK(shape_v41 || shape_v42,
                "WFP4A8 supports (H=5120, IH=2304) and (H=6144, IH=2048), got hidden=",
                hidden, " intermediate_hidden=", intermediate_hidden);
    // Fail at buffer-allocation time (model load) rather than on the first
    // forward if this device's grid has no instantiation.
    (void)wfp4a8_grid_plan();

    const auto ipc_bytes = get_total_ipc_buffer_bytes(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden);
    const auto local_bytes = get_local_buffer_total_bytes(
        num_ranks, num_experts, num_max_tokens_per_rank, num_topk,
        hidden, intermediate_hidden);

    auto slice_fn = pybind11::cpp_function([=](const torch::Tensor& ipc_buffer,
                                               const torch::Tensor& local_buffer) {
        auto* ipc_base = static_cast<uint8_t*>(ipc_buffer.data_ptr());
        auto* local_base = static_cast<uint8_t*>(local_buffer.data_ptr());
        uint8_t* workspace_base = get_workspace_base(ipc_base, num_ranks);
        auto slices = slice_sym_buffers(workspace_base, local_base, num_ranks, num_experts,
                                        num_max_tokens_per_rank, num_topk,
                                        hidden, intermediate_hidden);

        auto device = ipc_buffer.device();
        auto i8_opts = torch::TensorOptions().dtype(torch::kInt8).device(device);
        auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
        auto i64_opts = torch::TensorOptions().dtype(torch::kInt64).device(device);
        auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        auto x = torch::from_blob(slices.input_token_buffer.base,
                                  {num_max_tokens_per_rank, hidden}, i8_opts);
        auto x_sf = torch::from_blob(slices.input_sf_buffer.base,
                                     {num_max_tokens_per_rank}, f32_opts);
        auto topk_idx = torch::from_blob(slices.input_topk_idx_buffer.base,
                                         {num_max_tokens_per_rank, num_topk}, i64_opts);
        auto topk_weights = torch::from_blob(slices.input_topk_weights_buffer.base,
                                             {num_max_tokens_per_rank, num_topk}, f32_opts);

        const uint32_t num_max_pool_tokens = get_num_max_pool_tokens(
            num_ranks, num_max_tokens_per_rank, num_topk, num_experts / num_ranks);

        auto l1_acts = torch::from_blob(slices.l1_token_buffer.base,
                                        {static_cast<int64_t>(num_max_pool_tokens), hidden}, i8_opts);
        auto l1_acts_sf = torch::from_blob(slices.l1_sf_buffer.base,
                                           {static_cast<int64_t>(num_max_pool_tokens)}, f32_opts);
        auto l2_acts = torch::from_blob(slices.l2_token_buffer.base,
                                        {static_cast<int64_t>(num_max_pool_tokens),
                                         intermediate_hidden}, i8_opts);
        // WFP4A8 的 L2 A scale 是每行 IH/256 个（g768 时 IH/768 个），但按
        // 每 token IH/128 个 f32 预留（与 W8A8 同尺寸），首尾一致、够用。
        const int64_t l2_sf_cols = static_cast<int64_t>(intermediate_hidden / 128);
        auto l2_acts_sf = torch::from_blob(slices.l2_sf_buffer.base,
                                           {static_cast<int64_t>(num_max_pool_tokens),
                                            l2_sf_cols}, f32_opts);
        auto l1_topk_weights = torch::from_blob(slices.l1_topk_weights_buffer.base,
                                                {static_cast<int64_t>(num_max_pool_tokens)}, f32_opts);
        auto l1_output = torch::from_blob(slices.l1_output_buffer.base,
                                          {static_cast<int64_t>(num_max_pool_tokens),
                                           2 * intermediate_hidden}, bf16_opts);
        auto l2_output = torch::from_blob(slices.l2_output_buffer.base,
                                          {static_cast<int64_t>(num_max_pool_tokens), hidden},
                                          bf16_opts);

        // 前 8 片与 W8A8 的 get_symm_buffer_size_for_mega_moe 同序，方便
        // SymmBuffer 用同一段解包代码；WFP4A8 的三片追加在尾部。
        return pybind11::make_tuple(x, x_sf, topk_idx, topk_weights,
                                    l1_acts, l1_acts_sf, l2_acts, l2_acts_sf,
                                    l1_topk_weights, l1_output, l2_output);
    });

    return {static_cast<int64_t>(ipc_bytes), static_cast<int64_t>(local_bytes), slice_fn};
}

static void mega_moe_preprocess_fp8_launch(
    torch::Tensor x_bf16,
    torch::Tensor topk_idx,
    torch::Tensor topk_weights,
    torch::Tensor out_fp8,
    torch::Tensor out_scale,
    torch::Tensor out_topk_idx,
    torch::Tensor out_topk_weights,
    int64_t rows) {
    require_wfp4a8_gfx938();
    TORCH_CHECK(x_bf16.dim() == 2, "x_bf16 must be 2D");
    const int hidden = static_cast<int>(x_bf16.size(1));
    const int topk = static_cast<int>(topk_idx.size(1));
    const int n_rows = static_cast<int>(rows);
    TORCH_CHECK(hidden % 8 == 0,
                "WFP4A8 preprocess reads 8 bf16 per thread-step; hidden=", hidden);
    TORCH_CHECK(topk <= 256,
                "WFP4A8 preprocess stages topk on the first topk threads; topk=", topk);

    const bool topk_idx_i64 = (topk_idx.scalar_type() == torch::kInt64);
    const bool topk_weights_bf16 = (topk_weights.scalar_type() == torch::kBFloat16);

    launch_mega_moe_preprocess_fp8(
        x_bf16.data_ptr(),
        topk_idx.data_ptr(),
        topk_weights.data_ptr(),
        out_fp8.data_ptr(),
        out_scale.data_ptr<float>(),
        out_topk_idx.data_ptr<int64_t>(),
        out_topk_weights.data_ptr<float>(),
        n_rows, hidden, topk,
        topk_idx_i64, topk_weights_bf16);
    {
        const hipError_t err = hipGetLastError();
        TORCH_CHECK(err == hipSuccess, "WFP4A8 preprocess launch failed: ",
                    hipGetErrorString(err));
    }
}

static void wfp4a8_mega_moe_launch(
    const torch::Tensor& y,
    const torch::Tensor& l1_weights,
    const torch::Tensor& l2_weights,
    const torch::Tensor& l1_weights_sf,
    const torch::Tensor& l2_weights_sf,
    const torch::Tensor& sym_buffer,
    const torch::Tensor& local_buffer,
    const std::vector<int64_t>& sym_buffer_ptrs,
    const std::vector<int64_t>& signal_ptrs,
    int rank_idx,
    int num_max_tokens_per_rank,
    int num_experts,
    int num_topk,
    float activation_clamp,
    bool fast_math) {
    require_wfp4a8_gfx938();
    init_dbug_level_from_env();
    TORCH_CHECK(y.is_cuda() && l1_weights.is_cuda() && l2_weights.is_cuda(),
                "Tensors must be CUDA");
    TORCH_CHECK(y.scalar_type() == torch::kBFloat16, "y must be BF16");
    TORCH_CHECK(activation_clamp >= 0.0f, "activation_clamp must be >= 0");
    TORCH_CHECK(l1_weights.scalar_type() == torch::kInt8 ||
                l1_weights.scalar_type() == torch::kUInt8,
                "l1_weights must be INT8/UINT8 packed FP4");
    TORCH_CHECK(l2_weights.scalar_type() == torch::kInt8 ||
                l2_weights.scalar_type() == torch::kUInt8,
                "l2_weights must be INT8/UINT8 packed FP4");
    TORCH_CHECK(l1_weights_sf.is_cuda() && l2_weights_sf.is_cuda(),
                "weight scales must be CUDA tensors");
    TORCH_CHECK(l1_weights_sf.scalar_type() == torch::kFloat32, "l1_weights_sf must be FP32");
    TORCH_CHECK(l2_weights_sf.scalar_type() == torch::kFloat32, "l2_weights_sf must be FP32");

    const int num_tokens = static_cast<int>(y.size(0));
    const int hidden = static_cast<int>(y.size(1));
    const int num_ranks = static_cast<int>(sym_buffer_ptrs.size());
    TORCH_CHECK(num_experts % num_ranks == 0, "num_experts must be divisible by num_ranks");
    const int num_experts_per_rank = num_experts / num_ranks;
    TORCH_CHECK(num_tokens <= num_max_tokens_per_rank,
                "num_tokens=", num_tokens, " exceeds num_max_tokens_per_rank=",
                num_max_tokens_per_rank);

    const auto l1_sizes = l1_weights.sizes();
    const auto l2_sizes = l2_weights.sizes();
    auto bf8_packed = [](const torch::Tensor& weight) {
        const auto dim = weight.dim();
        if (dim == 3 || dim == 6)
            return false;
        TORCH_CHECK(dim == 5 || dim == 8,
                    "WFP4A8 weights require HIPC or BF8 Packed8. Repack weights from the original FP4 codes.");
        TORCH_CHECK(weight.size(-1) == 1 && weight.size(-2) == 1 && weight.is_contiguous(),
                    "BF8 Packed8 requires a contiguous tensor with two trailing singleton dimensions");
        if (dim == 8) {
            TORCH_CHECK(weight.size(3) == 4 && weight.size(4) == 32 && weight.size(5) == 8,
                        "Invalid WFP4A8 [E, K/64, N/32, 4, 32, 8] packed dimensions");
        }
        return true;
    };
    const bool bf8_weights = bf8_packed(l1_weights);
    TORCH_CHECK(bf8_weights == bf8_packed(l2_weights),
                "WFP4A8 L1 and L2 weights must both use the same packed format");
    const int marker_dims = bf8_weights ? 2 : 0;
    const int l1_dim = static_cast<int>(l1_sizes.size()) - marker_dims;
    const int l2_dim = static_cast<int>(l2_sizes.size()) - marker_dims;

    int ep_r1, ih2, hid1, ep_r2, hid2, ih;
    if (l1_dim == 3) {
        ep_r1 = static_cast<int>(l1_sizes[0]);
        ih2 = static_cast<int>(l1_sizes[1]);
        hid1 = static_cast<int>(l1_sizes[2]) * 2;
    } else {
        ep_r1 = static_cast<int>(l1_sizes[0]);
        if (bf8_weights) {
            ih2 = static_cast<int>(l1_sizes[2]) * 32;
            hid1 = static_cast<int>(l1_sizes[1]) * 64;
        } else {
            TORCH_CHECK(ep_r1 > 0, "WFP4A8 L1 weights require at least one expert");
            const int l1_total = static_cast<int>(l1_weights.numel()) / ep_r1;
            ih2 = l1_total * 2 / hidden;
            hid1 = hidden;
        }
    }

    if (l2_dim == 3) {
        ep_r2 = static_cast<int>(l2_sizes[0]);
        hid2 = static_cast<int>(l2_sizes[1]);
        ih = static_cast<int>(l2_sizes[2]) * 2;
    } else {
        ep_r2 = static_cast<int>(l2_sizes[0]);
        if (bf8_weights) {
            ih = static_cast<int>(l2_sizes[1]) * 64;
            hid2 = static_cast<int>(l2_sizes[2]) * 32;
        } else {
            TORCH_CHECK(ep_r2 > 0, "WFP4A8 L2 weights require at least one expert");
            const int l2_total = static_cast<int>(l2_weights.numel()) / ep_r2;
            ih = l2_total * 2 / hidden;
            hid2 = hidden;
        }
    }

    const int intermediate_hidden = ih;
    const bool shape_v41 = (hidden == 5120 && intermediate_hidden == 2304 &&
                            num_topk == 6);
    const bool shape_v41_dspark = (hidden == 5120 && intermediate_hidden == 2304 &&
                                   num_topk == 3);
    const bool shape_v41_any = shape_v41 || shape_v41_dspark;
    const bool shape_v42 = (hidden == 6144 && intermediate_hidden == 2048 &&
                            num_topk == 8);
    TORCH_CHECK(shape_v41_any || shape_v42,
                "WFP4A8 supports (topk=6/3, H=5120, IH=2304) and "
                "(topk=8, H=6144, IH=2048), got topk=", num_topk,
                " hidden=", hidden, " intermediate_hidden=", intermediate_hidden);

    const int block_m = wfp4a8_env_int("W4A8_BM", 64);
    TORCH_CHECK(block_m == 64,
                "WFP4A8 currently supports BM=64 only, got W4A8_BM=", block_m);
    const char* layout_env = std::getenv("W4A8_L1_LAYOUT");
    const std::string layout = layout_env && layout_env[0] ? layout_env : "tile256";
    TORCH_CHECK(layout == "tile256",
                "WFP4A8 BM=64 requires W4A8_L1_LAYOUT=tile256, got ", layout);
    TORCH_CHECK(hid1 == hidden, "l1 hidden mismatch");
    TORCH_CHECK(ih2 == 2 * intermediate_hidden, "l1 intermediate mismatch");
    TORCH_CHECK(hid2 == hidden, "l2 hidden mismatch");
    TORCH_CHECK(ep_r1 == num_experts_per_rank, "l1 expert count mismatch");
    TORCH_CHECK(ep_r2 == num_experts_per_rank, "l2 expert count mismatch");
    TORCH_CHECK(num_experts_per_rank <= 64 * kW4A8ExpertsPerLaneCap,
                "WFP4A8: num_experts_per_rank must be <= ", 64 * kW4A8ExpertsPerLaneCap,
                " (LDS-capped scheduler expert cache), got ", num_experts_per_rank);

    int preempt_tail = 48;
    if (const char* tail_env = std::getenv("W4A8_L2_PREEMPT_TAIL")) {
        if (tail_env[0] != '\0') preempt_tail = std::atoi(tail_env);
    }
    TORCH_CHECK(preempt_tail == 48,
                "WFP4A8 only instantiates W4A8_L2_PREEMPT_TAIL=48, got ",
                preempt_tail);

    int spin_trap = 0;
    if (const char* trap_env = std::getenv("W4A8_SPIN_TRAP")) {
        if (trap_env[0] != '\0') spin_trap = std::atoi(trap_env);
    }
    TORCH_CHECK(spin_trap == 0,
                "This WFP4A8 build disables spin trap; set W4A8_SPIN_TRAP=0");

    const int l1_n_tiles = (2 * intermediate_hidden) / 512;
    int l1_ngroup = 1;
    if (l1_n_tiles % 4 == 0 && num_tokens >= 2048) {
        l1_ngroup = 4;
    }
    if (const char* ngroup_env = std::getenv("W4A8_L1_NGROUP")) {
        if (ngroup_env[0] != '\0') l1_ngroup = std::atoi(ngroup_env);
    }
    TORCH_CHECK(l1_ngroup >= 1 && l1_ngroup <= 4,
                "W4A8_L1_NGROUP must be 1, 2, 3 or 4, got ", l1_ngroup);
    TORCH_CHECK(l1_n_tiles % l1_ngroup == 0,
                "W4A8_L1_NGROUP=", l1_ngroup, " needs 2*IH/512 divisible, got ",
                l1_n_tiles, " L1 N tiles for IH=", intermediate_hidden);
    const auto* props = at::cuda::getCurrentDeviceProperties();
    const std::string_view arch = props ? props->gcnArchName : "";
    const bool is_gfx938 = arch.substr(0, arch.find(':')) == "gfx938";
    TORCH_CHECK(!bf8_weights || is_gfx938, "WFP4A8 BF8 Packed8 requires gfx938");

    int** d_signal_ptrs = reinterpret_cast<int**>(
        get_peer_signal_ptrs(static_cast<uint8_t*>(sym_buffer.data_ptr()), num_ranks));
    (void)signal_ptrs;

    auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto* sym_buf_ptr = static_cast<uint8_t*>(sym_buffer.data_ptr());
    auto* local_buf_ptr = static_cast<uint8_t*>(local_buffer.data_ptr());

    const size_t expert_count_bytes = static_cast<size_t>(num_experts) * sizeof(uint32_t);
    const size_t smem_bytes = ((expert_count_bytes + 255) / 256) * 256;

    // Raw per-output-channel FP32 weight scales (no /16 division for FP4 E2M1).
    torch::Tensor l1_sf_contig, l2_sf_contig;
    const float* l1_sf_ptr = nullptr;
    const float* l2_sf_ptr = nullptr;
    if (l1_weights_sf.is_contiguous()) {
        l1_sf_ptr = l1_weights_sf.data_ptr<float>();
    } else {
        l1_sf_contig = l1_weights_sf.contiguous();
        l1_sf_ptr = l1_sf_contig.data_ptr<float>();
    }
    if (l2_weights_sf.is_contiguous()) {
        l2_sf_ptr = l2_weights_sf.data_ptr<float>();
    } else {
        l2_sf_contig = l2_weights_sf.contiguous();
        l2_sf_ptr = l2_sf_contig.data_ptr<float>();
    }

    const float expected_tokens_per_expert =
        static_cast<float>(num_tokens) * num_ranks * num_topk / num_experts;
    const bool packed_v41 = bf8_weights && shape_v41 && num_experts_per_rank == 48 &&
        l1_ngroup == 1 && wfp4a8_cached_control_enabled();
    const bool packed_ep4 = packed_v41 && num_ranks == 4;
    const bool bf8_ep8 = packed_v41 && num_ranks == 8;
    // Use the shared workspace capacity so every rank makes the same choice
    // even when their actual token counts differ.
    const bool auto_w8 = bf8_ep8 && props->multiProcessorCount == 64 &&
        num_max_tokens_per_rank >= 256 &&
        wfp4a8_env_int("W4A8_GRID", 128) == 128 && wfp4a8_env_int("W4A8_NDISP", 24) == 24;
    const bool use_w8 = DG_W4A8_SCHED_OPT && (packed_ep4 || bf8_ep8) && is_gfx938 && fast_math &&
        wfp4a8_env_int("W4A8_WFP4A8_W8", auto_w8) != 0;
    const Wfp4a8GridPlan plan = wfp4a8_grid_plan(use_w8 ? 2 : kWfp4a8CtasPerCu);
    const bool use_packed_ep4_policy = packed_ep4 && plan.num_cus == 64 &&
        (use_w8 || plan.grid == 192) &&
        (num_tokens == 512 || num_tokens == 1024 || num_tokens == 2048);
    // At 512 and 1024 tokens, fewer dispatch CTAs reserve the same routes
    // with fewer empty per-expert contributions.
    const int default_dispatch_ctas = use_packed_ep4_policy
        ? (num_tokens == 512 ? 16 : (num_tokens == 1024 ? 26 : 48)) : 48;
    const int ndisp = wfp4a8_num_dispatch_sms(use_w8 ? (default_dispatch_ctas + 1) / 2 : default_dispatch_ctas);
    TORCH_CHECK(ndisp > 0 && ndisp < plan.grid,
                "W4A8_NDISP must satisfy 0 < ndisp < grid=", plan.grid,
                ", got ", ndisp);

    const bool use_bf8_ep8_policy = bf8_ep8 && use_w8 && plan.num_cus == 64 &&
        plan.grid == 128 && ndisp == 24;
    int pre_e = 0, pre_p = 0;
    wfp4a8_prepull_from_env(&pre_e, &pre_p, num_tokens, plan.grid,
                          num_experts_per_rank, shape_v41_any, num_ranks, l1_ngroup,
                          use_packed_ep4_policy, use_bf8_ep8_policy);
    if (use_w8 && use_packed_ep4_policy && std::getenv("W4A8_L1_PULL_SMS") == nullptr)
        pre_p = (pre_p + 1) / 2;
    if (pre_e > 0) {
        TORCH_CHECK(pre_e <= num_experts_per_rank,
                    "W4A8_L1_PREPULL_EXPERTS=", pre_e,
                    " exceeds experts per rank (", num_experts_per_rank, ")");
        TORCH_CHECK(pre_p < plan.grid,
                    "W4A8_L1_PULL_SMS=", pre_p,
                    " must be < grid=", plan.grid,
                    " (at least one CTA must stay in the L1 group)");
    }

    const char* host_log_env = std::getenv("W4A8_HOST_LOG");
    const int host_log_mode = host_log_env ? std::atoi(host_log_env) : 2;
    static bool wfp4_launch_logged = false;
    const bool host_log =
        (host_log_mode == 1) || (host_log_mode == 2 && !wfp4_launch_logged);
    if (host_log) {
        wfp4_launch_logged = true;
        printf("[HOST] WFP4A8 launch BM=64 BN=512 grid=%d cus=%d ctas/cu=%d ndisp=%d "
               "epi=%d warps=%d/%d pin=%d pipe=2/2 smem=%zu rank=%d tokens=%d "
               "expected_tok/e=%.2f l2_tail=%d spin_trap=%d l1_ngroup=%d prepull=%d/%d weight_layout=%s\n",
               plan.grid, plan.num_cus, plan.ctas_per_cu, ndisp, plan.grid - ndisp,
               use_w8 ? 8 : 4, use_w8 ? 8 : 4, use_w8 ? 8 : 4, smem_bytes, rank_idx, num_tokens, expected_tokens_per_expert,
               preempt_tail, spin_trap, l1_ngroup, pre_e, pre_p,
               bf8_weights ? "bf8" : "hipc");
        fflush(stdout);
    }

    torch::Tensor span_buf;
    torch::Tensor dummy_buf;
    uint32_t* expert_tokens_ptr = nullptr;
    const bool block_timer = []() {
        const char* e = std::getenv("W4A8_BLOCK_TIMER");
        return e != nullptr && std::atoi(e) == 1;
    }();
    if (block_timer) {
        const auto u8 = torch::TensorOptions().dtype(torch::kUInt8).device(y.device());
        span_buf = torch::empty(
            {static_cast<int64_t>(plan.grid) *
             static_cast<int64_t>(sizeof(W4A8BlockSpan))}, u8);
        dummy_buf = torch::empty({8}, u8);
    }
    W4A8GemmTimeRec* gemm_time_ptr = block_timer
        ? reinterpret_cast<W4A8GemmTimeRec*>(dummy_buf.data_ptr()) : nullptr;
    const uint32_t gemm_time_cap = 0;
    W4A8BlockSpan* block_span_ptr = block_timer
        ? reinterpret_cast<W4A8BlockSpan*>(span_buf.data_ptr()) : nullptr;

    int occ = 0;
    const int needed_ctas_per_cu = plan.ctas_per_cu;
#define BMZ_WFP4A8_LAUNCH(WARPS, TOPK, H, IH, NGROUP, FAST_ACTIVATION, BF8)            \
    do {                                                                            \
        auto kernel = mega_moe_wfp4a8_kernel_bm64<                                    \
            TOPK, H, IH, 64, WARPS, WARPS, 2, 2, 512, WARPS, kWfp4a8L2PreemptTail, 0, NGROUP,     \
            kWfp4a8Watchdog, FAST_ACTIVATION, BF8>;                                   \
        const hipError_t occupancy_error =                                          \
            hipOccupancyMaxActiveBlocksPerMultiprocessor(                           \
                &occ, reinterpret_cast<const void*>(kernel), WARPS * 64, smem_bytes);   \
        TORCH_CHECK(occupancy_error == hipSuccess,                                  \
                    "WFP4A8 occupancy query failed: ",                              \
                    hipGetErrorString(occupancy_error));                            \
        TORCH_CHECK(occ >= needed_ctas_per_cu,                                      \
                    "WFP4A8: grid_sync needs ", needed_ctas_per_cu,                 \
                    " resident CTAs/CU for grid=", plan.grid,                       \
                    " on ", plan.num_cus, " CUs, but only ", occ, " fit");          \
        kernel<<<plan.grid, WARPS * 64, smem_bytes, stream>>>(                          \
            reinterpret_cast<hip_bfloat16*>(y.data_ptr()),                          \
            reinterpret_cast<const uint8_t*>(l1_weights.data_ptr()),                \
            reinterpret_cast<const uint8_t*>(l2_weights.data_ptr()),                \
            l1_sf_ptr, l2_sf_ptr, sym_buf_ptr, local_buf_ptr, d_signal_ptrs,        \
            rank_idx, num_experts_per_rank, num_ranks, num_tokens,                  \
            num_max_tokens_per_rank, activation_clamp, fast_math, gemm_time_ptr,    \
            gemm_time_cap, block_span_ptr, expert_tokens_ptr, pre_e, pre_p, ndisp,  \
            wfp4a8_cached_control_enabled());                                         \
    } while (0)

    auto launch_w4 = [&]<bool BF8>() {
        if (shape_v41) {
            if (l1_ngroup == 3) {
                BMZ_WFP4A8_LAUNCH(4, 6, 5120, 2304, 3, false, BF8);
            } else if (fast_math && is_gfx938) {
                BMZ_WFP4A8_LAUNCH(4, 6, 5120, 2304, 1, true, BF8);
            } else {
                BMZ_WFP4A8_LAUNCH(4, 6, 5120, 2304, 1, false, BF8);
            }
        } else if (shape_v41_dspark) {
            if (l1_ngroup == 3) {
                BMZ_WFP4A8_LAUNCH(4, 3, 5120, 2304, 3, false, BF8);
            } else {
                BMZ_WFP4A8_LAUNCH(4, 3, 5120, 2304, 1, false, BF8);
            }
        } else {
            switch (l1_ngroup) {
                case 2: BMZ_WFP4A8_LAUNCH(4, 8, 6144, 2048, 2, false, BF8); break;
                case 4: BMZ_WFP4A8_LAUNCH(4, 8, 6144, 2048, 4, false, BF8); break;
                default: BMZ_WFP4A8_LAUNCH(4, 8, 6144, 2048, 1, false, BF8); break;
            }
        }
    };
#if DG_W4A8_SCHED_OPT
    if (use_w8) {
        BMZ_WFP4A8_LAUNCH(8, 6, 5120, 2304, 1, true, true);
    } else
#endif
    if (bf8_weights) {
        launch_w4.template operator()<true>();
    } else {
        launch_w4.template operator()<false>();
    }
#undef BMZ_WFP4A8_LAUNCH

    {
        const hipError_t err = hipGetLastError();
        TORCH_CHECK(err == hipSuccess, "WFP4A8 fused launch failed: ",
                    hipGetErrorString(err));
    }

    if (host_log) {
        printf("[HOST] WFP4A8 occupancy=%d CTAs/CU (need %d for grid=%d), "
               "smem_dyn=%zu l1_ngroup=%d\n",
               occ, needed_ctas_per_cu, plan.grid, smem_bytes, l1_ngroup);
        fflush(stdout);
    }

    const char* sync_env = std::getenv("W4A8_HOST_SYNC");
    bool host_sync = (sync_env != nullptr) && (std::atoi(sync_env) != 0);
    if (l1_sf_contig.defined() || l2_sf_contig.defined()) {
        host_sync = true;
    }
    if (host_sync) {
        hipStreamSynchronize(stream);
    }

    if (block_timer && host_log && host_sync) {
        const auto spans_cpu = span_buf.cpu();
        const auto* sp =
            reinterpret_cast<const W4A8BlockSpan*>(spans_cpu.data_ptr());
        auto med = [](std::vector<uint64_t>& v) -> double {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return static_cast<double>(v[v.size() / 2]);
        };
        auto mx = [](std::vector<uint64_t>& v) -> double {
            if (v.empty()) return 0.0;
            return static_cast<double>(*std::max_element(v.begin(), v.end()));
        };
        auto summarize = [&](int begin, int end, const char* tag) {
            std::vector<uint64_t> pull, l1, l2, tot;
            pull.reserve(end - begin);
            l1.reserve(end - begin);
            l2.reserve(end - begin);
            tot.reserve(end - begin);
            for (int i = begin; i < end; ++i) {
                if (sp[i].t_enter == 0 || sp[i].t_l2_exit == 0) continue;
                pull.push_back(sp[i].t_l1_enter - sp[i].t_pull_go);
                l1.push_back(sp[i].t_l1_exit - sp[i].t_l1_enter);
                l2.push_back(sp[i].t_l2_exit - sp[i].t_l1_exit);
                tot.push_back(sp[i].t_l2_exit - sp[i].t_enter);
            }
            printf("[TIMER-WFP4A8] rank=%d ndisp=%d ng=%d E=%d P=%d | %s n=%zu | "
                   "pull %.0f/%.0f | L1 %.0f/%.0f | L2 %.0f/%.0f | "
                   "total %.0f/%.0f (kcyc med/max)\n",
                   rank_idx, ndisp, l1_ngroup, pre_e, pre_p, tag, tot.size(),
                   med(pull) / 1e3, mx(pull) / 1e3, med(l1) / 1e3, mx(l1) / 1e3,
                   med(l2) / 1e3, mx(l2) / 1e3, med(tot) / 1e3, mx(tot) / 1e3);
            fflush(stdout);
        };
        if (pre_p > 0) {
            summarize(0, pre_p, "pullgrp");
            summarize(pre_p, plan.grid, "L1grp");
        } else {
            summarize(0, plan.grid, "all");
        }
    }
}

void register_wfp4a8_bindings(pybind11::module& m) {
    m.def("get_symm_buffer_size_for_wfp4a8_mega_moe",
          &get_symm_buffer_size_for_wfp4a8_mega_moe,
          pybind11::arg("num_ranks"), pybind11::arg("num_experts"),
          pybind11::arg("num_max_tokens_per_rank"), pybind11::arg("num_topk"),
          pybind11::arg("hidden"), pybind11::arg("intermediate_hidden"));

    m.def("mega_moe_preprocess_fp8", &mega_moe_preprocess_fp8_launch,
          pybind11::arg("x_bf16"),
          pybind11::arg("topk_idx"), pybind11::arg("topk_weights"),
          pybind11::arg("out_fp8"), pybind11::arg("out_scale"),
          pybind11::arg("out_topk_idx"), pybind11::arg("out_topk_weights"),
          pybind11::arg("rows"));

    m.def("wfp4a8_mega_moe", &wfp4a8_mega_moe_launch,
          pybind11::arg("y"),
          pybind11::arg("l1_weights"), pybind11::arg("l2_weights"),
          pybind11::arg("l1_weights_sf"), pybind11::arg("l2_weights_sf"),
          pybind11::arg("sym_buffer"),
          pybind11::arg("local_buffer"),
          pybind11::arg("sym_buffer_ptrs"), pybind11::arg("signal_ptrs"),
          pybind11::arg("rank_idx"), pybind11::arg("num_max_tokens_per_rank"),
          pybind11::arg("num_experts"), pybind11::arg("num_topk"),
          pybind11::arg("activation_clamp") = 10.0f, pybind11::arg("fast_math") = true,
          pybind11::call_guard<pybind11::gil_scoped_release>());
}

} // namespace deep_gemm::mega::wfp4a8
