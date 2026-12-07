#include "arch_dispatch.h"

namespace gfx938 {
namespace m_grouped_fp8_gemm_nt_masked_act_fused {

std::tuple<int64_t, int64_t> m_grouped_fp8_gemm_nt_masked_act_fused(
    torch::Tensor input, torch::Tensor b_qweight, torch::Tensor a_scale,
    torch::Tensor b_scale, torch::Tensor masked_m, torch::Tensor output,
    bool enable_overlap, const c10::optional<torch::Tensor>& signal,
    int64_t mode, int64_t activation_type, double alpha, double limit);

}  // namespace m_grouped_fp8_gemm_nt_masked_act_fused
}  // namespace gfx938

namespace deepgemm {
namespace dispatch {

std::tuple<int64_t, int64_t> m_grouped_fp8_gemm_nt_masked_act_fused(
    torch::Tensor input, torch::Tensor b_qweight, torch::Tensor a_scale,
    torch::Tensor b_scale, torch::Tensor masked_m, torch::Tensor output,
    bool enable_overlap, const c10::optional<torch::Tensor>& signal,
    int64_t mode, int64_t activation_type, double alpha, double limit) {
  const auto dg_arch = ::deepgemm::arch::current();
#if defined(DEEPGEMM_ENABLE_GFX938)
  if (dg_arch == ::deepgemm::arch::Arch::kGfx938) {
    return ::gfx938::m_grouped_fp8_gemm_nt_masked_act_fused::
        m_grouped_fp8_gemm_nt_masked_act_fused(input, b_qweight, a_scale, b_scale,
                                            masked_m, output, enable_overlap,
                                            signal, mode, activation_type, alpha, limit);
  }
#endif
  ::deepgemm::arch::unsupported("m_grouped_fp8_gemm_nt_masked_act_fused");
}

}  // namespace dispatch
}  // namespace deepgemm

namespace gfx938::m_grouped_fp8_gemm_nt_masked_act_quant_fused {
std::tuple<int64_t, int64_t> m_grouped_fp8_gemm_nt_masked_act_quant_fused(
    torch::Tensor input, torch::Tensor b_qweight, torch::Tensor a_scale,
    torch::Tensor b_scale, torch::Tensor masked_m, torch::Tensor workspace,
    torch::Tensor output, torch::Tensor output_scale, int64_t mode,
    int64_t activation_type, double alpha, double limit);
}
namespace deepgemm::dispatch {
std::tuple<int64_t, int64_t> m_grouped_fp8_gemm_nt_masked_act_quant_fused(
    torch::Tensor input, torch::Tensor b_qweight, torch::Tensor a_scale,
    torch::Tensor b_scale, torch::Tensor masked_m, torch::Tensor workspace,
    torch::Tensor output, torch::Tensor output_scale, int64_t mode,
    int64_t activation_type, double alpha, double limit) {
    const auto dg_arch = ::deepgemm::arch::current();
#if defined(DEEPGEMM_ENABLE_GFX938)
    if (dg_arch == ::deepgemm::arch::Arch::kGfx938)
        return ::gfx938::m_grouped_fp8_gemm_nt_masked_act_quant_fused::m_grouped_fp8_gemm_nt_masked_act_quant_fused(input, b_qweight, a_scale, b_scale, masked_m, workspace, output, output_scale, mode, activation_type, alpha, limit);
#endif
    ::deepgemm::arch::unsupported("m_grouped_fp8_gemm_nt_masked_act_quant_fused");
}
}
