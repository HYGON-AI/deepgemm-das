#include "masked_act_quant.cuh"
namespace gfx936_gfx938_shared::m_grouped_w4a8_gemm_nt_masked_act_quant_fused {
std::tuple<int64_t, int64_t> m_grouped_w4a8_gemm_nt_masked_act_quant_fused(
    torch::Tensor input, torch::Tensor b_qweight, torch::Tensor a_scale,
    torch::Tensor b_scale, torch::Tensor masked_m, torch::Tensor workspace,
    torch::Tensor output, torch::Tensor output_scale, int64_t mode,
    int64_t activation_type, double alpha, double limit) {
    const c10::DeviceGuard guard(input.device());
    ::deepgemm::masked_act_quant::validate(workspace, masked_m, output, output_scale, false);
    auto result = ::gfx936_gfx938_shared::m_grouped_w4a8_gemm_nt_masked_act_fused::m_grouped_w4a8_gemm_nt_masked_act_fused(
        input, b_qweight, a_scale, b_scale, masked_m, workspace,
        false, c10::nullopt, mode, activation_type, alpha, limit);
    ::deepgemm::masked_act_quant::launch(workspace, masked_m, output, output_scale, false);
    return result;
}
} // namespace gfx936_gfx938_shared::m_grouped_w4a8_gemm_nt_masked_act_quant_fused
