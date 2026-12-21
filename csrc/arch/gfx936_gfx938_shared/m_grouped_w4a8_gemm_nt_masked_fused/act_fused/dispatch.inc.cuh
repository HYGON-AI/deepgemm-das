#include <torch/extension.h>
#include <tuple>
#include "bm32_bn256_bk128.inc.cuh"
#include "bm128_bn256_bk128.inc.cuh"
namespace gfx936_gfx938_shared::m_grouped_w4a8_gemm_nt_masked_act_fused {
template <typename Activation>
std::tuple<int64_t,int64_t> dispatch_activation(torch::Tensor input,torch::Tensor b,torch::Tensor as,torch::Tensor bs,torch::Tensor mask,torch::Tensor output,bool overlap,const c10::optional<torch::Tensor>& signal,int64_t mode,w4actop::Params params) {
    TORCH_CHECK(output.dim()==3,"output must be [E,M,output_n]");
    const int64_t gemm_n=output.size(-1)*(Activation::kGated ? 2 : 1);
    const int64_t n_tiles=gemm_n/256+(gemm_n%256!=0);
    auto sig=signal.has_value()?*signal:torch::Tensor();
    if(mode==1001) {
        w4a8_act_fused_bm128::launch<Activation>(input,b,as,bs,mask,overlap,sig,output,params);
        return {128,n_tiles};
    }
    if(mode==1002) {
        w4a8_act_fused_bm32::launch<Activation>(input,b,as,bs,mask,overlap,sig,output,params);
        return {64,2*n_tiles};
    }
    TORCH_CHECK(false,"unsupported mode=",mode);
}
std::tuple<int64_t,int64_t> m_grouped_w4a8_gemm_nt_masked_act_fused(torch::Tensor input,torch::Tensor b,torch::Tensor as,torch::Tensor bs,torch::Tensor mask,torch::Tensor output,bool overlap,const c10::optional<torch::Tensor>& signal,int64_t mode,int64_t activation_type,double alpha,double limit) {
    const w4actop::Params params{static_cast<float>(alpha),static_cast<float>(limit)};
    if(activation_type==6 || activation_type==7)
        TORCH_CHECK(std::isfinite(params.limit) && params.limit>=0,"activation limit must be finite and nonnegative");
    if(activation_type==7)
        TORCH_CHECK(std::isfinite(params.alpha) && params.alpha>0,"activation alpha must be finite and positive");
    switch(static_cast<w4actop::Type>(activation_type)) {
    case w4actop::Type::None: return dispatch_activation<w4actop::Identity>(input,b,as,bs,mask,output,overlap,signal,mode,params);
    case w4actop::Type::Silu: return dispatch_activation<w4actop::Silu>(input,b,as,bs,mask,output,overlap,signal,mode,params);
    case w4actop::Type::Gelu: return dispatch_activation<w4actop::Gelu>(input,b,as,bs,mask,output,overlap,signal,mode,params);
    case w4actop::Type::GeluTanh: return dispatch_activation<w4actop::GeluTanh>(input,b,as,bs,mask,output,overlap,signal,mode,params);
    case w4actop::Type::SwiGLU: return dispatch_activation<w4actop::SwiGLU>(input,b,as,bs,mask,output,overlap,signal,mode,params);
    case w4actop::Type::GeGLU: return dispatch_activation<w4actop::GeGLU>(input,b,as,bs,mask,output,overlap,signal,mode,params);
    case w4actop::Type::SwiGLUStep: return dispatch_activation<w4actop::SwiGLUStep>(input,b,as,bs,mask,output,overlap,signal,mode,params);
    case w4actop::Type::SwiGLUGptOss: return dispatch_activation<w4actop::SwiGLUGptOss>(input,b,as,bs,mask,output,overlap,signal,mode,params);
    default: TORCH_CHECK(false,"unsupported activation_type=",activation_type);
    }
}
}
