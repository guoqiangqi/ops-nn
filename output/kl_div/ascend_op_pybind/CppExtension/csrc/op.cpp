#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor kl_div_custom_impl_npu(const at::Tensor& input, const at::Tensor& target) {
    at::Tensor result = at::empty_like(input);
    EXEC_NPU_CMD(aclnnKlDivCustom, input, target, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("kl_div_custom", &kl_div_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("kl_div_custom", &kl_div_custom_impl_npu, "KL Divergence Loss");
}
