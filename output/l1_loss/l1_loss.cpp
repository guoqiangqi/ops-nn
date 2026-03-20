#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor l1_loss_custom_impl_npu(const at::Tensor& input, const at::Tensor& target) {
    at::Tensor result = at::empty({}, input.options());
    EXEC_NPU_CMD(aclnnL1LossCustom, input, target, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("l1_loss_custom", &l1_loss_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("l1_loss_custom", &l1_loss_custom_impl_npu, "L1 Loss (Mean Absolute Error)");
}
