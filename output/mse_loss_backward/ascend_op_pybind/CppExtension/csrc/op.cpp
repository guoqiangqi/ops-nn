#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor mse_loss_backward_custom_impl_npu(const at::Tensor& grad_output, const at::Tensor& input, const at::Tensor& target, const std::string& reduction) {
    at::Tensor grad_input = at::empty_like(input);
    EXEC_NPU_CMD(aclnnMseLossBackwardCustom, grad_output, input, target, reduction, grad_input);
    return grad_input;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("mse_loss_backward_custom", &mse_loss_backward_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mse_loss_backward_custom", &mse_loss_backward_custom_impl_npu, "Mean Squared Error Loss Backward");
}