#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor binary_cross_entropy_backward_custom_impl_npu(
    const at::Tensor& grad_output,
    const at::Tensor& self_tensor,
    const at::Tensor& target,
    const c10::optional<at::Tensor>& weight,
    const std::string& reduction) {
    
    at::Tensor grad_input = at::empty_like(self_tensor);
    EXEC_NPU_CMD(aclnnBinaryCrossEntropyBackwardCustom, grad_output, self_tensor, target, weight, reduction, grad_input);
    return grad_input;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("binary_cross_entropy_backward_custom", &binary_cross_entropy_backward_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("binary_cross_entropy_backward_custom", &binary_cross_entropy_backward_custom_impl_npu, "Binary Cross Entropy Backward");
}
