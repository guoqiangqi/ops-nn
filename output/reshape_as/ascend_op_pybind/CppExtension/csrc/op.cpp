#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor reshape_as_custom_impl_npu(const at::Tensor& self_tensor, const at::Tensor& other_tensor) {
    at::Tensor result = at::empty_like(other_tensor);
    EXEC_NPU_CMD(aclnnReshapeAsCustom, self_tensor, other_tensor, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("reshape_as_custom", &reshape_as_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("reshape_as_custom", &reshape_as_custom_impl_npu, "Reshape As Operation");
}
