#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor alias_custom_impl_npu(const at::Tensor& input) {
    // Alias operation: returns a view of the same tensor data
    at::Tensor result = input;
    EXEC_NPU_CMD(aclnnAliasCustom, input, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("alias_custom", &alias_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("alias_custom", &alias_custom_impl_npu, "Alias operation - returns a view of the input tensor");
}
