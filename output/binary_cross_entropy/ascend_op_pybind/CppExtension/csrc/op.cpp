#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor binary_cross_entropy_custom_impl_npu(const at::Tensor& self_tensor, const at::Tensor& target, const at::Tensor& weight, const std::string& reduction) {
    at::Tensor result = at::empty({}, self_tensor.options());
    EXEC_NPU_CMD(aclnnBinaryCrossEntropyCustom, self_tensor, target, weight, reduction, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("binary_cross_entropy_custom", &binary_cross_entropy_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("binary_cross_entropy_custom", &binary_cross_entropy_custom_impl_npu, "Binary Cross Entropy Loss");
}
