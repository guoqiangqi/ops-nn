#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor contiguous_custom_impl_npu(const at::Tensor& input, int64_t memory_format) {
    at::Tensor result = at::empty_like(input);
    EXEC_NPU_CMD(aclnnContiguousCustom, input, memory_format, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("contiguous_custom", &contiguous_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("contiguous_custom", &contiguous_custom_impl_npu, "Contiguous operation");
}
