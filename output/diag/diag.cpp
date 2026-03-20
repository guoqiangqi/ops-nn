#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor diag_custom_impl_npu(const at::Tensor& input, int64_t diagonal) {
    // Calculate output size for 1D input -> 2D diagonal matrix
    int64_t n = input.numel();
    at::Tensor result = at::empty({n, n}, input.options());
    EXEC_NPU_CMD(aclnnDiagCustom, input, diagonal, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("diag_custom", &diag_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("diag_custom", &diag_custom_impl_npu, "Diagonal Matrix Creation");
}
