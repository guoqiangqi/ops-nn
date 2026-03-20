#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor sym_stride_custom_impl_npu(const at::Tensor& input, int64_t dim) {
    // Handle negative dimensions
    if (dim < 0) {
        dim += input.dim();
    }
    // Get stride at specified dimension
    int64_t stride_val = input.stride(dim);
    // Create output tensor with the stride value
    at::Tensor result = at::scalar_tensor(stride_val, at::TensorOptions().dtype(at::kLong).device(input.device()));
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("sym_stride_custom", &sym_stride_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("sym_stride_custom", &sym_stride_custom_impl_npu, "Symbolic Stride");
}
