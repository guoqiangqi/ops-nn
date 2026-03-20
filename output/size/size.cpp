#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>
#include <cstdint>

at::Tensor size_custom_impl_npu(const at::Tensor& self) {
    // Get the shape of the input tensor
    auto sizes = self.sizes();
    int64_t ndim = sizes.size();
    
    // Create output tensor to hold the sizes
    at::Tensor result = at::empty({ndim}, at::kLong);
    
    // Copy sizes to result tensor
    for (int64_t i = 0; i < ndim; i++) {
        result[i] = sizes[i];
    }
    
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("size_custom", &size_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("size_custom", &size_custom_impl_npu, "Size");
}
