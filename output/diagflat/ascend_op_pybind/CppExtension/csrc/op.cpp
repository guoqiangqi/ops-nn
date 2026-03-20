#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor diagflat_custom_impl_npu(const at::Tensor& self, int64_t offset) {
    // Calculate output shape: flattened size + abs(offset)
    int64_t flat_size = self.numel();
    int64_t output_size = flat_size + std::abs(offset);
    std::vector<int64_t> output_shape = {output_size, output_size};
    
    at::Tensor result = at::empty(output_shape, self.options());
    EXEC_NPU_CMD(aclnnDiagflatCustom, self, offset, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("diagflat_custom", &diagflat_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("diagflat_custom", &diagflat_custom_impl_npu, "Diagflat operation - flattens input and creates diagonal matrix");
}
