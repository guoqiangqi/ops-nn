#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor diagonal_copy_custom_impl_npu(const at::Tensor& input, int64_t offset, int64_t dim1, int64_t dim2) {
    // Calculate output shape based on input dimensions and diagonal parameters
    auto input_sizes = input.sizes();
    int64_t n_dims = input_sizes.size();
    
    // Handle negative dimensions
    if (dim1 < 0) dim1 += n_dims;
    if (dim2 < 0) dim2 += n_dims;
    
    // Calculate diagonal length
    int64_t dim1_size = input_sizes[dim1];
    int64_t dim2_size = input_sizes[dim2];
    int64_t diag_len;
    
    if (offset >= 0) {
        diag_len = std::min(dim1_size, dim2_size - offset);
    } else {
        diag_len = std::min(dim1_size + offset, dim2_size);
    }
    
    // Build output sizes
    std::vector<int64_t> output_sizes;
    for (int64_t i = 0; i < n_dims; i++) {
        if (i != dim1 && i != dim2) {
            output_sizes.push_back(input_sizes[i]);
        }
    }
    output_sizes.push_back(diag_len);
    
    at::Tensor result = at::empty(output_sizes, input.options());
    EXEC_NPU_CMD(aclnnDiagonalCopyCustom, input, offset, dim1, dim2, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("diagonal_copy_custom", &diagonal_copy_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("diagonal_copy_custom", &diagonal_copy_custom_impl_npu, "Diagonal Copy");
}
