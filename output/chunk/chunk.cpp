#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>
#include <vector>

std::vector<at::Tensor> chunk_custom_impl_npu(const at::Tensor& input, int64_t chunks, int64_t dim) {
    // Handle negative dimension
    if (dim < 0) {
        dim += input.dim();
    }
    
    // Calculate split size
    int64_t dim_size = input.size(dim);
    int64_t split_size = (dim_size + chunks - 1) / chunks;  // Ceiling division
    
    // Prepare output tensors
    std::vector<at::Tensor> outputs;
    outputs.reserve(chunks);
    
    for (int64_t i = 0; i < chunks; i++) {
        int64_t start_idx = i * split_size;
        int64_t end_idx = std::min(start_idx + split_size, dim_size);
        
        if (start_idx >= dim_size) {
            // Create empty tensor for remaining chunks
            auto sizes = input.sizes().vec();
            sizes[dim] = 0;
            outputs.push_back(at::empty(sizes, input.options()));
        } else {
            // Slice the input tensor
            std::vector<at::indexing::TensorIndex> indices(input.dim(), at::indexing::Slice());
            indices[dim] = at::indexing::Slice(start_idx, end_idx);
            outputs.push_back(input.index(indices));
        }
    }
    
    return outputs;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("chunk_custom", &chunk_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("chunk_custom", &chunk_custom_impl_npu, "Chunk - Split tensor into chunks");
}
