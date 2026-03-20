#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor embedding_sparse_backward_custom_impl_npu(
    const at::Tensor& grad_output,
    const at::Tensor& indices,
    int64_t num_weights,
    int64_t padding_idx,
    bool scale_grad_by_freq
) {
    at::Tensor grad_weight = at::empty({num_weights, grad_output.size(1)}, grad_output.options());
    EXEC_NPU_CMD(
        aclnnEmbeddingSparseBackwardCustom,
        grad_output,
        indices,
        num_weights,
        padding_idx,
        scale_grad_by_freq,
        grad_weight
    );
    return grad_weight;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("embedding_sparse_backward_custom", &embedding_sparse_backward_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "embedding_sparse_backward_custom",
        &embedding_sparse_backward_custom_impl_npu,
        "Embedding Sparse Backward"
    );
}
