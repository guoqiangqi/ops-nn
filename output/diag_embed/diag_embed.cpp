#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor diag_embed_custom_impl_npu(const at::Tensor& x, int64_t offset, int64_t dim1, int64_t dim2) {
    // Calculate output shape: [n+abs(offset), n+abs(offset)] for diagonal matrix
    int64_t n = x.size(0);
    int64_t out_size = n + (offset >= 0 ? offset : -offset);
    at::Tensor result = at::zeros({out_size, out_size}, x.options());
    EXEC_NPU_CMD(aclnnDiagEmbedCustom, x, offset, dim1, dim2, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("diag_embed_custom", &diag_embed_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("diag_embed_custom", &diag_embed_custom_impl_npu, "Diagonal Embedding");
}
