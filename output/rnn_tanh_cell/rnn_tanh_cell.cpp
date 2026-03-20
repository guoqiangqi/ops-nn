#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor rnn_tanh_cell_custom_impl_npu(const at::Tensor& input, const at::Tensor& hx) {
    at::Tensor result = at::empty_like(hx);
    EXEC_NPU_CMD(aclnnRnnTanhCellCustom, input, hx, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("rnn_tanh_cell_custom", &rnn_tanh_cell_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rnn_tanh_cell_custom", &rnn_tanh_cell_custom_impl_npu, "RNN Tanh Cell");
}
