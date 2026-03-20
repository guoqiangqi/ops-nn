#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include "pytorch_npu_helper.hpp"
#include <torch/extension.h>

at::Tensor margin_ranking_loss_custom_impl_npu(const at::Tensor& input1, const at::Tensor& input2, const at::Tensor& target, double margin, const std::string& reduction) {
    at::Tensor result = at::empty({}, input1.options());
    EXEC_NPU_CMD(aclnnMarginRankingLossCustom, input1, input2, target, margin, reduction, result);
    return result;
}

TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
    m.impl("margin_ranking_loss_custom", &margin_ranking_loss_custom_impl_npu);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("margin_ranking_loss_custom", &margin_ranking_loss_custom_impl_npu, "Margin Ranking Loss");
}
