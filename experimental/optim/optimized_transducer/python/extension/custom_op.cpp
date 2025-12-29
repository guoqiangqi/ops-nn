/**
*
* Copyright (C) 2024. Huawei Technologies Co., Ltd. All rights reserved.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
*/
#include <torch/extension.h>
#include <torch/csrc/autograd/custom_function.h>
#include "../common/pytorch_npu_helper.hpp"
using torch::autograd::Function;
using torch::autograd::AutogradContext;
using tensor_list = std::vector<at::Tensor>;
using namespace at;


std::tuple<at::Tensor, at::Tensor> my_op_impl_npu(
        const at::Tensor& logits, 
        const at::Tensor& targets, 
        const at::Tensor &logit_lengths,
        const at::Tensor &target_lengths,
        int64_t blank,
        double clamp,
        std::string reduction,
        bool fused_log_softmax,
        bool requires_grad) {
    std::string reduction_str = std::string(reduction);
    char *reduction_ptr = const_cast<char *>(reduction_str.c_str());
    at::Tensor loss = at::empty_like(logit_lengths, torch::TensorOptions().dtype(logits.dtype()));
    at::Tensor grad = at::empty_like(logits);
    EXEC_NPU_CMD(aclnnOptimizedTransducer, logits, targets, logit_lengths, target_lengths, blank, clamp, reduction_ptr, fused_log_softmax, requires_grad, loss, grad);
    if (reduction == "sum")
        return {loss.sum(), grad};
    else if (reduction == "mean")
        return {loss.mean(), grad / logits.size(0)};
    else
        return {loss, grad};
}



// 修改my_op的输入输出
TORCH_LIBRARY(myops, m) {
		m.def("my_op(Tensor logits, Tensor targets, Tensor logit_lengths, Tensor target_lengths, int blank, float clamp, str reduction, bool fused_log_softmax, bool requires_grad) -> (Tensor, Tensor)");
}

// 不修改
TORCH_LIBRARY_IMPL(myops, PrivateUse1, m) {
		m.impl("my_op", &my_op_impl_npu);
}

// 不修改
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
		m.def("custom_op", &my_op_impl_npu, "torch optimized_transducer");
}
