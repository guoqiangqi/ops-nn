/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include "../common/aclnn_common.h"

namespace cann_ops_nn {
namespace activation {
namespace {
void CheckNpuTensor(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined(), name, " must be defined");
    TORCH_CHECK(torch_npu::utils::is_npu(tensor), name, " must be on NPU device");
}

void CheckOptionalNpuTensor(const c10::optional<at::Tensor>& tensor, const char* name)
{
    if (tensor.has_value() && tensor.value().defined()) {
        CheckNpuTensor(tensor.value(), name);
    }
}
} // namespace

std::tuple<at::Tensor, at::Tensor> swiglu_group_quant_backward(const at::Tensor& grad_y, const at::Tensor& x,
                                                               const c10::optional<at::Tensor>& weight,
                                                               const c10::optional<at::Tensor>& y_origin,
                                                               const c10::optional<at::Tensor>& group_index,
                                                               double clamp_limit)
{
    CheckNpuTensor(grad_y, "grad_y");
    CheckNpuTensor(x, "x");
    CheckOptionalNpuTensor(weight, "weight");
    CheckOptionalNpuTensor(y_origin, "y_origin");
    CheckOptionalNpuTensor(group_index, "group_index");

    // grad_x: same shape and dtype as x
    at::Tensor grad_x = at::empty(x.sizes(), x.options());

    // grad_weight: same shape as weight if provided, otherwise empty
    at::Tensor grad_weight = at::empty({0}, x.options().dtype(at::kFloat));
    if (weight.has_value() && weight.value().defined()) {
        grad_weight = at::empty(weight.value().sizes(), x.options().dtype(at::kFloat));
    }

    ACLNN_CMD(aclnnSwigluGroupQuantGrad, grad_y, x, weight, y_origin, group_index, clamp_limit, grad_x, grad_weight);
    return std::make_tuple(grad_x, grad_weight);
}

} // namespace activation
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swiglu_group_quant_backward", &cann_ops_nn::activation::swiglu_group_quant_backward,
          "SwigluGroupQuantGrad on NPU");
}
