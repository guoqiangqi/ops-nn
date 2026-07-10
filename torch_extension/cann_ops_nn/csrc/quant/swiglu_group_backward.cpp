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
#include "aclnnop/aclnn_swiglu_group_grad.h"
#include "../common/aclnn_common.h"

namespace cann_ops_nn {
namespace quant {

std::tuple<at::Tensor, at::Tensor> swiglu_group_backward(
    const at::Tensor& grad_y,
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& y_origin,
    const c10::optional<at::Tensor>& group_index,
    double clamp_limit)
{
    TORCH_CHECK(grad_y.device().type() == at::kPrivateUse1, "grad_y must be on NPU device");
    TORCH_CHECK(x.device().type() == at::kPrivateUse1, "x must be on NPU device");
    TORCH_CHECK(grad_y.dim() == 2, "grad_y must be 2D, but got ", grad_y.dim(), "D");
    TORCH_CHECK(x.dim() == 2, "x must be 2D, but got ", x.dim(), "D");
    TORCH_CHECK(grad_y.numel() > 0, "grad_y should not be empty");
    TORCH_CHECK(x.numel() > 0, "x should not be empty");
    TORCH_CHECK(x.size(0) == grad_y.size(0), "x.shape[0] must equal grad_y.shape[0]");
    TORCH_CHECK(x.size(1) == grad_y.size(1) * 2, "x.shape[1] must equal 2 * grad_y.shape[1]");
    TORCH_CHECK(clamp_limit >= 0.0, "clamp_limit must be >= 0.0");
    TORCH_CHECK(grad_y.scalar_type() == at::kHalf || grad_y.scalar_type() == at::kBFloat16 ||
                    grad_y.scalar_type() == at::kFloat,
                "grad_y should be FLOAT16, BFLOAT16 or FLOAT");
    TORCH_CHECK(x.scalar_type() == grad_y.scalar_type(), "x dtype must equal grad_y dtype");

    at::Tensor grad_x = at::empty(x.sizes(), grad_y.options());

    at::Tensor grad_weight;
    if (weight.has_value() && weight.value().defined()) {
        TORCH_CHECK(weight.value().dim() == 2, "weight must be 2D when present");
        TORCH_CHECK(weight.value().size(0) == grad_y.size(0), "weight.shape[0] must equal grad_y.shape[0]");
        TORCH_CHECK(weight.value().size(1) == 1, "weight.shape[1] must be 1");
        grad_weight = at::empty(weight.value().sizes(), weight.value().options().dtype(at::kFloat));
    } else {
        grad_weight = at::empty({0}, grad_y.options().dtype(at::kFloat));
    }

    if (y_origin.has_value() && y_origin.value().defined()) {
        TORCH_CHECK(y_origin.value().sizes() == grad_y.sizes(), "y_origin shape must equal grad_y shape");
        TORCH_CHECK(y_origin.value().scalar_type() == grad_y.scalar_type(), "y_origin dtype must equal grad_y dtype");
    }
    if (group_index.has_value() && group_index.value().defined()) {
        TORCH_CHECK(group_index.value().dim() == 1, "group_index must be 1D when present");
        TORCH_CHECK(group_index.value().scalar_type() == at::kLong, "group_index dtype must be int64");
    }

    ACLNN_CMD(aclnnSwigluGroupGrad, grad_y, x, weight, y_origin, group_index, static_cast<float>(clamp_limit), grad_x,
              grad_weight);

    return std::make_tuple(grad_x, grad_weight);
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def(
        "swiglu_group_backward", &cann_ops_nn::quant::swiglu_group_backward,
        "SwigluGroupGrad backward operator on NPU");
}
