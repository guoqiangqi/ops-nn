/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/library.h>
#include "ops_common.h"

namespace ascend_ops {
namespace SwigluGroupGrad {

using namespace at_npu::native;

std::tuple<at::Tensor, c10::optional<at::Tensor>> swiglu_group_grad_meta(
    const at::Tensor& grad_y,
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& y_origin,
    const c10::optional<at::Tensor>& group_index,
    double clamp_limit)
{
    TORCH_CHECK(grad_y.numel() > 0, "Input tensor grad_y should not be empty.");
    TORCH_CHECK(x.numel() > 0, "Input tensor x should not be empty.");
    TORCH_CHECK(x.size(x.dim() - 1) % 2 == 0, "x last dim must be even.");
    TORCH_CHECK(clamp_limit >= 0.0, "clamp_limit must be >= 0.0.");

    auto options = grad_y.options();
    at::Tensor grad_x = at::empty(x.sizes(), options);

    c10::optional<at::Tensor> grad_weight_opt = c10::nullopt;
    if (weight.has_value() && weight.value().defined()) {
        at::Tensor grad_weight = at::empty(weight.value().sizes(), options.dtype(at::kFloat));
        grad_weight_opt = grad_weight;
    }

    return std::make_tuple(grad_x, grad_weight_opt);
}

std::tuple<at::Tensor, c10::optional<at::Tensor>> swiglu_group_grad_npu(
    const at::Tensor& grad_y,
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& y_origin,
    const c10::optional<at::Tensor>& group_index,
    double clamp_limit)
{
    TORCH_CHECK(grad_y.numel() > 0, "Input tensor grad_y should not be empty.");
    TORCH_CHECK(x.numel() > 0, "Input tensor x should not be empty.");
    TORCH_CHECK(x.size(x.dim() - 1) % 2 == 0, "x last dim must be even.");
    TORCH_CHECK(clamp_limit >= 0.0, "clamp_limit must be >= 0.0.");
    TORCH_CHECK(grad_y.dtype() == at::kHalf || grad_y.dtype() == at::kBFloat16 || grad_y.dtype() == at::kFloat,
                "grad_y should be FLOAT16, BFLOAT16 or FLOAT.");

    auto options = grad_y.options();
    at::Tensor grad_x = at::empty(x.sizes(), options);

    c10::optional<at::Tensor> grad_weight_opt = c10::nullopt;
    if (weight.has_value() && weight.value().defined()) {
        at::Tensor grad_weight = at::empty(weight.value().sizes(), options.dtype(at::kFloat));
        grad_weight_opt = grad_weight;
    }

    c10::optional<at::Scalar> clamp_limit_scalar;
    if (clamp_limit > 0.0) {
        clamp_limit_scalar = at::Scalar(clamp_limit);
    }

    EXEC_NPU_CMD_V1(aclnnSwigluGroupGrad, grad_y, x, weight, y_origin, group_index,
                    clamp_limit_scalar, grad_x, grad_weight_opt);

    return std::make_tuple(grad_x, grad_weight_opt);
}

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("swiglu_group_grad(Tensor grad_y, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, "
          "Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor?)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, Meta, m)
{
    m.impl("swiglu_group_grad", swiglu_group_grad_meta);
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("swiglu_group_grad", swiglu_group_grad_npu);
}

} // namespace SwigluGroupGrad
} // namespace ascend_ops
