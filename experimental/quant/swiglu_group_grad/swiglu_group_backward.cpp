/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <tuple>

#include <ATen/ATen.h>
#include <torch/all.h>
#include <torch/library.h>

#include "aclnn_common.h"
#include "quant/swiglu_group_grad/op_api/aclnn_swiglu_group_grad.h"

namespace ascend_ops {
namespace SwigluGroupBackward {

std::tuple<at::Tensor, at::Tensor> SwigluGroupBackwardNpu(
    const at::Tensor& gradY,
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& yOrigin,
    const c10::optional<at::Tensor>& groupIndex,
    double clampLimit)
{
    TORCH_CHECK(torch_npu::utils::is_npu(gradY), "grad_y must be on NPU device");
    TORCH_CHECK(torch_npu::utils::is_npu(x), "x must be on NPU device");
    TORCH_CHECK(gradY.dim() == 2, "grad_y must be 2D, but got ", gradY.dim(), "D");
    TORCH_CHECK(x.dim() == 2, "x must be 2D, but got ", x.dim(), "D");
    TORCH_CHECK(gradY.numel() > 0, "grad_y should not be empty");
    TORCH_CHECK(x.numel() > 0, "x should not be empty");
    TORCH_CHECK(x.size(0) == gradY.size(0), "x.shape[0] must equal grad_y.shape[0]");
    TORCH_CHECK(x.size(1) == gradY.size(1) * 2, "x.shape[1] must equal 2 * grad_y.shape[1]");
    TORCH_CHECK(clampLimit >= 0.0, "clamp_limit must be >= 0.0");
    TORCH_CHECK(gradY.scalar_type() == at::kHalf || gradY.scalar_type() == at::kBFloat16 ||
                    gradY.scalar_type() == at::kFloat,
                "grad_y should be FLOAT16, BFLOAT16 or FLOAT");
    TORCH_CHECK(x.scalar_type() == gradY.scalar_type(), "x dtype must equal grad_y dtype");

    at::Tensor gradX = at::empty(x.sizes(), gradY.options());
    at::Tensor gradWeight;
    if (weight.has_value() && weight.value().defined()) {
        TORCH_CHECK(weight.value().dim() == 2, "weight must be 2D when present");
        TORCH_CHECK(weight.value().size(0) == gradY.size(0), "weight.shape[0] must equal grad_y.shape[0]");
        TORCH_CHECK(weight.value().size(1) == 1, "weight.shape[1] must be 1");
        gradWeight = at::empty(weight.value().sizes(), weight.value().options().dtype(at::kFloat));
    } else {
        gradWeight = at::empty({0}, gradY.options().dtype(at::kFloat));
    }

    if (yOrigin.has_value() && yOrigin.value().defined()) {
        TORCH_CHECK(yOrigin.value().sizes() == gradY.sizes(), "y_origin shape must equal grad_y shape");
        TORCH_CHECK(yOrigin.value().scalar_type() == gradY.scalar_type(), "y_origin dtype must equal grad_y dtype");
    }
    if (groupIndex.has_value() && groupIndex.value().defined()) {
        TORCH_CHECK(groupIndex.value().dim() == 1, "group_index must be 1D when present");
        TORCH_CHECK(groupIndex.value().scalar_type() == at::kLong, "group_index dtype must be int64");
    }

    ACLNN_CMD(aclnnSwigluGroupGrad, gradY, x, weight, yOrigin, groupIndex, static_cast<float>(clampLimit), gradX,
              gradWeight);
    return std::make_tuple(gradX, gradWeight);
}

TORCH_LIBRARY_FRAGMENT(EXTENSION_MODULE_NAME, m)
{
    m.def("swiglu_group_backward(Tensor grad_y, Tensor x, *, Tensor? weight=None, Tensor? y_origin=None, "
          "Tensor? group_index=None, float clamp_limit=0.0) -> (Tensor, Tensor)");
}

TORCH_LIBRARY_IMPL(EXTENSION_MODULE_NAME, PrivateUse1, m)
{
    m.impl("swiglu_group_backward", SwigluGroupBackwardNpu);
}

} // namespace SwigluGroupBackward
} // namespace ascend_ops
