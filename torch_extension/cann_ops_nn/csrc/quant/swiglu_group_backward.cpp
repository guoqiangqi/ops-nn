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
#include <aclnn/acl_meta.h>
#include "../common/aclnn_common.h"

extern "C" {
aclnnStatus aclnnSwigluGroupGradGetWorkspaceSize(
    const aclTensor* gradY, const aclTensor* x, const aclTensor* weightOptional,
    const aclTensor* yOriginOptional, const aclTensor* groupIndexOptional,
    const aclScalar* clampLimitOptional, const aclTensor* gradXOut,
    const aclTensor* gradWeightOutOptional, uint64_t* workspaceSize, aclOpExecutor** executor);

aclnnStatus aclnnSwigluGroupGrad(void* workspace, uint64_t workspaceSize,
                                  aclOpExecutor* executor, aclrtStream stream);
}

namespace cann_ops_nn {
namespace quant {

std::tuple<at::Tensor, at::Tensor> swiglu_group_grad(
    const at::Tensor& grad_y,
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& y_origin,
    const c10::optional<at::Tensor>& group_index,
    double clamp_limit)
{
    TORCH_CHECK(grad_y.device().type() == at::kPrivateUse1, "grad_y must be on NPU device");
    TORCH_CHECK(x.device().type() == at::kPrivateUse1, "x must be on NPU device");
    TORCH_CHECK(grad_y.numel() > 0, "grad_y should not be empty");
    TORCH_CHECK(x.numel() > 0, "x should not be empty");
    TORCH_CHECK(x.size(x.dim() - 1) % 2 == 0, "x last dim must be even");
    TORCH_CHECK(clamp_limit >= 0.0, "clamp_limit must be >= 0.0");
    TORCH_CHECK(grad_y.dtype() == at::kHalf || grad_y.dtype() == at::kBFloat16 || grad_y.dtype() == at::kFloat,
                "grad_y should be FLOAT16, BFLOAT16 or FLOAT");

    at::Tensor grad_x = at::empty(x.sizes(), grad_y.options());

    at::Tensor grad_weight;
    if (weight.has_value() && weight.value().defined()) {
        grad_weight = at::empty(weight.value().sizes(), weight.value().options().dtype(at::kFloat));
    } else {
        grad_weight = at::empty({0}, grad_y.options().dtype(at::kFloat));
    }

    c10::optional<at::Scalar> clamp_limit_scalar;
    if (clamp_limit > 0.0) {
        clamp_limit_scalar = at::Scalar(clamp_limit);
    }

    ACLNN_CMD(aclnnSwigluGroupGrad, grad_y, x, weight, y_origin, group_index,
              clamp_limit_scalar, grad_x, grad_weight);

    return std::make_tuple(grad_x, grad_weight);
}

} // namespace quant
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swiglu_group_grad", &cann_ops_nn::quant::swiglu_group_grad,
          "SwigluGroupGrad operator on NPU");
}
