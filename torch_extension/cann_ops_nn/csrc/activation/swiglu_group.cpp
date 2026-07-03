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
#include "aclnn_common.h"

namespace cann_ops_nn {
namespace activation {
namespace {

std::vector<int64_t> GetSwigluOutputShape(const at::Tensor& x)
{
    TORCH_CHECK(x.dim() > 0, "x rank should be greater than 0.");
    TORCH_CHECK(x.size(-1) % 2 == 0, "x last dim should be divisible by 2.");
    std::vector<int64_t> shape(x.sizes().begin(), x.sizes().end());
    shape.back() /= 2;
    return shape;
}

}  // namespace

at::Tensor SwigluGroup(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& groupIndex,
    double clampLimit)
{
    TORCH_CHECK(torch_npu::utils::is_npu(x), "x must be on NPU device.");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kFloat,
                "x dtype should be float16, bfloat16 or float32.");
    if (weight.has_value()) {
        TORCH_CHECK(weight.value().scalar_type() == at::kFloat, "weight dtype should be float32.");
    }
    if (groupIndex.has_value()) {
        TORCH_CHECK(groupIndex.value().scalar_type() == at::kLong, "group_index dtype should be int64.");
    }

    auto out = at::empty(GetSwigluOutputShape(x), x.options());
    ACLNN_CMD(aclnnSwigluGroup, x, weight, groupIndex, clampLimit, out);
    return out;
}

}  // namespace activation
}  // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swiglu_group", &cann_ops_nn::activation::SwigluGroup, "SwigluGroup on NPU");
}
