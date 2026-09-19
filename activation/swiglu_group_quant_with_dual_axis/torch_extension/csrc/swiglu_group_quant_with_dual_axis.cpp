/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_quant_with_dual_axis.cpp
 * \brief Torch binding of the forward-only SwigluGroupQuantWithDualAxis operator.
 */

#include <cmath>
#include <limits>
#include <vector>
#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn::activation {
namespace {
constexpr int64_t kMxQuantMode = 1;
constexpr int64_t kMinRank = 2;
constexpr int64_t kMaxRank = 8;

int64_t CheckedMul(int64_t lhs, int64_t rhs)
{
    TORCH_CHECK(lhs > 0 && rhs > 0 && lhs <= std::numeric_limits<int64_t>::max() / rhs,
                "canonical shape exceeds int64");
    return lhs * rhs;
}

std::pair<int64_t, int64_t> CanonicalGeometry(const at::Tensor& x)
{
    TORCH_CHECK(x.dim() >= kMinRank && x.dim() <= kMaxRank, "x rank must be in [2,8]");
    int64_t rows = 1;
    for (int64_t i = 0; i < x.dim(); ++i) {
        TORCH_CHECK(x.size(i) > 0, "x dimensions must be positive");
        if (i + 1 < x.dim()) {
            rows = CheckedMul(rows, x.size(i));
        }
    }
    TORCH_CHECK(x.size(-1) % 64 == 0, "x split dimension must be divisible by 64");
    const int64_t cols = x.size(-1) / 2;
    TORCH_CHECK(cols >= 32, "H must be at least 32");
    return {rows, cols};
}

void CheckNpu(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined() && torch_npu::utils::is_npu(tensor), name, " must be a defined NPU tensor");
}

c10::optional<at::Tensor> ContiguousOptional(const c10::optional<at::Tensor>& tensor)
{
    if (!tensor.has_value() || !tensor->defined()) {
        return c10::nullopt;
    }
    return tensor->contiguous();
}

at::ScalarType GetOutputScalarType(aclDataType dtype)
{
    if (dtype == ACL_FLOAT8_E5M2) {
        return at::ScalarType::Float8_e5m2;
    }
    TORCH_CHECK(dtype == ACL_FLOAT8_E4M3FN, "dst_type must select FLOAT8_E5M2 or FLOAT8_E4M3FN");
    return at::ScalarType::Float8_e4m3fn;
}
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> swiglu_group_quant_with_dual_axis(
    const at::Tensor& x, const c10::optional<at::Tensor>& weight, const c10::optional<at::Tensor>& groupIndex,
    int64_t dstType, int64_t quantMode, double clampLimit, bool outputOrigin, double alpha, double bias)
{
    CheckNpu(x, "x");
    TORCH_CHECK(!x.requires_grad() && (!weight.has_value() || !weight->defined() || !weight->requires_grad()),
                "swiglu_group_quant_with_dual_axis is forward-only and does not support autograd");
    TORCH_CHECK(x.scalar_type() == at::ScalarType::Half || x.scalar_type() == at::ScalarType::BFloat16,
                "x must be float16 or bfloat16");
    TORCH_CHECK(quantMode == kMxQuantMode, "quant_mode must be 1");
    TORCH_CHECK(std::isfinite(alpha) && alpha > 0.0 && std::isfinite(bias),
                "alpha must be positive and alpha/bias must be finite");
    TORCH_CHECK(std::isfinite(clampLimit) && (clampLimit == -1.0 || clampLimit > 0.0),
                "clamp_limit must be -1 or positive");

    const aclDataType outputAclType = GetAclDataType(dstType);
    const auto outputScalarType = GetOutputScalarType(outputAclType);
    const auto [rows, cols] = CanonicalGeometry(x);
    auto xContiguous = x.contiguous();
    auto weightContiguous = ContiguousOptional(weight);
    if (weightContiguous.has_value()) {
        CheckNpu(*weightContiguous, "weight");
        const auto weightType = weightContiguous->scalar_type();
        TORCH_CHECK(weightContiguous->dim() >= 1 && weightContiguous->dim() <= kMaxRank,
                    "weight rank must be in [1,8]");
        TORCH_CHECK((weightType == at::ScalarType::Half || weightType == at::ScalarType::BFloat16 ||
                     weightType == at::ScalarType::Float) &&
                        weightContiguous->numel() == rows,
                    "weight must be float16, bfloat16 or float32 with T elements");
    }

    int64_t groups = 1;
    bool hasGroup = false;
    auto groupContiguous = ContiguousOptional(groupIndex);
    if (groupContiguous.has_value()) {
        CheckNpu(*groupContiguous, "group_index");
        TORCH_CHECK(groupContiguous->scalar_type() == at::ScalarType::Long && groupContiguous->dim() == 1 &&
                        groupContiguous->numel() > 0,
                    "group_index must be a non-empty int64 vector");
        groups = groupContiguous->numel();
        hasGroup = true;
    }
    TORCH_CHECK(!weightContiguous.has_value() || hasGroup, "weight is only supported when group_index is provided");

    auto yOptions = x.options().dtype(outputScalarType);
    auto scaleOptions = x.options().dtype(at::ScalarType::Float8_e8m0fnu);
    auto yShape = hasGroup ? std::vector<int64_t>{rows, cols} : x.sizes().vec();
    yShape.back() = cols;
    auto scale1Shape = yShape;
    scale1Shape.back() = (cols + 63) / 64;
    scale1Shape.push_back(2);
    auto scale2Shape = yShape;
    scale2Shape[scale2Shape.size() - 2] = hasGroup ? rows / 64 + groups : (x.size(-2) + 63) / 64;
    scale2Shape.push_back(2);
    at::Tensor y1 = at::empty(yShape, yOptions);
    at::Tensor mxScale1 = at::empty(scale1Shape, scaleOptions);
    at::Tensor y2 = at::empty(yShape, yOptions);
    at::Tensor mxScale2 = at::empty(scale2Shape, scaleOptions);
    at::Tensor yOrigin = outputOrigin ? at::empty(yShape, x.options()) : at::empty({0}, x.options());

    TensorWrapper y1Wrapper{y1, outputAclType};
    TensorWrapper scale1Wrapper{mxScale1, ACL_FLOAT8_E8M0};
    TensorWrapper y2Wrapper{y2, outputAclType};
    TensorWrapper scale2Wrapper{mxScale2, ACL_FLOAT8_E8M0};
    TensorWrapper originWrapper{yOrigin, ConvertToAclDataType(yOrigin.scalar_type())};
    ACLNN_CMD(aclnnSwigluGroupQuantWithDualAxis, xContiguous, weightContiguous, groupContiguous, outputAclType,
              quantMode, clampLimit, outputOrigin, alpha, bias, y1Wrapper, scale1Wrapper, y2Wrapper, scale2Wrapper,
              originWrapper);
    return {y1, mxScale1, y2, mxScale2, yOrigin};
}
} // namespace cann_ops_nn::activation

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swiglu_group_quant_with_dual_axis", &cann_ops_nn::activation::swiglu_group_quant_with_dual_axis,
          "SwigluGroupQuantWithDualAxis forward on NPU");
}
