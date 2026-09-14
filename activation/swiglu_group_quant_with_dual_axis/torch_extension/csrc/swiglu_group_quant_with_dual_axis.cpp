/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>
#include <limits>
#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn::activation {
namespace {
constexpr int64_t kDstType = 36;
constexpr int64_t kDual = 5;
constexpr int64_t kMaxRank = 8;

int64_t CheckedMul(int64_t lhs, int64_t rhs)
{
    TORCH_CHECK(lhs > 0 && rhs > 0 && lhs <= std::numeric_limits<int64_t>::max() / rhs,
                "canonical shape exceeds int64");
    return lhs * rhs;
}

std::pair<int64_t, int64_t> CanonicalGeometry(const at::Tensor& x, int64_t dim)
{
    TORCH_CHECK(x.dim() > 0 && x.dim() <= kMaxRank, "x rank must be in [1,8]");
    TORCH_CHECK(dim == -1, "only dim=-1 is supported");
    int64_t rows = 1;
    for (int64_t i = 0; i < x.dim(); ++i) {
        TORCH_CHECK(x.size(i) > 0, "x dimensions must be positive");
        if (i + 1 < x.dim()) {
            rows = CheckedMul(rows, x.size(i));
        }
    }
    TORCH_CHECK(x.size(-1) % 2 == 0, "x split dimension must be even");
    return {rows, x.size(-1) / 2};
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
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> swiglu_group_quant_with_dual_axis(
    const at::Tensor& x, const c10::optional<at::Tensor>& weight, const c10::optional<at::Tensor>& groupIndex,
    const c10::optional<at::Tensor>& scale, int64_t dstType, int64_t quantMode, int64_t blockSize, bool roundScale,
    double clampLimit, double dstTypeMax, bool outputOrigin, int64_t dim, double alpha, double bias, bool interleaved)
{
    CheckNpu(x, "x");
    TORCH_CHECK(!x.requires_grad() && (!weight.has_value() || !weight->defined() || !weight->requires_grad()),
                "swiglu_group_quant_with_dual_axis is forward-only and does not support autograd");
    TORCH_CHECK(x.scalar_type() == at::ScalarType::Half || x.scalar_type() == at::ScalarType::BFloat16,
                "x must be float16 or bfloat16");
    TORCH_CHECK(dstType == kDstType, "dst_type must be 36 (FLOAT8_E4M3FN)");
    TORCH_CHECK(quantMode == kDual, "quant_mode must be 5");
    TORCH_CHECK(blockSize == 0 || blockSize == 32, "block_size must be 0 or 32");
    TORCH_CHECK(roundScale, "round_scale must be true");
    TORCH_CHECK(!interleaved, "interleaved=True is not supported");
    TORCH_CHECK(!scale.has_value() || !scale->defined(), "scale must be None for V2 MX modes");
    TORCH_CHECK(std::isfinite(alpha) && alpha > 0.0 && std::isfinite(bias) && std::isfinite(dstTypeMax),
                "alpha must be positive and alpha/bias/dst_type_max must be finite");
    TORCH_CHECK(std::isfinite(clampLimit) && (clampLimit == -1.0 || clampLimit > 0.0),
                "clamp_limit must be -1 or positive");

    const auto [rows, cols] = CanonicalGeometry(x, dim);
    auto xContiguous = x.contiguous();
    auto weightContiguous = ContiguousOptional(weight);
    if (weightContiguous.has_value()) {
        CheckNpu(*weightContiguous, "weight");
        const auto weightType = weightContiguous->scalar_type();
        TORCH_CHECK((weightType == at::ScalarType::Half || weightType == at::ScalarType::BFloat16 ||
                     weightType == at::ScalarType::Float) && weightContiguous->numel() == rows,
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
    TORCH_CHECK(!weightContiguous.has_value() || hasGroup,
                "weight is only supported when group_index is provided");

    auto yOptions = x.options().dtype(at::ScalarType::Float8_e4m3fn);
    auto scaleOptions = x.options().dtype(at::ScalarType::Float8_e8m0fnu);
    at::Tensor y1 = at::empty({rows, cols}, yOptions);
    at::Tensor mxScale1 = at::empty({rows, (cols + 63) / 64, 2}, scaleOptions);
    at::Tensor y2 = at::empty({rows, cols}, yOptions);
    const int64_t scale2Rows = hasGroup ? rows / 64 + groups : (rows + 63) / 64;
    at::Tensor mxScale2 = at::empty({scale2Rows, cols, 2}, scaleOptions);
    at::Tensor yOrigin = outputOrigin ? at::empty({rows, cols}, x.options()) : at::empty({0}, x.options());

    TensorWrapper y1Wrapper{y1, ACL_FLOAT8_E4M3FN};
    TensorWrapper scale1Wrapper{mxScale1, ACL_FLOAT8_E8M0};
    TensorWrapper y2Wrapper{y2, ACL_FLOAT8_E4M3FN};
    TensorWrapper scale2Wrapper{mxScale2, ACL_FLOAT8_E8M0};
    TensorWrapper originWrapper{yOrigin, ConvertToAclDataType(yOrigin.scalar_type())};
    const c10::optional<at::Tensor> noScale = c10::nullopt;
    aclDataType dstTypeAcl = ACL_FLOAT8_E4M3FN;
    ACLNN_CMD(aclnnSwigluGroupQuantWithDualAxis, xContiguous, weightContiguous, groupContiguous, noScale, dstTypeAcl,
              quantMode, blockSize, roundScale, clampLimit, dstTypeMax, outputOrigin, dim, alpha, bias, interleaved,
              y1Wrapper, scale1Wrapper, y2Wrapper, scale2Wrapper, originWrapper);
    return {y1, mxScale1, y2, mxScale2, yOrigin};
}
} // namespace cann_ops_nn::activation

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swiglu_group_quant_with_dual_axis", &cann_ops_nn::activation::swiglu_group_quant_with_dual_axis,
          "SwigluGroupQuantWithDualAxis forward on NPU");
}
