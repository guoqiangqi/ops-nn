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

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "aclnn_common.h"

namespace cann_ops_nn {
namespace matmul {
namespace {
constexpr const char* FMM_WITH_SCALE_ADD_OP_TYPE = "fmm_with_scale_add";

std::vector<int64_t> InferOutputShape(const at::Tensor& x, const at::Tensor& x2)
{
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dimensions, but got ", x.dim());
    TORCH_CHECK(x2.dim() >= 2, "x2 must have at least 2 dimensions, but got ", x2.dim());
    TORCH_CHECK(x.size(-1) == x2.size(-2), "x and x2 K dimensions must match");

    std::vector<int64_t> outputShape;
    const int64_t xBatchDims = x.dim() - 2;
    const int64_t x2BatchDims = x2.dim() - 2;
    const int64_t outputBatchDims = std::max(xBatchDims, x2BatchDims);
    outputShape.reserve(outputBatchDims + 2);
    for (int64_t i = 0; i < outputBatchDims; ++i) {
        const int64_t xIndex = i - (outputBatchDims - xBatchDims);
        const int64_t x2Index = i - (outputBatchDims - x2BatchDims);
        const int64_t xDim = xIndex < 0 ? 1 : x.size(xIndex);
        const int64_t x2Dim = x2Index < 0 ? 1 : x2.size(x2Index);
        TORCH_CHECK(xDim == x2Dim || xDim == 1 || x2Dim == 1, "x and x2 batch dimensions are not broadcastable");
        outputShape.push_back(std::max(xDim, x2Dim));
    }
    outputShape.push_back(x.size(-2));
    outputShape.push_back(x2.size(-1));
    return outputShape;
}

void CheckOptionalScale(const c10::optional<at::Tensor>& scale, const char* name)
{
    if (!scale.has_value() || !scale->defined()) {
        return;
    }
    auto scalarType = scale->scalar_type();
    TORCH_CHECK(scalarType == at::kFloat || scalarType == at::kHalf || scalarType == at::kBFloat16, name,
                " must be float32, float16 or bfloat16");
    TORCH_CHECK(scale->numel() == 1, name, " must be a scalar or one-element tensor");
}

bool IsDefaultScale(const c10::optional<at::Tensor>& scale)
{
    return !scale.has_value() || !scale->defined() || scale->item<double>() == 1.0;
}

void CheckFusedMatmulInputs(const at::Tensor& x, const at::Tensor& x2, const c10::optional<at::Tensor>& x3,
                            c10::string_view fusedOpType)
{
    TORCH_CHECK(x.scalar_type() == x2.scalar_type(), "x and x2 must have the same dtype");
    const bool hasX3 = x3.has_value() && x3->defined();
    const bool supportsX3 = fusedOpType == c10::string_view("add") || fusedOpType == c10::string_view("mul") ||
                            fusedOpType == c10::string_view(FMM_WITH_SCALE_ADD_OP_TYPE);
    if (supportsX3) {
        TORCH_CHECK(hasX3, "x3 must be provided for add, mul or fmm_with_scale_add");
    } else {
        TORCH_CHECK(!hasX3, "x3 is only supported for add, mul or fmm_with_scale_add");
    }
}

void CheckFmmWithScaleAddInputs(const at::Tensor& x, const at::Tensor& x2, const c10::optional<at::Tensor>& bias,
                                const c10::optional<at::Tensor>& x3, c10::string_view fusedOpType)
{
    if (fusedOpType != c10::string_view(FMM_WITH_SCALE_ADD_OP_TYPE)) {
        return;
    }
    TORCH_CHECK(!bias.has_value(), "bias must be None in the fmm_with_scale_add scenario");
    TORCH_CHECK(x3.has_value(), "x3 must be provided in the fmm_with_scale_add scenario");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                "x must be float16 or bfloat16 in the fmm_with_scale_add scenario");
    TORCH_CHECK(x2.scalar_type() == x.scalar_type(),
                "x2 must have the same dtype as x in the fmm_with_scale_add scenario");
    TORCH_CHECK(x3->scalar_type() == x.scalar_type(),
                "x3 must have the same dtype as x in the fmm_with_scale_add scenario");
    TORCH_CHECK(x.dim() == 3, "x must have shape [B, M, K] in the fmm_with_scale_add scenario");
    TORCH_CHECK(x2.dim() == 3, "x2 must have shape [B, K, N] in the fmm_with_scale_add scenario");
    TORCH_CHECK(x3->dim() == 3, "x3 must have shape [B, M, N] in the fmm_with_scale_add scenario");
    TORCH_CHECK(x.is_contiguous() && x2.is_contiguous(),
                "transposed x or x2 is not supported in the fmm_with_scale_add scenario; expected [B, M, K] and "
                "[B, K, N]");
    TORCH_CHECK(x.size(0) == x2.size(0) && x.size(0) == x3->size(0),
                "batch dimensions must match in the fmm_with_scale_add scenario");
    TORCH_CHECK(x.size(2) == x2.size(1), "K dimensions must match in the fmm_with_scale_add scenario");
    TORCH_CHECK(x.size(1) == x3->size(1), "M dimensions must match in the fmm_with_scale_add scenario");
    TORCH_CHECK(x2.size(2) == x3->size(2), "N dimensions must match in the fmm_with_scale_add scenario");
}
} // namespace

at::Tensor fused_matmul(const at::Tensor& x, const at::Tensor& x2, const c10::optional<at::Tensor>& bias,
                        const c10::optional<at::Tensor>& x3, const c10::optional<at::Tensor>& alpha,
                        const c10::optional<at::Tensor>& beta, c10::string_view fusedOpType)
{
    CheckFusedMatmulInputs(x, x2, x3, fusedOpType);
    CheckOptionalScale(alpha, "alpha");
    CheckOptionalScale(beta, "beta");
    const bool alphaIsDefault = IsDefaultScale(alpha);
    const bool betaIsDefault = IsDefaultScale(beta);
    CheckFmmWithScaleAddInputs(x, x2, bias, x3, fusedOpType);

    auto outputOptions = fusedOpType == c10::string_view("16cast32") ? x.options().dtype(at::kFloat) : x.options();
    at::Tensor y = at::empty(InferOutputShape(x, x2), outputOptions);
    std::string fusedOpTypeString(fusedOpType.data(), fusedOpType.size());
    constexpr int8_t cubeMathType = 0;
    c10::optional<at::Tensor> alphaForAclnn = alphaIsDefault ? c10::nullopt : alpha;
    c10::optional<at::Tensor> betaForAclnn = betaIsDefault ? c10::nullopt : beta;
    if (fusedOpType == c10::string_view(FMM_WITH_SCALE_ADD_OP_TYPE)) {
        ACLNN_CMD(aclnnFusedMatmulV2, x, x2, bias, x3, alphaForAclnn, betaForAclnn, fusedOpTypeString, cubeMathType,
                  y);
    } else {
        TORCH_CHECK(alphaIsDefault && betaIsDefault,
                    "non-default alpha or beta requires fused_op_type=fmm_with_scale_add");
        ACLNN_CMD(aclnnFusedMatmul, x, x2, bias, x3, fusedOpTypeString, cubeMathType, y);
    }
    return y;
}

} // namespace matmul
} // namespace cann_ops_nn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("fused_matmul", &cann_ops_nn::matmul::fused_matmul, "FusedMatmul on NPU");
}
