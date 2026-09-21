/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO THE NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include "aclnn_common.h"

namespace cann_ops_nn::activation {
namespace {
constexpr int64_t FP8_E5M2 = 35;
constexpr int64_t FP8_E4M3FN = 36;

void CheckNpu(const at::Tensor& tensor, const char* name)
{
    TORCH_CHECK(tensor.defined() && torch_npu::utils::is_npu(tensor), name, " must be an NPU tensor");
}

c10::SymInt Product(c10::SymIntArrayRef sizes, int64_t end)
{
    c10::SymInt result = 1;
    for (int64_t i = 0; i < end; ++i) {
        result *= sizes[i];
    }
    return result;
}

void CheckGroupValues(const at::Tensor& groupIndex, int64_t totalRows)
{
    const at::Tensor groupIndexCpu = groupIndex.contiguous().cpu();
    const auto* values = groupIndexCpu.data_ptr<int64_t>();
    int64_t previousEndpoint = 0;
    for (int64_t group = 0; group < groupIndexCpu.numel(); ++group) {
        const int64_t endpoint = values[group];
        TORCH_CHECK(endpoint > previousEndpoint && endpoint <= totalRows,
                    "group_index must be strictly increasing and within (0, total_rows]");
        previousEndpoint = endpoint;
    }
    TORCH_CHECK(previousEndpoint == totalRows, "group_index last endpoint must equal total_rows");
}

c10::SymInt CheckGroups(const c10::optional<at::Tensor>& groupIndex, const c10::SymInt& totalRows)
{
    if (!groupIndex.has_value() || !groupIndex->defined()) {
        return 1;
    }
    CheckNpu(*groupIndex, "group_index");
    TORCH_CHECK(
        groupIndex->scalar_type() == at::kLong && groupIndex->dim() == 1 && groupIndex->sym_numel() > 0,
        "group_index must be a non-empty 1D int64 tensor");
    // Dynamic graph mode cannot materialize totalRows or copy group_index without
    // specializing the graph, so value validation is limited to concrete eager calls.
    if (!totalRows.is_symbolic()) {
        CheckGroupValues(*groupIndex, totalRows.expect_int());
    }
    return groupIndex->sym_numel();
}
} // namespace

std::vector<at::Tensor> swiglu_group_dual_quant_backward(
    const at::Tensor& gradY,
    const at::Tensor& x,
    const c10::optional<at::Tensor>& weight,
    const c10::optional<at::Tensor>& yOrigin,
    const c10::optional<at::Tensor>& groupIndex,
    double clampLimit,
    double alpha,
    double bias,
    int64_t quantMode,
    int64_t dstType)
{
    CheckNpu(gradY, "grad_y");
    CheckNpu(x, "x");
    // Host tiling validates dtype, shape and attribute ranges. Keep only the rank
    // guard required to construct the -2-axis output shape below.
    TORCH_CHECK(x.dim() >= 2, "x must have at least 2 dimensions");

    const c10::SymInt totalRows = Product(x.sym_sizes(), x.dim() - 1);
    const c10::SymInt groups = CheckGroups(groupIndex, totalRows);
    const bool hasGroup = groupIndex.has_value() && groupIndex->defined();
    const bool hasWeight = weight.has_value() && weight->defined();
    const bool hasYOrigin = yOrigin.has_value() && yOrigin->defined();
    TORCH_CHECK(hasWeight == hasYOrigin, "weight and y_origin must be provided together");

    c10::optional<at::Tensor> weightC = c10::nullopt;
    c10::optional<at::Tensor> yOriginC = c10::nullopt;
    if (hasWeight) {
        CheckNpu(*weight, "weight");
        CheckNpu(*yOrigin, "y_origin");
        weightC = weight->contiguous();
        yOriginC = yOrigin->contiguous();
    }

    c10::optional<at::Tensor> groupC =
        hasGroup ? c10::optional<at::Tensor>(groupIndex->contiguous()) : c10::nullopt;
    at::Tensor gradYC = gradY.contiguous();
    at::Tensor xC = x.contiguous();

    const bool useE5M2 = dstType == FP8_E5M2;
    const auto fp8Type = useE5M2 ? at::ScalarType::Float8_e5m2 : at::ScalarType::Float8_e4m3fn;
    const auto fp8AclType = useE5M2 ? ACL_FLOAT8_E5M2 : ACL_FLOAT8_E4M3FN;
    auto fp8Options = x.options().dtype(fp8Type);
    auto scaleOptions = x.options().dtype(at::ScalarType::Float8_e8m0fnu);
    const c10::SymInt width = x.sym_size(-1);

    at::Tensor y1 = at::empty_symint(x.sym_sizes(), fp8Options);
    std::vector<c10::SymInt> scale1Shape(x.sym_sizes().begin(), x.sym_sizes().end() - 1);
    scale1Shape.push_back((width + 63) / 64);
    scale1Shape.push_back(2);
    at::Tensor scale1 = at::empty_symint(scale1Shape, scaleOptions);
    at::Tensor y2 = at::empty_symint(x.sym_sizes(), fp8Options);
    // NPU zero_ does not support E8M0; zero the byte storage, then reinterpret its bits.
    std::vector<c10::SymInt> scale2Shape;
    if (hasGroup) {
        scale2Shape = {totalRows / 64 + groups, width, 2};
    } else {
        scale2Shape.assign(x.sym_sizes().begin(), x.sym_sizes().end() - 2);
        scale2Shape.push_back((x.sym_size(-2) + 63) / 64);
        scale2Shape.push_back(width);
        scale2Shape.push_back(2);
    }
    at::Tensor scale2 = at::zeros_symint(scale2Shape, x.options().dtype(at::kByte))
                            .view(at::ScalarType::Float8_e8m0fnu);

    c10::optional<at::Tensor> gradWeightOut = c10::nullopt;
    at::Tensor gradWeight;
    if (hasWeight) {
        gradWeight = at::empty_symint(weight->sym_sizes(), weight->options());
        gradWeightOut = gradWeight;
    }

    TensorWrapper y1W = {y1, fp8AclType};
    TensorWrapper scale1W = {scale1, ACL_FLOAT8_E8M0};
    TensorWrapper y2W = {y2, fp8AclType};
    TensorWrapper scale2W = {scale2, ACL_FLOAT8_E8M0};
    ACLNN_CMD(aclnnSwigluGroupQuantBackward,
              gradYC, xC, weightC, yOriginC, groupC, clampLimit, alpha, bias, quantMode, dstType,
              y1W, scale1W, y2W, scale2W, gradWeightOut);

    std::vector<at::Tensor> outputs = {y1, scale1, y2, scale2};
    if (hasWeight) {
        outputs.emplace_back(gradWeight);
    }
    return outputs;
}
} // namespace cann_ops_nn::activation

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("swiglu_group_dual_quant_backward",
          &cann_ops_nn::activation::swiglu_group_dual_quant_backward,
          "swiglu_group_dual_quant_backward on NPU");
}
