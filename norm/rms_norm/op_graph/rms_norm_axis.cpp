/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Older SDKs omit these GE declarations. Do not recreate private ABI types;
// fusion remains available, while axis registration requires the GE headers.
#if __has_include("register/infer_axis_slice_registry.h") && __has_include("graph/axis_type_info.h")
#include <algorithm>
#include <utility>
#include "register/infer_axis_slice_registry.h"

namespace ge {
namespace {
struct RmsNormShape {
    std::vector<int64_t> x;
    size_t prefix = 0;
};

bool RmsNormShapes(Operator& op, RmsNormShape& shape)
{
    if (op.GetInputsSize() != 2 || op.GetOutputsSize() != 2) {
        return false;
    }
    const auto x = op.GetInputDescByName("x");
    const auto gamma = op.GetInputDescByName("gamma");
    const auto y = op.GetOutputDescByName("y");
    const auto rstd = op.GetOutputDescByName("rstd");
    shape.x = x.GetShape().GetDims();
    const auto g = gamma.GetShape().GetDims();
    const auto floating = [](DataType type) { return type == DT_FLOAT || type == DT_FLOAT16 || type == DT_BF16; };
    if (x.GetFormat() != FORMAT_ND || gamma.GetFormat() != FORMAT_ND || y.GetFormat() != FORMAT_ND ||
        rstd.GetFormat() != FORMAT_ND || !floating(x.GetDataType()) || y.GetDataType() != x.GetDataType() ||
        (gamma.GetDataType() != x.GetDataType() && gamma.GetDataType() != DT_FLOAT) || rstd.GetDataType() != DT_FLOAT ||
        shape.x.empty() || shape.x.size() > 8 || g.empty() || g.size() > shape.x.size() ||
        std::any_of(shape.x.begin(), shape.x.end(), [](int64_t dim) { return dim <= 0; }) ||
        !std::equal(g.rbegin(), g.rend(), shape.x.rbegin()) || y.GetShape().GetDims() != shape.x) {
        return false;
    }
    shape.prefix = shape.x.size() - g.size();
    auto expectedRstd = shape.x;
    std::fill(expectedRstd.begin() + shape.prefix, expectedRstd.end(), 1);
    return rstd.GetShape().GetDims() == expectedRstd;
}

graphStatus RmsNormAxisType(Operator& op, std::vector<AxisTypeInfo>& axes)
{
    RmsNormShape shape;
    if (!RmsNormShapes(op, shape)) {
        return GRAPH_FAILED;
    }
    std::vector<AxisTypeInfo> result;
    for (size_t i = 0; i < shape.prefix; ++i) {
        const auto axis = static_cast<int64_t>(i);
        AxisTypeInfo info;
        info.SetAxisType(AxisType::ELEMENTWISE);
        info.SetRelateInputs({{0, {axis}}});
        info.SetRelateOutputs({{0, {axis}}, {1, {axis}}});
        result.push_back(info);
    }
    axes = std::move(result);
    return GRAPH_SUCCESS;
}

graphStatus RmsNormAxisSlice(Operator& op, const AxisTypeInfo& info, const DataSliceInfo& outputs,
                             DataSliceInfo& inputs)
{
    RmsNormShape shape;
    const auto& related = info.GetRelateInputs();
    if (!inputs.empty() || !RmsNormShapes(op, shape) || info.GetAxisType() != AxisType::ELEMENTWISE ||
        related.size() != 1 || related[0].first != 0 || related[0].second.size() != 1) {
        return GRAPH_FAILED;
    }
    const auto axis = related[0].second[0];
    if (axis < 0 || static_cast<size_t>(axis) >= shape.prefix ||
        info.GetRelateOutputs() != std::vector<CutInfo>{{0, {axis}}, {1, {axis}}} || outputs.size() != 2 ||
        outputs[0].size() != shape.x.size() || outputs[1].size() != shape.x.size() || outputs[0] != outputs[1]) {
        return GRAPH_FAILED;
    }
    for (size_t i = 0; i < shape.x.size(); ++i) {
        if (i != static_cast<size_t>(axis) && !outputs[0][i].empty()) {
            return GRAPH_FAILED;
        }
    }
    const auto& ranges = outputs[0][axis];
    if (ranges.empty() || ranges.size() % 2 != 0) {
        return GRAPH_FAILED;
    }
    // GE slice ranges are closed intervals. Only x's selected prefix axis is
    // sliced; all normalization dimensions and the complete gamma stay intact.
    for (size_t i = 0; i < ranges.size(); i += 2) {
        if (ranges[i] < 0 || ranges[i] > ranges[i + 1] || ranges[i + 1] >= shape.x[axis]) {
            return GRAPH_FAILED;
        }
    }
    inputs = {outputs[0]};
    return GRAPH_SUCCESS;
}
} // namespace

INFER_AXIS_TYPE_INFO_REG(RmsNorm, RmsNormAxisType);
INFER_AXIS_SLICE_FUNC_REG(RmsNorm, RmsNormAxisSlice);
} // namespace ge
#endif
