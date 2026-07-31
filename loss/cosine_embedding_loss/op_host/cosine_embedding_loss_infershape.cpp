/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

using namespace ge;
namespace ops {
namespace {
constexpr size_t INPUT_X1 = 0;
constexpr size_t INPUT_X2 = 1;
constexpr size_t INPUT_TARGET = 2;
constexpr size_t OUTPUT_Y = 0;
constexpr size_t ATTR_REDUCTION = 1;
constexpr size_t MAX_RANK = 8;

bool ShapeToVector(const gert::Shape* shape, std::vector<int64_t>& dims)
{
    if (shape->GetDimNum() > MAX_RANK) {
        return false;
    }
    dims.clear();
    dims.reserve(shape->GetDimNum());
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        dims.push_back(shape->GetDim(i));
    }
    return true;
}

bool BroadcastDim(int64_t lhs, int64_t rhs, int64_t& out)
{
    if (lhs == rhs) {
        out = lhs;
        return true;
    }
    if (lhs == 1) {
        out = rhs;
        return true;
    }
    if (rhs == 1) {
        out = lhs;
        return true;
    }
    if (lhs < 0 || rhs < 0) {
        out = -1;
        return true;
    }
    return false;
}

bool BroadcastShapes(const std::vector<int64_t>& lhs, const std::vector<int64_t>& rhs, std::vector<int64_t>& out)
{
    const size_t rank = std::max(lhs.size(), rhs.size());
    if (rank > MAX_RANK) {
        return false;
    }
    out.assign(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        const int64_t lhsDim = i < lhs.size() ? lhs[lhs.size() - 1 - i] : 1;
        const int64_t rhsDim = i < rhs.size() ? rhs[rhs.size() - 1 - i] : 1;
        int64_t outDim = 1;
        if (!BroadcastDim(lhsDim, rhsDim, outDim)) {
            return false;
        }
        out[rank - 1 - i] = outDim;
    }
    return true;
}

std::vector<int64_t> ReduceAxis1Shape(const std::vector<int64_t>& xShape)
{
    std::vector<int64_t> reduced;
    reduced.reserve(xShape.size() - 1);
    for (size_t i = 0; i < xShape.size(); ++i) {
        if (i != 1) {
            reduced.push_back(xShape[i]);
        }
    }
    return reduced;
}

void SetShape(gert::Shape* shape, const std::vector<int64_t>& dims)
{
    shape->SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape->SetDim(i, dims[i]);
    }
}
} // namespace

// y = broadcast(remove_axis_1(broadcast(x1, x2)), target) for reduction "none";
// y = [1] for "sum"/"mean".
static ge::graphStatus InferShapeCosineEmbeddingLoss(gert::InferShapeContext* context)
{
    auto x1_shape = context->GetInputShape(INPUT_X1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1_shape);
    auto x2_shape = context->GetInputShape(INPUT_X2);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2_shape);
    auto target_shape = context->GetInputShape(INPUT_TARGET);
    OP_CHECK_NULL_WITH_CONTEXT(context, target_shape);
    auto out_shape = context->GetOutputShape(OUTPUT_Y);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const char* reduction = attrs->GetAttrPointer<char>(ATTR_REDUCTION); // margin(0), reduction(1)
    const char* reductionValue = reduction == nullptr ? "mean" : reduction;
    if (strcmp(reductionValue, "none") != 0 && strcmp(reductionValue, "sum") != 0 &&
        strcmp(reductionValue, "mean") != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "reduction", reductionValue,
                                              "reduction should be none, sum or mean");
        return GRAPH_FAILED;
    }

    if (Ops::Base::IsUnknownRank(*x1_shape) || Ops::Base::IsUnknownRank(*x2_shape) ||
        Ops::Base::IsUnknownRank(*target_shape)) {
        if (strcmp(reductionValue, "none") == 0) {
            Ops::Base::SetUnknownRank(*out_shape);
        } else {
            *out_shape = gert::Shape({1});
        }
        return GRAPH_SUCCESS;
    }

    std::vector<int64_t> x1Dims;
    std::vector<int64_t> x2Dims;
    std::vector<int64_t> targetDims;
    if (!ShapeToVector(x1_shape, x1Dims) || !ShapeToVector(x2_shape, x2Dims) ||
        !ShapeToVector(target_shape, targetDims)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "input", "invalid shape",
                                              "input rank should be <= 8");
        return GRAPH_FAILED;
    }

    std::vector<int64_t> xBroadcastDims;
    if (!BroadcastShapes(x1Dims, x2Dims, xBroadcastDims)) {
        std::string shapeMsg = Ops::Base::ToString(*x1_shape) + " and " + Ops::Base::ToString(*x2_shape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "x1 and x2", shapeMsg.c_str(),
                                               "x1 and x2 should be broadcastable");
        return GRAPH_FAILED;
    }
    if (xBroadcastDims.size() < 2) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "x1 and x2",
                                                 std::to_string(xBroadcastDims.size()).c_str(),
                                                 "broadcast rank should be at least 2 for axis=1 reduction");
        return GRAPH_FAILED;
    }

    const std::vector<int64_t> xReducedDims = ReduceAxis1Shape(xBroadcastDims);
    std::vector<int64_t> outputDims;
    if (!BroadcastShapes(xReducedDims, targetDims, outputDims)) {
        std::string shapeMsg = Ops::Base::ToString(*target_shape);
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "target", shapeMsg.c_str(),
                                              "target should be broadcastable with x1/x2 shape after reducing axis 1");
        return GRAPH_FAILED;
    }
    if (strcmp(reductionValue, "none") != 0) {
        *out_shape = gert::Shape({1});
        return GRAPH_SUCCESS;
    }
    SetShape(out_shape, outputDims);
    return GRAPH_SUCCESS;
}

// y is always fp32 (IR: .OUTPUT(y, DT_FLOAT)), regardless of input dtype.
static ge::graphStatus InferDataTypeCosineEmbeddingLoss(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CosineEmbeddingLoss)
    .InferShape(InferShapeCosineEmbeddingLoss)
    .InferDataType(InferDataTypeCosineEmbeddingLoss);

} // namespace ops
