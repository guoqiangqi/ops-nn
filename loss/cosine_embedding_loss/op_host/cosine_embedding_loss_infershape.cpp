/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "graph/utils/type_utils.h"
#include "runtime/infer_shape_context.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

#include <limits>
#include <string>

using namespace ge;
namespace ops {
namespace {
constexpr size_t INPUT_X1 = 0;
constexpr size_t INPUT_X2 = 1;
constexpr size_t INPUT_TARGET = 2;
constexpr size_t OUTPUT_Y = 0;
constexpr size_t ATTR_REDUCTION = 1;

bool IsSameShape(const gert::Shape* lhs, const gert::Shape* rhs)
{
    if (lhs->GetDimNum() != rhs->GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs->GetDimNum(); ++i) {
        if (lhs->GetDim(i) != rhs->GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool HasUnknownDim(const gert::Shape* shape)
{
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        if (shape->GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

bool ShapeElements(const gert::Shape* shape, int64_t& elements)
{
    elements = 1;
    for (size_t i = 0; i < shape->GetDimNum(); ++i) {
        const int64_t dim = shape->GetDim(i);
        if (dim <= 0) {
            return false;
        }
        if (elements > std::numeric_limits<int64_t>::max() / dim) {
            return false;
        }
        elements *= dim;
    }
    return true;
}

bool BatchElements(const gert::Shape* shape, int64_t& elements)
{
    elements = 1;
    if (shape->GetDimNum() <= 1) {
        return true;
    }
    for (size_t i = 0; i + 1 < shape->GetDimNum(); ++i) {
        const int64_t dim = shape->GetDim(i);
        if (dim <= 0) {
            return false;
        }
        if (elements > std::numeric_limits<int64_t>::max() / dim) {
            return false;
        }
        elements *= dim;
    }
    return true;
}
} // namespace

// y = batch shape (all dims of x1 except the last / feature dim) for reduction "none";
// scalar for "sum"/"mean".  Rank-1 input [D] is a single sample -> batch shape is scalar.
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
    OP_CHECK_NULL_WITH_CONTEXT(context, reduction);
    if (!IsSameShape(x1_shape, x2_shape)) {
        std::string shapeMsg = Ops::Base::ToString(*x1_shape) + " and " + Ops::Base::ToString(*x2_shape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "x1 and x2", shapeMsg.c_str(),
                                               "x2 shape should match x1");
        return GRAPH_FAILED;
    }
    if (!HasUnknownDim(x1_shape) && !HasUnknownDim(target_shape)) {
        int64_t batchElements = 0;
        int64_t targetElements = 0;
        if (!BatchElements(x1_shape, batchElements) || !ShapeElements(target_shape, targetElements) ||
            batchElements != targetElements) {
            std::string shapeMsg = Ops::Base::ToString(*target_shape);
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "target", shapeMsg.c_str(),
                                                  "target should contain one label for each flattened input row");
            return GRAPH_FAILED;
        }
    }

    if (strcmp(reduction, "none") == 0) {
        const size_t rank = x1_shape->GetDimNum();
        if (rank <= 1) {
            out_shape->SetDimNum(0); // 1-D input -> single sample -> scalar loss
        } else {
            out_shape->SetDimNum(rank - 1);
            for (size_t i = 0; i + 1 < rank; ++i) {
                out_shape->SetDim(i, x1_shape->GetDim(i));
            }
        }
    } else {
        out_shape->SetDimNum(0);
    }
    return GRAPH_SUCCESS;
}

// y is always fp32 (IR: .OUTPUT(y, DT_FLOAT)), regardless of x1/x2 dtype.
static ge::graphStatus InferDataTypeCosineEmbeddingLoss(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CosineEmbeddingLoss)
    .InferShape(InferShapeCosineEmbeddingLoss)
    .InferDataType(InferDataTypeCosineEmbeddingLoss);

} // namespace ops
