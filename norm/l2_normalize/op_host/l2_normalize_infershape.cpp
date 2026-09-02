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
 * \file l2_normalize_infershape.cpp
 * \brief L2Normalize infershape: y has the shape and dtype of x (one-in-one-out).
 *
 * spec outputs.y: y.shape = x.shape, y.dtype = x.dtype, ND layout, no aliasing.
 * Shape-range propagation follows the same one-in-one-out rule (known-rank dynamic
 * dims only; dynamic rank is not promised).
 */

#include "op_common/log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
static constexpr size_t INPUT_X_IDX = 0;
static constexpr size_t OUTPUT_Y_IDX = 0;

static ge::graphStatus InferShape4L2Normalize(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4L2Normalize.");
    const gert::Shape* x_shape = context->GetInputShape(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    gert::Shape* y_shape = context->GetOutputShape(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    *y_shape = *x_shape;
    OP_LOGD(context, "End to do InferShape4L2Normalize.");
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4L2Normalize(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4L2Normalize");
    context->SetOutputDataType(OUTPUT_Y_IDX, context->GetInputDataType(INPUT_X_IDX));
    OP_LOGD(context, "End to do InferDataType4L2Normalize");
    return GRAPH_SUCCESS;
}

static graphStatus InferShapeRange4L2Normalize(gert::InferShapeRangeContext* context)
{
    OP_LOGD(context, "Begin to do InferShapeRange4L2Normalize");
    auto xShapeRange = context->GetInputShapeRange(INPUT_X_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShapeRange);
    auto yShapeRange = context->GetOutputShapeRange(OUTPUT_Y_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShapeRange);

    const gert::Shape* xMin = xShapeRange->GetMin();
    const gert::Shape* xMax = xShapeRange->GetMax();
    if (xMin == nullptr || xMax == nullptr) {
        OP_LOGD(context, "End to do InferShapeRange4L2Normalize, x shape range is not set.");
        return ge::GRAPH_SUCCESS;
    }
    if (yShapeRange->GetMin() != nullptr && yShapeRange->GetMax() != nullptr) {
        const size_t dimNum = xMax->GetDimNum();
        yShapeRange->GetMin()->SetDimNum(dimNum);
        yShapeRange->GetMax()->SetDimNum(dimNum);
        for (size_t i = 0U; i < dimNum; i++) {
            yShapeRange->GetMin()->SetDim(i, xMin->GetDim(i));
            yShapeRange->GetMax()->SetDim(i, xMax->GetDim(i));
        }
    }
    OP_LOGD(context, "End to do InferShapeRange4L2Normalize");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(L2Normalize)
    .InferShape(InferShape4L2Normalize)
    .InferDataType(InferDataType4L2Normalize)
    .InferShapeRange(InferShapeRange4L2Normalize);
} // namespace ops
