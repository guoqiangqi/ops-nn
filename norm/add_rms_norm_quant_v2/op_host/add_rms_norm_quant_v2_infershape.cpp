/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file add_rms_norm_quant_v2_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include <algorithm>

static constexpr int INPUT_X1_IDX = 0;
static constexpr int INPUT_SCALES2_IDX = 4;
static constexpr int OUTPUT_Y1_IDX = 0;
static constexpr int OUTPUT_Y2_IDX = 1;
static constexpr int OUTPUT_X_IDX = 2;
static constexpr int OUTPUT_RES_OUT_IDX = 3;

using namespace ge;

namespace ops {
static ge::graphStatus InferShape4AddRmsNormQuantV2(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4AddRmsNormQuantV2");

    // get input shapes
    const gert::Shape* x1Shape = context->GetInputShape(INPUT_X1_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1Shape);

    // get output shapes
    gert::Shape* y1Shape = context->GetOutputShape(OUTPUT_Y1_IDX);
    gert::Shape* y2Shape = context->GetOutputShape(OUTPUT_Y2_IDX);
    gert::Shape* xShape = context->GetOutputShape(OUTPUT_X_IDX);
    gert::Shape* resOutShape = context->GetOutputShape(OUTPUT_RES_OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, y1Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, y2Shape);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, resOutShape);

    *y1Shape = *x1Shape;

    // y2: if scales2 exists, same as x1; else {1}
    const gert::Shape* scale2Shape = context->GetOptionalInputShape(INPUT_SCALES2_IDX);
    if (nullptr != scale2Shape && (scale2Shape->GetDimNum() != 0)) {
        *y2Shape = *x1Shape;
    } else {
        *y2Shape = gert::Shape({1});
    }

    // x: always set to x1Shape (output always exists in graph)
    *xShape = *x1Shape;

    // resOut: always set to x1Shape (output always exists in graph)
    *resOutShape = *x1Shape;

    OP_LOGD(context, "End to do InferShape4AddRmsNormQuantV2");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4AddRmsNormQuantV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4AddRmsNormQuantV2");

    // V2: y1 and y2 are always INT8
    context->SetOutputDataType(OUTPUT_Y1_IDX, ge::DT_INT8);
    context->SetOutputDataType(OUTPUT_Y2_IDX, ge::DT_INT8);
    context->SetOutputDataType(OUTPUT_X_IDX, context->GetInputDataType(INPUT_X1_IDX));
    context->SetOutputDataType(OUTPUT_RES_OUT_IDX, context->GetInputDataType(INPUT_X1_IDX));

    OP_LOGD(context, "End to do InferDataType4AddRmsNormQuantV2");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AddRmsNormQuantV2).InferShape(InferShape4AddRmsNormQuantV2).InferDataType(InferDataType4AddRmsNormQuantV2);
} // namespace ops
