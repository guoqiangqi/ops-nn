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
 * \file adaptive_avg_pool2d_grad_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"
#include "platform/platform_info.h"

using namespace ge;

namespace {
constexpr size_t Y_GRAD_INDEX = 0;
constexpr size_t OUTPUT_INDEX = 0;
} // namespace

namespace ops {
static ge::graphStatus InferShape4AdaptiveAvgPool2dGrad(gert::InferShapeContext* context)
{
    // input 1: y_grad shape
    const gert::Shape* gradShape = context->GetInputShape(Y_GRAD_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);

    // output shape
    gert::Shape* xGradShape = context->GetOutputShape(OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xGradShape);

    auto attrPtr = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrPtr);
    auto outputSizePtr = attrPtr->GetAttrPointer<gert::ContinuousVector>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputSizePtr);

    size_t outputSizeLen = outputSizePtr->GetSize();
    auto outputSize = static_cast<const int64_t*>(outputSizePtr->GetData());
    OP_CHECK_NULL_WITH_CONTEXT(context, outputSize);

    OP_CHECK_IF(
        outputSizeLen == 0,
        OP_LOGE(context->GetNodeName(), "orig_input_shape is empty."),
        return GRAPH_FAILED);

    gert::Shape outputSizeShape;
    outputSizeShape.SetDimNum(outputSizeLen);
    for (size_t i = 0; i < outputSizeLen; ++i) {
        outputSizeShape.SetDim(i, outputSize[i]);
    }

    // -2：unknown rank，直接设置输出 unknown rank
    if (Ops::Base::IsUnknownRank(outputSizeShape) || Ops::Base::IsUnknownRank(*gradShape)) {
        Ops::Base::SetUnknownRank(*xGradShape);
        return GRAPH_SUCCESS;
    }

    // -1：unknown shape，直接设置输出 unknown shape
    if (Ops::Base::IsUnknownShape(outputSizeShape) || Ops::Base::IsUnknownShape(*gradShape)) {
        Ops::Base::SetUnknownShape(outputSizeLen, *xGradShape);
        return GRAPH_SUCCESS;
    }

    size_t inputDimNum = gradShape->GetDimNum();

    OP_CHECK_IF(
        inputDimNum != outputSizeLen,
        OP_LOGE(
            context->GetNodeName(),
            "Dim number mismatch: grad dim number (%lu) != input dim number(%lu)",
            static_cast<unsigned long>(inputDimNum),
            static_cast<unsigned long>(outputSizeLen)),
        return GRAPH_FAILED);

    for (int64_t i = 0; i < static_cast<int64_t>(outputSizeLen); i++) {
        OP_CHECK_IF(
            outputSize[i] <= 0,
            OP_LOGE(context->GetNodeName(), "the value(%ld) is invalid for orig_input_shape", outputSize[i]),
            return GRAPH_FAILED);
    }

    // 维度数赋值
    xGradShape->SetDimNum(outputSizeLen);

    // 输出shape赋值+0维度校验
    for (size_t i = 0; i < outputSizeLen; ++i) {
        xGradShape->SetDim(i, outputSize[i]);
    }

    return GRAPH_SUCCESS;
}

static graphStatus InferDtype4AdaptiveAvgPool2dGrad(gert::InferDataTypeContext* context)
{
    auto gradDataType = context->GetInputDataType(Y_GRAD_INDEX);

    // 校验数据类型合法性
    OP_CHECK_IF(
        (gradDataType != ge::DT_FLOAT) && (gradDataType != ge::DT_FLOAT16) && (gradDataType != ge::DT_BF16),
        OP_LOGE(context->GetNodeName(), "Data type invalid: x(%d), expect fp32/fp16/bf16.", gradDataType),
        return ge::GRAPH_FAILED);

    context->SetOutputDataType(OUTPUT_INDEX, gradDataType);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdaptiveAvgPool2dGrad)
    .InferShape(InferShape4AdaptiveAvgPool2dGrad)
    .InferDataType(InferDtype4AdaptiveAvgPool2dGrad);
} // namespace ops