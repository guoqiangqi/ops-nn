/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {

static int64_t CalculateOutputW(int64_t inputW, int64_t padL, int64_t padR, int64_t ksize, int64_t strides,
                                bool ceilMode)
{
    int64_t outputW = ceilMode ? (inputW + padL + padR - ksize + strides - 1) / strides + 1
                               : ((inputW + padL + padR) - ksize) / strides + 1;
    if (padL && ((outputW - 1) * strides) >= (inputW + padL)) {
        outputW--;
    }
    return outputW;
}

static ge::graphStatus InferShape4AvgPool1DAvgMatrix(gert::InferShapeContext *context)
{
    const gert::Shape *inputShape = context->GetInputShape(0);
    auto *outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    OP_CHECK_IF(inputShape->GetDimNum() < 4, OP_LOGE(context->GetNodeName(), "input dims must >= 4"),
                return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const auto *ksize = attrs->GetAttrPointer<int64_t>(0);
    const auto *strides = attrs->GetAttrPointer<int64_t>(1);
    const auto *pads = attrs->GetAttrPointer<gert::ContinuousVector>(2);
    const auto *ceilMode = attrs->GetAttrPointer<bool>(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, ksize);
    OP_CHECK_NULL_WITH_CONTEXT(context, strides);
    OP_CHECK_NULL_WITH_CONTEXT(context, pads);
    OP_CHECK_NULL_WITH_CONTEXT(context, ceilMode);
    OP_CHECK_IF(*strides == 0, OP_LOGE(context->GetNodeName(), "strides should not be 0"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(pads->GetSize() < 2, OP_LOGE(context->GetNodeName(), "pads size must >= 2"), return ge::GRAPH_FAILED);

    int64_t inputW = inputShape->GetDim(3);
    int64_t outputW = inputW;
    if (inputW != ge::UNKNOWN_DIM) {
        const auto *padsData = static_cast<const int64_t *>(pads->GetData());
        outputW = CalculateOutputW(inputW, padsData[0], padsData[1], *ksize, *strides, *ceilMode);
    }

    outputShape->SetDimNum(4);
    outputShape->SetDim(0, 1);
    outputShape->SetDim(1, 16);
    outputShape->SetDim(2, 1);
    outputShape->SetDim(3, outputW);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AvgPool1DAvgMatrix).InferShape(InferShape4AvgPool1DAvgMatrix);

static ge::graphStatus InferDataType4AvgPool1DAvgMatrix(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP(AvgPool1DAvgMatrix).InferDataType(InferDataType4AvgPool1DAvgMatrix);

} // namespace ops
