/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file soft_margin_loss_grad_v2_infershape.cpp
 * \brief infershape for soft_margin_loss_grad_v2 operator
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {

static constexpr int64_t IDX_0 = 0;
static constexpr int64_t IDX_1 = 1;
static constexpr int64_t IDX_2 = 2;

static ge::graphStatus InferShape4soft_margin_loss_grad_v2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4soft_margin_loss_grad_v2");

    auto xShape = context->GetInputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    auto outShape = context->GetOutputShape(IDX_0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);

    *outShape = *xShape;
    auto yShape = context->GetInputShape(IDX_1);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);
    auto zShape = context->GetInputShape(IDX_2);
    OP_CHECK_NULL_WITH_CONTEXT(context, zShape);
    OP_CHECK_IF((*xShape != *yShape) || (*xShape != *zShape),
                OP_LOGE(context->GetNodeName(), "x, y and z must have the same shape."),
                return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "End to do InferShape4soft_margin_loss_grad_v2");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4soft_margin_loss_grad_v2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferDataType4soft_margin_loss_grad_v2");

    auto inputType = context->GetInputDataType(IDX_0);

    context->SetOutputDataType(IDX_0, inputType);

    OP_LOGD(context->GetNodeName(), "End to do InferDataType4soft_margin_loss_grad_v2");

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SoftMarginLossGradV2).InferShape(InferShape4soft_margin_loss_grad_v2).InferDataType(InferDataType4soft_margin_loss_grad_v2);
} // namespace ops
