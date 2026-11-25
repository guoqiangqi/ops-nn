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
 * \file apply_adam_w_v2_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace ops {
static ge::graphStatus InferShape4ApplyAdamWV2(gert::InferShapeContext* context)
{
    OP_LOGD(context, "Begin to do InferShape4ApplyAdamWV2");
    const gert::Shape* varShape = context->GetInputShape(0);
    const gert::Shape* mShape = context->GetInputShape(1);
    const gert::Shape* vShape = context->GetInputShape(2);
    const gert::Shape* gradShape = context->GetInputShape(3);
    const gert::Shape* stepShape = context->GetInputShape(4);
    const gert::Shape* mgnShape = context->GetOptionalInputShape(5);
    if (varShape == nullptr || mShape == nullptr || vShape == nullptr || gradShape == nullptr || stepShape == nullptr) {
        OP_LOGE(context, "Get input shape failed, input shape must not be nullptr.");
        return ge::GRAPH_FAILED;
    }
    if (*mShape != *varShape || *vShape != *varShape || *gradShape != *varShape) {
        OP_LOGE(context, "The shapes of m, v, grad must be the same as that of var.");
        return ge::GRAPH_FAILED;
    }
    if (stepShape->GetShapeSize() != 1) {
        OP_LOGE(context, "Step should be a scalar(0D) or have shape size 1.");
        return ge::GRAPH_FAILED;
    }
    if (mgnShape != nullptr && *mgnShape != *varShape) {
        OP_LOGE(context, "The shape of max_grad_norm must be the same as that of var.");
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outVar = context->GetOutputShape(0);
    gert::Shape* outM = context->GetOutputShape(1);
    gert::Shape* outV = context->GetOutputShape(2);
    gert::Shape* outMgn = context->GetOutputShape(3);
    if (outVar == nullptr || outM == nullptr || outV == nullptr || outMgn == nullptr) {
        OP_LOGE(context, "Get output shape failed, output shape must not be nullptr.");
        return ge::GRAPH_FAILED;
    }
    *outVar = *varShape;
    *outM = *varShape;
    *outV = *varShape;
    *outMgn = *varShape;
    OP_LOGD(context, "End to do InferShape4ApplyAdamWV2");
    return GRAPH_SUCCESS;
}

static graphStatus InferDataType4ApplyAdamWV2(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataType4ApplyAdamWV2");
    auto varDtype = context->GetInputDataType(0);
    auto gradDtype = context->GetInputDataType(3);
    context->SetOutputDataType(0, varDtype);
    context->SetOutputDataType(1, varDtype);
    context->SetOutputDataType(2, varDtype);
    context->SetOutputDataType(3, gradDtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyAdamWV2).InferShape(InferShape4ApplyAdamWV2).InferDataType(InferDataType4ApplyAdamWV2);
} // namespace ops
