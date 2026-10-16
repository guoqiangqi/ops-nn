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
 * \file mlp_gather_backward_infershape.cpp
 * \brief MlpGatherBackward shape/dtype 推导：gradx 形状为 [grady.dim(0)/topk, grady.dim(1)]，dtype 与 grady 一致
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr size_t MLP_GATHER_BACKWARD_INPUT_GRADY_INDEX = 0;
static constexpr size_t MLP_GATHER_BACKWARD_OUTPUT_GRADX_INDEX = 0;
static constexpr size_t MLP_GATHER_BACKWARD_ATTR_TOPK_INDEX = 0;

static graphStatus InferShape4MlpGatherBackward(gert::InferShapeContext* context)
{
    const gert::Shape* gradyShape = context->GetInputShape(MLP_GATHER_BACKWARD_INPUT_GRADY_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradyShape);
    gert::Shape* gradxShape = context->GetOutputShape(MLP_GATHER_BACKWARD_OUTPUT_GRADX_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradxShape);

    int64_t gradxDimNum = gradyShape->GetDimNum();
    if (gradxDimNum != 2) {
        OP_LOGE(context->GetNodeName(), "Dim of grady must be 2, but got %ld.", gradxDimNum);
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto topkPtr = attrs->GetAttrPointer<int64_t>(MLP_GATHER_BACKWARD_ATTR_TOPK_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, topkPtr);
    int64_t topk = *topkPtr;
    if (topk <= 0) {
        OP_LOGE(context->GetNodeName(), "topk must be positive, but got %ld.", topk);
        return ge::GRAPH_FAILED;
    }

    gradxShape->SetDimNum(2);
    gradxShape->SetDim(0, gradyShape->GetDim(0) / topk);
    gradxShape->SetDim(1, gradyShape->GetDim(1));
    return ge::GRAPH_SUCCESS;
}

static graphStatus InferDataType4MlpGatherBackward(gert::InferDataTypeContext* context)
{
    auto gradyDtype = context->GetInputDataType(MLP_GATHER_BACKWARD_INPUT_GRADY_INDEX);
    context->SetOutputDataType(MLP_GATHER_BACKWARD_OUTPUT_GRADX_INDEX, gradyDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpGatherBackward)
    .InferShape(InferShape4MlpGatherBackward)
    .InferDataType(InferDataType4MlpGatherBackward);
} // namespace ops
