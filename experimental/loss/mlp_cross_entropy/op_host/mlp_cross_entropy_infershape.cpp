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
 * \file mlp_cross_entropy_infershape.cpp
 * \brief MlpCrossEntropy shape/dtype 推导：loss=[bs]（与 target 同形），grad 与 logits 同形
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static constexpr size_t CE_IN_LOGITS = 0;
static constexpr size_t CE_IN_TARGET = 1;
static constexpr size_t CE_OUT_LOSS = 0;
static constexpr size_t CE_OUT_GRAD = 1;

static ge::graphStatus InferShape4MlpCrossEntropy(gert::InferShapeContext* context)
{
    const gert::Shape* logitsShape = context->GetInputShape(CE_IN_LOGITS);
    const gert::Shape* targetShape = context->GetInputShape(CE_IN_TARGET);
    gert::Shape* lossShape = context->GetOutputShape(CE_OUT_LOSS);
    gert::Shape* gradShape = context->GetOutputShape(CE_OUT_GRAD);
    OP_CHECK_NULL_WITH_CONTEXT(context, logitsShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, lossShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);

    *lossShape = *targetShape;
    *gradShape = *logitsShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MlpCrossEntropy(gert::InferDataTypeContext* context)
{
    const auto logitsDtype = context->GetInputDataType(CE_IN_LOGITS);
    context->SetOutputDataType(CE_OUT_LOSS, logitsDtype);
    context->SetOutputDataType(CE_OUT_GRAD, logitsDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpCrossEntropy).InferShape(InferShape4MlpCrossEntropy).InferDataType(InferDataType4MlpCrossEntropy);
} // namespace ops
