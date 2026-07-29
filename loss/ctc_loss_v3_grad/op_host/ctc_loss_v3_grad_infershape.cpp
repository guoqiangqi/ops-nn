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
 * \file ctc_loss_v3_grad_infershape.cpp
 * \brief CTCLossV3Grad shape and dtype inference.
 */

#include "error_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;

namespace {
constexpr int64_t GRAD_OUT_IDX = 0;
constexpr int64_t LOG_PROBS_IDX = 1;
constexpr int64_t GRAD_IDX = 0;
} // namespace

namespace ops {
static ge::graphStatus InferShape4CTCLossV3Grad(gert::InferShapeContext* context)
{
    auto logProbsShape = context->GetInputShape(LOG_PROBS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, logProbsShape);
    auto gradShape = context->GetOutputShape(GRAD_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);
    *gradShape = *logProbsShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4CTCLossV3Grad(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(GRAD_IDX, context->GetInputDataType(GRAD_OUT_IDX));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CTCLossV3Grad).InferShape(InferShape4CTCLossV3Grad).InferDataType(InferDataType4CTCLossV3Grad);
} // namespace ops
