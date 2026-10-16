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
 * \file mlp_chunk_sum_exp_infershape.cpp
 * \brief MlpChunkSumExp shape/dtype 推导：local_sum_exp=[bs]，logits_submax/exp_logits 与 logits 同形
 */
#include "log/log.h"
#include "register/op_impl_registry.h"

using namespace ge;
namespace ops {
static constexpr size_t SUMEXP_IN_LOGITS = 0;
static constexpr size_t SUMEXP_IN_LOGITS_MAX = 1;
static constexpr size_t SUMEXP_OUT_LOCAL_SUM_EXP = 0;
static constexpr size_t SUMEXP_OUT_LOGITS_SUBMAX = 1;
static constexpr size_t SUMEXP_OUT_EXP_LOGITS = 2;

static ge::graphStatus InferShape4MlpChunkSumExp(gert::InferShapeContext* context)
{
    const gert::Shape* logitsShape = context->GetInputShape(SUMEXP_IN_LOGITS);
    const gert::Shape* logitsMaxShape = context->GetInputShape(SUMEXP_IN_LOGITS_MAX);
    gert::Shape* localSumExpShape = context->GetOutputShape(SUMEXP_OUT_LOCAL_SUM_EXP);
    gert::Shape* logitsSubmaxShape = context->GetOutputShape(SUMEXP_OUT_LOGITS_SUBMAX);
    gert::Shape* expLogitsShape = context->GetOutputShape(SUMEXP_OUT_EXP_LOGITS);
    OP_CHECK_NULL_WITH_CONTEXT(context, logitsShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, logitsMaxShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, localSumExpShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, logitsSubmaxShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, expLogitsShape);

    *localSumExpShape = *logitsMaxShape;
    *logitsSubmaxShape = *logitsShape;
    *expLogitsShape = *logitsShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MlpChunkSumExp(gert::InferDataTypeContext* context)
{
    const auto logitsDtype = context->GetInputDataType(SUMEXP_IN_LOGITS);
    context->SetOutputDataType(SUMEXP_OUT_LOCAL_SUM_EXP, logitsDtype);
    context->SetOutputDataType(SUMEXP_OUT_LOGITS_SUBMAX, logitsDtype);
    context->SetOutputDataType(SUMEXP_OUT_EXP_LOGITS, logitsDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MlpChunkSumExp).InferShape(InferShape4MlpChunkSumExp).InferDataType(InferDataType4MlpChunkSumExp);
} // namespace ops
