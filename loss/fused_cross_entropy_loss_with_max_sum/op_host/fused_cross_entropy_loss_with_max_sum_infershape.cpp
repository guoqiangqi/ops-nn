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
 * \file fused_cross_entropy_loss_with_max_sum_infershape.cpp
 * \brief InferShape implementation for FusedCrossEntropyLossWithMaxSum
 *
 * loss.shape = logits_max.shape; softmax.shape = vocab_parallel_logits.shape (vocab 缺省时为 0 维)
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {
constexpr size_t IDX_LOGITS_MAX = 0;
constexpr size_t IDX_VOCAB = 5;
constexpr size_t IDX_LOSS = 0;
constexpr size_t IDX_SOFTMAX = 1;

static ge::graphStatus InferShape4FusedCrossEntropyLossWithMaxSum(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin InferShape4FusedCrossEntropyLossWithMaxSum");

    const gert::Shape* logitsMaxShape = context->GetInputShape(IDX_LOGITS_MAX);
    OP_CHECK_NULL_WITH_CONTEXT(context, logitsMaxShape);

    gert::Shape* lossShape = context->GetOutputShape(IDX_LOSS);
    OP_CHECK_NULL_WITH_CONTEXT(context, lossShape);
    gert::Shape* softmaxShape = context->GetOutputShape(IDX_SOFTMAX);
    OP_CHECK_NULL_WITH_CONTEXT(context, softmaxShape);

    *lossShape = *logitsMaxShape;

    const gert::Shape* vocabShape = context->GetOptionalInputShape(IDX_VOCAB);
    if (vocabShape != nullptr) {
        *softmaxShape = *vocabShape;
    } else {
        softmaxShape->SetDimNum(0);
    }

    OP_LOGD(context->GetNodeName(), "End InferShape4FusedCrossEntropyLossWithMaxSum");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedCrossEntropyLossWithMaxSum).InferShape(InferShape4FusedCrossEntropyLossWithMaxSum);

} // namespace ops
