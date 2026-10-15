/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You should not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_cross_entropy_loss_with_max_sum_infershape.cpp
 * \brief InferShape for FusedCrossEntropyLossWithMaxSum
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "op_api/runtime2_util_nn.h"

using namespace Ops::Base;
using namespace ge;
namespace ops {
constexpr size_t input_logits_max_index = 0;
constexpr size_t input_vocab_index = 5;
constexpr size_t output_loss_index = 0;
constexpr size_t output_softmax_index = 1;

static graphStatus InferShape4FusedCrossEntropyLossWithMaxSum(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShape4FusedCrossEntropyLossWithMaxSum.");

    const gert::Shape* logitsMaxShape = context->GetInputShape(input_logits_max_index);
    OP_CHECK_NULL_WITH_CONTEXT(context, logitsMaxShape);
    gert::Shape* lossShape = context->GetOutputShape(output_loss_index);
    OP_CHECK_NULL_WITH_CONTEXT(context, lossShape);
    gert::Shape* softmaxShape = context->GetOutputShape(output_softmax_index);
    OP_CHECK_NULL_WITH_CONTEXT(context, softmaxShape);

    *lossShape = *logitsMaxShape;

    const gert::Shape* vocabShape = context->GetInputShape(input_vocab_index);
    if (vocabShape != nullptr) {
        *softmaxShape = *vocabShape;
    } else {
        softmaxShape->SetDimNum(0);
    }

    OP_LOGD(context->GetNodeName(), "End to do InferShape4FusedCrossEntropyLossWithMaxSum.");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedCrossEntropyLossWithMaxSum).InferShape(InferShape4FusedCrossEntropyLossWithMaxSum);
} // namespace ops
