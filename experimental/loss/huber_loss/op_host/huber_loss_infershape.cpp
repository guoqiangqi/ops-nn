/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/huber_loss_tiling_data.h"

namespace ops {
static bool SameShape(const gert::Shape* left, const gert::Shape* right)
{
    if (left->GetDimNum() != right->GetDimNum())
        return false;
    for (size_t i = 0; i < left->GetDimNum(); ++i)
        if (left->GetDim(i) != right->GetDim(i))
            return false;
    return true;
}

static ge::graphStatus InferShapeHuberLoss(gert::InferShapeContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const auto* input = context->GetInputShape(0);
    const auto* target = context->GetInputShape(1);
    auto* output = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input);
    OP_CHECK_NULL_WITH_CONTEXT(context, target);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);
    OP_CHECK_IF(!SameShape(input, target), OP_LOGE(context, "HuberLoss requires equal input shapes"),
                return ge::GRAPH_FAILED);

    const int32_t reduction = huber_loss_host::GetReductionTypeFromContext(context);
    if (reduction < 0) {
        OP_LOGE(context, "Invalid reduction attr");
        return ge::GRAPH_FAILED;
    }
    if (reduction == 0) {
        *output = *input;
    } else {
        // sum/mean 输出为 0 维标量。
        output->SetDimNum(0);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(HuberLoss).InferShape(InferShapeHuberLoss);
} // namespace ops
