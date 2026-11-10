/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */
#ifndef CROSS_ENTROPY_LOSS_LSE_INFERSHAPE_H
#define CROSS_ENTROPY_LOSS_LSE_INFERSHAPE_H
#include "cross_entropy_loss_lse_common.h"
#include "util/shape_util.h"

namespace optiling::CeLossLse {
inline ge::graphStatus InferForward(gert::InferShapeContext* context)
{
    OP_CHECK_IF(CheckMode(context->GetAttrs()) != ge::GRAPH_SUCCESS || context->GetOptionalInputShape(2) != nullptr ||
                    GetBool(context->GetAttrs(), 4, false),
                OP_LOGE(context, "LSE mode requires reduction=none and no weight/smoothing/z-loss"),
                return ge::GRAPH_FAILED);
    const auto* input = context->GetInputShape(0);
    const auto* target = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, input);
    OP_CHECK_NULL_WITH_CONTEXT(context, target);
    auto* loss = context->GetOutputShape(0);
    auto* logProb = context->GetOutputShape(1);
    auto* zloss = context->GetOutputShape(2);
    auto* lse = context->GetOutputShape(3);
    OP_CHECK_NULL_WITH_CONTEXT(context, loss);
    OP_CHECK_NULL_WITH_CONTEXT(context, logProb);
    OP_CHECK_NULL_WITH_CONTEXT(context, zloss);
    OP_CHECK_NULL_WITH_CONTEXT(context, lse);
    if (Ops::Base::IsUnknownRank(*input) || Ops::Base::IsUnknownRank(*target)) {
        Ops::Base::SetUnknownRank(*loss);
        Ops::Base::SetUnknownRank(*logProb);
        Ops::Base::SetUnknownRank(*lse);
    } else {
        OP_CHECK_IF(input->GetDimNum() != 2 || target->GetDimNum() != 1,
                    OP_LOGE(context, "input must be [N,C], target [N]"), return ge::GRAPH_FAILED);
        const int64_t n = input->GetDim(0);
        OP_CHECK_IF((n >= 0 && target->GetDim(0) >= 0 && n != target->GetDim(0)) || (n > 0 && input->GetDim(1) == 0),
                    OP_LOGE(context, "mismatched target or empty vocabulary"), return ge::GRAPH_FAILED);
        loss->SetDimNum(1);
        loss->SetDim(0, n);
        *logProb = *input;
        *lse = *loss;
    }
    zloss->SetDimNum(1);
    zloss->SetDim(0, 0);
    if (!GetBool(context->GetAttrs(), RETURN_LOG_PROB_ATTR, true)) {
        logProb->SetDimNum(1);
        logProb->SetDim(0, 0);
    }
    if (!GetBool(context->GetAttrs(), RETURN_LSE_ATTR, false)) {
        lse->SetDimNum(1);
        lse->SetDim(0, 0);
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling::CeLossLse
#endif
