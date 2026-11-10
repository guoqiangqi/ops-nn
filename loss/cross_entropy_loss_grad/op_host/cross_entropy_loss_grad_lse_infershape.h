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
#ifndef CROSS_ENTROPY_LOSS_GRAD_LSE_INFERSHAPE_H
#define CROSS_ENTROPY_LOSS_GRAD_LSE_INFERSHAPE_H
#include "../../cross_entropy_loss/op_host/cross_entropy_loss_lse_common.h"
#include "util/shape_util.h"

namespace optiling::CeLossLse {
inline ge::graphStatus InferBackward(gert::InferShapeContext* context)
{
    OP_CHECK_IF(CheckMode(context->GetAttrs()) != ge::GRAPH_SUCCESS || context->GetOptionalInputShape(3) != nullptr ||
                    context->GetOptionalInputShape(4) != nullptr,
                OP_LOGE(context, "logits/LSE mode requires reduction=none and no "
                                 "weight/smoothing/z-loss"),
                return ge::GRAPH_FAILED);
    const auto* input = context->GetInputShape(1);
    const auto* target = context->GetInputShape(2);
    const auto* upstream = context->GetInputShape(0);
    const auto* lse = context->GetOptionalInputShape(5);
    auto* output = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input);
    OP_CHECK_NULL_WITH_CONTEXT(context, target);
    OP_CHECK_NULL_WITH_CONTEXT(context, upstream);
    OP_CHECK_NULL_WITH_CONTEXT(context, lse);
    OP_CHECK_NULL_WITH_CONTEXT(context, output);
    if (!Ops::Base::IsUnknownRank(*input)) {
        OP_CHECK_IF(input->GetDimNum() != 2, OP_LOGE(context, "logits must be [N,C]"), return ge::GRAPH_FAILED);
        const int64_t n = input->GetDim(0);
        OP_CHECK_IF(n > 0 && input->GetDim(1) == 0, OP_LOGE(context, "vocabulary cannot be empty for nonempty input"),
                    return ge::GRAPH_FAILED);
        for (const auto* vector : {target, upstream, lse}) {
            if (Ops::Base::IsUnknownRank(*vector)) {
                continue;
            }
            OP_CHECK_IF(vector->GetDimNum() != 1 || (n >= 0 && vector->GetDim(0) >= 0 && vector->GetDim(0) != n),
                        OP_LOGE(context, "target/upstream/LSE must match N"), return ge::GRAPH_FAILED);
        }
    }
    *output = *input;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling::CeLossLse
#endif
