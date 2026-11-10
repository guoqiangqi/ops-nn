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
#ifndef CROSS_ENTROPY_LOSS_LSE_TILING_H
#define CROSS_ENTROPY_LOSS_LSE_TILING_H
#include "cross_entropy_loss_lse_common.h"

namespace optiling::CeLossLse {
inline ge::graphStatus TileForward(gert::TilingContext* context)
{
    const auto* attrs = context->GetAttrs();
    OP_CHECK_IF(CheckA5(context) != ge::GRAPH_SUCCESS || CheckMode(attrs) != ge::GRAPH_SUCCESS ||
                    context->GetOptionalInputDesc(2) != nullptr || GetBool(attrs, 4, false),
                OP_LOGE(context, "LSE mode requires A5, reduction=none, no weight/smoothing/z-loss"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckMatrix(context, 0, 1) != ge::GRAPH_SUCCESS, OP_LOGE(context, "invalid LSE-mode input"),
                return ge::GRAPH_FAILED);
    const auto& input = context->GetInputShape(0)->GetStorageShape();
    const int64_t rows = input.GetDim(0);
    const bool writeLogProb = GetBool(attrs, RETURN_LOG_PROB_ATTR, true);
    const bool writeLse = GetBool(attrs, RETURN_LSE_ATTR, false);
    OP_CHECK_IF(CheckVector(context, 0, rows, true) != ge::GRAPH_SUCCESS ||
                    CheckVector(context, 3, writeLse ? rows : 0, true) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "invalid FP32 loss/LSE buffers"), return ge::GRAPH_FAILED);
    const auto* logProb = context->GetOutputShape(1);
    const auto* zloss = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, logProb);
    OP_CHECK_NULL_WITH_CONTEXT(context, zloss);
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetOutputDesc(1));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetOutputDesc(2));
    const auto& logShape = logProb->GetStorageShape();
    const auto& zShape = zloss->GetStorageShape();
    const bool validLogShape = writeLogProb ? logShape == input : logShape.GetDimNum() == 1 && logShape.GetDim(0) == 0;
    OP_CHECK_IF(!validLogShape || zShape.GetDimNum() != 1 || zShape.GetDim(0) != 0 ||
                    context->GetOutputDesc(1)->GetDataType() != context->GetInputDesc(0)->GetDataType() ||
                    context->GetOutputDesc(2)->GetDataType() != context->GetInputDesc(0)->GetDataType(),
                OP_LOGE(context, "log_prob must match input or be [0]; reserved zloss must be [0]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(FillTiling(context, 0, IGNORE_ATTR) != ge::GRAPH_SUCCESS, OP_LOGE(context, "failed to tile LSE mode"),
                return ge::GRAPH_FAILED);
    // Keep the five legacy 8-bit key fields intact; only the schedule field is
    // nonzero.
    context->SetTilingKey(writeLogProb ? 4 : (writeLse ? 3 : 5));
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling::CeLossLse
#endif
