/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CROSS_ENTROPY_LOSS_V2_INFER_H
#define CROSS_ENTROPY_LOSS_V2_INFER_H
#include "register/op_impl_registry.h"
#include "log/log.h"
namespace ops::CeLseV2 {
inline bool FloatType(ge::DataType t) { return t == ge::DT_FLOAT || t == ge::DT_FLOAT16 || t == ge::DT_BF16; }
inline bool SameDim(int64_t a, int64_t b) { return a < 0 || b < 0 || a == b; }
template <bool Backward>
ge::graphStatus InferShape(gert::InferShapeContext* ctx)
{
    auto* x = ctx->GetInputShape(0);
    auto* target = ctx->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, x);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, target);
    const bool unknownX = x->GetDimNum() == 1 && x->GetDim(0) == -2;
    const bool unknownT = target->GetDimNum() == 1 && target->GetDim(0) == -2;
    OP_CHECK_IF(!unknownX && (x->GetDimNum() != 2 || (x->GetDim(0) > 0 && x->GetDim(1) == 0)),
                OP_LOGE(ctx, "input must have shape [N,C], C > 0 for nonempty input"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!unknownT && target->GetDimNum() != 1, OP_LOGE(ctx, "target must have shape [N]"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!unknownX && !unknownT && !SameDim(x->GetDim(0), target->GetDim(0)),
                OP_LOGE(ctx, "input and target must have matching rows"), return ge::GRAPH_FAILED);
    const int64_t rows = unknownX ? -1 : x->GetDim(0);
    if constexpr (Backward) {
        for (uint32_t index : {2U, 3U}) {
            const auto* v = ctx->GetInputShape(index);
            OP_CHECK_NULL_WITH_CONTEXT(ctx, v);
            const bool unknown = v->GetDimNum() == 1 && v->GetDim(0) == -2;
            OP_CHECK_IF(!unknown && (v->GetDimNum() != 1 || !SameDim(rows, v->GetDim(0))),
                        OP_LOGE(ctx, "grad_loss and lse must have shape [N]"), return ge::GRAPH_FAILED);
        }
        auto* out = ctx->GetOutputShape(0);
        OP_CHECK_NULL_WITH_CONTEXT(ctx, out);
        *out = *x;
    } else {
        for (uint32_t index : {0U, 1U}) {
            auto* out = ctx->GetOutputShape(index);
            OP_CHECK_NULL_WITH_CONTEXT(ctx, out);
            out->SetDimNum(1);
            out->SetDim(0, rows);
        }
    }
    return ge::GRAPH_SUCCESS;
}
template <bool Backward>
ge::graphStatus InferType(gert::InferDataTypeContext* ctx)
{
    const auto x = ctx->GetInputDataType(0), target = ctx->GetInputDataType(1);
    OP_CHECK_IF(!FloatType(x) || (target != ge::DT_INT32 && target != ge::DT_INT64),
                OP_LOGE(ctx, "expected floating input and INT32/INT64 target"), return ge::GRAPH_FAILED);
    if constexpr (Backward) {
        OP_CHECK_IF(ctx->GetInputDataType(2) != ge::DT_FLOAT || ctx->GetInputDataType(3) != ge::DT_FLOAT,
                    OP_LOGE(ctx, "grad_loss and lse must be FP32"), return ge::GRAPH_FAILED);
        return ctx->SetOutputDataType(0, x);
    }
    ctx->SetOutputDataType(0, ge::DT_FLOAT);
    return ctx->SetOutputDataType(1, ge::DT_FLOAT);
}
} // namespace ops::CeLseV2
#endif
