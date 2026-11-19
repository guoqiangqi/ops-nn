/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "../../cross_entropy_loss_v2/op_host/cross_entropy_loss_v2_common.h"
namespace optiling {
struct CeLseGradV2CompileInfo {};
static ge::graphStatus TilingCeLseGradV2(gert::TilingContext* ctx)
{
    using namespace CeLossV2;
    OP_CHECK_IF(CheckMatrix(ctx, 0, 1) != ge::GRAPH_SUCCESS, OP_LOGE(ctx, "invalid logits/target"),
                return ge::GRAPH_FAILED);
    const auto rows = ctx->GetInputShape(0)->GetStorageShape().GetDim(0);
    OP_CHECK_IF(
        CheckVector(ctx, 2, rows, false) != ge::GRAPH_SUCCESS || CheckVector(ctx, 3, rows, false) != ge::GRAPH_SUCCESS,
        OP_LOGE(ctx, "invalid upstream/LSE vectors"), return ge::GRAPH_FAILED);
    const auto* out = ctx->GetOutputShape(0);
    const auto* desc = ctx->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, out);
    OP_CHECK_NULL_WITH_CONTEXT(ctx, desc);
    OP_CHECK_IF(out->GetStorageShape() != ctx->GetInputShape(0)->GetStorageShape() ||
                    desc->GetDataType() != ctx->GetInputDesc(0)->GetDataType(),
                OP_LOGE(ctx, "x_grad must match logits"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(FillTiling(ctx, 0, 0) != ge::GRAPH_SUCCESS, OP_LOGE(ctx, "backward tiling failed"),
                return ge::GRAPH_FAILED);
    ctx->SetTilingKey(0);
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(CrossEntropyLossGradV2)
    .Tiling(TilingCeLseGradV2)
    .TilingParse<CeLseGradV2CompileInfo>([](gert::TilingParseContext*) { return ge::GRAPH_SUCCESS; });
} // namespace optiling
