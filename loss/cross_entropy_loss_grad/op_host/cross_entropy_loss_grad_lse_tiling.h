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
#ifndef CROSS_ENTROPY_LOSS_GRAD_LSE_TILING_H
#define CROSS_ENTROPY_LOSS_GRAD_LSE_TILING_H
#include "../../cross_entropy_loss/op_host/cross_entropy_loss_lse_common.h"
#include "../op_kernel/arch35/cross_entropy_loss_grad_tiling_data.h"

namespace optiling::CeLossLse {
inline ge::graphStatus TileBackward(gert::TilingContext* context)
{
    OP_CHECK_IF(CheckA5(context) != ge::GRAPH_SUCCESS || CheckMode(context->GetAttrs()) != ge::GRAPH_SUCCESS ||
                    context->GetOptionalInputDesc(3) != nullptr || context->GetOptionalInputDesc(4) != nullptr,
                OP_LOGE(context, "logits/LSE mode requires A5, reduction=none, "
                                 "no weight/smoothing/z-loss"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CheckMatrix(context, 1, 2) != ge::GRAPH_SUCCESS, OP_LOGE(context, "invalid logits/target"),
                return ge::GRAPH_FAILED);
    const auto& input = context->GetInputShape(1)->GetStorageShape();
    const int64_t rows = input.GetDim(0);
    OP_CHECK_IF(CheckVector(context, 0, rows, false) != ge::GRAPH_SUCCESS ||
                    CheckVector(context, 5, rows, false, true) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "upstream/LSE must be FP32 [N]"), return ge::GRAPH_FAILED);
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetOutputShape(0));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetOutputDesc(0));
    OP_CHECK_IF(context->GetOutputShape(0)->GetStorageShape() != input ||
                    context->GetOutputDesc(0)->GetDataType() != context->GetInputDesc(1)->GetDataType(),
                OP_LOGE(context, "x_grad must match logits"), return ge::GRAPH_FAILED);
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    const int64_t cores = platform.GetCoreNumAiv();
    OP_CHECK_IF(cores <= 0 || ubSize <= UB_RESERVE, OP_LOGE(context, "invalid core count or UB size"),
                return ge::GRAPH_FAILED);
    auto* data = context->GetTilingData<CrossEntropyLossGradRegbaseTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, data);
    *data = {};
    const uint64_t bytes = context->GetInputDesc(1)->GetDataType() == ge::DT_FLOAT ? 4 : 2;
    const uint64_t alignment = ALIGN_BYTES / bytes;
    const uint64_t capacity = (ubSize - UB_RESERVE) / (4 * bytes) / alignment * alignment;
    data->rowVal = rows;
    data->colVal = input.GetDim(1);
    data->usedCoreNum = std::max<int64_t>(1, std::min(rows, cores));
    data->cOnceNum = std::min(bytes == 4 ? TILE_LIMIT / 2 : TILE_LIMIT, capacity);
    data->ignoreIndex = GetIgnore(context->GetAttrs(), IGNORE_ATTR);
    OP_CHECK_IF(data->cOnceNum < 128, OP_LOGE(context, "UB too small for logits/LSE backward"),
                return ge::GRAPH_FAILED);
    context->SetBlockDim(data->usedCoreNum);
    context->SetTilingKey(3);
    auto* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
    workspace[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling::CeLossLse
#endif
