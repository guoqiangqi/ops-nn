/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_dense_grad_v2_indices_cast_tiling.cpp
 * \brief
 */
#include "embedding_dense_grad_v2_indices_cast_tiling.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "log/log.h"
#include <algorithm>

namespace optiling {
static ge::graphStatus TilingIndicesCast(gert::TilingContext* context)
{
    constexpr uint64_t INDICES_PER_TILE = 1024;
    const auto info = context->GetCompileInfo<EmbeddingDenseGradV2IndicesCastCompileInfo>();
    const auto shape = context->GetInputShape(0);
    OP_CHECK_IF(info == nullptr || info->coreNum == 0 || shape == nullptr,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Invalid safe indices conversion context."),
                return ge::GRAPH_FAILED);
    const int64_t count = shape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(count <= 0,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Safe indices conversion requires nonempty input."),
                return ge::GRAPH_FAILED);
    const uint64_t cores = std::min((static_cast<uint64_t>(count) + INDICES_PER_TILE - 1) / INDICES_PER_TILE,
                                    info->coreNum);
    EmbeddingDenseGradV2IndicesCastTilingData data;
    data.set_count(static_cast<uint64_t>(count));
    data.set_coreNum(cores);
    data.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(data.GetDataSize());
    context->SetBlockDim(cores);
    context->SetTilingKey(0);
    context->GetWorkspaceSizes(1)[0] = 0;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ParseIndicesCast(gert::TilingParseContext* context)
{
    auto info = context->GetCompiledInfo<EmbeddingDenseGradV2IndicesCastCompileInfo>();
    OP_CHECK_IF(info == nullptr || context->GetPlatformInfo() == nullptr,
                OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Missing safe indices conversion platform."),
                return ge::GRAPH_FAILED);
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    info->coreNum = platform.GetCoreNumAiv();
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(EmbeddingDenseGradV2IndicesCast)
    .Tiling(TilingIndicesCast)
    .TilingParse<EmbeddingDenseGradV2IndicesCastCompileInfo>(ParseIndicesCast);
} // namespace optiling
