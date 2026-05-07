/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file in_training_update_grad_tiling.cpp
 * \brief INTrainingUpdateGrad tiling: row-parallel pivot dispatch with HW-tiled inner loops.
 *
 * Layout: (N, C, H, W) -> totalRows = N * C, rowSize = H * W. Each row reduces
 * independently across (H, W). Cores process whole rows; first `pivot` cores each
 * own one extra row. Each row is processed in `innerLoops = ceil(rowSize/tileSize)`
 * inner tiles. tileSize is capped at MAX_TILE_SIZE to bound UB usage.
 */

#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/in_training_update_grad_tiling_data.h"
#include "../op_kernel/in_training_update_grad_tiling_key.h"

namespace optiling {

static const uint32_t MAX_TILE_SIZE = 4096U;

struct INTrainingUpdateGradCompileInfo {};

static ge::graphStatus INTrainingUpdateGradTilingFunc(gert::TilingContext* context)
{
    auto* tiling = context->GetTilingData<INTrainingUpdateGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const gert::StorageShape* dyShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, dyShape);
    const auto& storage = dyShape->GetStorageShape();

    size_t dimNum = storage.GetDimNum();
    uint64_t totalRows64 = 1U;
    uint64_t rowSize64 = 1U;
    if (dimNum >= 2U) {
        for (size_t i = 0; i + 2U < dimNum; ++i) {
            totalRows64 *= static_cast<uint64_t>(storage.GetDim(i));
        }
        rowSize64 = static_cast<uint64_t>(storage.GetDim(dimNum - 2U)) *
                    static_cast<uint64_t>(storage.GetDim(dimNum - 1U));
    } else if (dimNum == 1U) {
        totalRows64 = 1U;
        rowSize64 = static_cast<uint64_t>(storage.GetDim(0));
    }
    if (totalRows64 == 0U) { totalRows64 = 1U; }
    if (rowSize64 == 0U)   { rowSize64 = 1U; }
    if (totalRows64 > UINT32_MAX || rowSize64 > UINT32_MAX) {
        OP_LOGE(context, "[INTrainingUpdateGrad] totalRows or rowSize exceeds UINT32_MAX");
        return ge::GRAPH_FAILED;
    }
    uint32_t totalRows = static_cast<uint32_t>(totalRows64);
    uint32_t rowSize   = static_cast<uint32_t>(rowSize64);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0U) { coreNum = 1U; }
    uint32_t usedCoreNum = (totalRows < coreNum) ? totalRows : coreNum;
    context->SetBlockDim(usedCoreNum);

    uint32_t baseRows = totalRows / usedCoreNum;
    uint32_t pivot    = totalRows % usedCoreNum;

    uint32_t tileSize = (rowSize < MAX_TILE_SIZE) ? rowSize : MAX_TILE_SIZE;
    if (tileSize == 0U) { tileSize = 1U; }
    uint32_t innerLoops = (rowSize + tileSize - 1U) / tileSize;

    tiling->totalRows  = totalRows;
    tiling->rowSize    = rowSize;
    tiling->baseRows   = baseRows;
    tiling->pivot      = pivot;
    tiling->tileSize   = tileSize;
    tiling->innerLoops = innerLoops;
    tiling->nUsed      = usedCoreNum;

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForINTrainingUpdateGrad(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(INTrainingUpdateGrad)
    .Tiling(INTrainingUpdateGradTilingFunc)
    .TilingParse<INTrainingUpdateGradCompileInfo>(TilingParseForINTrainingUpdateGrad);

} // namespace optiling
