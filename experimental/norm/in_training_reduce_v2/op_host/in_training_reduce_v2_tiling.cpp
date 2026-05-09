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
 * \file in_training_reduce_v2_tiling.cpp
 * \brief Dual-strategy tiling for InTrainingReduceV2.
 *
 *   Path A (small HW: rowSize <= SMALL_HW_THRESH): pack many rows into a single
 *     UB tile and reduce them all in one WholeReduceSum call. Amortizes per-call
 *     overhead for high-(N*C) workloads.
 *
 *   Path B (large HW: rowSize > SMALL_HW_THRESH): per-row 2-stage tree reduce.
 *     Stage 1 = WholeReduceSum<Wchunk> over W axis -> H partials; Stage 2 =
 *     ReduceSum on H partials. Tree shape matches torch NPU x.sum(dim=(2,3)).
 */

#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "in_training_reduce_v2/op_kernel/in_training_reduce_v2_tiling_data.h"
#include "in_training_reduce_v2/op_kernel/in_training_reduce_v2_tiling_key.h"

namespace optiling {

constexpr uint32_t MAX_TILE_SIZE = 4096;          // Path B: max HW elements per tile
constexpr uint32_t SMALL_HW_THRESH = 64;          // rowSize <= 64 -> Path A
constexpr uint32_t PATH_A_ROWS_PER_TILE = 240;    // <= 255 (WholeReduceSum repeatTime cap)

struct InTrainingReduceV2CompileInfo {};

static ge::graphStatus InTrainingReduceV2TilingFunc(gert::TilingContext* context)
{
    InTrainingReduceV2TilingData* tiling = context->GetTilingData<InTrainingReduceV2TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(
        memset_s(tiling, sizeof(InTrainingReduceV2TilingData), 0, sizeof(InTrainingReduceV2TilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    const gert::StorageShape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    const auto& storage = xShape->GetStorageShape();

    // Compute totalRows = product of leading dims, rowSize = product of last 2 dims.
    // Robust fallback: if rank < 2, treat as a single 1-D row.
    size_t dimNum = storage.GetDimNum();
    uint64_t totalRows64 = 1;
    uint64_t rowSize64 = 1;
    if (dimNum >= 2) {
        for (size_t i = 0; i < dimNum - 2; ++i) {
            totalRows64 *= static_cast<uint64_t>(storage.GetDim(i));
        }
        rowSize64 = static_cast<uint64_t>(storage.GetDim(dimNum - 2)) *
                    static_cast<uint64_t>(storage.GetDim(dimNum - 1));
    } else if (dimNum == 1) {
        totalRows64 = 1;
        rowSize64 = static_cast<uint64_t>(storage.GetDim(0));
    }
    if (totalRows64 == 0) { totalRows64 = 1; }
    if (rowSize64 == 0) { rowSize64 = 1; }
    OP_CHECK_IF(totalRows64 > UINT32_MAX || rowSize64 > UINT32_MAX,
        OP_LOGE(context, "shape exceeds uint32 limits"), return ge::GRAPH_FAILED);

    uint32_t totalRows = static_cast<uint32_t>(totalRows64);
    uint32_t rowSize = static_cast<uint32_t>(rowSize64);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) { coreNum = 1; }
    uint32_t usedCoreNum = (totalRows < coreNum) ? totalRows : coreNum;
    if (usedCoreNum == 0) { usedCoreNum = 1; }

    uint32_t baseRows = totalRows / usedCoreNum;
    uint32_t pivot = totalRows % usedCoreNum;

    // Path A vs Path B selection.
    uint32_t pathSelect = 0;
    uint32_t rowsPerTile = 0;
    uint32_t batchTiles = 0;
    if (rowSize <= SMALL_HW_THRESH) {
        pathSelect = 1;
        rowsPerTile = PATH_A_ROWS_PER_TILE;
        uint32_t maxMyRows = baseRows + (pivot > 0 ? 1U : 0U);
        if (rowsPerTile > maxMyRows) { rowsPerTile = maxMyRows; }
        if (rowsPerTile == 0) { rowsPerTile = 1; }
        batchTiles = (maxMyRows + rowsPerTile - 1) / rowsPerTile;
    }

    uint32_t tileSize = (rowSize < MAX_TILE_SIZE) ? rowSize : MAX_TILE_SIZE;
    if (tileSize == 0) { tileSize = 1; }
    uint32_t innerLoops = (rowSize + tileSize - 1) / tileSize;

    tiling->totalRows = totalRows;
    tiling->rowSize = rowSize;
    tiling->baseRows = baseRows;
    tiling->pivot = pivot;
    tiling->tileSize = tileSize;
    tiling->innerLoops = innerLoops;
    tiling->nUsed = usedCoreNum;
    tiling->pathSelect = pathSelect;
    tiling->rowsPerTile = rowsPerTile;
    tiling->batchTiles = batchTiles;

    context->SetBlockDim(usedCoreNum);

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForInTrainingReduceV2([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(InTrainingReduceV2)
    .Tiling(InTrainingReduceV2TilingFunc)
    .TilingParse<InTrainingReduceV2CompileInfo>(TilingParseForInTrainingReduceV2);
}  // namespace optiling
