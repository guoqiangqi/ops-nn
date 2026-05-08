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
 * \file clip_by_norm_no_div_sum_tiling.cpp
 * \brief ClipByNormNoDivSum tiling (arch22 / arch35).
 *
 * Strategy (ported from the standalone MindStudio project):
 *   1. Query AIV core count at runtime; pick usedCore = min(coreNum, totalElems)
 *      so tiny inputs do not launch idle cores.
 *   2. Pivot distribution: first `pivot` cores process `basePerCore + 1`
 *      elements, the rest process `basePerCore`; ensures <= 1 element skew.
 *   3. Per-core UB tile: 4096 elements. Chosen so the fp16 path stays under
 *      the 192 KB UB budget on ascend910b:
 *          5 x TQue<half>   = 5 x tileSize x 2 = 10 x tileSize
 *          7 x TBuf<float>  = 7 x tileSize x 4 = 28 x tileSize
 *          selMask          ~= 512 B
 *          total ~= 38 x tileSize + 0.5 KB  ->  ~= 152 KB at tileSize=4096.
 *      ascend950 has 256 KB UB so tileSize=4096 also holds comfortably.
 *
 * TilingKey is selected via ASCENDC_TPL_SEL_PARAM from D_T_X + SCH_MODE.
 */

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/clip_by_norm_no_div_sum_tiling_data.h"
#include "../op_kernel/clip_by_norm_no_div_sum_tiling_key.h"

namespace optiling {

constexpr uint32_t TILE_SIZE_ELEMS = 4096U;
constexpr size_t WS_SYS_SIZE = 0U;

struct ClipByNormNoDivSumCompileInfo {};

static ge::graphStatus ClipByNormNoDivSumTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // Tiling data slot.
    ClipByNormNoDivSumTilingData* tiling =
        context->GetTilingData<ClipByNormNoDivSumTilingData>();
    if (tiling == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // Input shape (x is the broadcast-aligned canonical shape).
    const gert::StorageShape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // Accumulate into uint64 so we can reject inputs that overflow uint32.
    uint64_t totalElems64 = 1U;
    for (size_t i = 0; i < xShape->GetStorageShape().GetDimNum(); ++i) {
        int64_t dim = xShape->GetStorageShape().GetDim(i);
        if (dim < 0) {
            return ge::GRAPH_FAILED;
        }
        totalElems64 *= static_cast<uint64_t>(dim);
        if (totalElems64 > UINT32_MAX) {
            return ge::GRAPH_FAILED;
        }
    }
    uint32_t totalElems = static_cast<uint32_t>(totalElems64);

    // Input dtype drives the TilingKey selection.
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }
    ge::DataType dataType = inputDesc->GetDataType();
    if (dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16) {
        return ge::GRAPH_FAILED;
    }

    // Workspace is unused.
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspace[0] = WS_SYS_SIZE;

    // Empty-tensor fast-path: run exactly 1 idle core so the launcher still
    // succeeds, and rely on the kernel's `totalElems == 0` early return.
    if (totalElems == 0U) {
        tiling->totalElems  = 0U;
        tiling->basePerCore = 0U;
        tiling->pivot       = 0U;
        tiling->tileSize    = TILE_SIZE_ELEMS;
        context->SetBlockDim(1U);
        uint32_t dTypeVar = static_cast<uint32_t>(dataType);
        uint32_t schMode = CLIP_BY_NORM_NO_DIV_SUM_SCH_MODE_DEFAULT;
        ASCENDC_TPL_SEL_PARAM(context, dTypeVar, schMode);
        return ge::GRAPH_SUCCESS;
    }

    // Dynamic AIV core count.
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0U) {
        coreNum = 1U;
    }
    uint32_t usedCoreNum = (totalElems < coreNum) ? totalElems : coreNum;
    if (usedCoreNum == 0U) {
        usedCoreNum = 1U;
    }

    uint32_t basePerCore = totalElems / usedCoreNum;
    uint32_t pivot       = totalElems % usedCoreNum;

    tiling->totalElems  = totalElems;
    tiling->basePerCore = basePerCore;
    tiling->pivot       = pivot;
    tiling->tileSize    = TILE_SIZE_ELEMS;

    context->SetBlockDim(usedCoreNum);

    uint32_t dTypeVar = static_cast<uint32_t>(dataType);
    uint32_t schMode = CLIP_BY_NORM_NO_DIV_SUM_SCH_MODE_DEFAULT;
    ASCENDC_TPL_SEL_PARAM(context, dTypeVar, schMode);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForClipByNormNoDivSum(
    [[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ClipByNormNoDivSum)
    .Tiling(ClipByNormNoDivSumTilingFunc)
    .TilingParse<ClipByNormNoDivSumCompileInfo>(TilingParseForClipByNormNoDivSum);

} // namespace optiling
