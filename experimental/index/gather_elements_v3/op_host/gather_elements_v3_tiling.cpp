/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Cao Xiaojuan
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN
 * Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not
 * use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT
 * WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY,
 * OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the
 * License.
 */
/*!
 * \file gather_elements_v3_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "util/math_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "../op_kernel/gather_elements_v3_tiling_data.h"
#include "../op_kernel/gather_elements_v3_tiling_key.h"

namespace optiling {
namespace {
constexpr uint64_t U32_MAX_VALUE = 0xffffffffULL;

static bool GetU32Product(const gert::Shape& shape, uint64_t begin, uint64_t end, uint32_t& result,
                          bool saturateOverflow = false)
{
    uint64_t product = 1;
    bool overflow = false;
    for (uint64_t i = begin; i < end; ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0) {
            return false;
        }
        const uint64_t dimSize = static_cast<uint64_t>(dim);
        if (dimSize == 0) {
            product = 0;
            overflow = false;
            continue;
        }
        if (overflow) {
            continue;
        }
        if (dimSize > U32_MAX_VALUE || (dimSize != 0 && product > U32_MAX_VALUE / dimSize)) {
            if (saturateOverflow) {
                overflow = true;
                continue;
            }
            return false;
        }
        product *= dimSize;
    }
    result = overflow ? static_cast<uint32_t>(U32_MAX_VALUE) : static_cast<uint32_t>(product);
    return true;
}

} // namespace

constexpr uint32_t WS_SYS_SIZE = 0;
struct GatherElementsV3CompileInfo {};

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    size_t usrSize = 0;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = usrSize + sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus GatherElementsV3TilingFunc(gert::TilingContext* context)
{
    GatherElementsV3TilingData* tiling = context->GetTilingData<GatherElementsV3TilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(GatherElementsV3TilingData), 0, sizeof(GatherElementsV3TilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    // ---------- 1. 平台信息 ----------
    uint64_t ubSize;
    uint32_t coreNum;
    auto plat = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    plat.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    coreNum = plat.GetCoreNum();

    // ---------- 2. 输入 shape ----------
    auto xShape = context->GetInputShape(0)->GetStorageShape();
    auto idxShape = context->GetInputShape(1)->GetStorageShape();
    OP_CHECK_IF(idxShape.GetDimNum() != xShape.GetDimNum(), OP_LOGE(context, "x and index ranks must match"),
                return ge::GRAPH_FAILED);

    // ---------- 3. 获取 dim ----------
    uint64_t dim = 0;
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    dim = *(attrs->GetAttrPointer<uint64_t>(0));
    OP_CHECK_IF(dim >= xShape.GetDimNum(), OP_LOGE(context, "dim out of range"), return ge::GRAPH_FAILED);

    // ---------- 4. 获取 dtype 长度并计算对齐 ----------
    uint32_t typeLength = 0;
    auto dt = context->GetInputDesc(0)->GetDataType();
    ge::TypeUtils::GetDataTypeLength(dt, typeLength);

    uint32_t alignX = 32 / typeLength;
    constexpr uint32_t alignIdx = 8;
    uint32_t alignNum = (alignX > alignIdx) ? alignX : alignIdx;
    if (alignNum == 0)
        alignNum = 1;

    // ---------- 5. 维度 flatten ----------
    uint32_t xPre = 1, xPost = 1, xGather = 1;
    uint32_t idxPre = 1, idxPost = 1, idxGather = 1;
    // xPreDim is not used in kernel address calculations; retain saturated metadata for oversized prefixes.
    OP_CHECK_IF(!GetU32Product(xShape, dim, dim + 1, xGather) || !GetU32Product(idxShape, dim, dim + 1, idxGather) ||
                    !GetU32Product(xShape, 0, dim, xPre, true) || !GetU32Product(idxShape, 0, dim, idxPre) ||
                    !GetU32Product(idxShape, dim + 1, idxShape.GetDimNum(), idxPost),
                OP_LOGE(context, "flattened shape products must fit uint32_t offsets"), return ge::GRAPH_FAILED);

    // ---------- 6. usedCores ----------
    uint64_t totalRows = (uint64_t)idxPre * (uint64_t)idxGather;
    const bool noRows = totalRows == 0;
    const bool xPostUnused = noRows || idxPost == 0 || (idxPre == 1 && xGather == 1);
    if (!GetU32Product(xShape, dim + 1, xShape.GetDimNum(), xPost)) {
        OP_CHECK_IF(!xPostUnused, OP_LOGE(context, "x post product exceeds uint32_t offset range"),
                    return ge::GRAPH_FAILED);
        // With no rows, or a single row over a unit gather dimension, the kernel never
        // multiplies a nonzero value by xPost. Zero is therefore a safe tiling sentinel.
        xPost = 0;
    }
    if (!noRows && idxPost > 0) {
        const uint64_t maxOffset = U32_MAX_VALUE;
        if (!(idxPre == 1 && xGather == 1)) {
            const uint64_t maxGatheredRow = (uint64_t)(idxPre - 1) * xGather + (xGather - 1);
            OP_CHECK_IF(xPost != 0 && maxGatheredRow > (maxOffset + 1) / xPost,
                        OP_LOGE(context, "reachable x offsets exceed uint32_t range"), return ge::GRAPH_FAILED);
            const uint64_t xBaseMax = maxGatheredRow * xPost;
            OP_CHECK_IF(xBaseMax > maxOffset || (uint64_t)idxPost - 1 > maxOffset - xBaseMax,
                        OP_LOGE(context, "reachable x offsets exceed uint32_t range"), return ge::GRAPH_FAILED);
        } else {
            OP_CHECK_IF((uint64_t)idxPost - 1 > maxOffset,
                        OP_LOGE(context, "reachable x offsets exceed uint32_t range"), return ge::GRAPH_FAILED);
        }
        OP_CHECK_IF(totalRows > (maxOffset + 1) / idxPost,
                    OP_LOGE(context, "reachable index offsets exceed uint32_t range"), return ge::GRAPH_FAILED);
    }
    uint32_t usedCore = (uint32_t)coreNum;
    if (totalRows < (uint64_t)coreNum && totalRows > 0) {
        usedCore = (uint32_t)totalRows;
    }
    if (usedCore == 0) {
        OP_LOGE(context, "coreNum is 0");
        return ge::GRAPH_FAILED;
    }
    if (totalRows > U32_MAX_VALUE || (totalRows > 0 && totalRows - 1 + usedCore > U32_MAX_VALUE)) {
        OP_LOGE(context, "row count exceeds uint32_t kernel traversal range");
        return ge::GRAPH_FAILED;
    }

    // ---------- 7. tileSize ----------
    constexpr uint64_t RESERVED_UB = 1024;
    uint64_t availUbPerBuffer = (ubSize > RESERVED_UB ? ubSize - RESERVED_UB : ubSize / 2) / 2;

    uint32_t bytesPerElement = sizeof(int32_t) + typeLength;
    uint64_t maxTileElements = (bytesPerElement == 0) ? 0 : (availUbPerBuffer / bytesPerElement);

    if (alignNum > 1) {
        maxTileElements &= ~(uint64_t)(alignNum - 1);
    }
    if (maxTileElements == 0)
        maxTileElements = alignNum;

    uint32_t tileSize = (uint32_t)maxTileElements;
    if (tileSize > idxPost)
        tileSize = idxPost;

    // ---------- 8. 写入 tiling ----------
    tiling->xPreDim = xPre;
    tiling->xGatherDim = xGather;
    tiling->xPostDim = xPost;
    tiling->idxPreDim = idxPre;
    tiling->idxGatherDim = idxGather;
    tiling->idxPostDim = idxPost;
    tiling->tileSize = tileSize;
    tiling->usedCores = usedCore;

    // ---------- 9. workspace / blockDim ----------
    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS, OP_LOGE(context, "GetWorkspaceSize error"),
                return ge::GRAPH_FAILED);
    context->SetBlockDim(tiling->usedCores);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForGatherElementsV3([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(GatherElementsV3)
    .Tiling(GatherElementsV3TilingFunc)
    .TilingParse<GatherElementsV3CompileInfo>(TilingParseForGatherElementsV3);
} // namespace optiling
