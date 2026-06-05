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
 * \file scatter_add_tiling.cpp
 * \brief ScatterAdd tiling for Atlas A2.
 */

#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/scatter_add_tiling_data.h"
#include "../op_kernel/scatter_add_tiling_key.h"

namespace optiling {
namespace {
constexpr uint64_t BLOCK_BYTES = 32;
constexpr uint64_t RESERVED_UB_BYTES = 8 * 1024;
constexpr uint64_t INDEX_TILE_NUM = 1024;
constexpr uint32_t MIN_CORE_NUM = 1;
constexpr uint32_t MODE_ROW_PARTITION = 0;
constexpr uint32_t MODE_ATOMIC_BATCH = 1;
constexpr uint32_t MODE_ROW_CACHE = 2;

struct ScatterAddCompileInfo {};

uint64_t GetDtypeSize(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT16:
            return sizeof(uint16_t);
        case ge::DT_FLOAT:
            return sizeof(float);
        case ge::DT_INT32:
            return sizeof(int32_t);
        default:
            return sizeof(float);
    }
}

uint64_t AlignUp(uint64_t value, uint64_t align)
{
    if (align == 0) {
        return value;
    }
    return (value + align - 1) / align * align;
}

bool CheckScatterAddShape(gert::TilingContext* context, const gert::Shape& varShape, const gert::Shape& indicesShape,
                          const gert::Shape& updatesShape)
{
    const size_t varDimNum = varShape.GetDimNum();
    const size_t indicesDimNum = indicesShape.GetDimNum();
    const size_t updatesDimNum = updatesShape.GetDimNum();
    OP_CHECK_IF(varDimNum == 0 || indicesDimNum == 0,
                OP_LOGE(context, "var and indices must be at least 1-D."), return false);
    OP_CHECK_IF(updatesDimNum != indicesDimNum + varDimNum - 1,
                OP_LOGE(context, "updates dim num must equal indices dim num + var dim num - 1."), return false);
    for (size_t i = 0; i < indicesDimNum; ++i) {
        OP_CHECK_IF(updatesShape.GetDim(i) != indicesShape.GetDim(i),
                    OP_LOGE(context, "updates prefix shape must equal indices shape."), return false);
    }
    for (size_t i = 1; i < varDimNum; ++i) {
        OP_CHECK_IF(updatesShape.GetDim(indicesDimNum + i - 1) != varShape.GetDim(i),
                    OP_LOGE(context, "updates suffix shape must equal var.shape[1:]."), return false);
    }
    return true;
}

ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    size_t* workspaceSize = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSize);
    workspaceSize[0] = platform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
}  // namespace

static ge::graphStatus ScatterAddTilingFunc(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "ScatterAdd tiling start.");
    auto varShapePtr = context->GetInputShape(0);
    auto indicesShapePtr = context->GetInputShape(1);
    auto updatesShapePtr = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesShapePtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, updatesShapePtr);

    const auto& varShape = varShapePtr->GetStorageShape();
    const auto& indicesShape = indicesShapePtr->GetStorageShape();
    const auto& updatesShape = updatesShapePtr->GetStorageShape();
    OP_CHECK_IF(!CheckScatterAddShape(context, varShape, indicesShape, updatesShape),
                OP_LOGE(context, "ScatterAdd shape check failed."), return ge::GRAPH_FAILED);

    auto varDesc = context->GetInputDesc(0);
    auto indicesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);
    const uint64_t dtypeSize = GetDtypeSize(varDesc->GetDataType());
    const uint64_t indicesDtypeSize = GetDtypeSize(indicesDesc->GetDataType());
    OP_CHECK_IF(dtypeSize == 0, OP_LOGE(context, "dtype size is zero."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(indicesDtypeSize == 0, OP_LOGE(context, "indices dtype size is zero."), return ge::GRAPH_FAILED);

    uint64_t varRows = static_cast<uint64_t>(varShape.GetDim(0));
    uint64_t sliceSize = 1;
    for (size_t i = 1; i < varShape.GetDimNum(); ++i) {
        sliceSize *= static_cast<uint64_t>(varShape.GetDim(i));
    }
    const uint64_t indicesNum = static_cast<uint64_t>(indicesShape.GetShapeSize());
    const uint64_t varNum = static_cast<uint64_t>(varShape.GetShapeSize());

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    uint32_t coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = MIN_CORE_NUM;
    }

    const uint64_t usableUb = ubBytes > RESERVED_UB_BYTES ? ubBytes - RESERVED_UB_BYTES : ubBytes / 2;
    uint64_t tileElems = usableUb / dtypeSize / 4;
    uint64_t elemsPerBlock = BLOCK_BYTES / dtypeSize;
    if (elemsPerBlock == 0) {
        elemsPerBlock = 1;
    }
    tileElems = AlignUp(tileElems == 0 ? elemsPerBlock : tileElems, elemsPerBlock);
    if (sliceSize != 0 && tileElems > sliceSize) {
        tileElems = AlignUp(sliceSize, elemsPerBlock);
    }

    ScatterAddTilingData* tiling = context->GetTilingData<ScatterAddTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ScatterAddTilingData), 0, sizeof(ScatterAddTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);
    tiling->varRows = varRows;
    tiling->sliceSize = sliceSize;
    tiling->indicesNum = indicesNum;
    tiling->varNum = varNum;
    const uint64_t rowsPerCoreForCache = (varRows + coreNum - 1) / coreNum;
    const uint64_t cacheElems = rowsPerCoreForCache * sliceSize;
    const uint64_t cacheBytes = AlignUp(cacheElems, elemsPerBlock) * dtypeSize;
    const uint64_t indexBytes = INDEX_TILE_NUM * indicesDtypeSize;
    const uint64_t updateBytes = AlignUp(tileElems, elemsPerBlock) * dtypeSize;

    uint64_t parallelUnitNum = indicesNum;
    uint32_t atomicCoreNum = static_cast<uint32_t>(parallelUnitNum < coreNum && parallelUnitNum > 0 ? parallelUnitNum : coreNum);
    if (atomicCoreNum == 0) {
        atomicCoreNum = MIN_CORE_NUM;
    }
    const uint64_t indicesPerAtomicCore = (indicesNum + atomicCoreNum - 1) / atomicCoreNum;
    const uint64_t atomicRowStride = AlignUp(sliceSize, elemsPerBlock);
    uint64_t atomicBatchElems = 0;
    uint32_t atomicBufferNum = 1;
    if (sliceSize > 0 && atomicRowStride > 0 && usableUb > indexBytes + updateBytes) {
        uint64_t batchBudgetElems = (usableUb - indexBytes - updateBytes) / dtypeSize;
        uint64_t atomicBatchRows = batchBudgetElems / atomicRowStride;
        if (atomicBatchRows > INDEX_TILE_NUM) {
            atomicBatchRows = INDEX_TILE_NUM;
        }
        if (atomicBatchRows > indicesPerAtomicCore) {
            atomicBatchRows = indicesPerAtomicCore;
        }

        if (usableUb > updateBytes + 2 * indexBytes) {
            const uint64_t doubleBufferBudgetElems = (usableUb - updateBytes - 2 * indexBytes) / dtypeSize / 2;
            uint64_t doubleBufferRows = doubleBufferBudgetElems / atomicRowStride;
            if (doubleBufferRows > INDEX_TILE_NUM) {
                doubleBufferRows = INDEX_TILE_NUM;
            }
            if (doubleBufferRows > indicesPerAtomicCore) {
                doubleBufferRows = indicesPerAtomicCore;
            }
            if (doubleBufferRows > 0 && indicesPerAtomicCore > doubleBufferRows) {
                atomicBatchRows = doubleBufferRows;
                atomicBufferNum = 2;
            }
        }
        atomicBatchElems = atomicBatchRows * atomicRowStride;
    }

    tiling->tileElems = tileElems;
    tiling->cacheElems = 0;
    if (varDesc->GetDataType() == ge::DT_FLOAT || varDesc->GetDataType() == ge::DT_FLOAT16 ||
        varDesc->GetDataType() == ge::DT_INT32) {
        tiling->mode = MODE_ATOMIC_BATCH;
        tiling->cacheElems = atomicBatchElems;
        tiling->bufferNum = atomicBufferNum;
    } else if (sliceSize % elemsPerBlock == 0 && cacheElems > 0 && cacheBytes + indexBytes + updateBytes <= usableUb) {
        tiling->mode = MODE_ROW_CACHE;
        tiling->cacheElems = cacheElems;
        tiling->bufferNum = 1;
    } else {
        tiling->mode = MODE_ROW_PARTITION;
        tiling->bufferNum = 1;
    }
    parallelUnitNum = tiling->mode == MODE_ATOMIC_BATCH ? indicesNum : varRows;
    tiling->usedCoreNum = static_cast<uint32_t>(parallelUnitNum < coreNum && parallelUnitNum > 0 ? parallelUnitNum : coreNum);
    if (tiling->usedCoreNum == 0) {
        tiling->usedCoreNum = MIN_CORE_NUM;
    }

    OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "ScatterAdd workspace size setup failed."), return ge::GRAPH_FAILED);
    context->SetBlockDim(tiling->usedCoreNum);
    context->SetTilingKey(SCATTER_ADD_TPL_MODE_0);

    OP_LOGD(context->GetNodeName(), "ScatterAdd tiling end.");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForScatterAdd([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ScatterAdd).Tiling(ScatterAddTilingFunc).TilingParse<ScatterAddCompileInfo>(TilingParseForScatterAdd);
}  // namespace optiling
