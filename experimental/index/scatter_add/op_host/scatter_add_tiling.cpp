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
 * \brief ScatterAdd tiling for Atlas A2/910B.
 */

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/scatter_add_tiling_data.h"
#include "../op_kernel/scatter_add_tiling_key.h"

namespace optiling {
namespace {
constexpr uint64_t BLOCK_BYTES = 32;
constexpr uint64_t RESERVED_UB_BYTES = 8 * 1024;
constexpr uint64_t INDEX_TILE_NUM = 1024;
constexpr uint32_t MIN_CORE_NUM = 1;
constexpr uint64_t MAX_RANK = 8;
constexpr size_t ATTR_DIM_IDX = 0;
constexpr uint32_t MODE_ATOMIC_BATCH = 1;
constexpr uint32_t MODE_GENERIC = 3;
constexpr uint32_t MODE_LAST_DIM_CACHE = 4;
constexpr uint32_t MODE_LAST_DIM_BLOCK_ATOMIC = 5;
constexpr uint64_t MAX_GENERIC_TILE_NUM = 16384;
constexpr uint64_t MAX_LAST_DIM_BLOCK_ATOMIC_BLOCKS = 128;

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
        case ge::DT_INT64:
            return sizeof(int64_t);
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

uint64_t GetShapeSize(const gert::Shape& shape)
{
    uint64_t size = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        size *= static_cast<uint64_t>(shape.GetDim(i));
    }
    return size;
}

void FillContiguousStride(const gert::Shape& shape, uint64_t* stride)
{
    if (shape.GetDimNum() == 0) {
        return;
    }
    stride[shape.GetDimNum() - 1] = 1;
    for (int64_t i = static_cast<int64_t>(shape.GetDimNum()) - 2; i >= 0; --i) {
        stride[i] = stride[i + 1] * static_cast<uint64_t>(shape.GetDim(static_cast<size_t>(i + 1)));
    }
}

bool IsDim0NdSliceShape(const gert::Shape& varShape, const gert::Shape& indicesShape, const gert::Shape& updatesShape,
                        int64_t dim)
{
    if (dim != 0 || varShape.GetDimNum() == 0 || indicesShape.GetDimNum() == 0) {
        return false;
    }
    const size_t varDimNum = varShape.GetDimNum();
    const size_t indicesDimNum = indicesShape.GetDimNum();
    const size_t updatesDimNum = updatesShape.GetDimNum();
    if (updatesDimNum != indicesDimNum + varDimNum - 1) {
        return false;
    }
    for (size_t i = 0; i < indicesDimNum; ++i) {
        if (updatesShape.GetDim(i) != indicesShape.GetDim(i)) {
            return false;
        }
    }
    for (size_t i = 1; i < varDimNum; ++i) {
        if (updatesShape.GetDim(indicesDimNum + i - 1) != varShape.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool IsLastDimCacheShape(const gert::Shape& varShape, const gert::Shape& indicesShape,
                         const gert::Shape& updatesShape, int64_t dim)
{
    const size_t rank = varShape.GetDimNum();
    if (rank == 0 || dim < 0 || dim >= static_cast<int64_t>(rank)) {
        return false;
    }
    if (indicesShape.GetDimNum() != rank || updatesShape.GetDimNum() != rank) {
        return false;
    }
    if (static_cast<size_t>(dim) != rank - 1) {
        return false;
    }
    for (size_t axis = 0; axis < rank; ++axis) {
        if (updatesShape.GetDim(axis) != indicesShape.GetDim(axis)) {
            return false;
        }
        if (axis != static_cast<size_t>(dim) && indicesShape.GetDim(axis) != varShape.GetDim(axis)) {
            return false;
        }
    }
    return varShape.GetDim(static_cast<size_t>(dim)) > 0 && indicesShape.GetDim(static_cast<size_t>(dim)) > 0;
}

bool CheckScatterAddShape(gert::TilingContext* context, int64_t dim, const gert::Shape& varShape,
                          const gert::Shape& indicesShape, const gert::Shape& updatesShape)
{
    const size_t varDimNum = varShape.GetDimNum();
    const size_t indicesDimNum = indicesShape.GetDimNum();
    const size_t updatesDimNum = updatesShape.GetDimNum();
    OP_CHECK_IF(varDimNum == 0 || indicesDimNum == 0 || updatesDimNum == 0,
                OP_LOGE(context, "var, indices and updates must be at least 1-D."), return false);
    OP_CHECK_IF(varDimNum > MAX_RANK || indicesDimNum > MAX_RANK || updatesDimNum > MAX_RANK,
                OP_LOGE(context, "var, indices and updates must be no more than 8-D."), return false);
    if (IsDim0NdSliceShape(varShape, indicesShape, updatesShape, dim)) {
        return true;
    }
    OP_CHECK_IF(varDimNum != indicesDimNum || indicesDimNum != updatesDimNum,
                OP_LOGE(context, "var, indices and updates must have same rank."), return false);
    OP_CHECK_IF(dim < 0 || dim >= static_cast<int64_t>(varDimNum),
                OP_LOGE(context, "dim is out of range."), return false);
    for (size_t i = 0; i < varDimNum; ++i) {
        OP_CHECK_IF(indicesShape.GetDim(i) > updatesShape.GetDim(i),
                    OP_LOGE(context, "indices shape must be less than or equal to updates shape."), return false);
        if (i != static_cast<size_t>(dim)) {
            OP_CHECK_IF(indicesShape.GetDim(i) > varShape.GetDim(i),
                        OP_LOGE(context, "indices shape must be less than or equal to var shape except dim."),
                        return false);
        }
    }
    return true;
}

void FillDim0NdSliceTiling(gert::TilingContext* context, ScatterAddTilingData* tiling, const gert::Shape& varShape,
                           const gert::Shape& indicesShape, const gert::Shape& updatesShape,
                           ge::DataType varDtype, ge::DataType indicesDtype, uint32_t coreNum)
{
    const uint64_t dtypeSize = GetDtypeSize(varDtype);
    const uint64_t indicesDtypeSize = GetDtypeSize(indicesDtype);

    uint64_t sliceSize = 1;
    for (size_t i = 1; i < varShape.GetDimNum(); ++i) {
        sliceSize *= static_cast<uint64_t>(varShape.GetDim(i));
    }
    const uint64_t indicesNum = GetShapeSize(indicesShape);
    const uint64_t varRows = static_cast<uint64_t>(varShape.GetDim(0));

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const uint64_t usableUb = ubBytes > RESERVED_UB_BYTES ? ubBytes - RESERVED_UB_BYTES : ubBytes / 2;

    uint64_t elemsPerBlock = BLOCK_BYTES / dtypeSize;
    if (elemsPerBlock == 0) {
        elemsPerBlock = 1;
    }
    uint64_t tileElems = usableUb / dtypeSize / 4;
    tileElems = AlignUp(tileElems == 0 ? elemsPerBlock : tileElems, elemsPerBlock);
    if (sliceSize != 0 && tileElems > sliceSize) {
        tileElems = AlignUp(sliceSize, elemsPerBlock);
    }

    tiling->varRows = varRows;
    tiling->sliceSize = sliceSize;
    tiling->indicesNum = indicesNum;
    tiling->varNum = GetShapeSize(varShape);
    tiling->rank = static_cast<uint64_t>(varShape.GetDimNum());
    tiling->dim = 0;
    for (size_t i = 0; i < varShape.GetDimNum(); ++i) {
        tiling->varShape[i] = static_cast<uint64_t>(varShape.GetDim(i));
    }
    for (size_t i = 0; i < indicesShape.GetDimNum(); ++i) {
        tiling->indexShape[i] = static_cast<uint64_t>(indicesShape.GetDim(i));
    }
    FillContiguousStride(varShape, tiling->varStride);
    FillContiguousStride(indicesShape, tiling->indexStride);
    FillContiguousStride(updatesShape, tiling->srcStride);

    const uint64_t indexBytes = INDEX_TILE_NUM * indicesDtypeSize;
    const uint64_t updateBytes = AlignUp(tileElems, elemsPerBlock) * dtypeSize;

    uint32_t atomicCoreNum = static_cast<uint32_t>(indicesNum < coreNum && indicesNum > 0 ? indicesNum : coreNum);
    if (atomicCoreNum == 0) {
        atomicCoreNum = MIN_CORE_NUM;
    }
    const uint64_t indicesPerAtomicCore = (indicesNum + atomicCoreNum - 1) / atomicCoreNum;
    const uint64_t atomicRowStride = AlignUp(sliceSize, elemsPerBlock);
    uint64_t atomicBatchElems = 0;
    uint32_t atomicBufferNum = 1;
    if (sliceSize > 0 && atomicRowStride > 0 && usableUb > indexBytes + updateBytes) {
        uint64_t atomicBatchRows = (usableUb - indexBytes - updateBytes) / dtypeSize / atomicRowStride;
        if (atomicBatchRows > INDEX_TILE_NUM) {
            atomicBatchRows = INDEX_TILE_NUM;
        }
        if (atomicBatchRows > indicesPerAtomicCore) {
            atomicBatchRows = indicesPerAtomicCore;
        }
        if (usableUb > updateBytes + 2 * indexBytes) {
            uint64_t doubleBufferRows = (usableUb - updateBytes - 2 * indexBytes) / dtypeSize / 2 / atomicRowStride;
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
    tiling->cacheElems = atomicBatchElems;
    tiling->mode = MODE_ATOMIC_BATCH;
    tiling->bufferNum = atomicBufferNum;
    tiling->usedCoreNum = static_cast<uint32_t>(indicesNum < coreNum && indicesNum > 0 ? indicesNum : coreNum);
    if (tiling->usedCoreNum == 0) {
        tiling->usedCoreNum = MIN_CORE_NUM;
    }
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

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    auto dimPtr = attrs->GetAttrPointer<int64_t>(ATTR_DIM_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, dimPtr);

    const auto& varShape = varShapePtr->GetStorageShape();
    const auto& indicesShape = indicesShapePtr->GetStorageShape();
    const auto& updatesShape = updatesShapePtr->GetStorageShape();
    int64_t dim = *dimPtr;
    const int64_t rank = static_cast<int64_t>(varShape.GetDimNum());
    if (dim < 0) {
        dim += rank;
    }

    OP_CHECK_IF(!CheckScatterAddShape(context, dim, varShape, indicesShape, updatesShape),
                OP_LOGE(context, "ScatterAdd shape check failed."), return ge::GRAPH_FAILED);

    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = MIN_CORE_NUM;
    }

    ScatterAddTilingData* tiling = context->GetTilingData<ScatterAddTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    OP_CHECK_IF(memset_s(tiling, sizeof(ScatterAddTilingData), 0, sizeof(ScatterAddTilingData)) != EOK,
                OP_LOGE(context, "set tiling data error"), return ge::GRAPH_FAILED);

    auto varDesc = context->GetInputDesc(0);
    auto indicesDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, varDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, indicesDesc);

    if (IsDim0NdSliceShape(varShape, indicesShape, updatesShape, dim)) {
        FillDim0NdSliceTiling(context, tiling, varShape, indicesShape, updatesShape, varDesc->GetDataType(),
                              indicesDesc->GetDataType(), coreNum);
        OP_CHECK_IF(GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
                    OP_LOGE(context, "ScatterAdd workspace size setup failed."), return ge::GRAPH_FAILED);
        context->SetBlockDim(tiling->usedCoreNum);
        context->SetTilingKey(SCATTER_ADD_TPL_MODE_0);
        OP_LOGD(context->GetNodeName(), "ScatterAdd dim0 nd-slice tiling end.");
        return ge::GRAPH_SUCCESS;
    }

    const uint64_t indicesNum = GetShapeSize(indicesShape);
    const uint64_t varNum = GetShapeSize(varShape);
    const uint64_t dtypeSize = GetDtypeSize(varDesc->GetDataType());
    const uint64_t indicesDtypeSize = GetDtypeSize(indicesDesc->GetDataType());
    uint64_t elemsPerBlock = BLOCK_BYTES / dtypeSize;
    if (elemsPerBlock == 0) {
        elemsPerBlock = 1;
    }
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const uint64_t usableUb = ubBytes > RESERVED_UB_BYTES ? ubBytes - RESERVED_UB_BYTES : ubBytes / 2;
    const uint64_t bytesPerGenericElem = dtypeSize + indicesDtypeSize;
    uint64_t tileElems = bytesPerGenericElem == 0 ? INDEX_TILE_NUM : usableUb / bytesPerGenericElem;
    if (tileElems == 0) {
        tileElems = elemsPerBlock;
    }
    if (tileElems > MAX_GENERIC_TILE_NUM) {
        tileElems = MAX_GENERIC_TILE_NUM;
    }
    tileElems = AlignUp(tileElems, elemsPerBlock);
    uint64_t sliceSize = 1;
    for (size_t i = static_cast<size_t>(dim) + 1; i < varShape.GetDimNum(); ++i) {
        sliceSize *= static_cast<uint64_t>(varShape.GetDim(i));
    }
    tiling->varRows = static_cast<uint64_t>(varShape.GetDim(static_cast<size_t>(dim)));
    tiling->sliceSize = sliceSize;
    tiling->rank = static_cast<uint64_t>(rank);
    tiling->dim = static_cast<uint64_t>(dim);
    tiling->indicesNum = indicesNum;
    tiling->varNum = varNum;
    tiling->tileElems = tileElems;
    for (size_t i = 0; i < varShape.GetDimNum(); ++i) {
        tiling->varShape[i] = static_cast<uint64_t>(varShape.GetDim(i));
        tiling->indexShape[i] = static_cast<uint64_t>(indicesShape.GetDim(i));
    }
    FillContiguousStride(varShape, tiling->varStride);
    FillContiguousStride(indicesShape, tiling->indexStride);
    FillContiguousStride(updatesShape, tiling->srcStride);

    bool useLastDimCache = false;
    bool useLastDimBlockAtomic = false;
    uint64_t lastDimGroupCount = 0;
    if (IsLastDimCacheShape(varShape, indicesShape, updatesShape, dim)) {
        const uint64_t varDimSize = static_cast<uint64_t>(varShape.GetDim(static_cast<size_t>(dim)));
        const uint64_t indexDimSize = static_cast<uint64_t>(indicesShape.GetDim(static_cast<size_t>(dim)));
        const uint64_t cacheElems = AlignUp(varDimSize + elemsPerBlock - 1, elemsPerBlock);
        const uint64_t cacheBytes = cacheElems * dtypeSize;
        uint64_t rowTileElems = AlignUp(indexDimSize, elemsPerBlock);
        if (rowTileElems > tileElems) {
            rowTileElems = tileElems;
        }
        const uint64_t rowTileBytes = rowTileElems * (dtypeSize + indicesDtypeSize);
        if (cacheElems >= varDimSize && rowTileElems > 0 && usableUb > cacheBytes + rowTileBytes) {
            if (varDesc->GetDataType() == ge::DT_FLOAT16 &&
                cacheElems / elemsPerBlock <= MAX_LAST_DIM_BLOCK_ATOMIC_BLOCKS) {
                useLastDimBlockAtomic = true;
            } else if (varDesc->GetDataType() != ge::DT_FLOAT16) {
                useLastDimCache = true;
            }
            if (useLastDimCache || useLastDimBlockAtomic) {
                lastDimGroupCount = indicesNum / indexDimSize;
                tiling->tileElems = rowTileElems;
                tiling->cacheElems = cacheElems;
            }
        }
    }

    const uint64_t parallelUnits = (useLastDimCache || useLastDimBlockAtomic) ? lastDimGroupCount : indicesNum;
    tiling->usedCoreNum = static_cast<uint32_t>(parallelUnits < coreNum && parallelUnits > 0 ? parallelUnits : coreNum);
    if (tiling->usedCoreNum == 0) {
        tiling->usedCoreNum = MIN_CORE_NUM;
    }
    if (useLastDimCache) {
        tiling->mode = MODE_LAST_DIM_CACHE;
    } else if (useLastDimBlockAtomic) {
        tiling->mode = MODE_LAST_DIM_BLOCK_ATOMIC;
    } else {
        tiling->mode = MODE_GENERIC;
    }
    tiling->bufferNum = 1;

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

IMPL_OP_OPTILING(ScatterAddExp)
    .Tiling(ScatterAddTilingFunc)
    .TilingParse<ScatterAddCompileInfo>(TilingParseForScatterAdd);
}  // namespace optiling
