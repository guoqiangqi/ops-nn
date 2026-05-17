/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Pei Haobo<@xiaopei-1>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_normalization_grad_tiling.cpp
 * \brief BatchNormalizationGrad算子的tiling(分块)策略实现
 *
 * 本文件提供tiling逻辑，将计算任务按channel维度划分到多个AI Core上并行执行，
 * 并对单batch内空间维度进行tiling，适配UB容量约束。
 */

#include "log/log.h"
#include "util/math_util.h"
#include "util/platform_util.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_impl_registry.h"
#include "../op_kernel/batch_normalization_grad_tiling_data.h"
#include "../op_kernel/batch_normalization_grad_tiling_key.h"

namespace optiling {

constexpr uint32_t BLOCK_SIZE = 32;

struct BatchNormalizationGradCompileInfo {
};

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);

    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus BatchNormalizationGradTilingFunc(gert::TilingContext* context)
{
    // 1. 获取平台运行时信息
    uint64_t ubSize;
    int64_t hardwareCoreNum;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, hardwareCoreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    // 2. 获取输入信息
    auto dt = context->GetInputDesc(0)->GetDataType();
    uint32_t typeLength = 0;
    ge::TypeUtils::GetDataTypeLength(dt, typeLength);

    auto inputShape = context->GetInputShape(0)->GetStorageShape();
    uint32_t numDims = inputShape.GetDimNum();

    uint32_t numBatches = 0;
    uint32_t numChannels = 0;
    uint32_t numSpatial = 1;

    if (numDims >= 2) {
        numBatches = inputShape.GetDim(0);
        numChannels = inputShape.GetDim(1);
        for (uint32_t i = 2; i < numDims; i++) {
            numSpatial *= inputShape.GetDim(i);
        }
    }

    uint32_t m = numBatches * numSpatial;
    uint32_t elementsPerBlock = BLOCK_SIZE / typeLength;

    // 3. 多核负载规划
    uint32_t coreNum = 1;
    bool useMultiCore = false;
    if (numChannels > 1) {
        coreNum = std::min(static_cast<uint32_t>(hardwareCoreNum), numChannels);
        if (coreNum > 1) {
            useMultiCore = true;
        }
    }

    uint32_t channelsPerCore = numChannels / coreNum;
    uint32_t tailChannels = numChannels % coreNum;
    uint32_t maxChannelsPerCore = channelsPerCore + (tailChannels > 0 ? 1 : 0);

    // 4. UB空间计算
    uint32_t alignedMaxCPC = ((maxChannelsPerCore + 7) / 8) * 8;
    uint32_t fixedBufSize = 0;
    if (useMultiCore) {
        uint32_t accumBufSize = 2 * alignedMaxCPC * sizeof(float);
        uint32_t alignedNumCh = ((numChannels + 7) / 8) * 8;
        uint32_t workspaceBufSize = alignedNumCh * sizeof(float);
        fixedBufSize = accumBufSize + workspaceBufSize;
    }

    uint32_t reservedSize = 1024;
    uint32_t availableForTiles = 0;
    if (ubSize > fixedBufSize + reservedSize) {
        availableForTiles = ubSize - fixedBufSize - reservedSize;
    } else {
        availableForTiles = ubSize / 2;
    }

    // 5份 tile 缓冲区: input, gradOutput, temp, temp2, scalar
    uint32_t tileAlignedBytes = availableForTiles / 5;
    tileAlignedBytes = (tileAlignedBytes / BLOCK_SIZE) * BLOCK_SIZE;
    if (tileAlignedBytes == 0) tileAlignedBytes = BLOCK_SIZE;

    uint32_t tileElements = tileAlignedBytes / typeLength;
    tileElements = (tileElements / elementsPerBlock) * elementsPerBlock;
    if (tileElements == 0) tileElements = elementsPerBlock;

    // 5. 跨batch tiling策略
    uint32_t batchByteSpan = numSpatial * typeLength;
    uint32_t paddedBatchBytes = ((batchByteSpan + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
    uint32_t paddedSpatial = paddedBatchBytes / typeLength;

    uint32_t maxBatchesByUB = tileElements / paddedSpatial;
    if (maxBatchesByUB == 0) maxBatchesByUB = 1;

    bool batchStrideAligned = ((numChannels * numSpatial * typeLength) % BLOCK_SIZE) == 0;

    uint32_t batchesPerTile;
    if (batchStrideAligned) {
        batchesPerTile = std::min(numBatches, maxBatchesByUB);
    } else {
        if (numSpatial <= 64) {
            batchesPerTile = std::min(numBatches, maxBatchesByUB);
        } else {
            batchesPerTile = 1;
        }
    }

    uint32_t batchGroups = (numBatches + batchesPerTile - 1) / batchesPerTile;
    uint32_t tailBatches = numBatches % batchesPerTile;
    if (tailBatches == 0) tailBatches = batchesPerTile;

    // 6. 单batch内空间tiling
    uint32_t alignedSpatial = ((numSpatial + elementsPerBlock - 1) / elementsPerBlock) * elementsPerBlock;
    if (alignedSpatial == 0) alignedSpatial = elementsPerBlock;

    uint32_t spatialTileSize = std::min(tileElements, alignedSpatial);
    spatialTileSize = (spatialTileSize / elementsPerBlock) * elementsPerBlock;
    if (spatialTileSize == 0) spatialTileSize = elementsPerBlock;

    uint32_t spatialTileNum = numSpatial / spatialTileSize;
    uint32_t spatialTailSize = numSpatial % spatialTileSize;
    if (spatialTailSize > 0) {
        spatialTileNum += 1;
    } else {
        spatialTailSize = spatialTileSize;
    }

    // 7. 获取epsilon属性
    const gert::RuntimeAttrs *attrs = context->GetAttrs();
    const float *epsilonPoint = attrs->GetAttrPointer<float>(0);
    const float epsilon = (epsilonPoint != nullptr) ? *epsilonPoint : 1e-5f;

    // 8. DataCopyPad srcGap 溢出判断
    bool needPerBatchLoad = ((static_cast<uint64_t>(numChannels - 1) * numSpatial * typeLength) > 65535);

    // 9. 填充tiling数据
    BatchNormalizationGradTilingData* tiling = context->GetTilingData<BatchNormalizationGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    OP_CHECK_IF(
        memset_s(tiling, sizeof(BatchNormalizationGradTilingData), 0, sizeof(BatchNormalizationGradTilingData)) != EOK,
        OP_LOGE(context, "set tiling data error"),
        return ge::GRAPH_FAILED);

    tiling->numChannels = numChannels;
    tiling->numBatches = numBatches;
    tiling->numSpatial = numSpatial;
    tiling->m = m;
    tiling->mFloat = static_cast<float>(m);
    tiling->coreNum = coreNum;
    tiling->channelsPerCore = channelsPerCore;
    tiling->tailChannels = tailChannels;
    tiling->spatialTileSize = spatialTileSize;
    tiling->spatialTileNum = spatialTileNum;
    tiling->spatialTailSize = spatialTailSize;
    tiling->batchStrideAligned = batchStrideAligned ? 1 : 0;
    tiling->batchesPerTile = batchesPerTile;
    tiling->batchGroups = batchGroups;
    tiling->tailBatches = tailBatches;
    tiling->paddedSpatial = paddedSpatial;
    tiling->epsilon = epsilon;
    tiling->blockSize = BLOCK_SIZE;
    tiling->typeLength = typeLength;
    tiling->elementsPerBlock = elementsPerBlock;
    tiling->needPerBatchLoad = needPerBatchLoad ? 1 : 0;

    context->SetBlockDim(coreNum);

    // 10. Workspace: 多核模式需要 AtomicAdd 归约空间
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (useMultiCore) {
        size_t sysWsSize = static_cast<size_t>(platform_ascendc::PlatformAscendC(context->GetPlatformInfo()).GetLibApiWorkSpaceSize());
        uint32_t paddedWsCh = numChannels + alignedMaxCPC;
        currentWorkspace[0] = 2 * paddedWsCh * sizeof(float) + sysWsSize;
    } else {
        currentWorkspace[0] = 0;
    }

    // 11. 设置tiling key
    uint64_t tilingKey = 0;
    if (dt == ge::DT_FLOAT) {
        tilingKey = GET_TPL_TILING_KEY(BN_GRAD_TPL_SCH_MODE_FLOAT);
        context->SetTilingKey(tilingKey);
    } else if (dt == ge::DT_FLOAT16) {
        tilingKey = GET_TPL_TILING_KEY(BN_GRAD_TPL_SCH_MODE_FLOAT16);
        context->SetTilingKey(tilingKey);
    } else {
        OP_LOGE(context, "get dtype error");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForBatchNormalizationGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(BatchNormalizationGrad).Tiling(BatchNormalizationGradTilingFunc).TilingParse<BatchNormalizationGradCompileInfo>(TilingParseForBatchNormalizationGrad);
} // namespace optiling
