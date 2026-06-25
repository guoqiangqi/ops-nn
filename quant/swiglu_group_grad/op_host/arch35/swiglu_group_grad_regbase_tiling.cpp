/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_group_grad_regbase_tiling.cpp
 * \brief SwigluGroupGrad RegBase tiling implementation (arch35, Ascend950)
 */

#include "swiglu_group_grad_regbase_tiling.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

constexpr int64_t WS_SYS_SIZE = 16 * 1024 * 1024;

ge::graphStatus SwigluGroupGradRegBaseTiling::GetPlatformInfo()
{
    return GetSwigluGroupGradPlatformInfo(context_, ubSize_, coreNumAll_);
}

ge::graphStatus SwigluGroupGradRegBaseTiling::GetShapeAttrsInfo()
{
    return GetSwigluGroupGradShapeAttrsInfo(context_, inputData);
}

bool SwigluGroupGradRegBaseTiling::IsCapable()
{
    bool canUseSimt = (inputData.isYOrigin == 0);
    bool preferSimt = canUseSimt &&
        ((inputData.totalRows < coreNumAll_ / 2) || (inputData.H < VL_FP32_ARCH35 / 2));
    return !preferSimt;
}

ge::graphStatus SwigluGroupGradRegBaseTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradRegBaseTiling::GetWorkspaceSize()
{
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradRegBaseTiling::CalcTilingStrategy()
{
    int64_t H = inputData.H;
    int64_t totalRows = inputData.totalRows;
    int64_t HA = ((H + VL_FP32_ARCH35 - 1) / VL_FP32_ARCH35) * VL_FP32_ARCH35;
    int64_t dim2HA = HA * 2;
    constexpr int64_t FP32_ALIGN = 8;
    constexpr int64_t FP32_BYTES = 4;

    int64_t dt = 0;
    if (inputData.gradYDtype == ge::DT_FLOAT) {
        dt = 4;
    } else if (inputData.gradYDtype == ge::DT_FLOAT16 || inputData.gradYDtype == ge::DT_BF16) {
        dt = 2;
    } else {
        dt = 4;
    }

    int64_t ubAvailable = static_cast<int64_t>(ubSize_);
    int64_t ubMargin = 8 * 1024;
    int64_t ubUsable = ubAvailable - ubMargin;

    OP_CHECK_IF(
        ubUsable <= 0,
        OP_LOGE(context_->GetNodeName(), "UB too small: available=%ld, margin=%ld", ubAvailable, ubMargin),
        return ge::GRAPH_FAILED);

    int64_t veccalcPerRow = (dt < FP32_BYTES) ? (3 * HA * FP32_BYTES) : 0;
    int64_t ioQueuesPerRow = (2 * HA + 2 * dim2HA + dim2HA) * dt;

    if (inputData.isWeight && inputData.isYOrigin) {
        if (dt < FP32_BYTES) {
            veccalcPerRow += HA * FP32_BYTES;
        }
        ioQueuesPerRow += HA * dt;
    }
    if (inputData.isWeight) {
        ioQueuesPerRow += 2 * FP32_BYTES;
    }

    int64_t totalPerRowNormal = veccalcPerRow + ioQueuesPerRow;

    OP_CHECK_IF(
        totalPerRowNormal <= 0,
        OP_LOGE(context_->GetNodeName(), "totalPerRowNormal is invalid, value=%ld", totalPerRowNormal),
        return ge::GRAPH_FAILED);

    int64_t splitHidden = 0;
    int64_t ubChunkH = HA;
    int64_t numChunksPerRow = 1;
    int64_t blkH = 0;

    if (totalPerRowNormal > ubUsable) {
        splitHidden = 1;

        int64_t veccalcBytesPerChunkElement = (dt < FP32_BYTES) ? (3 * FP32_BYTES) : 0;
        if (inputData.isWeight && inputData.isYOrigin && dt < FP32_BYTES) {
            veccalcBytesPerChunkElement += FP32_BYTES;
        }
        int64_t bytesPerChunkElement = veccalcBytesPerChunkElement + 5 * dt;
        if (inputData.isWeight && inputData.isYOrigin) {
            bytesPerChunkElement += dt;
        }

        int64_t chunkFixedOverhead = 128;

        OP_CHECK_IF(
            bytesPerChunkElement <= 0 || ubUsable <= chunkFixedOverhead,
            OP_LOGE(context_->GetNodeName(),
                "invalid chunk ub params, ubUsable=%ld, chunkFixedOverhead=%ld, bytesPerChunkElement=%ld",
                ubUsable, chunkFixedOverhead, bytesPerChunkElement),
            return ge::GRAPH_FAILED);

        int64_t rawUbChunkH = (ubUsable - chunkFixedOverhead) / bytesPerChunkElement;
        ubChunkH = FloorAlign(rawUbChunkH, FP32_ALIGN);
        if (ubChunkH < FP32_ALIGN) { ubChunkH = FP32_ALIGN; }
        if (ubChunkH > HA) { ubChunkH = HA; }
        if (ubChunkH >= FP32_ALIGN) { ubChunkH = FloorAlign(ubChunkH, FP32_ALIGN); }
        if (ubChunkH <= 0) { ubChunkH = FP32_ALIGN; }

        numChunksPerRow = CeilDiv(HA, ubChunkH);

        int64_t dwAccumBytes = ((numChunksPerRow * FP32_BYTES + 31) / 32) * 32;
        int64_t weightDwBytes = inputData.isWeight ? 64 : 0;
        int64_t actualFixedOverhead = dwAccumBytes + weightDwBytes;
        if (actualFixedOverhead > 128) {
            int64_t correctedAvailable = ubUsable - actualFixedOverhead;
            if (correctedAvailable > 0 && bytesPerChunkElement > 0) {
                int64_t correctedRawUbChunkH = correctedAvailable / bytesPerChunkElement;
                int64_t correctedUbChunkH = FloorAlign(correctedRawUbChunkH, FP32_ALIGN);
                if (correctedUbChunkH < FP32_ALIGN) { correctedUbChunkH = FP32_ALIGN; }
                if (correctedUbChunkH > HA) { correctedUbChunkH = HA; }
                if (correctedUbChunkH > 0) {
                    ubChunkH = correctedUbChunkH;
                    numChunksPerRow = CeilDiv(HA, ubChunkH);
                }
            }
        }

        blkH = 1;
    } else {
        splitHidden = 0;
        ubChunkH = HA;
        numChunksPerRow = 1;

        int64_t rawBlkH = ubUsable / totalPerRowNormal;
        blkH = rawBlkH;

        OP_CHECK_IF(
            blkH <= 0,
            OP_LOGE(context_->GetNodeName(), "blkH is invalid, ubUsable=%ld, totalPerRowNormal=%ld",
                ubUsable, totalPerRowNormal),
            return ge::GRAPH_FAILED);

        if (blkH > totalRows) { blkH = totalRows; }
        if (blkH >= FP32_ALIGN) { blkH = FloorAlign(blkH, FP32_ALIGN); }
        if (blkH <= 0) { blkH = 1; }
    }

    int64_t rFB = CeilDiv(totalRows, coreNumAll_);
    rFB = CeilDiv(rFB, blkH) * blkH;
    if (rFB <= 0) { rFB = 1; }

    tiling->coreNumAll = coreNumAll_;
    tiling->totalRows = totalRows;
    tiling->H = H;
    tiling->blkH = blkH;
    tiling->splitHidden = splitHidden;
    tiling->blockFactor = rFB;
    tiling->groupIndexG = inputData.groupIndexG;
    tiling->ubChunkH = ubChunkH;
    tiling->numChunksPerRow = numChunksPerRow;
    // tiling->clampLimit = inputData.clampLimit;
    // tiling->clampLimitRecp = (inputData.clampLimit > 0.0f) ? (1.0f / inputData.clampLimit) : 0.0f;

    schMode_ = TPL_REGBASE_KERNEL;

    OP_LOGD(context_->GetNodeName(),
        "RegBase CalcTilingStrategy: coreNum=%ld, T=%ld, H=%ld, HA=%ld, blkH=%ld, rFB=%ld, "
        "splitHidden=%ld, ubChunkH=%ld, numChunksPerRow=%ld",
        coreNumAll_, totalRows, H, HA, blkH, rFB, splitHidden, ubChunkH, numChunksPerRow);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradRegBaseTiling::DoOpTiling()
{
    tiling = context_->GetTilingData<SwigluGroupGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(SwigluGroupGradTilingData), 0, sizeof(SwigluGroupGradTilingData)) != EOK,
        OP_LOGE(context_->GetNodeName(), "memset tiling data error"), return ge::GRAPH_FAILED);

    if (inputData.totalRows == 0 || inputData.H == 0) {
        tiling->coreNumAll = coreNumAll_;
        tiling->totalRows = 0;
        tiling->H = 0;
        tiling->blkH = 0;
        tiling->splitHidden = 0;
        // tiling->clampLimit = 0.0f;
        // tiling->clampLimitRecp = 0.0f;
        tiling->blockFactor = 0;
        tiling->groupIndexG = 0;
        tiling->ubChunkH = 0;
        tiling->numChunksPerRow = 0;
        schMode_ = TPL_REGBASE_KERNEL;
        context_->SetBlockDim(1);
        return ge::GRAPH_SUCCESS;
    }

    return CalcTilingStrategy();
}

uint64_t SwigluGroupGradRegBaseTiling::GetTilingKey() const
{
    uint64_t key = GET_TPL_TILING_KEY(
        static_cast<uint32_t>(schMode_), static_cast<uint32_t>(inputData.hasClamp),
        static_cast<uint32_t>(inputData.isWeight), static_cast<uint32_t>(inputData.isYOrigin),
        static_cast<uint32_t>(inputData.isGroupIndex));

    OP_LOGI(context_->GetNodeName(),
        "RegBase GetTilingKey: key=%lu, schMode=%ld, hasClamp=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld",
        key, schMode_, inputData.hasClamp, inputData.isWeight, inputData.isYOrigin, inputData.isGroupIndex);
    return key;
}

ge::graphStatus SwigluGroupGradRegBaseTiling::PostTiling()
{
    uint64_t tilingKey = GetTilingKey();
    context_->SetTilingKey(tilingKey);

    if (inputData.totalRows == 0 || inputData.H == 0) {
        context_->SetBlockDim(1);
    } else {
        int64_t usedCoreNum = CeilDiv(inputData.totalRows, tiling->blockFactor);
        if (usedCoreNum <= 0) { usedCoreNum = 1; }
        context_->SetBlockDim(usedCoreNum);
    }

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(SwigluGroupGrad, SwigluGroupGradRegBaseTiling, 10);

} // namespace optiling
