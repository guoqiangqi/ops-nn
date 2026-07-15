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
 * \file swiglu_group_grad_tiling.cpp
 * \brief SwigluGroupGrad tiling implementation for Ascend950 (DAV_3510)
 */

#include "swiglu_group_grad_regbase_tiling.h"
#include <algorithm>
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "register/tilingdata_base.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {

constexpr uint64_t WS_SYS_SIZE = 0U;
constexpr int64_t FP32_BYTES_HOST = 4;
constexpr int64_t FP32_ALIGN_HOST = 8;
constexpr int64_t VEC_ALIGN_HOST = 64;
constexpr int64_t UB_MARGIN_BYTES = 8 * 1024;

namespace {
inline int64_t AlignUpHost(int64_t n, int64_t a) { return a <= 0 ? n : ((n + a - 1) / a) * a; }

inline int64_t FloorAlignHost(int64_t n, int64_t a) { return a <= 0 ? n : (n / a) * a; }

inline int64_t CeilDivHost(int64_t a, int64_t b) { return b <= 0 ? 0 : (a + b - 1) / b; }

} // namespace

ge::graphStatus SwigluGroupGradArch35Tiling::ComputeDataTypeParams(
    int64_t& HA, int64_t& dim2HA, int64_t& dt, int64_t& ubUsable)
{
    HA = AlignUpHost(inputData_.H, VEC_ALIGN_HOST);
    dim2HA = HA * 2;
    if (inputData_.gradYDtype == ge::DT_FLOAT) {
        dt = 4;
    } else if (inputData_.gradYDtype == ge::DT_FLOAT16 || inputData_.gradYDtype == ge::DT_BF16) {
        dt = 2;
    } else {
        dt = 4;
    }

    int64_t ubAvailable = static_cast<int64_t>(ubSize_);
    ubUsable = ubAvailable - UB_MARGIN_BYTES;
    OP_CHECK_IF(
        ubUsable <= 0,
        OP_LOGE(context_->GetNodeName(), "UB too small: available=%ld, margin=%ld", ubAvailable, UB_MARGIN_BYTES),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

int64_t SwigluGroupGradArch35Tiling::CalcNormalUbBytes(int64_t rows, int64_t HA, int64_t dim2HA, int64_t dt)
{
    int64_t dyQBytes = 2 * rows * HA * dt;
    int64_t xQBytes = 2 * rows * dim2HA * dt;
    int64_t dxOutQBytes = rows * dim2HA * dt;
    int64_t veccalcBytes = 0;
    if (dt < FP32_BYTES_HOST) {
        veccalcBytes += rows * HA * FP32_BYTES_HOST;
        veccalcBytes += rows * dim2HA * FP32_BYTES_HOST;
    }
    int64_t yOriginBytes = 0;
    if (inputData_.isWeight && inputData_.isYOrigin) {
        yOriginBytes += rows * HA * dt;
        if (dt < FP32_BYTES_HOST) {
            yOriginBytes += rows * HA * FP32_BYTES_HOST;
        }
    }
    int64_t weightBytes =
        inputData_.isWeight ? AlignUpHost((rows - 1) * FP32_BYTES_HOST + VEC_ALIGN_HOST * FP32_BYTES_HOST, 32) : 0;
    int64_t dwOutBytes =
        inputData_.isWeight ? AlignUpHost((rows - 1) * FP32_BYTES_HOST + VEC_ALIGN_HOST * FP32_BYTES_HOST, 32) : 0;
    return dyQBytes + xQBytes + dxOutQBytes + veccalcBytes + yOriginBytes + weightBytes + dwOutBytes;
}

int64_t SwigluGroupGradArch35Tiling::CalcSplitUbBytes(int64_t chunkH, int64_t HA, int64_t dt)
{
    int64_t chunks = CeilDivHost(HA, chunkH);
    int64_t dyQBytes = chunkH * dt;
    int64_t xQBytes = 2 * chunkH * dt;
    int64_t dxOutQBytes = 2 * chunkH * dt;
    int64_t veccalcBytes = 0;
    if (dt < FP32_BYTES_HOST) {
        veccalcBytes += chunkH * FP32_BYTES_HOST;
        veccalcBytes += 2 * chunkH * FP32_BYTES_HOST;
    }
    int64_t yOriginBytes = 0;
    if (inputData_.isWeight && inputData_.isYOrigin) {
        yOriginBytes += chunkH * dt;
        if (dt < FP32_BYTES_HOST) {
            yOriginBytes += chunkH * FP32_BYTES_HOST;
        }
    }
    int64_t dwAccumBytes = AlignUpHost(AlignUpHost(chunks, VEC_ALIGN_HOST) * FP32_BYTES_HOST, 32);
    int64_t weightBytes = inputData_.isWeight ? AlignUpHost(FP32_ALIGN_HOST * FP32_BYTES_HOST, 32) : 0;
    int64_t dwOutBytes = inputData_.isWeight ? AlignUpHost(FP32_ALIGN_HOST * FP32_BYTES_HOST, 32) : 0;
    return dyQBytes + xQBytes + dxOutQBytes + veccalcBytes + yOriginBytes + dwAccumBytes + weightBytes + dwOutBytes;
}

ge::graphStatus SwigluGroupGradArch35Tiling::TryCalcNormalTiling(
    int64_t HA, int64_t dim2HA, int64_t dt, int64_t ubUsable, int64_t& splitHidden, int64_t& blkH)
{
    int64_t dyQPerRow = 2 * HA * dt;
    int64_t xQPerRow = 2 * dim2HA * dt;
    int64_t dxOutQPerRow = dim2HA * dt;
    int64_t veccalcPerRow = 0;
    if (dt < FP32_BYTES_HOST) {
        veccalcPerRow += HA * FP32_BYTES_HOST;
        veccalcPerRow += dim2HA * FP32_BYTES_HOST;
    }
    int64_t yOriginPerRow = 0;
    if (inputData_.isWeight && inputData_.isYOrigin) {
        yOriginPerRow += HA * dt;
        if (dt < FP32_BYTES_HOST) {
            yOriginPerRow += HA * FP32_BYTES_HOST;
        }
    }
    int64_t totalPerRowNormalLowerBound = dyQPerRow + xQPerRow + dxOutQPerRow + veccalcPerRow + yOriginPerRow +
                                          (inputData_.isWeight ? 2 * FP32_BYTES_HOST : 0);
    OP_CHECK_IF(
        totalPerRowNormalLowerBound <= 0,
        OP_LOGE(context_->GetNodeName(), "totalPerRowNormal is invalid, value=%ld", totalPerRowNormalLowerBound),
        return ge::GRAPH_FAILED);

    int64_t rawBlkH = ubUsable / totalPerRowNormalLowerBound;
    if (rawBlkH <= 0) {
        splitHidden = 1;
        return ge::GRAPH_SUCCESS;
    }
    blkH = std::min(rawBlkH, inputData_.totalRows);
    if (blkH >= FP32_ALIGN_HOST) {
        blkH = FloorAlignHost(blkH, FP32_ALIGN_HOST);
    }
    if (blkH <= 0) {
        blkH = 1;
    }
    while (blkH > 0 && CalcNormalUbBytes(blkH, HA, dim2HA, dt) > ubUsable) {
        if (blkH > FP32_ALIGN_HOST) {
            blkH = FloorAlignHost(blkH - 1, FP32_ALIGN_HOST);
        } else {
            blkH--;
        }
    }
    if (blkH <= 0) {
        splitHidden = 1;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::TryCalcSplitTiling(
    int64_t HA, int64_t dt, int64_t ubUsable, int64_t& ubChunkH, int64_t& numChunksPerRow, int64_t& blkH)
{
    int64_t perElementBytes = 5 * dt;
    if (dt < FP32_BYTES_HOST) {
        perElementBytes += 3 * FP32_BYTES_HOST;
    }
    if (inputData_.isWeight && inputData_.isYOrigin) {
        perElementBytes += dt;
        if (dt < FP32_BYTES_HOST) {
            perElementBytes += FP32_BYTES_HOST;
        }
    }
    int64_t minFixedBytes = AlignUpHost(VEC_ALIGN_HOST * FP32_BYTES_HOST, 32) +
                            (inputData_.isWeight ? 2 * AlignUpHost(FP32_ALIGN_HOST * FP32_BYTES_HOST, 32) : 0);
    OP_CHECK_IF(
        perElementBytes <= 0 || ubUsable <= minFixedBytes,
        OP_LOGE(
            context_->GetNodeName(), "invalid chunk ub params, ubUsable=%ld, minFixedBytes=%ld, perElementBytes=%ld",
            ubUsable, minFixedBytes, perElementBytes),
        return ge::GRAPH_FAILED);

    int64_t rawUbChunkH = (ubUsable - minFixedBytes) / perElementBytes;
    ubChunkH = FloorAlignHost(rawUbChunkH, VEC_ALIGN_HOST);
    if (ubChunkH > HA) {
        ubChunkH = HA;
    }
    if (ubChunkH < VEC_ALIGN_HOST) {
        ubChunkH = VEC_ALIGN_HOST;
    }
    while (ubChunkH >= VEC_ALIGN_HOST && CalcSplitUbBytes(ubChunkH, HA, dt) > ubUsable) {
        ubChunkH -= VEC_ALIGN_HOST;
    }
    OP_CHECK_IF(
        ubChunkH < VEC_ALIGN_HOST,
        OP_LOGE(
            context_->GetNodeName(), "ubChunkH is invalid, ubUsable=%ld, H=%ld, HA=%ld", ubUsable, inputData_.H, HA),
        return ge::GRAPH_FAILED);

    numChunksPerRow = CeilDivHost(HA, ubChunkH);
    blkH = 1;
    return ge::GRAPH_SUCCESS;
}

void SwigluGroupGradArch35Tiling::ComputeBlockDist(int64_t blkH, int64_t& rFB)
{
    int64_t coreNum = coreNumAll_;
    rFB = CeilDivHost(inputData_.totalRows, coreNum);
    rFB = CeilDivHost(rFB, blkH) * blkH;
    if (rFB <= 0) {
        rFB = 1;
    }
}

void SwigluGroupGradArch35Tiling::FillTilingFields(
    int64_t HA, int64_t blkH, int64_t splitHidden, int64_t ubChunkH, int64_t numChunksPerRow, int64_t rFB)
{
    tiling->coreNumAll = coreNumAll_;
    tiling->totalRows = inputData_.totalRows;
    tiling->H = inputData_.H;
    tiling->blkH = blkH;
    tiling->splitHidden = splitHidden;
    tiling->clampLimit = inputData_.clampLimit;
    tiling->groupIndexG = inputData_.groupIndexG;
    tiling->ubChunkH = ubChunkH;
    tiling->numChunksPerRow = numChunksPerRow;
    tiling->blockFactor = rFB;

    bool canUseSimt = (inputData_.isYOrigin == 0);
    schMode_ = (canUseSimt && ((inputData_.totalRows < coreNumAll_ / 2) || (inputData_.H < VEC_ALIGN_HOST / 2))) ?
                   TPL_SIMT_KERNEL :
                   TPL_REGBASE_KERNEL;

    OP_LOGD(
        context_->GetNodeName(),
        "CalcTilingStrategy: coreNum=%ld, T=%ld, H=%ld, HA=%ld, blkH=%ld, rFB=%ld, usedCores=%ld, splitHidden=%ld, "
        "ubChunkH=%ld, numChunksPerRow=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld, hasClamp=%ld, "
        "clampLimit=%.2f, schMode=%ld",
        coreNumAll_, inputData_.totalRows, inputData_.H, HA, blkH, rFB, CeilDivHost(inputData_.totalRows, rFB),
        splitHidden, ubChunkH, numChunksPerRow, inputData_.isWeight, inputData_.isYOrigin, inputData_.isGroupIndex,
        inputData_.hasClamp, inputData_.clampLimit, schMode_);
}

ge::graphStatus SwigluGroupGradArch35Tiling::CalcTilingStrategy()
{
    int64_t HA = 0;
    int64_t dim2HA = 0;
    int64_t dt = 0;
    int64_t ubUsable = 0;
    OP_CHECK_IF(
        ComputeDataTypeParams(HA, dim2HA, dt, ubUsable) != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "ComputeDataTypeParams failed"), return ge::GRAPH_FAILED);

    int64_t splitHidden = 0;
    int64_t blkH = 0;
    OP_CHECK_IF(
        TryCalcNormalTiling(HA, dim2HA, dt, ubUsable, splitHidden, blkH) != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "TryCalcNormalTiling failed"), return ge::GRAPH_FAILED);

    int64_t ubChunkH = HA;
    int64_t numChunksPerRow = 1;
    if (splitHidden == 1) {
        OP_CHECK_IF(
            TryCalcSplitTiling(HA, dt, ubUsable, ubChunkH, numChunksPerRow, blkH) != ge::GRAPH_SUCCESS,
            OP_LOGE(context_->GetNodeName(), "TryCalcSplitTiling failed"), return ge::GRAPH_FAILED);
    }

    int64_t rFB = 0;
    ComputeBlockDist(blkH, rFB);
    FillTilingFields(HA, blkH, splitHidden, ubChunkH, numChunksPerRow, rFB);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::SetTilingData() const { return ge::GRAPH_SUCCESS; }

bool SwigluGroupGradArch35Tiling::IsCapable()
{
    bool preferSimt = (inputData_.totalRows < coreNumAll_ / 2) || (inputData_.H < VL_FP32_ARCH35 / 2);
    return !preferSimt;
}

ge::graphStatus SwigluGroupGradArch35Tiling::DoOpTiling()
{
    tiling = context_->GetTilingData<SwigluGroupGradTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tiling);
    OP_CHECK_IF(
        memset_s(tiling, sizeof(SwigluGroupGradTilingData), 0, sizeof(SwigluGroupGradTilingData)) != EOK,
        OP_LOGE(context_->GetNodeName(), "memset tiling data error"), return ge::GRAPH_FAILED);

    if (inputData_.totalRows == 0 || inputData_.H == 0) {
        tiling->coreNumAll = coreNumAll_;
        tiling->totalRows = 0;
        tiling->H = 0;
        tiling->blkH = 0;
        tiling->splitHidden = 0;
        tiling->clampLimit = 0.0f;
        tiling->blockFactor = 0;
        tiling->groupIndexG = 0;
        tiling->ubChunkH = 0;
        tiling->numChunksPerRow = 0;
        schMode_ = TPL_REGBASE_KERNEL;
        return ge::GRAPH_SUCCESS;
    }
    OP_CHECK_IF(
        CalcTilingStrategy() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "CalcTilingStrategy failed"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus SwigluGroupGradArch35Tiling::GetWorkspaceSize()
{
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SwigluGroupGradArch35Tiling::PostTiling()
{
    uint64_t tilingKey = GetTilingKey();
    context_->SetTilingKey(tilingKey);

    if (inputData_.totalRows == 0 || inputData_.H == 0) {
        context_->SetBlockDim(1);
    } else if (schMode_ == TPL_SIMT_KERNEL) {
        int64_t simtRowsPerCore = CeilDivHost(inputData_.totalRows, coreNumAll_);
        if (simtRowsPerCore <= 0) {
            simtRowsPerCore = 1;
        }
        int64_t simtUsedCoreNum = CeilDivHost(inputData_.totalRows, simtRowsPerCore);
        if (simtUsedCoreNum <= 0) {
            simtUsedCoreNum = 1;
        }
        context_->SetBlockDim(simtUsedCoreNum);
    } else {
        int64_t usedCoreNum = CeilDivHost(inputData_.totalRows, tiling->blockFactor);
        if (usedCoreNum <= 0) {
            usedCoreNum = 1;
        }
        context_->SetBlockDim(usedCoreNum);
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t SwigluGroupGradArch35Tiling::GetTilingKey() const
{
    uint64_t key = GET_TPL_TILING_KEY(
        static_cast<uint32_t>(schMode_), static_cast<uint32_t>(inputData_.hasClamp),
        static_cast<uint32_t>(inputData_.isWeight), static_cast<uint32_t>(inputData_.isYOrigin),
        static_cast<uint32_t>(inputData_.isGroupIndex));
    OP_LOGI(
        context_->GetNodeName(),
        "GetTilingKey: key=%lu, schMode=%ld, hasClamp=%ld, isWeight=%ld, isYOrigin=%ld, isGroupIndex=%ld", key,
        schMode_, inputData_.hasClamp, inputData_.isWeight, inputData_.isYOrigin, inputData_.isGroupIndex);
    return key;
}

REGISTER_OPS_TILING_TEMPLATE(SwigluGroupGrad, SwigluGroupGradArch35Tiling, 0);

} // namespace optiling
