/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file dynamic_dual_level_mx_quant_tiling.cpp
 * \brief
 */

#include "dynamic_dual_level_mx_quant_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "error_util.h"
#include "util/math_util.h"
#include "quant/dynamic_dual_level_mx_quant/op_kernel/arch35/dynamic_dual_level_mx_quant_struct.h"
#include "dynamic_dual_level_mx_quant_tiling.h"

using namespace std;
using namespace ge;
using namespace AscendC;
using namespace DynamicDualLevelMxQuantOp;

namespace optiling {
constexpr int64_t INDEX_ATTR_ROUND_MODE = 0;
constexpr int64_t INDEX_ATTR_LEVEL0_BLOCK_SIZE = 1;
constexpr int64_t INDEX_ATTR_LEVEL1_BLOCK_SIZE = 2;
constexpr int64_t DIGIT_ONE = 1;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_64 = 64;
constexpr int64_t BLOCK_SIZE = 512;
constexpr int64_t UB_PROCESS_SIZE = DIGIT_64 * BLOCK_SIZE;
constexpr int64_t BYTES_OF_INPUT_TYPE = 2;
constexpr int64_t RESERVED_UB_SIZE = 1024;
constexpr int64_t N_BUFFER = 2;
constexpr int64_t DEFAULT_LEVEL0_BLOCK_SIZE = 512;
constexpr int64_t DEFAULT_LEVEL1_BLOCK_SIZE = 32;
constexpr int64_t DST_TYPE_FP4E2M1 = 40;
constexpr int64_t DST_TYPE_FP4E1M2 = 41;

const std::set<ge::DataType> INPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};
const std::set<ge::DataType> Y_SUPPORT_DTYPE_FP4_SET = {ge::DT_FLOAT4_E2M1};
const std::set<ge::DataType> LEVEL0_SCALE_OUTPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT};
const std::set<ge::DataType> LEVEL1_SCALE_OUTPUT_SUPPORT_DTYPE_SET = {ge::DT_FLOAT8_E8M0};

RoundModeList DynamicDualLevelMxQuantOptimizeTiling::GetRoundMode(const std::string& roundMode)
{
    if (roundMode == "rint") {
        return RoundModeList::MODE_RINT;
    } else if (roundMode == "round") {
        return RoundModeList::MODE_ROUND;
    } else if (roundMode == "floor") {
        return RoundModeList::MODE_FLOOR;
    }
    return RoundModeList::MODE_UNDEFINED;
}

ge::graphStatus DynamicDualLevelMxQuantOptimizeTiling::MergeAxis()
{
    auto xShapePtr = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShapePtr);
    auto xShape = xShapePtr->GetStorageShape();

    tilingParams.rowSize = 1;
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        tilingParams.rowSize *= xShape.GetDim(i);
    }
    OP_LOGD(context_->GetNodeName(), "Tiling usedCoreNum is %ld.", tilingParams.usedCoreNum);
    tilingParams.colSize = xShape.GetDim(xShape.GetDimNum() - 1);
    OP_LOGD(context_->GetNodeName(), "Tiling usedCoreNum is %ld.", tilingParams.usedCoreNum);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicDualLevelMxQuantOptimizeTiling::AutoTiling()
{
    OP_LOGD("AutoTiling", "Template AutoTiling Enter.");

    int64_t totalSize = tilingParams.colSize * tilingParams.rowSize;
    int64_t blockNum = Ops::Base::CeilDiv(totalSize, UB_PROCESS_SIZE);
    tilingParams.totalTaskNum = blockNum;
    tilingParams.usedCoreNum = std::min(tilingParams.totalCoreNum, blockNum);
    tilingParams.usedCoreNum = tilingParams.usedCoreNum == 0 ? 1 : tilingParams.usedCoreNum;

    tilingParams.normalTileBlockNum = Ops::Base::CeilDiv(blockNum, tilingParams.usedCoreNum);
    tilingParams.tailTileBlockNum = blockNum / tilingParams.usedCoreNum;
    tilingParams.normalCoreNum = blockNum % tilingParams.usedCoreNum;

    tilingParams.normalTileSize = tilingParams.normalTileBlockNum * UB_PROCESS_SIZE;
    tilingParams.tailTileSize = tilingParams.tailTileBlockNum * UB_PROCESS_SIZE;
    tilingParams.tailCoreTailBlockSize = totalSize % UB_PROCESS_SIZE;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicDualLevelMxQuantOptimizeTiling::SplitCore()
{
    uint64_t xUbSize = UB_PROCESS_SIZE * BYTES_OF_INPUT_TYPE * N_BUFFER;
    uint64_t yUbSize = UB_PROCESS_SIZE / DIGIT_TWO * N_BUFFER;
    uint64_t tempMaxUbSize = DIGIT_64 * (BLOCK_SIZE / DEFAULT_LEVEL1_BLOCK_SIZE) * BYTES_OF_INPUT_TYPE;
    uint64_t tempScaleUbSize = DIGIT_64 * (BLOCK_SIZE / DEFAULT_LEVEL1_BLOCK_SIZE) * sizeof(uint32_t);
    uint64_t tmpLevel0MaxUbSize = DIGIT_64 * sizeof(uint32_t);

    uint64_t mxOutUbSize = DIGIT_64 * (BLOCK_SIZE / DEFAULT_LEVEL1_BLOCK_SIZE) * N_BUFFER;
    uint64_t scale1OutUbSize = DIGIT_64 * sizeof(uint32_t) * N_BUFFER;

    tilingParams.ubFactor =
        (tilingParams.ubSize - RESERVED_UB_SIZE) /
        (xUbSize + yUbSize + tempMaxUbSize + tempScaleUbSize + mxOutUbSize + scale1OutUbSize + tmpLevel0MaxUbSize);
    OP_CHECK_IF(
        tilingParams.ubSize <= RESERVED_UB_SIZE || tilingParams.ubFactor <= 0,
        OP_LOGE(
            context_->GetNodeName(), "Invalid ubSize/ubFactor for SplitCore: ubSize: %ld, ubFactor: %ld",
            tilingParams.ubSize, tilingParams.ubFactor),
        return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicDualLevelMxQuantOptimizeTiling::SetTilingParams()
{
    OP_LOGD(context_->GetNodeName(), "Enter DynamicDualLevelMxQuantOptimizeTiling SetTilingParams.");

    tilingParams.level0BlockSize = DEFAULT_LEVEL0_BLOCK_SIZE;
    tilingParams.level1BlockSize = DEFAULT_LEVEL1_BLOCK_SIZE;
    tilingParams.blockSize = BLOCK_SIZE;
    MergeAxis();
    AutoTiling();
    if (SplitCore() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (tilingParams.normalTileBlockNum) {
        tilingParams.normalTileLoopNum = Ops::Base::CeilDiv(tilingParams.normalTileBlockNum, tilingParams.ubFactor);
    } else {
        tilingParams.normalTileLoopNum = 1;
    }

    if (tilingParams.tailTileBlockNum) {
        tilingParams.tailTileLoopNum = Ops::Base::CeilDiv(tilingParams.tailTileBlockNum, tilingParams.ubFactor);
    } else {
        tilingParams.tailTileLoopNum = 1;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DynamicDualLevelMxQuantOptimizeTiling::DoTiling()
{
    OP_LOGD(context_->GetNodeName(), "Enter DynamicDualLevelMxQuantOptimizeTiling DoTiling.");

    OP_CHECK_IF(
        SetTilingParams() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "DynamicDualLevelMxQuantOptimizeTiling SetTilingParams failed"),
        return ge::GRAPH_FAILED);

    SetTilingKey();
    SetTilingData();
    PrintTilingData();

    OP_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    auto rawTilingData = context_->GetRawTilingData();
    uint64_t tilingDataSize = sizeof(tilingData);
    errno_t ret = memcpy_s(
        rawTilingData->GetData(), rawTilingData->GetCapacity(), reinterpret_cast<void*>(&tilingData), tilingDataSize);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "Tiling DataSize Greater than capacity, please check.");
        return ge::GRAPH_FAILED;
    }
    context_->GetRawTilingData()->SetDataSize(tilingDataSize);

    OP_LOGD(context_->GetNodeName(), "Tiling usedCoreNum is %ld.", tilingParams.usedCoreNum);
    context_->SetBlockDim(tilingParams.usedCoreNum);

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = tilingParams.workspaceSize;

    return ge::GRAPH_SUCCESS;
}

void DynamicDualLevelMxQuantOptimizeTiling::SetTilingKey()
{
    if (tilingParams.roundMode == static_cast<int64_t>(RoundModeList::MODE_ROUND)) {
        roundMode_ = TPL_ROUND;
    } else if (tilingParams.roundMode == static_cast<int64_t>(RoundModeList::MODE_FLOOR)) {
        roundMode_ = TPL_FLOOR;
    } else if (tilingParams.roundMode == static_cast<int64_t>(RoundModeList::MODE_RINT)) {
        roundMode_ = TPL_RINT;
    }
    templateMode_ = TPL_OPTIMIZE;
    if (tilingParams.dstType == DST_TYPE_FP4E2M1) {
        dstType_ = TPL_DST_TYPE_FP4E2M1;
    } else if (tilingParams.dstType == DST_TYPE_FP4E1M2) {
        dstType_ = TPL_DST_TYPE_FP4E1M2;
    }

    uint64_t scaleAlg_ = TPL_SCALE_ALG_0;
    if (tilingParams.scaleAlg == DIGIT_TWO) {
        scaleAlg_ = TPL_SCALE_ALG_2;
    }

    int64_t tilingKey = GET_TPL_TILING_KEY(templateMode_, roundMode_, dstType_, scaleAlg_);
    OP_LOGD(
        context_->GetNodeName(), "templateMode_ is %ld,roundMode is %ld, dstType is %ld, scaleAlg is %ld",
        templateMode_, roundMode_, dstType_, scaleAlg_);
    context_->SetTilingKey(tilingKey);
}

void DynamicDualLevelMxQuantOptimizeTiling::SetTilingData()
{
    tilingData->tilingKey = tilingParams.tilingKey;
    tilingData->totalCoreNum = tilingParams.totalCoreNum;
    tilingData->usedCoreNum = tilingParams.usedCoreNum;
    tilingData->totalTaskNum = tilingParams.totalTaskNum;
    tilingData->roundMode = tilingParams.roundMode;
    tilingData->level0BlockSize = tilingParams.level0BlockSize;
    tilingData->level1BlockSize = tilingParams.level1BlockSize;
    tilingData->rowSize = tilingParams.rowSize;
    tilingData->colSize = tilingParams.colSize;
    tilingData->blockSize = tilingParams.blockSize;
    tilingData->normalTileBlockNum = tilingParams.normalTileBlockNum;
    tilingData->tailTileBlockNum = tilingParams.tailTileBlockNum;
    tilingData->normalTileSize = tilingParams.normalTileSize;
    tilingData->tailTileSize = tilingParams.tailTileSize;
    tilingData->normalTileLoopNum = tilingParams.normalTileLoopNum;
    tilingData->tailTileLoopNum = tilingParams.tailTileLoopNum;
    tilingData->ubFactor = tilingParams.ubFactor;
    tilingData->normalCoreNum = tilingParams.normalCoreNum;
    tilingData->needSmoothScale = tilingParams.needSmoothScale;
    tilingData->tailCoreTailBlockSize = tilingParams.tailCoreTailBlockSize;
    tilingData->dstType = tilingParams.dstType;
    tilingData->scaleAlg = tilingParams.scaleAlg;
    tilingData->dstTypeMax = tilingParams.dstTypeMax;
    tilingData->invDstTypeMax = tilingParams.invDstTypeMax;
}

void DynamicDualLevelMxQuantOptimizeTiling::PrintTilingData()
{
    OP_LOGD(
        context_->GetNodeName(),
        "TilingData tilingKey: %ld, totalCoreNum: %ld, usedCoreNum: %ld,totalTaskNum: %ld, roundMode: %ld, "
        "level0BlockSize: %ld, level1BlockSize: %ld, "
        "rowSize: %ld, colSize: %ld, blockSize: %ld, "
        "normalTileBlockNum: %ld, tailTileBlockNum: %ld, "
        "normalTileSize: %ld, tailTileSize: %ld, "
        "normalTileLoopNum: %ld, tailTileLoopNum: %ld, "
        "ubFactor: %ld, normalCoreNum: %ld, needSmoothScale: %ld, tailCoreTailBlockSize: %ld, "
        "dstType: %ld, scaleAlg: %ld, dstTypeMax: %f, invDstTypeMax: %f",
        tilingData->tilingKey, tilingData->totalCoreNum, tilingData->usedCoreNum, tilingData->totalTaskNum,
        tilingData->roundMode, tilingData->level0BlockSize, tilingData->level1BlockSize, tilingData->rowSize,
        tilingData->colSize, tilingData->blockSize, tilingData->normalTileBlockNum, tilingData->tailTileBlockNum,
        tilingData->normalTileSize, tilingData->tailTileSize, tilingData->normalTileLoopNum, tilingData->tailTileLoopNum,
        tilingData->ubFactor, tilingData->normalCoreNum, tilingData->needSmoothScale, tilingData->tailCoreTailBlockSize,
        tilingData->dstType, tilingData->scaleAlg, tilingData->dstTypeMax, tilingData->invDstTypeMax);
}

} // namespace optiling
