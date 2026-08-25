/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_weight_quant_per_group_swat_tiling.cpp
 * \brief Per-Group weight-quant SWAT tiling implementation for A8W4 F8F4 scenario.
 */

#include "quant_batch_matmul_v4_weight_quant_per_group_swat_tiling.h"

#include <sstream>
#include <string>

#include "error_util.h"
#include "log/log.h"
#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"

namespace optiling {
using namespace matmul_v4;

namespace {
constexpr uint64_t DB_SIZE = 2UL;
constexpr uint64_t L1_FOUR_BUFFER = 4UL;
constexpr const char* OP_TYPE = "QuantBatchMatmulV4";

struct WeightQuantPerGroupSwatScenario {
    ge::DataType aDtype;
    ge::DataType bDtype;
    ge::DataType x2ScaleDtype;
};

bool MatchWeightQuantPerGroupSwatScenario(const WeightQuantPerGroupSwatScenario& scenario)
{
    bool isFp8A = (scenario.aDtype == ge::DT_FLOAT8_E4M3FN || scenario.aDtype == ge::DT_FLOAT8_E5M2);
    bool isFp4B = (scenario.bDtype == ge::DT_FLOAT4_E2M1 || scenario.bDtype == ge::DT_FLOAT);
    bool isFp16OrBf16Scale =
        (scenario.x2ScaleDtype == ge::DT_FLOAT16 || scenario.x2ScaleDtype == ge::DT_BF16);
    return isFp8A && isFp4B && isFp16OrBf16Scale;
}

ge::graphStatus GetWeightQuantPerGroupSwatScenario(
    const gert::TilingContext* context, WeightQuantPerGroupSwatScenario& scenario)
{
    if (context == nullptr) {
        OP_LOGE(OP_TYPE, "Tiling context is null.");
        return ge::GRAPH_FAILED;
    }

    const auto* x1Desc = context->GetInputDesc(X1_INDEX);
    const auto* x2Desc = context->GetInputDesc(X2_INDEX);
    const auto* x2ScaleDesc = context->GetOptionalInputDesc(X2_SCALE_INDEX);
    if (unlikely(x1Desc == nullptr || x2Desc == nullptr)) {
        OP_LOGE(context, "Get required x1/x2 desc failed");
        return ge::GRAPH_FAILED;
    }
    if (unlikely(x2ScaleDesc == nullptr)) {
        OP_LOGD(context, "x2Scale desc is missing, skip PerGroup SWAT template");
        return ge::GRAPH_PARAM_INVALID;
    }
    scenario = {x1Desc->GetDataType(), x2Desc->GetDataType(), x2ScaleDesc->GetDataType()};
    return ge::GRAPH_SUCCESS;
}

uint32_t GetScaleDtypeValue(ge::DataType scaleDtype)
{
    if (scaleDtype == ge::DT_BF16) {
        return 1U;
    }
    return 0U;
}
} // namespace

ge::graphStatus QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::GetShapeAttrsInfo()
{
    WeightQuantPerGroupSwatScenario scenario{};
    auto status = GetWeightQuantPerGroupSwatScenario(context_, scenario);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    if (!MatchWeightQuantPerGroupSwatScenario(scenario)) {
        return ge::GRAPH_PARAM_INVALID;
    }
    return QuantBatchMatmulV4TilingBase::GetShapeAttrsInfo();
}

bool QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::IsCapable()
{
    return IsWeightQuantPerGroupSwatScenario();
}

bool QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::IsWeightQuantPerGroupSwatScenario() const
{
    WeightQuantPerGroupSwatScenario scenario{inputParams_.aDtype, inputParams_.bDtype, inputParams_.x2ScaleDtype};
    return MatchWeightQuantPerGroupSwatScenario(scenario);
}

ge::graphStatus QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::DoOpTiling()
{
    OP_TILING_CHECK(CheckTilingDataCapacity(&tilingData_, sizeof(tilingData_)) != ge::GRAPH_SUCCESS,
                    OP_LOGE(inputParams_.opName, "unable to get pointer of PerGroup SWAT tiling data"),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CustomCheck(), OP_LOGE(inputParams_.opName, "Custom check failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckCoreNum(), OP_LOGE(inputParams_.opName, "Check CoreNum failed."), return ge::GRAPH_FAILED);

    WeightQuantMxSwatPlatformParam platform = {aicNum_,
                                                aicoreParams_.ubSize,
                                                aicoreParams_.l1Size,
                                                aicoreParams_.l0aSize,
                                                aicoreParams_.l0bSize,
                                                aicoreParams_.l0cSize};
    WeightQuantMxSwatShapeParam shape = {inputParams_.mSize, inputParams_.nSize, inputParams_.kSize};

    qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData mxTilingData;
    std::string reason;
    WeightQuantMxSwatTilingSolver doubleBufferSolver(DB_SIZE);
    bool solved = doubleBufferSolver.Solve(platform, shape, inputParams_.groupSize, inputParams_.hasBias,
                                           inputParams_.hasX1Scale, inputParams_.hasX2Scale, inputParams_.weightNz,
                                           inputParams_.cDtype, mxTilingData, reason);
    if (!solved) {
        OP_LOGD(inputParams_.opName, "2-buffer PerGroup SWAT tiling skipped: %s", reason.c_str());
        reason.clear();
        WeightQuantMxSwatTilingSolver fourBufferSolver(L1_FOUR_BUFFER, true);
        solved = fourBufferSolver.Solve(platform, shape, inputParams_.groupSize, inputParams_.hasBias,
                                        inputParams_.hasX1Scale, inputParams_.hasX2Scale, inputParams_.weightNz,
                                        inputParams_.cDtype, mxTilingData, reason);
    }
    OP_CHECK_IF(!solved,
                OP_LOGE(inputParams_.opName, "Unable to get PerGroup SWAT tiling for mnk[%lu, %lu, %lu]: %s",
                        inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, reason.c_str()),
                return ge::GRAPH_FAILED);

    tilingData_.m = mxTilingData.m;
    tilingData_.n = mxTilingData.n;
    tilingData_.k = mxTilingData.k;
    tilingData_.baseM = mxTilingData.baseM;
    tilingData_.baseN = mxTilingData.baseN;
    tilingData_.baseK = mxTilingData.baseK;
    tilingData_.tileShapeKL1 = mxTilingData.tileShapeKL1;
    tilingData_.usedCoreNum = mxTilingData.usedCoreNum;
    tilingData_.cubeNumBlocksM = mxTilingData.cubeNumBlocksM;
    tilingData_.cubeNumBlocksN = mxTilingData.cubeNumBlocksN;
    tilingData_.iterateOrder = mxTilingData.iterateOrder;
    tilingData_.mTailTile = mxTilingData.mTailTile;
    tilingData_.nTailTile = mxTilingData.nTailTile;
    tilingData_.mBaseTailSplitCnt = mxTilingData.mBaseTailSplitCnt;
    tilingData_.nBaseTailSplitCnt = mxTilingData.nBaseTailSplitCnt;
    tilingData_.mTailMain = mxTilingData.mTailMain;
    tilingData_.nTailMain = mxTilingData.nTailMain;
    tilingData_.nBubSize = mxTilingData.nBubSize;
    tilingData_.kBubSize = mxTilingData.kBubSize;
    tilingData_.groupSize = inputParams_.groupSize;
    tilingData_.hasBias = inputParams_.hasBias ? 1U : 0U;
    auto yScaleShape = context_->GetOptionalInputShape(Y_SCALE_INDEX);
    bool hasYScale = (yScaleShape != nullptr) && (yScaleShape->GetStorageShape().GetShapeSize() != 0);
    tilingData_.hasYScale = hasYScale ? 1U : 0U;
    tilingData_.weightNz = inputParams_.weightNz ? 1U : 0U;
    tilingData_.yDtype = static_cast<uint32_t>(inputParams_.cDtype);
    tilingData_.scaleDtype = GetScaleDtypeValue(inputParams_.x2ScaleDtype);
    tilingData_.l1BufferNum = mxTilingData.l1BufferNum;
    tilingData_.reserved = 0U;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::GetWorkspaceSize()
{
    workspaceSize_ = 0UL;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::PostTiling()
{
    auto status = SerializeTilingData(&tilingData_, sizeof(tilingData_), tilingData_.usedCoreNum);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    PrintSwatTilingData(true);
    return ge::GRAPH_SUCCESS;
}

void QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::PrintSwatTilingData(bool debugLevel) const
{
    DumpSwatTilingDataToLog(debugLevel);
}

void QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::DumpSwatTilingDataToLog(bool debugLevel) const
{
    std::stringstream ss;
    ss << "m/n/k: " << tilingData_.m << "/" << tilingData_.n << "/" << tilingData_.k
       << " baseM/baseN/baseK: " << tilingData_.baseM << "/" << tilingData_.baseN << "/" << tilingData_.baseK
       << " tileShapeKL1: " << tilingData_.tileShapeKL1
       << " usedCoreNum: " << tilingData_.usedCoreNum
       << " cubeNumBlocksM/N: " << tilingData_.cubeNumBlocksM << "/" << tilingData_.cubeNumBlocksN
       << " mTailTile/nTailTile: " << tilingData_.mTailTile << "/" << tilingData_.nTailTile
       << " mBaseTailSplitCnt/nBaseTailSplitCnt: " << tilingData_.mBaseTailSplitCnt << "/"
       << tilingData_.nBaseTailSplitCnt
       << " mTailMain/nTailMain: " << tilingData_.mTailMain << "/" << tilingData_.nTailMain
       << " nBubSize/kBubSize: " << tilingData_.nBubSize << "/" << tilingData_.kBubSize
       << " groupSize: " << tilingData_.groupSize
       << " weightNz: " << tilingData_.weightNz
       << " hasBias: " << tilingData_.hasBias
       << " hasYScale: " << tilingData_.hasYScale
       << " scaleDtype: " << tilingData_.scaleDtype
       << " l1BufferNum: " << tilingData_.l1BufferNum;
    if (debugLevel) {
        OPS_LOG_D(inputParams_.opName, "PerGroup SWAT tiling data: %s", ss.str().c_str());
    } else {
        OPS_LOG_E(inputParams_.opName, "PerGroup SWAT tiling data: %s", ss.str().c_str());
    }
}
} // namespace optiling
