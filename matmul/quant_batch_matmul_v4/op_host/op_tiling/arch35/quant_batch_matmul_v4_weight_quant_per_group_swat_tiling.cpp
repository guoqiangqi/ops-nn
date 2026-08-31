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
 * \file quant_batch_matmul_v4_weight_quant_per_group_swat_tiling.cpp
 * \brief SWAT tiling class for T-CG (A8W4 per-group) weight quantization.
 */

#include "quant_batch_matmul_v4_weight_quant_per_group_swat_tiling.h"

#include <sstream>
#include <string>

#include "error_util.h"
#include "log/log.h"
#include "quant_batch_matmul_v4_weight_quant_per_group_swat_tiling_solver.h"

namespace optiling {
using namespace matmul_v4;

namespace {
constexpr uint64_t DB_SIZE = 2UL;
constexpr uint64_t L1_FOUR_BUFFER = 4UL;
constexpr const char* OP_TYPE = "QuantBatchMatmulV4";

bool MatchWeightQuantPerGroupSwatScenario(ge::DataType aDtype, ge::DataType bDtype,
                                           bool hasX1Scale, ge::DataType x2ScaleDtype)
{
    if (aDtype == ge::DT_FLOAT8_E4M3FN && bDtype == ge::DT_FLOAT4_E2M1 &&
        !hasX1Scale &&
        (x2ScaleDtype == ge::DT_BF16 || x2ScaleDtype == ge::DT_FLOAT16)) {
        return true;
    }
    return false;
}
bool QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::IsWeightQuantPerGroupSwatScenario() const
{
    return MatchWeightQuantPerGroupSwatScenario(inputParams_.aDtype, inputParams_.bDtype,
                                                 inputParams_.hasX1Scale, inputParams_.x2ScaleDtype);
}

bool QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::IsCapable()
{
    return IsWeightQuantPerGroupSwatScenario();
}

ge::graphStatus QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::GetShapeAttrsInfo()
{
    auto ret = QuantBatchMatmulV4TilingBase::GetShapeAttrsInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    if (inputParams_.aDtype != ge::DT_FLOAT8_E4M3FN || inputParams_.bDtype != ge::DT_FLOAT4_E2M1) {
        return ge::GRAPH_PARAM_INVALID;
    }
    if (inputParams_.hasX1Scale) {
        OP_LOGD(inputParams_.opName, "T-CG per-group expects null x1Scale, got %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.x1ScaleDtype).c_str());
        return ge::GRAPH_PARAM_INVALID;
    }
    if (inputParams_.x2ScaleDtype != ge::DT_BF16 && inputParams_.x2ScaleDtype != ge::DT_FLOAT16) {
        OP_LOGD(inputParams_.opName, "T-CG per-group expects BF16/FP16 x2Scale, got %s",
                ge::TypeUtils::DataTypeToSerialString(inputParams_.x2ScaleDtype).c_str());
        return ge::GRAPH_PARAM_INVALID;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4WeightQuantPerGroupSwatTiling::DoOpTiling()
{
    OP_TILING_CHECK(CheckTilingDataCapacity(&tilingData_, sizeof(tilingData_)) != ge::GRAPH_SUCCESS,
                    OP_LOGE(inputParams_.opName, "unable to get pointer of SWAT tiling data"),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CustomCheck(), OP_LOGE(inputParams_.opName, "Custom check failed."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckCoreNum(), OP_LOGE(inputParams_.opName, "Check CoreNum failed."),
                return ge::GRAPH_FAILED);

    WeightQuantPerGroupSwatPlatformParam platform = {aicNum_, aicoreParams_.ubSize, aicoreParams_.l1Size,
                                                      aicoreParams_.l0aSize, aicoreParams_.l0bSize,
                                                      aicoreParams_.l0cSize};
    WeightQuantPerGroupSwatShapeParam shape = {inputParams_.mSize, inputParams_.nSize, inputParams_.kSize};
    std::string reason;
    WeightQuantPerGroupSwatTilingSolver doubleBufferSolver(DB_SIZE);
    if (!doubleBufferSolver.Solve(platform, shape, inputParams_.groupSize, inputParams_.weightNz,
                                  inputParams_.x2ScaleDtype, tilingData_, reason)) {
        OP_LOGD(inputParams_.opName, "2-buffer SWAT tiling skipped: %s", reason.c_str());
        reason.clear();
        WeightQuantPerGroupSwatTilingSolver fourBufferSolver(L1_FOUR_BUFFER, true);
        OP_CHECK_IF(!fourBufferSolver.Solve(platform, shape, inputParams_.groupSize, inputParams_.weightNz,
                                            inputParams_.x2ScaleDtype, tilingData_, reason),
                    OP_LOGE(inputParams_.opName, "Unable to get SWAT tiling for mnk[%lu, %lu, %lu]: %s",
                            inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, reason.c_str()),
                    return ge::GRAPH_FAILED);
    }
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
       << " l1BufferNum: " << tilingData_.l1BufferNum
       << " hasX2Scale: " << tilingData_.hasX2Scale;
    if (debugLevel) {
        OPS_LOG_D(inputParams_.opName, "T-CG SWAT tiling data: %s", ss.str().c_str());
    } else {
        OPS_LOG_E(inputParams_.opName, "T-CG SWAT tiling data: %s", ss.str().c_str());
    }
}

} // namespace optiling
