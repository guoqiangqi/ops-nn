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
 * \file quant_batch_matmul_v4_weight_quant_mx_swat_tiling.cpp
 * \brief
 */

#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling.h"

#include <sstream>
#include <string>

#include "error_util.h"
#include "graph/utils/type_utils.h"
#include "log/log.h"
#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"

namespace {
constexpr uint64_t DB_SIZE = 2UL;
constexpr uint64_t L1_FOUR_BUFFER = 4UL;

struct WeightQuantMxSwatScenario {
    ge::DataType aDtype;
    ge::DataType bDtype;
    ge::DataType x1ScaleDtype;
    ge::DataType x2ScaleDtype;
    ge::DataType cDtype;
    ge::Format bFormat;
    int64_t groupSize;
    bool transA;
    bool transB;
};

static bool IsTargetWeightFormat(ge::Format format)
{
    return format == ge::FORMAT_ND || format == ge::FORMAT_FRACTAL_NZ ||
           format == ge::FORMAT_FRACTAL_NZ_C0_32;
}

bool MatchesWeightQuantMxSwatScenario(const WeightQuantMxSwatScenario& scenario)
{
    return scenario.aDtype == ge::DT_FLOAT8_E4M3FN && scenario.bDtype == ge::DT_FLOAT4_E2M1 &&
           scenario.x1ScaleDtype == ge::DT_FLOAT8_E8M0 && scenario.x2ScaleDtype == ge::DT_FLOAT8_E8M0 &&
           scenario.groupSize == static_cast<int64_t>(optiling::matmul_v4::MX_GROUP_SIZE) && !scenario.transA && scenario.transB &&
           IsTargetWeightFormat(scenario.bFormat) &&
           (scenario.cDtype == ge::DT_BF16 || scenario.cDtype == ge::DT_FLOAT16);
}
} // namespace

namespace optiling {
using namespace matmul_v4;

ge::graphStatus QuantBatchMatmulV4WeightQuantMxSwatTiling::GetShapeAttrsInfo()
{
    if (!IsRawWeightQuantMxSwatScenario()) {
        return ge::GRAPH_PARAM_INVALID;
    }
    return QuantBatchMatmulV4TilingBase::GetShapeAttrsInfo();
}

bool QuantBatchMatmulV4WeightQuantMxSwatTiling::IsRawWeightQuantMxSwatScenario() const
{
    if (context_ == nullptr) {
        return false;
    }
    const auto* attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        return false;
    }
    const auto* x1Desc = context_->GetInputDesc(X1_INDEX);
    const auto* x2Desc = context_->GetInputDesc(X2_INDEX);
    const auto* x1ScaleDesc = context_->GetOptionalInputDesc(X1_SCALE_INDEX);
    const auto* x2ScaleDesc = context_->GetOptionalInputDesc(X2_SCALE_INDEX);
    const auto* yDesc = context_->GetOutputDesc(Y_OUTPUT_INDEX);
    if (x1Desc == nullptr || x2Desc == nullptr || x1ScaleDesc == nullptr || x2ScaleDesc == nullptr ||
        yDesc == nullptr) {
        return false;
    }
    const auto* transposeX1 = attrs->GetAttrPointer<bool>(TRANSPOSE_X1_INDEX);
    const auto* transposeX2 = attrs->GetAttrPointer<bool>(TRANSPOSE_X2_INDEX);
    const auto* groupSize = attrs->GetAttrPointer<int64_t>(GROUP_SIZE_INDEX);
    if (transposeX1 == nullptr || transposeX2 == nullptr || groupSize == nullptr) {
        return false;
    }

    WeightQuantMxSwatScenario scenario{
        x1Desc->GetDataType(),
        x2Desc->GetDataType(),
        x1ScaleDesc->GetDataType(),
        x2ScaleDesc->GetDataType(),
        yDesc->GetDataType(),
        static_cast<ge::Format>(ge::GetPrimaryFormat(x2Desc->GetStorageFormat())),
        *groupSize,
        *transposeX1,
        *transposeX2};
    return MatchesWeightQuantMxSwatScenario(scenario);
}

bool QuantBatchMatmulV4WeightQuantMxSwatTiling::IsCapable()
{
    return IsWeightQuantMxSwatScenario();
}

bool QuantBatchMatmulV4WeightQuantMxSwatTiling::IsWeightQuantMxSwatScenario() const
{
    if (inputParams_.antiQuantType != QuantType::MX) {
        return false;
    }
    WeightQuantMxSwatScenario scenario{
        inputParams_.aDtype,       inputParams_.bDtype,  inputParams_.x1ScaleDtype,
        inputParams_.x2ScaleDtype, inputParams_.cDtype, inputParams_.bFormat,
        inputParams_.groupSize,    inputParams_.transA, inputParams_.transB};
    return MatchesWeightQuantMxSwatScenario(scenario);
}

ge::graphStatus QuantBatchMatmulV4WeightQuantMxSwatTiling::DoOpTiling()
{
    OP_TILING_CHECK(InstantiateTilingData() == ge::GRAPH_FAILED,
                    OP_LOGE(inputParams_.opName, "unable to get pointer of SWAT tiling data"),
                    return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CustomCheck(), OP_LOGE(inputParams_.opName, "Custom check failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckCoreNum(), OP_LOGE(inputParams_.opName, "Check CoreNum fail."), return ge::GRAPH_FAILED);

    WeightQuantMxSwatPlatformParam platform = {aicNum_,
                                               aicoreParams_.ubSize,
                                               aicoreParams_.l1Size,
                                               L0A_SIZE_V100,
                                               L0B_SIZE_V100,
                                               L0C_SIZE_V100};
    WeightQuantMxSwatShapeParam shape = {inputParams_.mSize, inputParams_.nSize, inputParams_.kSize};
    std::string reason;
    WeightQuantMxSwatTilingSolver doubleBufferSolver(DB_SIZE);
    if (!doubleBufferSolver.Solve(platform, shape, inputParams_.groupSize, inputParams_.hasBias,
                                inputParams_.hasX1Scale, inputParams_.hasX2Scale, inputParams_.weightNz,
                                inputParams_.cDtype, tilingData_, reason)) {
        OP_LOGD(inputParams_.opName, "2-buffer SWAT tiling skipped: %s", reason.c_str());
        reason.clear();
        WeightQuantMxSwatTilingSolver fourBufferSolver(L1_FOUR_BUFFER, true);
        OP_CHECK_IF(!fourBufferSolver.Solve(platform, shape, inputParams_.groupSize, inputParams_.hasBias,
                                              inputParams_.hasX1Scale, inputParams_.hasX2Scale, inputParams_.weightNz,
                                              inputParams_.cDtype, tilingData_, reason),
                    OP_LOGE(inputParams_.opName, "Unable to get SWAT tiling for mnk[%lu, %lu, %lu]: %s",
                            inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, reason.c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4WeightQuantMxSwatTiling::GetWorkspaceSize()
{
    workspaceSize_ = WORKSPACE_SIZE;
    workspaceSize_ += tilingData_.cubeNumBlocksN * tilingData_.cubeNumBlocksM * sizeof(uintptr_t);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4WeightQuantMxSwatTiling::PostTiling()
{
    auto status = SerializeTilingData(&tilingData_, sizeof(tilingData_), tilingData_.usedCoreNum);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    PrintSwatTilingData(true);
    return ge::GRAPH_SUCCESS;
}

void QuantBatchMatmulV4WeightQuantMxSwatTiling::PrintSwatTilingData(bool debugLevel) const
{
    if (debugLevel) {
        OPS_LOG_D(inputParams_.opName, "%ld", DumpSwatTilingDataToLog(debugLevel));
    } else {
        OPS_LOG_E(inputParams_.opName, "%ld", DumpSwatTilingDataToLog(debugLevel));
    }
}

int64_t QuantBatchMatmulV4WeightQuantMxSwatTiling::DumpSwatTilingDataToLog(bool debugLevel) const
{
    std::stringstream ss;
    ss << "m/n/k: " << tilingData_.m << "/" << tilingData_.n << "/" << tilingData_.k
       << " baseM/baseN/baseK: " << tilingData_.baseM << "/" << tilingData_.baseN << "/" << tilingData_.baseK
       << " tileShapeKL1: " << tilingData_.tileShapeKL1
       << " tileShapeScaleKL1: " << tilingData_.tileShapeScaleKL1
       << " usedCoreNum: " << tilingData_.usedCoreNum
       << " cubeNumBlocksM/N: " << tilingData_.cubeNumBlocksM << "/" << tilingData_.cubeNumBlocksN
       << " mTailTile/nTailTile: " << tilingData_.mTailTile << "/" << tilingData_.nTailTile
       << " mBaseTailSplitCnt/nBaseTailSplitCnt: " << tilingData_.mBaseTailSplitCnt << "/"
       << tilingData_.nBaseTailSplitCnt
       << " mTailMain/nTailMain: "
       << tilingData_.mTailMain << "/" << tilingData_.nTailMain
       << " nBubSize/kBubSize: " << tilingData_.nBubSize << "/"
       << tilingData_.kBubSize << " groupSize: " << tilingData_.groupSize
       << " weightNz: " << tilingData_.weightNz
       << " hasBias: " << tilingData_.hasBias
       << " l1BufferNum: " << tilingData_.l1BufferNum;
    if (debugLevel) {
        OPS_LOG_D(inputParams_.opName, "SWAT tiling data: %s", ss.str().c_str());
    } else {
        OPS_LOG_E(inputParams_.opName, "SWAT tiling data: %s", ss.str().c_str());
    }
    return 0;
}

ge::graphStatus QuantBatchMatmulV4WeightQuantMxSwatTiling::InstantiateTilingData()
{
    return CheckTilingDataCapacity(&tilingData_, sizeof(tilingData_));
}

void QuantBatchMatmulV4WeightQuantMxSwatTiling::PrintTilingData(bool debugLevel)
{
    PrintSwatTilingData(debugLevel);
}
} // namespace optiling
