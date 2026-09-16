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
 * \brief scaleAB (E4M3 x E4M3 + E8M0 scaleA/scaleB) MX SWAT tiling implementation.
 */

#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling.h"

#include <sstream>
#include <string>

#include "error_util.h"
#include "log/log.h"
#include "securec.h"
#include "quant_batch_matmul_v4_weight_quant_mx_swat_tiling_solver.h"
#include "../../../op_kernel/arch35/quant_batch_matmul_v4_tiling_key.h"

namespace optiling {
using namespace matmul_v4;

namespace {
constexpr uint64_t DB_SIZE = 2UL;
constexpr uint64_t L1_FOUR_BUFFER = 4UL;
constexpr const char* OP_TYPE = "QuantBatchMatmulV4";

struct WeightQuantMxSwatScenario {
    ge::DataType aDtype;
    ge::DataType bDtype;
    ge::DataType x1ScaleDtype;
    ge::DataType x2ScaleDtype;
};

// On this branch the SWAT template only claims the f8f8+scaleAB (E4M3 x E4M3 + E8M0 scales)
// combination; MX FP4 keeps going through the CMCT RegBase path.
bool MatchWeightQuantMxSwatScenario(const WeightQuantMxSwatScenario& scenario)
{
    if (scenario.aDtype == ge::DT_FLOAT8_E4M3FN && scenario.bDtype == ge::DT_FLOAT8_E4M3FN &&
        scenario.x1ScaleDtype == ge::DT_FLOAT8_E8M0 && scenario.x2ScaleDtype == ge::DT_FLOAT8_E8M0) {
        return true;
    }
    return false;
}

ge::graphStatus GetWeightQuantMxSwatScenario(const gert::TilingContext* context, WeightQuantMxSwatScenario& scenario)
{
    if (context == nullptr) {
        OP_LOGE(OP_TYPE, "Tiling context is null.");
        return ge::GRAPH_FAILED;
    }

    const auto* x1Desc = context->GetInputDesc(X1_INDEX);
    const auto* x2Desc = context->GetInputDesc(X2_INDEX);
    const auto* x1ScaleDesc = context->GetOptionalInputDesc(X1_SCALE_INDEX);
    const auto* x2ScaleDesc = context->GetOptionalInputDesc(X2_SCALE_INDEX);
    if (unlikely(x1Desc == nullptr || x2Desc == nullptr)) {
        OP_LOGE(context, "Get required x1/x2 desc failed");
        return ge::GRAPH_FAILED;
    }
    if (unlikely(x1ScaleDesc == nullptr || x2ScaleDesc == nullptr)) {
        const bool hasMxScale = (x1ScaleDesc != nullptr && x1ScaleDesc->GetDataType() == ge::DT_FLOAT8_E8M0) ||
                                (x2ScaleDesc != nullptr && x2ScaleDesc->GetDataType() == ge::DT_FLOAT8_E8M0);
        if (hasMxScale) {
            OP_LOGE(context, "MX x1Scale/x2Scale desc is incomplete");
            return ge::GRAPH_FAILED;
        }
        OP_LOGD(context, "x1Scale/x2Scale desc is missing, skip MX SWAT template");
        return ge::GRAPH_PARAM_INVALID;
    }
    scenario = {x1Desc->GetDataType(), x2Desc->GetDataType(), x1ScaleDesc->GetDataType(), x2ScaleDesc->GetDataType()};
    return ge::GRAPH_SUCCESS;
}
} // namespace

ge::graphStatus QuantBatchMatmulV4WeightQuantMxSwatTiling::GetShapeAttrsInfo()
{
    WeightQuantMxSwatScenario scenario{};
    auto status = GetWeightQuantMxSwatScenario(context_, scenario);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    if (!MatchWeightQuantMxSwatScenario(scenario)) {
        return ge::GRAPH_PARAM_INVALID;
    }
    return QuantBatchMatmulV4TilingBase::GetShapeAttrsInfo();
}

bool QuantBatchMatmulV4WeightQuantMxSwatTiling::IsCapable() { return IsWeightQuantMxSwatScenario(); }

bool QuantBatchMatmulV4WeightQuantMxSwatTiling::IsWeightQuantMxSwatScenario() const
{
    WeightQuantMxSwatScenario scenario{inputParams_.aDtype, inputParams_.bDtype, inputParams_.x1ScaleDtype,
                                       inputParams_.x2ScaleDtype};
    return MatchWeightQuantMxSwatScenario(scenario);
}

bool QuantBatchMatmulV4WeightQuantMxSwatTiling::CustomCheck() const { return CheckScaleAbParams(); }

ge::graphStatus QuantBatchMatmulV4WeightQuantMxSwatTiling::CheckTilingDataCapacity(const void* data,
                                                                                    size_t size) const
{
    OPS_CHECK_NULL_WITH_CONTEXT(context_, data);
    OP_TILING_CHECK(context_->GetRawTilingData()->GetCapacity() < size,
                    OP_LOGE(inputParams_.opName, "tiling data capacity %zu < actual tiling data size %zu",
                            context_->GetRawTilingData()->GetCapacity(), size),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4WeightQuantMxSwatTiling::SerializeTilingData(const void* data, size_t size,
                                                                              uint32_t usedCoreNum)
{
    OPS_CHECK_NULL_WITH_CONTEXT(context_, data);
    OP_TILING_CHECK(size % sizeof(uint64_t) != 0,
                    OP_LOGE(inputParams_.opName, "tiling data size[%zu] not aligned to 8", size),
                    return ge::GRAPH_FAILED);
    context_->GetRawTilingData()->SetDataSize(size);
    context_->SetSimdNumBlocks(usedCoreNum);

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = workspaceSize_;

    errno_t ret = memcpy_s(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity(), data,
                           size);
    if (ret != EOK) {
        OP_LOGE(context_->GetNodeName(), "memcpy_s failed, ret=%d", ret);
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool QuantBatchMatmulV4WeightQuantMxSwatTiling::CheckScaleAbParams() const
{
    OP_CHECK_IF(inputParams_.transA,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "transposeX1", "true",
                                                      "The value of transposeX1 must be false"),
                return false);
    OP_CHECK_IF(inputParams_.bFormat == ge::FORMAT_ND && !inputParams_.transB,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "transposeX2", "false",
                                                      "When the format of x2 is ND, transposeX2 must be true"),
                return false);
    OP_CHECK_IF(inputParams_.groupSize != MX_GROUP_SIZE,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "groupSize",
                                                      std::to_string(inputParams_.groupSize).c_str(),
                                                      "groupSize must be 32 when the quantization mode is MX"),
                return false);
    OP_CHECK_IF(inputParams_.groupSize % GROUP_ALIGN_SIZE > 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "groupSize",
                                                      std::to_string(inputParams_.groupSize).c_str(),
                                                      "groupSize must be aligned to 32"),
                return false);
    OP_CHECK_IF(
        inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ && inputParams_.nSize % N_ALIGN_SIZE > 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "nSize", std::to_string(inputParams_.nSize).c_str(),
                                              "nSize must be aligned to 8 when the format of x2 is FRACTAL_NZ"),
        return false);
    OP_CHECK_IF(inputParams_.x1ScaleNz != inputParams_.x2ScaleNz,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    inputParams_.opName, "x1Scale, x2Scale",
                    inputParams_.x1ScaleNz ? "FRACTAL_NZ, ND" : "ND, FRACTAL_NZ",
                    "When the quant mode is scaleAB, the formats of x1Scale and x2Scale must be the same "
                    "(both ND or both FRACTAL_NZ)"),
                return false);
    return true;
}

ge::graphStatus QuantBatchMatmulV4WeightQuantMxSwatTiling::DoOpTiling()
{
    OP_TILING_CHECK(CheckTilingDataCapacity(&tilingData_, sizeof(tilingData_)) != ge::GRAPH_SUCCESS,
                    OP_LOGE(inputParams_.opName, "unable to get pointer of SWAT tiling data"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CustomCheck(), OP_LOGE(inputParams_.opName, "Custom check failed."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CheckCoreNum(), OP_LOGE(inputParams_.opName, "Check CoreNum failed."), return ge::GRAPH_FAILED);

    WeightQuantMxSwatPlatformParam platform = {aicNum_,
                                               aicoreParams_.ubSize,
                                               aicoreParams_.l1Size,
                                               aicoreParams_.l0aSize,
                                               aicoreParams_.l0bSize,
                                               aicoreParams_.l0cSize};
    WeightQuantMxSwatShapeParam shape = {inputParams_.mSize, inputParams_.nSize, inputParams_.kSize};
    std::string reason;
    WeightQuantMxSwatTilingSolver doubleBufferSolver(DB_SIZE);
    if (!doubleBufferSolver.Solve(platform, shape, inputParams_.bDtype, inputParams_.groupSize,
                                  inputParams_.hasBias,
                                  inputParams_.hasX1Scale, inputParams_.hasX2Scale, inputParams_.weightNz,
                                  inputParams_.cDtype, tilingData_, reason)) {
        OP_LOGD(inputParams_.opName, "2-buffer SWAT tiling skipped: %s", reason.c_str());
        reason.clear();
        WeightQuantMxSwatTilingSolver fourBufferSolver(L1_FOUR_BUFFER, true);
        OP_CHECK_IF(!fourBufferSolver.Solve(platform, shape, inputParams_.bDtype, inputParams_.groupSize,
                                            inputParams_.hasBias,
                                            inputParams_.hasX1Scale, inputParams_.hasX2Scale, inputParams_.weightNz,
                                            inputParams_.cDtype, tilingData_, reason),
                    OP_LOGE(inputParams_.opName, "Unable to get SWAT tiling for mnk[%lu, %lu, %lu]: %s",
                            inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, reason.c_str()),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

uint64_t QuantBatchMatmulV4WeightQuantMxSwatTiling::GetTilingKey() const
{
    uint64_t trans = (static_cast<uint64_t>(inputParams_.transA) << 1) | static_cast<uint64_t>(inputParams_.transB);
    return GET_TPL_TILING_KEY(
        trans, static_cast<uint64_t>(inputParams_.antiQuantType),
        static_cast<uint64_t>(inputParams_.hasAntiQuantOffset), static_cast<uint64_t>(inputParams_.weightNz),
        static_cast<uint64_t>(KernelTemplateType::BASIS), static_cast<uint64_t>(inputParams_.scaleNz));
}

ge::graphStatus QuantBatchMatmulV4WeightQuantMxSwatTiling::GetWorkspaceSize()
{
    workspaceSize_ = 0UL;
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
    DumpSwatTilingDataToLog(debugLevel);
}

void QuantBatchMatmulV4WeightQuantMxSwatTiling::DumpSwatTilingDataToLog(bool debugLevel) const
{
    std::stringstream ss;
    ss << "m/n/k: " << tilingData_.m << "/" << tilingData_.n << "/" << tilingData_.k
       << " baseM/baseN/baseK: " << tilingData_.baseM << "/" << tilingData_.baseN << "/" << tilingData_.baseK
       << " tileShapeKL1: " << tilingData_.tileShapeKL1 << " tileShapeScaleKL1: " << tilingData_.tileShapeScaleKL1
       << " usedCoreNum: " << tilingData_.usedCoreNum << " cubeNumBlocksM/N: " << tilingData_.cubeNumBlocksM << "/"
       << tilingData_.cubeNumBlocksN << " mTailTile/nTailTile: " << tilingData_.mTailTile << "/"
       << tilingData_.nTailTile << " mBaseTailSplitCnt/nBaseTailSplitCnt: " << tilingData_.mBaseTailSplitCnt << "/"
       << tilingData_.nBaseTailSplitCnt << " mTailMain/nTailMain: " << tilingData_.mTailMain << "/"
       << tilingData_.nTailMain << " nBubSize/kBubSize: " << tilingData_.nBubSize << "/" << tilingData_.kBubSize
       << " groupSize: " << tilingData_.groupSize << " weightNz: " << tilingData_.weightNz
       << " hasBias: " << tilingData_.hasBias << " l1BufferNum: " << tilingData_.l1BufferNum;
    if (debugLevel) {
        OPS_LOG_D(inputParams_.opName, "SWAT tiling data: %s", ss.str().c_str());
    } else {
        OPS_LOG_E(inputParams_.opName, "SWAT tiling data: %s", ss.str().c_str());
    }
}
} // namespace optiling
