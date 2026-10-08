/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_reg_base_tiling.cpp
 * \brief Per-group A8W4 (T-CG) host tiling via the shared weight-quant SWAT solver.
 */

#include "quant_batch_matmul_v4_reg_base_tiling.h"

#include <sstream>
#include <string>

#include "error_util.h"
#include "log/log.h"
#include "quant_batch_matmul_v4_weight_quant_swat_tiling_solver.h"

namespace optiling {
using namespace matmul_v4;

namespace {
constexpr uint64_t DB_SIZE = 2UL;
constexpr uint64_t L1_FOUR_BUFFER = 4UL;
// SWAT tail merge/split switch: on since Step 2 (the merge repacks near-empty trailing
// windows, the split fills idle cores on small shapes). Temporary staging knob - removed
// together with the solver constructor parameter once the stepwise bring-up completes.
constexpr bool SWAP_TAIL_OPT_ENABLED = true;
} // namespace

bool QuantBatchMatmulV4RegBase::IsCapable() { return true; }

ge::graphStatus QuantBatchMatmulV4RegBase::DoOpTiling()
{
    OP_TILING_CHECK(CheckTilingDataCapacity(&tilingData_, sizeof(tilingData_)) != ge::GRAPH_SUCCESS,
                    OP_LOGE(inputParams_.opName, "unable to get pointer of SWAT tiling data"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(!CustomCheck(), OP_LOGE(inputParams_.opName, "Custom check failed."), return ge::GRAPH_FAILED);

    if (!CheckCoreNum()) {
        OP_LOGE(inputParams_.opName, "Check CoreNum failed.");
        return ge::GRAPH_FAILED;
    }

    const bool weightNz = inputParams_.bFormat == ge::FORMAT_FRACTAL_NZ;
    WeightQuantMxSwatPlatformParam platform = {aicNum_,
                                               aicoreParams_.ubSize,
                                               aicoreParams_.l1Size,
                                               static_cast<uint64_t>(L0A_SIZE_V100),
                                               static_cast<uint64_t>(L0B_SIZE_V100),
                                               static_cast<uint64_t>(L0C_SIZE_V100)};
    WeightQuantMxSwatShapeParam shape = {inputParams_.mSize, inputParams_.nSize, inputParams_.kSize};
    std::string reason;
    // QUAD first (the AIV dequant throughput favours the 4-slot pipeline and NZ forbids the
    // BL1=2 slot alternation), the ND double-buffer slot alternation next, and the
    // conservative QUAD as the last resort.
    WeightQuantPergroupSwatTilingSolver quadSolver(L1_FOUR_BUFFER, false, SWAP_TAIL_OPT_ENABLED);
    quadSolver.SetGroupSize(inputParams_.groupSize);
    if (quadSolver.Solve(platform, shape, inputParams_.groupSize, inputParams_.hasBias, inputParams_.hasX1Scale,
                         inputParams_.hasX2Scale, weightNz, inputParams_.cDtype, tilingData_, reason)) {
        return ge::GRAPH_SUCCESS;
    }
    OP_LOGD(inputParams_.opName, "4-buffer per-group SWAT tiling skipped: %s", reason.c_str());

    if (!weightNz) {
        reason.clear();
        WeightQuantPergroupSwatTilingSolver dbSolver(DB_SIZE, false, SWAP_TAIL_OPT_ENABLED);
        dbSolver.SetGroupSize(inputParams_.groupSize);
        if (dbSolver.Solve(platform, shape, inputParams_.groupSize, inputParams_.hasBias, inputParams_.hasX1Scale,
                           inputParams_.hasX2Scale, weightNz, inputParams_.cDtype, tilingData_, reason)) {
            return ge::GRAPH_SUCCESS;
        }
        OP_LOGD(inputParams_.opName, "2-buffer per-group SWAT tiling skipped: %s", reason.c_str());
    }

    reason.clear();
    WeightQuantPergroupSwatTilingSolver conservativeSolver(L1_FOUR_BUFFER, true, SWAP_TAIL_OPT_ENABLED);
    conservativeSolver.SetGroupSize(inputParams_.groupSize);
    OP_CHECK_IF(!conservativeSolver.Solve(platform, shape, inputParams_.groupSize, inputParams_.hasBias,
                                          inputParams_.hasX1Scale, inputParams_.hasX2Scale, weightNz,
                                          inputParams_.cDtype, tilingData_, reason),
                OP_LOGE(inputParams_.opName, "Unable to get per-group SWAT tiling for mnk[%lu, %lu, %lu]: %s",
                        inputParams_.mSize, inputParams_.nSize, inputParams_.kSize, reason.c_str()),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4RegBase::GetWorkspaceSize()
{
    workspaceSize_ = WORKSPACE_SIZE;
    workspaceSize_ += tilingData_.cubeNumBlocksM * tilingData_.cubeNumBlocksN * sizeof(uintptr_t);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus QuantBatchMatmulV4RegBase::PostTiling()
{
    // Launch core count (MX pattern): every AIC when the base tiles cover them, otherwise the
    // split-aware tail tile count (the device scheduler's GetTileCount).
    auto status = SerializeTilingData(&tilingData_, sizeof(tilingData_), tilingData_.usedCoreNum);
    if (status != ge::GRAPH_SUCCESS) {
        return status;
    }
    PrintTilingData(true);
    return ge::GRAPH_SUCCESS;
}

void QuantBatchMatmulV4RegBase::PrintTilingData(bool debugLevel) const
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
       << " l1BufferNum: " << tilingData_.l1BufferNum;
    if (debugLevel) {
        OPS_LOG_D(inputParams_.opName, "per-group SWAT tiling data: %s", ss.str().c_str());
    } else {
        OPS_LOG_E(inputParams_.opName, "per-group SWAT tiling data: %s", ss.str().c_str());
    }
}
} // namespace optiling
