/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file instance_norm_tiling_ar_split_r_arch35.cpp
 * \brief
 */

#include <vector>
#include <algorithm>
#include "instance_norm_tiling.h"

using namespace ge;

namespace optiling {
constexpr int64_t TILINGKEY_AR_WELFORD = 300000;

constexpr static int64_t WELFORD_CONSTANT_TWO = 2;
constexpr static int64_t WELFORD_TILELENGTH_STEP_SIZE = 64;
constexpr static int64_t WELFORD_DOUBLE_BUFFER = 2;
constexpr static int64_t WELFORD_AGGREGATION_COUNT = 256;
constexpr static uint32_t WELFORD_DEFAULT_WORKSPACE = 16 * 1024 * 1024;
constexpr static int64_t WELFORD_B32_SIZE = 4;
constexpr static int64_t WELFORD_B16_SIZE = 2;

void InstanceNormARWelfordTiling::Reset(gert::TilingContext* context)
{
    InstanceNormRegbaseTilingBase::Reset(context);
    blockNum_ = 0;
    // binaryAddQuotient = 0;
}

bool InstanceNormARWelfordTiling::IsCapable()
{
    if (format != FORMAT_NCHW && format != FORMAT_NCDHW) {
        // NHWC和NHDWC场景中，如果a0是1，也放在AR模版处理
        if (a0 != 1) {
            return false;
        }
    }

    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling IsCapable: IsCapable is true !");

    return true;
}

ge::graphStatus InstanceNormARWelfordTiling::DoOpTiling()
{
    td_.set_r(r);
    td_.set_a1(a1);
    td_.set_a0(a0);
    td_.set_epsilon(epsilon);

    GammaBetaTypeSize = WELFORD_B32_SIZE;
    if (gammaDataType == ge::DT_FLOAT16 || gammaDataType == ge::DT_BF16) {
        GammaBetaTypeSize = WELFORD_B16_SIZE;
    }
    int64_t a0Inner = WELFORD_CONSTANT_TWO * vectorLength / GammaBetaTypeSize;
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: class member vectorLength is %lu !", vectorLength);
    int64_t a0Outer = Ops::Base::CeilDiv(a0, a0Inner);
    int64_t a0Tail = a0 - a0Inner * (a0Outer - 1);

    // 分核
    int64_t totalTiles = a1 * a0Outer;
    int64_t tilesPerCore = Ops::Base::CeilDiv(totalTiles, static_cast<int64_t>(aicoreParams_.blockDim));
    blockNum_ = Ops::Base::CeilDiv(totalTiles, tilesPerCore);

    td_.set_totalTiles(totalTiles);
    td_.set_tilesPerCore(tilesPerCore);
    td_.set_blockNum(blockNum_);
    td_.set_a0Outer(a0Outer);
    td_.set_a0Inner(a0Inner);
    td_.set_a0Tail(a0Tail);

    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: r is %lu !", r);
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: a1 is %lu !", a1);
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: a0 is %lu !", a0);
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: totalTiles is %lu !", totalTiles);
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: tilesPerCore is %lu !", tilesPerCore);
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: blockNum_ is %lu !", blockNum_);
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: a0Outer is %lu !", a0Outer);
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: a0Inner is %lu !", a0Inner);
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: a0Tail is %lu !", a0Tail);

    return ge::GRAPH_SUCCESS;
}

bool InstanceNormARWelfordTiling::IsValidwelfordTileLength(int64_t welfordTileLength)
{
    int64_t xSize = 0;
    int64_t ySize = 0;
    int64_t meanSize = 0;
    int64_t varianceSize = 0;
    int64_t welfordTempSize = 0;
    int64_t gammaSize = 0;
    int64_t betaSize = 0;
    int64_t apiTempSize = 0;
    int64_t cntBufSize = 0;

    // tensor size
    int64_t xDataTypeSize = WELFORD_B32_SIZE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        xSize = WELFORD_DOUBLE_BUFFER * welfordTileLength * WELFORD_B16_SIZE;
        ySize = WELFORD_DOUBLE_BUFFER * welfordTileLength * WELFORD_B16_SIZE;
        xDataTypeSize = WELFORD_B16_SIZE;
    } else {
        xSize = WELFORD_DOUBLE_BUFFER * welfordTileLength * WELFORD_B32_SIZE;
        ySize = WELFORD_DOUBLE_BUFFER * welfordTileLength * WELFORD_B32_SIZE;
    }

    // mean rstd welfordTemp size
    meanSize = WELFORD_DOUBLE_BUFFER * td_.get_a0Inner() * WELFORD_B32_SIZE;
    varianceSize = WELFORD_DOUBLE_BUFFER * td_.get_a0Inner() * WELFORD_B32_SIZE;
    welfordTempSize += WELFORD_DOUBLE_BUFFER * welfordTileLength * WELFORD_B32_SIZE;
    welfordTempSize += td_.get_a0Inner() * WELFORD_B32_SIZE;
    td_.set_welfordTempSize(welfordTempSize);
    cntBufSize = welfordTileLength * WELFORD_B32_SIZE;

    // gamma beta size
    gammaSize = WELFORD_DOUBLE_BUFFER * td_.get_a0Inner() * GammaBetaTypeSize;
    betaSize = WELFORD_DOUBLE_BUFFER * td_.get_a0Inner() * GammaBetaTypeSize;

    // apiTemp size
    int64_t welfordUpdateApiTempSize = 0;
    int64_t welfordFinalizeApiTempSize = 0;
    int64_t normalizeApiTempSize = 0;
    uint32_t minValue{0};
    uint32_t maxValue{0};
    ge::Shape tensorShape({1, welfordTileLength});
    AscendC::GetWelfordUpdateMaxMinTmpSize(
        tensorShape, xDataTypeSize, WELFORD_B32_SIZE, false, true, maxValue, minValue);
    welfordUpdateApiTempSize = minValue;
    AscendC::GetWelfordFinalizeMaxMinTmpSize(tensorShape, WELFORD_B32_SIZE, false, maxValue, minValue);
    welfordFinalizeApiTempSize = minValue;
    AscendC::GetNormalizeMaxMinTmpSize(
        tensorShape, GammaBetaTypeSize, xDataTypeSize, true, true, false, maxValue, minValue);
    normalizeApiTempSize = minValue;
    apiTempSize = welfordUpdateApiTempSize + welfordFinalizeApiTempSize + normalizeApiTempSize;
    td_.set_apiTempBufferSize(apiTempSize);

    // total size
    int64_t totalSize =
        (xSize + ySize) + (meanSize + varianceSize) + (gammaSize + betaSize) + welfordTempSize + apiTempSize + cntBufSize;
    return (totalSize <= static_cast<int64_t>(aicoreParams_.ubSize));
}

ge::graphStatus InstanceNormARWelfordTiling::DoLibApiTiling()
{
    auto meanDesc = context_->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanDesc);
    meanDataType = meanDesc->GetDataType();

    int64_t welfordTileLength = 0;
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoLibApiTiling:  static_cast<int64_t>(aicoreParams_.ubSize) is %lu !",  static_cast<int64_t>(aicoreParams_.ubSize));
    while (IsValidwelfordTileLength(welfordTileLength + WELFORD_CONSTANT_TWO * WELFORD_TILELENGTH_STEP_SIZE)) {
        welfordTileLength += WELFORD_TILELENGTH_STEP_SIZE;
    }
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoLibApiTiling: welfordTileLength is %lu !", welfordTileLength);

    int64_t welfordUpdateTimes = r / welfordTileLength;
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoLibApiTiling: welfordUpdateTimes is %lu !", welfordUpdateTimes);

    int64_t welfordUpdateTail = r - welfordUpdateTimes * welfordTileLength;
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoLibApiTiling: welfordUpdateTail is %lu !", welfordUpdateTail);
    
    td_.set_welfordTileLength(welfordTileLength);
    td_.set_welfordUpdateTimes(welfordUpdateTimes);
    td_.set_welfordUpdateTail(welfordUpdateTail);
    return ge::GRAPH_SUCCESS;
}

uint64_t InstanceNormARWelfordTiling::GetTilingKey() const
{
    return TILINGKEY_AR_WELFORD;
}

ge::graphStatus InstanceNormARWelfordTiling::PostTiling()
{
    context_->SetBlockDim(blockNum_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    currentWorkspace[0] = workspaceSize_;
    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_IF(
        td_.GetDataSize() > rawTilingData->GetCapacity(),
        OP_LOGE(
            context_->GetNodeName(), "actual tiling data size %zu > context tiling data size %zu",
            td_.GetDataSize(), rawTilingData->GetCapacity()),
        return ge::GRAPH_FAILED);
    td_.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(td_.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(InstanceNorm, InstanceNormARWelfordTiling, IN_AR_WRLFORD_PRIORITY);
} // namespace optiling