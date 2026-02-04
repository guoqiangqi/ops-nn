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
    td_.set_a1(a0);
    // td_.set_rAlign(commonParams.rowAlign);
    td_.set_epsilon(epsilon);
    

    int64_t cBlockFactor = (c + aicoreParams_.blockDim - 1) / aicoreParams_.blockDim;

    blockNum_ = (a1 + blockFactor - 1) / blockFactor;

    td_.set_blockNum(blockNum_);
    td_.set_aBlockFactor(blockFactor);

    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: blockNum_ is %lu !", blockNum_);
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoOpTiling: blockFactor is %lu !", blockFactor);

    return ge::GRAPH_SUCCESS;
}

bool InstanceNormARWelfordTiling::IsValidTileLength(int64_t tileLength)
{
    int64_t xSize = 0;
    int64_t ySize = 0;
    int64_t meanSize = 0;
    int64_t varianceSize = 0;
    int64_t welfordTempSize = 0;
    int64_t gammaSize = 0;
    int64_t betaSize = 0;
    int64_t apiTempSize = 0;

    // tensor size
    int64_t xDataTypeSize = WELFORD_B16_SIZE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        xSize = WELFORD_DOUBLE_BUFFER * tileLength * WELFORD_B16_SIZE;
        ySize = WELFORD_DOUBLE_BUFFER * tileLength * WELFORD_B16_SIZE;
    } else {
        xSize = WELFORD_DOUBLE_BUFFER * tileLength * WELFORD_B32_SIZE;
        ySize = WELFORD_DOUBLE_BUFFER * tileLength * WELFORD_B32_SIZE;
        xDataTypeSize = WELFORD_B32_SIZE;
    }

    // mean rstd welfordTemp size
    meanSize = WELFORD_DOUBLE_BUFFER * WELFORD_AGGREGATION_COUNT * WELFORD_B32_SIZE;
    varianceSize = WELFORD_DOUBLE_BUFFER * WELFORD_AGGREGATION_COUNT * WELFORD_B32_SIZE;
    welfordTempSize += WELFORD_DOUBLE_BUFFER * tileLength * WELFORD_B32_SIZE;
    td_.set_welfordTempSize(welfordTempSize);

    // gamma beta size
    int64_t GammaBetaTypeSize = WELFORD_B16_SIZE;
    if (gammaDataType == ge::DT_FLOAT16 || gammaDataType == ge::DT_BF16) {
        gammaSize = WELFORD_DOUBLE_BUFFER * ops::CeilAlign(td_.get_aBlockFactor(), blockSize_ / WELFORD_B16_SIZE) * WELFORD_B16_SIZE;
        betaSize = WELFORD_DOUBLE_BUFFER * ops::CeilAlign(td_.get_aBlockFactor(), blockSize_ / WELFORD_B16_SIZE) * WELFORD_B16_SIZE;
    } else {
        gammaSize = WELFORD_DOUBLE_BUFFER * ops::CeilAlign(td_.get_aBlockFactor(), blockSize_ / WELFORD_B32_SIZE) * WELFORD_B32_SIZE;
        betaSize = WELFORD_DOUBLE_BUFFER * ops::CeilAlign(td_.get_aBlockFactor(), blockSize_ / WELFORD_B32_SIZE) * WELFORD_B32_SIZE;
        GammaBetaTypeSize = WELFORD_B32_SIZE;
    }

    // apiTemp size
    int64_t normalizeApiTempSize = 0;
    int64_t welfordUpdateApiTempSize = 0;
    int64_t welfordFinalizeApiTempSize = 0;
    uint32_t minValue{0};
    uint32_t maxValue{0};
    ge::Shape tensorShape({1, tileLength});
    AscendC::GetWelfordUpdateMaxMinTmpSize(
        tensorShape, xDataTypeSize, WELFORD_B32_SIZE, false, true, maxValue, minValue);
    welfordUpdateApiTempSize = minValue;
    AscendC::GetWelfordFinalizeMaxMinTmpSize(tensorShape, WELFORD_B32_SIZE, false, maxValue, minValue);
    welfordFinalizeApiTempSize = minValue;
    AscendC::GetNormalizeMaxMinTmpSize(
        tensorShape, GammaBetaTypeSize, xDataTypeSize, true, true, false, maxValue, minValue);
    normalizeApiTempSize = minValue;
    apiTempSize = normalizeApiTempSize + welfordUpdateApiTempSize + welfordFinalizeApiTempSize;
    td_.set_apiTempBufferSize(apiTempSize);

    // total size
    int64_t totalSize =
        (xSize + ySize) + (meanSize + varianceSize) + (gammaSize + betaSize) + welfordTempSize + apiTempSize;
    return (totalSize <= static_cast<int64_t>(aicoreParams_.ubSize));
}

ge::graphStatus InstanceNormARWelfordTiling::DoLibApiTiling()
{
    auto meanDesc = context_->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, meanDesc);
    meanDataType = meanDesc->GetDataType();

    int64_t tileLength = 0;
    while (IsValidTileLength(tileLength + WELFORD_CONSTANT_TWO * WELFORD_TILELENGTH_STEP_SIZE)) {
        tileLength += WELFORD_TILELENGTH_STEP_SIZE;
    }
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoLibApiTiling: tileLength is %lu !", tileLength);

    int64_t welfordUpdateTimes = r / tileLength;
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoLibApiTiling: welfordUpdateTimes is %lu !", welfordUpdateTimes);

    int64_t welfordUpdateTail = r - welfordUpdateTimes * tileLength;
    OP_LOGI(context_->GetNodeName(), "InstanceNormARWelfordTiling DoLibApiTiling: welfordUpdateTail is %lu !", welfordUpdateTail);
    
    td_.set_tileLength(tileLength);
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