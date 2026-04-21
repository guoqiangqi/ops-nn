/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file layer_norm_v4_welford_tiling.cpp
 * \brief
 */

#include "layer_norm_v4_tiling.h"

namespace optiling {
constexpr static int64_t WELFORD_CONSTANT_TWO = 2;
constexpr static int64_t WELFORD_TILELENGTH_STEP_SIZE = 64;
constexpr static int64_t WELFORD_DOUBLE_BUFFER = 2;
constexpr static int64_t WELFORD_AGGREGATION_COUNT = 256;
constexpr static uint32_t WELFORD_DEFAULT_WORKSPACE = 16 * 1024 * 1024;
constexpr static int64_t WELFORD_B32_SIZE = 4;
constexpr static int64_t WELFORD_B16_SIZE = 2;

bool LayerNormV4WelfordTiling::IsCapable()
{
    return commonParams.isRegBase;
}

ge::graphStatus LayerNormV4WelfordTiling::DoOpTiling()
{
    td_.set_M(commonParams.colSize);
    td_.set_N(commonParams.rowSize);
    td_.set_rAlign(commonParams.rowAlign);
    td_.set_nullptrGamma(commonParams.gammaNullPtr);
    td_.set_nullptrBeta(commonParams.betaNullPtr);
    td_.set_epsilon(commonParams.eps);

    int64_t blockFactor = (td_.get_M() + commonParams.coreNum - 1) / commonParams.coreNum;
    int64_t numBlocks = (td_.get_M() + blockFactor - 1) / blockFactor;
    int64_t mainBlockCount = td_.get_M() / blockFactor;
    td_.set_mainBlockCount(mainBlockCount);
    td_.set_numBlocks(numBlocks);
    td_.set_mainBlockFactor(blockFactor);
    td_.set_tailBlockFactor(td_.get_M() - mainBlockCount * blockFactor);

    return ge::GRAPH_SUCCESS;
}

static int64_t CalcApiTempSize(int64_t tileLength, int64_t gammaBetaTypeSize)
{
    uint32_t minValue{0};
    uint32_t maxValue{0};
    ge::Shape tensorShape({1, tileLength});
    AscendC::GetWelfordUpdateMaxMinTmpSize(
        tensorShape, WELFORD_B32_SIZE, gammaBetaTypeSize, false, true, maxValue, minValue);
    int64_t welfordUpdateApiTempSize = minValue;
    AscendC::GetWelfordFinalizeMaxMinTmpSize(tensorShape, WELFORD_B32_SIZE, false, maxValue, minValue);
    int64_t welfordFinalizeApiTempSize = minValue;
    AscendC::GetNormalizeMaxMinTmpSize(
        tensorShape, WELFORD_B32_SIZE, gammaBetaTypeSize, true, true, false, maxValue, minValue);
    int64_t normalizeApiTempSize = minValue;
    return normalizeApiTempSize + welfordUpdateApiTempSize + welfordFinalizeApiTempSize;
}

bool LayerNormV4WelfordTiling::IsValidTileLength(int64_t tileLength)
{
    int64_t tensorTypeSize = WELFORD_B32_SIZE;
    if (commonParams.tensorDtype == ge::DT_FLOAT16 || commonParams.tensorDtype == ge::DT_BF16) {
        tensorTypeSize = WELFORD_B16_SIZE;
    }
    int64_t xSize = WELFORD_DOUBLE_BUFFER * tileLength * tensorTypeSize;
    int64_t ySize = xSize;

    int64_t meanSize = WELFORD_DOUBLE_BUFFER * WELFORD_AGGREGATION_COUNT * WELFORD_B32_SIZE;
    int64_t rstdSize = meanSize;
    int64_t welfordTempSize = WELFORD_DOUBLE_BUFFER * tileLength * WELFORD_B32_SIZE +
                              WELFORD_AGGREGATION_COUNT * WELFORD_B32_SIZE;
    td_.set_welfordTempSize(welfordTempSize);

    int64_t gammaBetaTypeSize = WELFORD_B16_SIZE;
    int64_t gammaSize = WELFORD_DOUBLE_BUFFER * tileLength * WELFORD_B16_SIZE;
    int64_t betaSize = gammaSize;
    if (commonParams.paramDtype != ge::DT_FLOAT16 && commonParams.paramDtype != ge::DT_BF16) {
        gammaSize = WELFORD_DOUBLE_BUFFER * tileLength * WELFORD_B32_SIZE;
        betaSize = gammaSize;
        gammaBetaTypeSize = WELFORD_B32_SIZE;
    }
    if (commonParams.gammaNullPtr) {
        gammaSize = 0;
    }
    if (commonParams.betaNullPtr) {
        betaSize = 0;
    }

    int64_t apiTempSize = CalcApiTempSize(tileLength, gammaBetaTypeSize);
    td_.set_apiTempBufferSize(apiTempSize);

    int64_t totalSize =
        (xSize + ySize) + (meanSize + rstdSize) + (gammaSize + betaSize) + welfordTempSize + apiTempSize;
    return (totalSize <= static_cast<int64_t>(commonParams.ubSizePlatForm));
}

ge::graphStatus LayerNormV4WelfordTiling::DoLibApiTiling()
{
    int64_t tileLength = 0;
    while (IsValidTileLength(tileLength + WELFORD_CONSTANT_TWO * WELFORD_TILELENGTH_STEP_SIZE)) {
        tileLength += WELFORD_TILELENGTH_STEP_SIZE;
    }
    int64_t welfordUpdateTimes = td_.get_N() / tileLength;
    int64_t welfordUpdateTail = td_.get_N() - welfordUpdateTimes * tileLength;
    td_.set_tileLength(tileLength);
    td_.set_welfordUpdateTimes(welfordUpdateTimes);
    td_.set_welfordUpdateTail(welfordUpdateTail);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LayerNormV4WelfordTiling::PostTiling()
{
    int64_t numBlocks = td_.get_numBlocks();
    context_->SetBlockDim(numBlocks);
    td_.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(td_.GetDataSize());
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    currentWorkspace[0] = WELFORD_DEFAULT_WORKSPACE;

    return ge::GRAPH_SUCCESS;
}

uint64_t LayerNormV4WelfordTiling::GetTilingKey() const
{
    uint64_t templateKey = static_cast<uint64_t>(LNTemplateKey::WELFORD);
    return templateKey * LN_TEMPLATE_KEY_WEIGHT + static_cast<uint64_t>(commonParams.dtypeKey);
}

REGISTER_OPS_TILING_TEMPLATE(LayerNormV4, LayerNormV4WelfordTiling, 4000);
} // namespace optiling
