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
 * \file instance_norm_tiling_ara_welford_arch35.cpp
 * \brief
 */

#include <vector>
#include <algorithm>
#include "instance_norm_tiling.h"

using namespace ge;

namespace {
constexpr int64_t TILINGKEY_ARA_WELFORD = 500000;

constexpr int64_t FP32_BYTE = 4;
constexpr int64_t FP16_BYTE = 2;
constexpr int64_t BINARY_ADD_COEF = 2;
constexpr int64_t BINARY_ADD_COEF_FOUR = 4;
constexpr int64_t ARA_BINARY_ADD_THRESHOLD = 4;
constexpr int64_t MEAN_VAR_BUFFER_NUM = 2;
constexpr int64_t BETA_GAMMA_BUFFER_NUM = 2;
constexpr int64_t DOUBLE_BUFFER_NUM = 2;
} // namespace

namespace optiling {

inline static int64_t CeilDiv(int64_t value, int64_t factor) 
{
    int64_t valueNum = 0;
    if (factor == 0) {
        return value;
    }
    if (value % factor == 0) {
        valueNum = value / factor;
    } else {
        valueNum = value / factor + 1;
    }
    return valueNum;
<<<<<<< Updated upstream
}

bool InstanceNormARAWelfordTiling::IsCapable()
{
    return true;
}

=======
}

bool InstanceNormARAWelfordTiling::IsCapable() override
{
    return true;
}

>>>>>>> Stashed changes
// aFactor must be aligned
ge::graphStatus InstanceNormARAWelfordTiling::BinaryAddTiling(int64_t elemSize, int64_t weightElemSize, int64_t aFactor)
{
    // rFactor
    int64_t saveMeanVarianceSize = aFactor * static_cast<int64_t>(sizeof(float)) * MEAN_VAR_BUFFER_NUM;
    int64_t betaGammaSize = aFactor * weightElemSize * BETA_GAMMA_BUFFER_NUM;
    int64_t xSizePerR = aFactor * elemSize * DOUBLE_BUFFER_NUM;
    int64_t ySizePerR = aFactor * elemSize * DOUBLE_BUFFER_NUM;
    int64_t tmpMeanM2PerR = aFactor * static_cast<int64_t>(sizeof(float)) * MEAN_VAR_BUFFER_NUM;
    int64_t tmpCountPerR = sizeof(float);

    int64_t ubSizeCanUse = aicoreParams_.ubSize - saveMeanVarianceSize - betaGammaSize;
    OP_CHECK_IF(
        ubSizeCanUse <= 0, OP_LOGE(context_->GetNodeName(), "ubSizeCanUse is not a positive number."),
        return ge::GRAPH_PARAM_INVALID);
    int64_t rFactor = ubSizeCanUse / (xSizePerR + ySizePerR + tmpMeanM2PerR + tmpCountPerR);
    // rFactor是Welford算法的迭代段长度
    rFactor = Ops::Base::FloorAlign(rFactor, ARA_BINARY_ADD_THRESHOLD);
    OP_CHECK_IF(rFactor == 0, OP_LOGE(context_->GetNodeName(), "rfactor is 0."), return ge::GRAPH_FAILED);
    int64_t rFactorAlign =
        Ops::Base::CeilAlign(static_cast<int64_t>(rFactor * sizeof(float)), blockSize) / sizeof(float);
    if ((rFactor != rFactorAlign) &&
        ((rFactor * (xSizePerR + ySizePerR + tmpMeanM2PerR) + rFactorAlign * tmpCountPerR) > ubSizeCanUse)) {
        rFactor -= ARA_BINARY_ADD_THRESHOLD;
    }
    if (rFactor > r) {
        rFactor = Ops::Base::FloorAlign(r, ARA_BINARY_ADD_THRESHOLD);
    }
    td_.set_welfordrFactor(rFactor);

    int64_t binaryQuotient = ARA_BINARY_ADD_THRESHOLD;
    while (binaryQuotient < rFactor) {
        binaryQuotient *= BINARY_ADD_COEF;
    }
    binaryQuotient /= BINARY_ADD_COEF;
    td_.set_binaryAddQuotient(binaryQuotient);
    int64_t binaryAddNum = binaryQuotient / ARA_BINARY_ADD_THRESHOLD;
    int64_t binaryAddK = 0;
    int64_t curBinaryAddNum = 1;
    while (curBinaryAddNum < binaryAddNum) {
        binaryAddK++;
        curBinaryAddNum *= BINARY_ADD_COEF_FOUR;
    }
    if (curBinaryAddNum == binaryAddNum) {
        td_.set_binaryAddK(binaryAddK);
        td_.set_binaryAddLast(0);
    } else if (curBinaryAddNum == binaryAddNum * BINARY_ADD_COEF) {
        td_.set_binaryAddK(binaryAddK - 1);
        td_.set_binaryAddLast(1);
    } else {
        OP_LOGE(context_->GetNodeName(), "Binary add calculate error.");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormARAWelfordTiling::DoOpTiling()
{
    // dim
<<<<<<< Updated upstream
    td_.set_r(r);
    td_.set_a1(a1);
    td_.set_a0(a0);
    // attr
    td_.set_epsilon(epsilon);
=======
    instanceNormTilingData.set_r(r);
    instanceNormTilingData.set_a1(a1);
    instanceNormTilingData.set_a0(a0);
    // attr
    instanceNormTilingData.set_epsilon(epsilon);
>>>>>>> Stashed changes

    int64_t elemSize = FP32_BYTE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        elemSize = FP16_BYTE;
    }
    int64_t gammaElemSize = FP32_BYTE;
    if (gammaDataType == ge::DT_FLOAT16 || gammaDataType == ge::DT_BF16) {
        gammaElemSize = FP16_BYTE;
    }
<<<<<<< Updated upstream

    int64_t a0TileBase = vectorLength / sizeof(float);

    // 切a0, 尽量占多核
    int64_t factorMax = aicoreParams_.ubSize /
        ((elemSize * DOUBLE_BUFFER_NUM + FP32_BYTE * DOUBLE_BUFFER_NUM + FP32_BYTE) * r + FP32_BYTE + FP32_BYTE) / a0TileBase;

    OP_CHECK_IF(factorMax <= 0, OP_LOGI(context_->GetNodeName(),
                        "ARA full load template is not capable. merged shape is (%ld, %ld, %ld), ub size: %ldB, "
                        "tileBase: %ld, ub factor: %ld.", a1, r, a0, aicoreParams_.ubSize, a0TileBase, factorMax),
                    return ge::GRAPH_PARAM_INVALID);

    int64_t a0FactorMax = CeilDiv(a0, a0TileBase);
    int64_t totalTilesMax = a1 * a0FactorMax;
    int64_t a0InnerMax = CeilDiv(totalTilesMax, static_cast<int64_t>(aicoreParams_.blockDim));
    int64_t a0Inner = a0InnerMax < factorMax ? a0InnerMax : factorMax;
    a0Inner = a0Inner < a0FactorMax ? a0Inner : a0FactorMax;

    int64_t tileA0Len = a0Inner * a0TileBase;
    int64_t a0Outer = CeilDiv(a0, tileA0Len);
    int64_t tileA0Tail = a0 - tileA0Len * (a0Outer - 1);

    int64_t a1Inner = 1;

    // 分核
    int64_t totalTiles = a1 * a0Outer;
    int64_t tilesPerCore = CeilDiv(totalTiles, static_cast<int64_t>(aicoreParams_.blockDim));
    int64_t blockNum = CeilDiv(totalTiles, tilesPerCore);

    td_.set_totalTiles(totalTiles);
    td_.set_tilesPerCore(tilesPerCore);
    td_.set_blockNum(blockNum);
    td_.set_totalA1Len(a1);
    td_.set_totalRLen(r);
    td_.set_totalA0Len(a0);
    td_.set_a1Outer(a1);
    td_.set_a0Outer(a0Outer);
    td_.set_tileA1Len(a1Inner);
    td_.set_tileA1Tail(a1);
    td_.set_tileA0Len(tileA0Len);
    td_.set_tileA0Tail(tileA0Tail);

    int64_t powerOfTwoForR = 1;
    while (powerOfTwoForR < r) {
        powerOfTwoForR *= BINARY_ADD_COEF;
    }
    td_.set_powerOfTwoForR(powerOfTwoForR);
=======

    int64_t a0TileBase = vectorLength / sizeof(float);

    // 切a0, 尽量占多核
    int64_t factorMax = aicoreParams_.ubSize /
        ((elemSize * DOUBLE_BUFFER + FP32_BYTE * DOUBLE_BUFFER + FP32_BYTE) * r + FP32_BYTE + FP32_BYTE) / a0TileBase;

    OP_CHECK_IF(factorMax <= 0, OP_LOGI(context_->GetNodeName(),
                        "ARA full load template is not capable. merged shape is (%ld, %ld, %ld), ub size: %ldB, "
                        "tileBase: %ld, ub factor: %ld.", a1, r, a0, aicoreParams_.ubSize, a0TileBase, factorMax),
                    return ge::GRAPH_PARAM_INVALID);

    int64_t a0FactorMax = CeilDiv(a0, a0TileBase);
    int64_t totalTilesMax = a1 * a0FactorMax;
    int64_t a0InnerMax = CeilDiv(totalTilesMax, static_cast<int64_t>(aicoreParams_.blockDim));
    int64_t a0Inner = a0InnerMax < factorMax ? a0InnerMax : factorMax;
    a0Inner = a0Inner < a0FactorMax ? a0Inner : a0FactorMax;

    int64_t tileA0Len = a0Inner * a0TileBase;
    int64_t a0Outer = CeilDiv(a0, tileA0Len);
    int64_t tileA0Tail = a0 - tileA0Len * (a0Outer - 1);

    int64_t a1Inner = 1;

    // 分核
    int64_t totalTiles = a1 * a0Outer;
    int64_t tilesPerCore = CeilDiv(totalTiles, static_cast<int64_t>(aicoreParams_.blockDim));
    int64_t blockNum = CeilDiv(totalTiles, tilesPerCore);

    td_.set_totalTiles(totalTiles);
    td_.set_tilesPerCore(tilesPerCore);
    td_.set_blockNum(blockNum);
    td_.set_totalA1Len(a1);
    td_.set_totalRLen(r);
    td_.set_totalA0Len(a0);
    td_.set_a1Outer(a1);
    td_.set_a0Outer(a0Outer);
    td_.set_tileA1Len(a1Inner);
    td_.set_tileA1Tail(a1);
    td_.set_tileA0Len(tileA0Len);
    td_.set_tileA0Tail(tileA0Tail);
>>>>>>> Stashed changes

    return BinaryAddTiling(elemSize, gammaElemSize, tileA0Len);
}

uint64_t InstanceNormARAWelfordTiling::GetTilingKey() const
{
    return TILINGKEY_ARA_WELFORD;
}

ge::graphStatus InstanceNormARAWelfordTiling::PostTiling()
{
    context_->SetBlockDim(blockNum);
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

REGISTER_OPS_TILING_TEMPLATE(InstanceNorm, InstanceNormARAWelfordTiling, IN_ARA_WRLFORD_PRIORITY);
} // namespace optiling
