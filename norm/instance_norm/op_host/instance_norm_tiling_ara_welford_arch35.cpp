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
constexpr int64_t A0_UB_FACTOR_COEF = 2;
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
}

bool InstanceNormARAWelfordTiling::IsCapable()
{
    return true;
}

// tileA0Len must be aligned
ge::graphStatus InstanceNormARAWelfordTiling::BinaryAddTiling(int64_t elemSize, int64_t gammaElemSize, int64_t tileA0Len)
{
    // rFactor
    int64_t saveMeanVarianceSize = tileA0Len * static_cast<int64_t>(sizeof(float)) * MEAN_VAR_BUFFER_NUM; // meanQue 和 varQueue
    int64_t tmpRstdSize = tileA0Len * static_cast<int64_t>(sizeof(float));
    int64_t betaGammaSize = tileA0Len * gammaElemSize * BETA_GAMMA_BUFFER_NUM;
    int64_t xSizePerR = tileA0Len * elemSize * DOUBLE_BUFFER_NUM;
    int64_t ySizePerR = tileA0Len * elemSize * DOUBLE_BUFFER_NUM;
    int64_t tmpMeanM2PerR = tileA0Len * static_cast<int64_t>(sizeof(float)) * MEAN_VAR_BUFFER_NUM; // welford中tmpMean 和 tmpVar
    int64_t tmpCountPerR = sizeof(float);

    int64_t ubSizeCanUse = aicoreParams_.ubSize - tmpRstdSize - saveMeanVarianceSize - betaGammaSize;
    OP_CHECK_IF(
        ubSizeCanUse <= 0, OP_LOGE(context_->GetNodeName(), "ubSizeCanUse is not a positive number."),
        return ge::GRAPH_PARAM_INVALID);
    int64_t rFactor = ubSizeCanUse / (xSizePerR + ySizePerR + tmpMeanM2PerR + tmpCountPerR);
    // rFactor是Welford算法的迭代段长度
    rFactor = Ops::Base::FloorAlign(rFactor, ARA_BINARY_ADD_THRESHOLD); // 这里为什么向下取整对齐到4的倍数
    OP_CHECK_IF(rFactor == 0, OP_LOGE(context_->GetNodeName(), "rfactor is 0."), return ge::GRAPH_FAILED);
    int64_t rFactorAlign =
        Ops::Base::CeilAlign(static_cast<int64_t>(rFactor * sizeof(float)), blockSize) / sizeof(float); // rFactor 32B 对齐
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
    td_.set_binaryAddQuotient(binaryQuotient); // R轴做二分时，前半部分的大小，例如R=100，该值为64
    int64_t binaryAddNum = binaryQuotient / ARA_BINARY_ADD_THRESHOLD;
    int64_t binaryAddK = 0;
    int64_t curBinaryAddNum = 1;
    while (curBinaryAddNum < binaryAddNum) {
        binaryAddK++;
        curBinaryAddNum *= BINARY_ADD_COEF_FOUR;
    }
    if (curBinaryAddNum == binaryAddNum) {
        td_.set_binaryAddK(binaryAddK); // R轴经过vcadd第一次缩放后，在ub上进行四折一的论述
        td_.set_binaryAddLast(0); // R轴经过多次四折一后，是否需要一次二折一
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
    td_.set_r(r);
    td_.set_a1(a1);
    td_.set_a0(a0);
    // attr
    td_.set_epsilon(epsilon);

    int64_t elemSize = FP32_BYTE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        elemSize = FP16_BYTE;
    }
    int64_t gammaElemSize = FP32_BYTE;
    if (gammaDataType == ge::DT_FLOAT16 || gammaDataType == ge::DT_BF16) {
        gammaElemSize = FP16_BYTE;
    }
    // 先考虑A0大的场景
    // 对于A0，每次切tileA0Len长度

    int64_t vlLength = vectorLength / sizeof(float); // 64 VL长度

    int64_t tileA0Len = vlLength * A0_UB_FACTOR_COEF; // 目前没有考虑A0长度小于固定长度
    // 切核：A1 * ceil(A0, tileA0Len) 
    int64_t a0Outer = CeilDiv(a0, tileA0Len); // 此时是a0向上对齐tileA0Len
    int64_t tileA0Tail = a0 - tileA0Len * (a0Outer - 1);
    int64_t totalTiles = a1 * a0Outer;
    int64_t tilesPerCore = CeilDiv(totalTiles, static_cast<int64_t>(aicoreParams_.blockDim)); // 每核处理的tileA0Len数量
    blockNum_ = CeilDiv(totalTiles, tilesPerCore); // 实际使用核数
    
    td_.set_a0Outer(a0Outer);
    td_.set_tileA0Tail(tileA0Tail);
    td_.set_totalTiles(totalTiles);
    td_.set_tileA0Len(tileA0Len);
    td_.set_tilesPerCore(tilesPerCore);
    td_.set_usedCoreNum(blockNum_);

    int64_t powerOfTwoForR = 1;
    while (powerOfTwoForR < r) {
        powerOfTwoForR *= BINARY_ADD_COEF;
    }
    td_.set_powerOfTwoForR(powerOfTwoForR); // 比R轴大，但最接近R轴的2的幂次方

    return BinaryAddTiling(elemSize, gammaElemSize, tileA0Len);
}

uint64_t InstanceNormARAWelfordTiling::GetTilingKey() const
{
    return TILINGKEY_ARA_WELFORD;
}

ge::graphStatus InstanceNormARAWelfordTiling::PostTiling()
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

REGISTER_OPS_TILING_TEMPLATE(InstanceNorm, InstanceNormARAWelfordTiling, IN_ARA_WRLFORD_PRIORITY);
} // namespace optiling
