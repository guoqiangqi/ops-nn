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
 * \file instance_norm_tiling_ara_full_reduce_arch35.cpp
 * \brief
 */

#include <vector>
#include <algorithm>
#include "instance_norm_tiling.h"

using namespace ge;

namespace {
constexpr int64_t TILINGKEY_ARA_FULL_REDUCE = 400000;

constexpr int64_t FP32_BYTE = 4;
constexpr int64_t FP16_BYTE = 2;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t BINARY_ADD_COEF = 2;
constexpr int64_t BINARY_ADD_COEF_FOUR = 4;
constexpr int64_t ARA_BINARY_ADD_THRESHOLD = 8;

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

bool InstanceNormARAFullReduceTiling::IsCapable()
{
    int64_t a0TileBase = vectorLength / sizeof(float);

    int64_t elemSize = FP32_BYTE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        elemSize = FP16_BYTE;
    }
    int64_t gammaElemSize = FP32_BYTE;
    if (gammaDataType == ge::DT_FLOAT16 || gammaDataType == ge::DT_BF16) {
        gammaElemSize = FP16_BYTE;
    }

    // 切a0, 尽量占多核
    int64_t factorMax = aicoreParams_.ubSize /
        ((elemSize * DOUBLE_BUFFER + FP32_BYTE * DOUBLE_BUFFER + FP32_BYTE) * r + FP32_BYTE + FP32_BYTE) / a0TileBase;

    if (factorMax >= 1) {
        // td_.set_aFactor(aFactorAlign);
        return true;
    }
    return false;
}

ge::graphStatus InstanceNormARAFullReduceTiling::BinaryAddTiling()
{
    int64_t binaryQuotient = ARA_BINARY_ADD_THRESHOLD;
    while (binaryQuotient < r) {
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

ge::graphStatus InstanceNormARAFullReduceTiling::DoOpTiling()
{
    // dim
    instanceNormTilingData.set_r(r);
    instanceNormTilingData.set_a1(a1);
    instanceNormTilingData.set_a0(a0);
    // attr
    instanceNormTilingData.set_epsilon(epsilon);

    int64_t elemSize = FP32_BYTE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        elemSize = FP16_BYTE;
    }
    int64_t gammaElemSize = FP32_BYTE;
    if (gammaDataType == ge::DT_FLOAT16 || gammaDataType == ge::DT_BF16) {
        gammaElemSize = FP16_BYTE;
    }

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

    if (r <= ARA_BINARY_ADD_THRESHOLD) {
        return ge::GRAPH_SUCCESS;
    }

    return BinaryAddTiling();
}

uint64_t InstanceNormARAFullReduceTiling::GetTilingKey() const
{
    return TILINGKEY_ARA_FULL_REDUCE;
}

ge::graphStatus InstanceNormARAFullReduceTiling::PostTiling()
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

REGISTER_OPS_TILING_TEMPLATE(InstanceNorm, InstanceNormARAFullReduceTiling, IN_ARA_FULL_REDUCE_PRIORITY);
} // namespace optiling
