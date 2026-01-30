/**
 * This program is free software, you can redistribute it and/or modify.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file instance_norm_tiling_ar_full_reduce_arch35.cpp
 * \brief
 */
#include <vector>
#include <algorithm>
#include "instance_norm_tiling.h"

using namespace ge;

namespace optiling {
constexpr int64_t TILINGKEY_AR_FULL_REDUCE = 200000;

constexpr int64_t SMALL_BUFFER_NUM_T = 2;
constexpr int64_t SMALL_BUFFER_NUM_FP32 = 6;
constexpr int64_t LARGE_BUFFER_NUM = 2;
constexpr int64_t DOUBLE_BUFFER = 2;

constexpr int64_t AR_BINARY_ADD_THRESHOLD = 8;
constexpr int64_t BINARY_ADD_COEF = 2;
constexpr int64_t BINARY_ADD_COEF_FOUR = 4;

constexpr int64_t FP32_BYTE = 4;
constexpr int64_t FP16_BYTE = 2;

bool InstanceNormARFullReduceTiling::IsCapable()
{
    // ARA当a0=1的特例纳入此场景
    if (format != FORMAT_NCHW && format != FORMAT_NCDHW) {
        // NHWC和NHDWC场景中，如果a0是1，也放在AR模版处理
        if (a0 != 1) {
            return false;
        }
    }
    // 数据类型的元素宽度
    int64_t elemSize = FP32_BYTE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        elemSize = FP16_BYTE;
    }
    int64_t gammaElemSize = FP32_BYTE;
    if (gammaDataType == ge::DT_FLOAT16 || gammaDataType == ge::DT_BF16) {
        gammaElemSize = FP16_BYTE;
    }

    // 判断r是否可全载
    int64_t ubCanUseSize = (((aicoreParams_.ubSize / DOUBLE_BUFFER) / blockSize) * blockSize);          // blockSize为32B，用于UB对齐，是在GetPlatformInfo()中获得
    int64_t ubSizePerA =
        (LARGE_BUFFER_NUM * r + 1) * elemSize + SMALL_BUFFER_NUM_T * gammaElemSize + SMALL_BUFFER_NUM_FP32 * FP32_BYTE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        ubSizePerA = LARGE_BUFFER_NUM * r * elemSize + (r + 1) * FP32_BYTE + SMALL_BUFFER_NUM_T * elemSize +
                         SMALL_BUFFER_NUM_FP32 * FP32_BYTE;
    }          // 问：为何按照dataType如此区分？
    int64_t aFactor = ubCanUseSize / ubSizePerA;
    int64_t aFactorAlign = (((aFactor * elemSize) / blockSize) * blockSize) / elemSize; // UB能装的这种尺寸的r的行数，实际是对r的判断
    if (aFactorAlign >= 1) {    // 说明UB至少能装满一整行A，说明可全载
        td_.set_aFactor(aFactorAlign);
        return true;
    }
    return false;
}

ge::graphStatus InstanceNormARFullReduceTiling::BinaryAddTiling()
{
    int64_t binaryQuotient = AR_BINARY_ADD_THRESHOLD;
    while (binaryQuotient < r) {
        binaryQuotient *= BINARY_ADD_COEF;
    }
    binaryQuotient /= BINARY_ADD_COEF;
    td_.set_binaryAddQuotient(binaryQuotient);
    int64_t binaryAddNum = binaryQuotient / AR_BINARY_ADD_THRESHOLD;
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

ge::graphStatus InstanceNormARFullReduceTiling::DoOpTiling()
{
    // dim
    td_.set_r(r);
    td_.set_a1(a1);
    int64_t powerOfTwoForR = 1;
    while (powerOfTwoForR < r) {
        powerOfTwoForR *= BINARY_ADD_COEF;
    }
    td_.set_powerOfTwoForR(powerOfTwoForR);  // 小于r的最大的2的幂次
    // attr
    td_.set_epsilon(epsilon);
    // core num
    int64_t elemSize = FP32_BYTE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        elemSize = FP16_BYTE;
    }
    int64_t theLeastAPerCore = blockSize / elemSize;
    int64_t blockFactor = (a1 + aicoreParams_.blockDim - 1) / aicoreParams_.blockDim;
    if (blockFactor < theLeastAPerCore) {
        blockFactor = theLeastAPerCore;
    }
    blockNum_ = (a1 + blockFactor - 1) / blockFactor;
    td_.set_aBlockFactor(blockFactor);
    td_.set_blockNum(blockNum_);
    int64_t rAlign = (r + blockSize / elemSize - 1) / (blockSize / elemSize);
    td_.set_rAlign(rAlign);
    if (r <= AR_BINARY_ADD_THRESHOLD) {  // r的尺寸小于8时，不用二分累加
        return ge::GRAPH_SUCCESS;
    }
    return BinaryAddTiling();
}

uint64_t InstanceNormARFullReduceTiling::GetTilingKey() const
{
    return TILINGKEY_AR_FULL_REDUCE;
}

ge::graphStatus InstanceNormARFullReduceTiling::PostTiling()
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

REGISTER_OPS_TILING_TEMPLATE(InstanceNorm, InstanceNormARFullReduceTiling, IN_AR_FULL_REDUCE_PRIORITY);
} // namespace optiling


