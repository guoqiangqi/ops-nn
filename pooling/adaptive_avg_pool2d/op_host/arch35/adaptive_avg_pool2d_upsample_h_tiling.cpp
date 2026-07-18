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
 * \file adaptive_avg_pool2d_upsample_h_tiling.cpp
 * \brief
 */

#include <cstdint>
#include "adaptive_avg_pool2d_upsample_h_tiling.h"

constexpr uint64_t UPSAMPLE_H_MAX_WOUT = 512;
constexpr uint64_t UPSAMPLE_H_SMALL_KERNEL_LIMIT = 128;

namespace optiling {

bool AdaptiveAvgPool2dUpsampleHTiling::IsCapable()
{
    if (!InitComputeBase(computeInfo_)) {
        return false;
    }

    bool isHUpsampling = (input_.hOut > input_.hIn);
    bool isWOutBounded = (input_.wOut <= UPSAMPLE_H_MAX_WOUT);
    bool isWOutValid = (input_.wOut > 1);
    bool isNcEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / TILING_DOUBLE);
    bool isWUpTinyInput = (input_.wOut > input_.wIn && input_.wIn <= TILING_DOUBLE);
    computeInfo_.wInFactor = computeInfo_.alignNum;
    bool ubFit = IsMeetUbSize();
    if (!ubFit && computeInfo_.xDtypeSize == TILING_DOUBLE) {
        computeInfo_.ncFactor = computeInfo_.vfLen / TILING_DOUBLE;
        ubFit = IsMeetUbSize();
        computeInfo_.ncFactor = computeInfo_.vfLen;
    }
    bool isCapable = isHUpsampling && isWOutBounded && isWOutValid && isNcEnough && !isWUpTinyInput && ubFit;

    OP_LOGI(context_->GetNodeName(),
            "AdaptiveAvgPool2dUpsampleHTiling IsCapable: hIn=%lu, hOut=%lu, wIn=%lu, wOut=%lu, "
            "kHMax=%lu, kWMax=%lu, NC=%lu, ubSize=%lu, vfLen=%lu, isWOutValid=%s, isWUp=%s, result=%s",
            input_.hIn, input_.hOut, input_.wIn, input_.wOut, computeInfo_.kernelHMax, computeInfo_.kernelWMax,
            input_.nIn * input_.cIn, computeInfo_.availableUbSize, computeInfo_.vfLen, isWOutValid ? "true" : "false",
            (input_.wOut > input_.wIn) ? "true" : "false", isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool2dUpsampleHTiling::CalUbSplitSize()
{
    CalCommonUbSplitSize(computeInfo_, computeInfo_.wInFactor);
    // Early-Cast: fp16/bf16 Cast before TransOut, so resQue uses T-sized buffer (not fp32)
    if (computeInfo_.xDtypeSize < sizeof(float)) {
        uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
        uint64_t outTransAlign = Ops::Base::CeilAlign(computeInfo_.hoFactor * wOutAlign, TILING_TRANS_ADDR_LEN);
        computeInfo_.resQue1Size = outTransAlign * computeInfo_.ncFactor * computeInfo_.xDtypeSize;
        computeInfo_.resQue2Size = 0;
    }
}

bool AdaptiveAvgPool2dUpsampleHTiling::IsMeetUbSize()
{
    CalUbSplitSize();
    uint64_t wInFactorAlign = Ops::Base::CeilAlign(computeInfo_.wInFactor, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t vlNum = computeInfo_.ncFactor;
    uint64_t transRowAlign = Ops::Base::CeilAlign(computeInfo_.hiFactor * wInFactorAlign, TILING_TRANS_ADDR_LEN);
    uint64_t transBufSize = transRowAlign * vlNum * computeInfo_.xDtypeSize;
    uint64_t outTransAlign = Ops::Base::CeilAlign(computeInfo_.hoFactor * wOutAlign, TILING_TRANS_ADDR_LEN);
    uint64_t outBufSize = outTransAlign * vlNum * sizeof(float);
    uint64_t vfLenI32 = Ops::Base::GetVRegSize(context_) / sizeof(int32_t);
    uint64_t wBufSize = Ops::Base::CeilAlign(input_.wOut, vfLenI32) * sizeof(int32_t) * TILING_DOUBLE;
    uint64_t wiWoBufSize = 0;
    if (input_.wOut > input_.wIn) {
        uint64_t dataBlock = Ops::Base::GetUbBlockSize(context_);
        wiWoBufSize = Ops::Base::CeilAlign(input_.wIn * sizeof(int32_t), dataBlock) * TILING_DOUBLE;
    }
    uint64_t total = computeInfo_.inputQueSize + transBufSize + outBufSize + computeInfo_.resQue1Size +
                     computeInfo_.resQue2Size + wBufSize + wiWoBufSize;
    return total <= computeInfo_.availableUbSize;
}

ge::graphStatus AdaptiveAvgPool2dUpsampleHTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dUpsampleHTiling DoOpTiling start.");

    auto meetUb = [this]() { return IsMeetUbSize(); };
    computeInfo_.ncFactor = computeInfo_.vfLen;

    BinarySearchMaxWInFactor(computeInfo_, input_.wIn, meetUb);
    ShrinkHiFactor(computeInfo_, meetUb);
    BinarySearchMaxHoFactor(computeInfo_, input_.hOut, meetUb);

    // For fp16/bf16, try half vfLen (ncFactor/2) when hoFactor is stuck at 1. Halving the
    // buffers usually unlocks hoFactor>1, and is also required for correctness on chips whose
    // runtime UB is smaller than the compile-time UB (ncFactor=vfLen would overflow there).
    bool hoFactorStuckAt1 = (computeInfo_.hoFactor <= 1);
    bool largeKernel = (computeInfo_.kernelHMax * computeInfo_.kernelWMax > 32);
    if (hoFactorStuckAt1 || largeKernel) {
        uint64_t origNcFactor = computeInfo_.ncFactor;
        uint64_t origHiFactor = computeInfo_.hiFactor;
        uint64_t origHoFactor = computeInfo_.hoFactor;
        uint64_t origWInFactor = computeInfo_.wInFactor;
        bool origFits = IsMeetUbSize();
        uint64_t origCost = EstimateHUpsamplePerCoreCost(computeInfo_, origHoFactor, origWInFactor);
        computeInfo_.ncFactor = computeInfo_.vfLen / TILING_DOUBLE;
        BinarySearchMaxWInFactor(computeInfo_, input_.wIn, meetUb);
        ShrinkHiFactor(computeInfo_, meetUb);
        BinarySearchMaxHoFactor(computeInfo_, input_.hOut, meetUb);
        uint64_t newCost = EstimateHUpsamplePerCoreCost(computeInfo_, computeInfo_.hoFactor, computeInfo_.wInFactor);
        if (newCost >= origCost && origFits) {
            computeInfo_.ncFactor = origNcFactor;
            computeInfo_.hiFactor = origHiFactor;
            computeInfo_.hoFactor = origHoFactor;
            computeInfo_.wInFactor = origWInFactor;
        }
    }

    OptimizeHoForHUpsample(computeInfo_, meetUb);

    CalUbBlockFactor(computeInfo_);
    while (computeInfo_.useCoreNum < input_.coreNum && computeInfo_.hoFactor > 1 &&
           computeInfo_.totalOuter <= input_.coreNum * 4) {
        uint64_t lastBlockFactor = computeInfo_.blockFactor;
        computeInfo_.hoFactor--;
        CalUbBlockFactor(computeInfo_);
        if (computeInfo_.blockFactor > lastBlockFactor) {
            computeInfo_.hoFactor++;
            CalUbBlockFactor(computeInfo_);
            break;
        }
    }

    CalUbSplitSize();
    if (!IsMeetUbSize()) {
        OP_LOGE(context_->GetNodeName(),
                "AdaptiveAvgPool2dUpsampleHTiling FATAL: final config exceeds UB! "
                "ncFactor=%lu, hoFactor=%lu, hiFactor=%lu, ubSize=%lu",
                computeInfo_.ncFactor, computeInfo_.hoFactor, computeInfo_.hiFactor, computeInfo_.availableUbSize);
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(SetTilingData() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool2dUpsampleHTiling SetTilingData failed"),
                return ge::GRAPH_FAILED);
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dUpsampleHTiling::SetTilingData()
{
    auto ret = FillCommonTilingData<AdaptivePool2dUpsampleHTilingData>(context_, input_, computeInfo_);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    auto* tilingData = context_->GetTilingData<AdaptivePool2dUpsampleHTilingData>();
    tilingData->wInFactor = static_cast<int64_t>(computeInfo_.wInFactor);
    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool2dUpsampleHTiling::PrintTilingData() const
{
    PrintCommonTilingData(context_, input_, computeInfo_);
    OP_LOGI(context_->GetNodeName(), "wInFactor: %lu", computeInfo_.wInFactor);
}

uint64_t AdaptiveAvgPool2dUpsampleHTiling::GetTilingKey() const
{
    return CalCommonTilingKey(TPL_UPSAMPLE_H_KERNEL, computeInfo_);
}

ge::graphStatus AdaptiveAvgPool2dUpsampleHTiling::PostTiling()
{
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2d, AdaptiveAvgPool2dUpsampleHTiling, 0);
} // namespace optiling
