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
    CalCommonUbSplitSize(computeInfo_, input_.wIn);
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
    uint64_t wInAlign = Ops::Base::CeilAlign(input_.wIn, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t vlNum = computeInfo_.ncFactor;
    uint64_t transRowAlign = Ops::Base::CeilAlign(computeInfo_.hiFactor * wInAlign, TILING_TRANS_ADDR_LEN);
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

uint64_t AdaptiveAvgPool2dUpsampleHTiling::EstimateDmaBatches(uint64_t hoFactor, uint64_t hiFactor, bool canReuse) const
{
    uint64_t hoOuter = Ops::Base::CeilDiv(input_.hOut, hoFactor);
    if (canReuse) {
        return Ops::Base::CeilDiv(input_.hIn, hiFactor);
    }
    uint64_t total = 0;
    for (uint64_t hoIdx = 0; hoIdx < hoOuter; hoIdx++) {
        uint64_t hoStart = hoIdx * hoFactor;
        uint64_t hoEnd = std::min(hoStart + hoFactor, input_.hOut);
        uint64_t hiMin = (hoStart * input_.hIn) / input_.hOut;
        uint64_t hiMax = Ops::Base::CeilDiv(hoEnd * input_.hIn, input_.hOut);
        total += Ops::Base::CeilDiv(hiMax - hiMin, hiFactor);
    }
    return total;
}

void AdaptiveAvgPool2dUpsampleHTiling::TryInputReuse(CommonComputeInfo& ci, std::function<bool()> meetUb)
{
    if (ci.hiFactor >= input_.hIn) {
        return;
    }

    uint64_t origNcF = ci.ncFactor;
    uint64_t origHiF = ci.hiFactor;
    uint64_t origHoF = ci.hoFactor;

    uint64_t nc = input_.nIn * input_.cIn;
    uint64_t origNcOuter = Ops::Base::CeilDiv(nc, origNcF);
    uint64_t origHoOuter = Ops::Base::CeilDiv(input_.hOut, origHoF);
    uint64_t origTotalOuter = origNcOuter * origHoOuter;
    uint64_t origBlockF = Ops::Base::CeilDiv(origTotalOuter, input_.coreNum);
    uint64_t origDmaPerNc = EstimateDmaBatches(origHoF, origHiF, false);
    uint64_t bestCost = origBlockF * origDmaPerNc;

    uint64_t bestNcF = origNcF;
    uint64_t bestHiF = origHiF;
    uint64_t bestHoF = origHoF;

    uint64_t ncTrials[] = {ci.vfLen, ci.vfLen / TILING_DOUBLE};
    uint64_t trialCount = TILING_DOUBLE;

    for (uint64_t t = 0; t < trialCount; t++) {
        ci.ncFactor = ncTrials[t];
        ci.hiFactor = input_.hIn;
        ci.hoFactor = 1;
        if (!meetUb()) {
            continue;
        }
        BinarySearchMaxHoFactor(ci, input_.hOut, meetUb);
        uint64_t reuseHoOuter = Ops::Base::CeilDiv(input_.hOut, ci.hoFactor);
        if (reuseHoOuter < TILING_DOUBLE) {
            continue;
        }
        uint64_t reuseNcOuter = Ops::Base::CeilDiv(nc, ci.ncFactor);
        uint64_t reuseTotalOuter = reuseNcOuter * reuseHoOuter;
        uint64_t reuseBlockF = Ops::Base::CeilDiv(reuseTotalOuter, input_.coreNum);
        uint64_t reuseDma = EstimateDmaBatches(ci.hoFactor, ci.hiFactor, true);
        uint64_t reuseCost = reuseBlockF * reuseDma;
        if (reuseCost < bestCost) {
            bestCost = reuseCost;
            bestNcF = ci.ncFactor;
            bestHiF = ci.hiFactor;
            bestHoF = ci.hoFactor;
        }
    }

    ci.ncFactor = bestNcF;
    ci.hiFactor = bestHiF;
    ci.hoFactor = bestHoF;

    if (bestHiF >= input_.hIn) {
        OP_LOGI(context_->GetNodeName(),
                "UpsampleH InputReuse: enabled hiFactor=%lu >= hIn=%lu, ncFactor=%lu, hoFactor=%lu, "
                "origCost=%lu, reuseCost=%lu",
                bestHiF, input_.hIn, bestNcF, bestHoF, origBlockF * origDmaPerNc, bestCost);
    }
}

ge::graphStatus AdaptiveAvgPool2dUpsampleHTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dUpsampleHTiling DoOpTiling start.");

    auto meetUb = [this]() { return IsMeetUbSize(); };
    computeInfo_.ncFactor = computeInfo_.vfLen;

    ShrinkHiFactor(computeInfo_, meetUb);
    BinarySearchMaxHoFactor(computeInfo_, input_.hOut, meetUb);

    bool hoFactorStuckAt1 = (computeInfo_.hoFactor <= 1);
    bool largeKernel = (computeInfo_.kernelHMax * computeInfo_.kernelWMax > 32);
    if (computeInfo_.xDtypeSize == TILING_DOUBLE && (hoFactorStuckAt1 || largeKernel)) {
        uint64_t origNcFactor = computeInfo_.ncFactor;
        uint64_t origHiFactor = computeInfo_.hiFactor;
        uint64_t origHoFactor = computeInfo_.hoFactor;
        bool origFits = IsMeetUbSize();
        computeInfo_.ncFactor = computeInfo_.vfLen / TILING_DOUBLE;
        ShrinkHiFactor(computeInfo_, meetUb);
        BinarySearchMaxHoFactor(computeInfo_, input_.hOut, meetUb);
        if (computeInfo_.hoFactor <= origHoFactor && origFits) {
            computeInfo_.ncFactor = origNcFactor;
            computeInfo_.hiFactor = origHiFactor;
            computeInfo_.hoFactor = origHoFactor;
        }
    }

    TryInputReuse(computeInfo_, meetUb);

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
    return FillCommonTilingData<AdaptivePool2dUpsampleHTilingData>(context_, input_, computeInfo_);
}

void AdaptiveAvgPool2dUpsampleHTiling::PrintTilingData() const
{
    PrintCommonTilingData(context_, input_, computeInfo_);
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
