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

namespace optiling {

bool AdaptiveAvgPool2dUpsampleHTiling::IsCapable()
{
    if (!InitComputeBase(computeInfo_)) {
        return false;
    }

    bool isHUpsampling = (input_.hOut > input_.hIn);
    bool isWDownsampling = (input_.wOut <= input_.wIn);
    bool isWOutBounded = (input_.wOut <= UPSAMPLE_H_MAX_WOUT);
    bool isWOutValid = (input_.wOut > 1);
    bool isNcEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / TILING_DOUBLE);

    // UB feasibility: try wInFactor=alignNum (minimum useful chunk) to check if
    // at least some wIn chunking config fits UB.
    computeInfo_.wInFactor = input_.wIn;
    bool ubFit = IsMeetUbSize();
    if (!ubFit) {
        computeInfo_.wInFactor = computeInfo_.alignNum;
        ubFit = IsMeetUbSize();
    }
    if (!ubFit && computeInfo_.xDtypeSize == TILING_DOUBLE) {
        computeInfo_.ncFactor = computeInfo_.vfLen / TILING_DOUBLE;
        ubFit = IsMeetUbSize();
        computeInfo_.ncFactor = computeInfo_.vfLen;
    }
    computeInfo_.wInFactor = 0; // reset; DoOpTiling recomputes

    bool isCapable = isHUpsampling && isWDownsampling && isWOutBounded && isWOutValid && isNcEnough && ubFit;

    OP_LOGI(context_->GetNodeName(),
            "AdaptiveAvgPool2dUpsampleHTiling IsCapable: hIn=%lu, hOut=%lu, wIn=%lu, wOut=%lu, "
            "kHMax=%lu, kWMax=%lu, NC=%lu, ubSize=%lu, vfLen=%lu, isWOutValid=%s, result=%s",
            input_.hIn, input_.hOut, input_.wIn, input_.wOut, computeInfo_.kernelHMax, computeInfo_.kernelWMax,
            input_.nIn * input_.cIn, computeInfo_.availableUbSize, computeInfo_.vfLen, isWOutValid ? "true" : "false",
            isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool2dUpsampleHTiling::CalUbSplitSize()
{
    uint64_t wInVal = computeInfo_.wInFactor > 0 ? computeInfo_.wInFactor : input_.wIn;
    CalCommonUbSplitSize(computeInfo_, wInVal);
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
    uint64_t wInVal = computeInfo_.wInFactor > 0 ? computeInfo_.wInFactor : input_.wIn;
    uint64_t wInAlign = Ops::Base::CeilAlign(wInVal, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t vlNum = computeInfo_.ncFactor;
    uint64_t transRowAlign = Ops::Base::CeilAlign(computeInfo_.hiFactor * wInAlign, TILING_TRANS_ADDR_LEN);
    uint64_t transBufSize = transRowAlign * vlNum * computeInfo_.xDtypeSize;
    uint64_t outTransAlign = Ops::Base::CeilAlign(computeInfo_.hoFactor * wOutAlign, TILING_TRANS_ADDR_LEN);
    uint64_t outBufSize = outTransAlign * vlNum * sizeof(float);
    uint64_t sumBufSize = (wInVal < input_.wIn) ? wOutAlign * vlNum * sizeof(float) : 0;
    uint64_t vfLenI32 = Ops::Base::GetVRegSize(context_) / sizeof(int32_t);
    uint64_t wBufSize = Ops::Base::CeilAlign(input_.wOut, vfLenI32) * sizeof(int32_t) * TILING_DOUBLE;
    uint64_t total = computeInfo_.inputQueSize + transBufSize + outBufSize + sumBufSize + computeInfo_.resQue1Size +
                     computeInfo_.resQue2Size + wBufSize;
    return total <= computeInfo_.availableUbSize;
}

ge::graphStatus AdaptiveAvgPool2dUpsampleHTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dUpsampleHTiling DoOpTiling start.");

    auto meetUb = [this]() { return IsMeetUbSize(); };
    computeInfo_.ncFactor = computeInfo_.vfLen;
    computeInfo_.wInFactor = 0;

    // Phase 1: full-wIn path (original logic)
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

    // Phase 2: try wIn chunking for better hoFactor/core utilization
    OptimizeHoForHUpsample(computeInfo_, meetUb);

    CalUbSplitSize();
    if (!IsMeetUbSize()) {
        OP_LOGE(context_->GetNodeName(),
                "AdaptiveAvgPool2dUpsampleHTiling FATAL: final config exceeds UB! "
                "ncFactor=%lu, hoFactor=%lu, hiFactor=%lu, wInFactor=%lu, ubSize=%lu",
                computeInfo_.ncFactor, computeInfo_.hoFactor, computeInfo_.hiFactor, computeInfo_.wInFactor,
                computeInfo_.availableUbSize);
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
