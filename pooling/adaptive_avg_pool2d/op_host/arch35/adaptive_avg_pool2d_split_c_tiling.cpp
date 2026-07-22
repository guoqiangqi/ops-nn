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
 * \file adaptive_avg_pool2d_split_c_tiling.cpp
 * \brief
 */

#include <cstdint>
#include "adaptive_avg_pool2d_split_c_tiling.h"

constexpr uint64_t SPLIT_C_KERNEL_W_LINE = 32;
constexpr uint64_t SPLIT_C_KERNEL_W_MAX = 1000;
constexpr uint64_t SPLIT_C_SMALL_KERNEL_LIMIT = 32;
constexpr uint64_t SPLIT_C_MIN_NC_FOR_LOW_HIN = 200;
constexpr uint64_t SPLIT_C_LOW_HIN_THRESHOLD = 4;
// P1: when wIn is large, the SIMT fallback degrades to a very long per-output scalar
// W-scan; SplitC's wi-chunked streaming reduction is faster even for tiny hIn.
constexpr uint64_t SPLIT_C_LARGE_WIN_THRESHOLD = 512;

namespace optiling {

bool AdaptiveAvgPool2dSplitCTiling::IsCapable()
{
    if (!InitComputeBase(computeInfo_)) {
        return false;
    }
    computeInfo_.wInFactor = 1; // minimum wi-chunk for IsCapable; DoOpTiling maximizes

    // SplitC is the W-downsampling fallback (priority 5) tried after SplitW (priority 3).
    // NC must be at least vfLen/2 for vectorization to have sufficient efficiency;
    // below that threshold, the vector utilization is too low and BigKernel/SIMT
    // handles the case more efficiently. This matches SplitW's NC threshold.
    // SplitC supports both H-downsampling and H-upsampling: the kernel dispatches
    // to AccumulateWHUpsample (wi-driven scatter) for H-upsampling cases, avoiding
    // the wo-loop idle-spinning that makes the original AccumulateW slow when
    // each wi-chunk overlaps only a few wo positions.
    // P0: SplitC is the vectorized catch-all for W-downsampling. Besides the original
    // "large W kernel" path (kW>=32), it also picks up medium-kernel cases (kH*kW>=32)
    // that SmallKernel yields (when wIn<=256, SplitC's input-row reuse across ho beats
    // SmallKernel's per-output-point loading) and the cases SmallKernel rejects (kH*kW>=128).
    // The SplitC kernel reduces an arbitrarily sized window via its inner accumulate loop,
    // so it has no intrinsic kW>=32 requirement.
    bool isWBigKernel = (computeInfo_.kernelWMax >= SPLIT_C_KERNEL_W_LINE) ||
                        (computeInfo_.kernelHMax * computeInfo_.kernelWMax >= SPLIT_C_SMALL_KERNEL_LIMIT);
    bool isWKernelBounded = (computeInfo_.kernelWMax < SPLIT_C_KERNEL_W_MAX);
    bool isWDownsampling = (input_.wOut <= input_.wIn);
    bool isNcEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / TILING_DOUBLE);
    // SmallKernel yields medium-kernel small-wIn cases (kH*kW>=32 && wIn<=256) to
    // SplitC. Degenerate single-row output: SplitC's transpose/accumulate overhead
    // dominates, SIMT handles this more efficiently.
    bool isHOutValid = (input_.hOut > 1);
    // When hIn is very small (<=4) and NC is low (<200), the per-chunk transpose cost
    // is high relative to useful work. SIMT's simpler per-element approach wins —
    // EXCEPT when wIn is large: then SIMT does a very long scalar W-scan per output and
    // SplitC's wi-chunked burst reduction wins (P1: fp16 000211 wIn=12763, fp32 000337 wIn=9828).
    uint64_t nc = input_.nIn * input_.cIn;
    bool isSimtWorse = (input_.wIn > SPLIT_C_LARGE_WIN_THRESHOLD);
    bool isShapeEfficient = isSimtWorse ||
                            !(input_.hIn <= SPLIT_C_LOW_HIN_THRESHOLD && nc < SPLIT_C_MIN_NC_FOR_LOW_HIN);

    bool isHUpsample = (input_.hOut > input_.hIn);
    uint64_t ncOuterEst = Ops::Base::CeilDiv(nc, computeInfo_.vfLen);
    bool isHUpLowParallel = isHUpsample && (ncOuterEst * input_.hOut < input_.coreNum);
    bool isCapable = isWBigKernel && isWKernelBounded && isWDownsampling && isNcEnough && isHOutValid &&
                     isShapeEfficient && !isHUpLowParallel && IsMeetUbSize();

    OP_LOGI(context_->GetNodeName(),
            "AdaptiveAvgPool2dSplitCTiling IsCapable: kHMax=%lu, kWMax=%lu, wIn=%lu, wOut=%lu, hIn=%lu, hOut=%lu, "
            "NC=%lu, isHOutValid=%s, isShapeEfficient=%s, isWKernelBounded=%s, result=%s",
            computeInfo_.kernelHMax, computeInfo_.kernelWMax, input_.wIn, input_.wOut, input_.hIn, input_.hOut, nc,
            isHOutValid ? "true" : "false", isShapeEfficient ? "true" : "false", isWKernelBounded ? "true" : "false",
            isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool2dSplitCTiling::CalUbSplitSize()
{
    CalCommonUbSplitSize(computeInfo_, computeInfo_.wInFactor);
    if (computeInfo_.xDtypeSize == sizeof(float)) {
        computeInfo_.resQue2Size = 0;
    }
}

bool AdaptiveAvgPool2dSplitCTiling::IsMeetUbSize()
{
    CalUbSplitSize();
    uint64_t occupy = CalCommonUbOccupy(computeInfo_, computeInfo_.wInFactor);
    // SplitC double-buffers inputQue (INPUT_QUE_DEPTH=2) to hide the MTE2->Vector pipeline gap.
    // Account for the extra inputQue slot so tiling picks a hiFactor that still fits.
    occupy += computeInfo_.inputQueSize;
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t sumBufSaving = wOutAlign * computeInfo_.ncFactor * sizeof(float);
    return (occupy - sumBufSaving) <= computeInfo_.availableUbSize;
}

ge::graphStatus AdaptiveAvgPool2dSplitCTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dSplitCTiling DoOpTiling start.");

    auto meetUb = [this]() { return IsMeetUbSize(); };
    computeInfo_.ncFactor = computeInfo_.vfLen;
    computeInfo_.hiFactor = 1;
    computeInfo_.hoFactor = 1;

    BinarySearchMaxWInFactor(computeInfo_, input_.wIn, meetUb);
    BinarySearchMaxHoFactor(computeInfo_, input_.hOut, meetUb);

    SearchSplitCHiFactorStrategy(computeInfo_, meetUb);
    SearchSplitCHoWInTradeoff(computeInfo_, meetUb);
    RefineSplitCHiFactor(computeInfo_, meetUb);

    if (computeInfo_.xDtypeSize == TILING_DOUBLE &&
        (computeInfo_.hoFactor <= 1 || computeInfo_.kernelHMax * computeInfo_.kernelWMax > 32)) {
        TryHalfNcFactorSplitC(computeInfo_, meetUb);
    }

    OptimizeHoFactorForCores(computeInfo_);

    // Try full-width W with double-buffer: fewer, larger DMAs can hide MTE2 latency.
    // Only adopt if the DMA score improves over the search pipeline's result.
    uint64_t pipelineScore = EstimateSplitCDmaScore(computeInfo_);
    uint64_t savedWInFactor = computeInfo_.wInFactor;
    uint64_t savedHiFactor = computeInfo_.hiFactor;
    uint64_t savedHoFactor = computeInfo_.hoFactor;

    computeInfo_.wInFactor = input_.wIn;
    computeInfo_.hiFactor = computeInfo_.kernelHMax;
    while (computeInfo_.hiFactor > 1 && !meetUb()) {
        computeInfo_.hiFactor--;
    }
    if (!meetUb()) {
        BinarySearchMaxWInFactor(computeInfo_, input_.wIn, meetUb);
    }
    if (meetUb()) {
        BinarySearchMaxHoFactor(computeInfo_, input_.hOut, meetUb);
        OptimizeHoFactorForCores(computeInfo_);
        uint64_t fullWidthScore = EstimateSplitCDmaScore(computeInfo_);
        if (fullWidthScore >= pipelineScore) {
            computeInfo_.wInFactor = savedWInFactor;
            computeInfo_.hiFactor = savedHiFactor;
            computeInfo_.hoFactor = savedHoFactor;
            CalUbBlockFactor(computeInfo_);
        }
    } else {
        computeInfo_.wInFactor = savedWInFactor;
        computeInfo_.hiFactor = savedHiFactor;
        computeInfo_.hoFactor = savedHoFactor;
    }

    CalUbSplitSize();
    OP_CHECK_IF(SetTilingData() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool2dSplitCTiling SetTilingData failed"),
                return ge::GRAPH_FAILED);
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dSplitCTiling::SetTilingData()
{
    auto ret = FillCommonTilingData<AdaptivePool2dSplitCTilingData>(context_, input_, computeInfo_);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    auto* tilingData = context_->GetTilingData<AdaptivePool2dSplitCTilingData>();
    tilingData->wInFactor = static_cast<int64_t>(computeInfo_.wInFactor);
    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool2dSplitCTiling::PrintTilingData() const
{
    PrintCommonTilingData(context_, input_, computeInfo_);
    OP_LOGI(context_->GetNodeName(), "wInFactor: %lu", computeInfo_.wInFactor);
}

uint64_t AdaptiveAvgPool2dSplitCTiling::GetTilingKey() const
{
    return CalCommonTilingKey(TPL_SPLIT_C_KERNEL, computeInfo_);
}

ge::graphStatus AdaptiveAvgPool2dSplitCTiling::PostTiling()
{
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2d, AdaptiveAvgPool2dSplitCTiling, 5);
} // namespace optiling
