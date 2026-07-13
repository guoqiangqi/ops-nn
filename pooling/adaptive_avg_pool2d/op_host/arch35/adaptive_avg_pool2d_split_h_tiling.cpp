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
 * \file adaptive_avg_pool2d_split_h_tiling.cpp
 * \brief
 */

#include <cstdint>
#include "adaptive_avg_pool2d_split_h_tiling.h"

// SplitH benefits any genuine H-downsampling (hOut<hIn): vector Add count is the same,
// but outBuf read-modify-write drops O(hIn)->O(hOut). Small kernelH is in fact SplitH's best
// form (one batch per Ho window, isFirst always true, single outBuf write per Ho). So we only
// require kernelHMax>=2 (== genuine downsampling, since hOut<hIn implies some window has 2 rows).
constexpr uint64_t SPLIT_H_KERNEL_H_LINE = 2;
constexpr uint64_t SPLIT_H_WIN_THRESHOLD = 256;
constexpr uint64_t SPLIT_H_MAX_WOUT = 512;
constexpr uint64_t SPLIT_H_SMALL_KERNEL_LIMIT = 128;
constexpr uint64_t SPLIT_H_DMA_PER_OUTPUT_LIMIT = 90;
constexpr uint64_t SPLIT_H_MEDIUM_KERNEL_LIMIT = 32;
constexpr uint64_t SPLIT_H_SMALL_KW_LINE = 32;

namespace optiling {

bool AdaptiveAvgPool2dSplitHTiling::IsCapable()
{
    if (!InitComputeBase(computeInfo_)) {
        return false;
    }

    // SplitH targets W-upsampling cases (wOut>wIn) where the H direction is
    // a LARGE-kernel downsampling (hOut<=hIn, kernelHMax>=32). The naive approach
    // does hi-outer row-reuse which, for H downsampling, RMWs outBuf O(hIn) times -> slow.
    // SplitH instead does a ho-driven in-register reduction of each Ho window's covered rows,
    // writing outBuf once per (Ho, straddled-hiBatch) -> outBuf RMW shrinks to O(hIn/hiFactor).
    //
    // Also accepts W-downsampling with medium/large H kernels (kH*kW >= 32) and small kW
    // (kWMax < 32, so SplitW rejects). SplitH's in-register multi-row accumulation
    // (AccumulateRowsToHo) avoids the per-row per-wo sumReg load/store overhead of SplitC,
    // giving ~12x fewer UB round-trips for large kH cases like (81,87)->(7,21).
    bool isWSmall = (input_.wIn <= SPLIT_H_WIN_THRESHOLD);
    bool isWUpsampling = (input_.wOut > input_.wIn);
    bool isWDownsampleLargeHKernel = (input_.wOut <= input_.wIn) &&
                                     (computeInfo_.kernelHMax * computeInfo_.kernelWMax >= SPLIT_H_MEDIUM_KERNEL_LIMIT) &&
                                     (computeInfo_.kernelWMax < SPLIT_H_SMALL_KW_LINE);
    bool isNcEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / TILING_DOUBLE);
    // Kernel keeps wStart/wKerSize in UB buffers sized by wOut; guard wOut.
    bool isWOutBounded = (input_.wOut <= SPLIT_H_MAX_WOUT);
    // H-upsample with low magnification (hOut < 2*hIn), small kernel (kH*kW < 128),
    // and NC < vfLen: SplitH's transpose/RMW overhead dominates. SmallKernel (priority 4)
    // handles this shape class more efficiently with simpler tiling.
    bool isHUpLowMag = (input_.hOut > input_.hIn) && (input_.hOut < TILING_DOUBLE * input_.hIn);
    uint64_t nc = input_.nIn * input_.cIn;
    bool isSmallKernelBetter = isHUpLowMag && (nc < computeInfo_.vfLen) &&
                               (computeInfo_.kernelHMax * computeInfo_.kernelWMax < SPLIT_H_SMALL_KERNEL_LIMIT);
    bool isDmaPerOutputTooHigh = (input_.hIn > SPLIT_H_DMA_PER_OUTPUT_LIMIT * input_.hOut * input_.wOut);
    bool isSingleRowSmallKernel = (input_.hOut <= 1) &&
                                  (computeInfo_.kernelHMax * computeInfo_.kernelWMax < SPLIT_H_SMALL_KERNEL_LIMIT);
    bool isCapable = isWSmall && (isWUpsampling || isWDownsampleLargeHKernel) && isNcEnough && isWOutBounded &&
                     !isSmallKernelBetter && !isDmaPerOutputTooHigh && !isSingleRowSmallKernel && IsMeetUbSize();

    OP_LOGI(context_->GetNodeName(),
            "AdaptiveAvgPool2dSplitHTiling IsCapable: kHMax=%lu, kWMax=%lu, wIn=%lu, wOut=%lu, hIn=%lu, hOut=%lu, "
            "NC=%lu, isSmallKernelBetter=%s, isDmaPerOutputTooHigh=%s, isSingleRowSmallKernel=%s, result=%s",
            computeInfo_.kernelHMax, computeInfo_.kernelWMax, input_.wIn, input_.wOut, input_.hIn, input_.hOut, nc,
            isSmallKernelBetter ? "true" : "false", isDmaPerOutputTooHigh ? "true" : "false",
            isSingleRowSmallKernel ? "true" : "false", isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool2dSplitHTiling::CalUbSplitSize()
{
    CalCommonUbSplitSize(computeInfo_, input_.wIn);
    // fp32 TransOut transposes directly into resQue1_ with no cast; resQue2_ (cast buffer) is
    // unused, so drop it (mirrors SplitC). fp16/bf16 still need resQue2_ for the fp32->T cast.
    if (computeInfo_.xDtypeSize == sizeof(float)) {
        computeInfo_.resQue2Size = 0;
    }
}

bool AdaptiveAvgPool2dSplitHTiling::IsMeetUbSize()
{
    CalUbSplitSize();
    uint64_t dataBlock = Ops::Base::GetUbBlockSize(context_);
    uint64_t baseOccupy = CalCommonUbOccupy(computeInfo_, input_.wIn);
    // SplitH double-buffers inputQue (INPUT_QUE_DEPTH=2) to hide the MTE2->Vector pipeline gap.
    // Account for the extra inputQue slot so tiling picks a hiFactor that still fits.
    // baseOccupy += computeInfo_.inputQueSize;
    // sumBuf_ is not allocated (InitBuffers allocSumBuf=false); CalCommonUbOccupy over-counts it,
    // so subtract that slot. (fp32 resQue2_ is already dropped via CalUbSplitSize zeroing the field.)
    uint64_t sumBufSaving = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum) * computeInfo_.ncFactor *
                            sizeof(float);
    uint64_t wiBufSize = Ops::Base::CeilAlign(input_.wIn * sizeof(int32_t), dataBlock) * TILING_DOUBLE;
    return (baseOccupy + wiBufSize - sumBufSaving) <= computeInfo_.availableUbSize;
}

ge::graphStatus AdaptiveAvgPool2dSplitHTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dSplitHTiling DoOpTiling start.");

    auto meetUb = [this]() { return IsMeetUbSize(); };
    StandardUbOptimization(computeInfo_, meetUb);

    CalUbSplitSize();
    OP_CHECK_IF(SetTilingData() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool2dSplitHTiling SetTilingData failed"),
                return ge::GRAPH_FAILED);
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dSplitHTiling::SetTilingData()
{
    return FillCommonTilingData<AdaptivePool2dSplitHTilingData>(context_, input_, computeInfo_);
}

void AdaptiveAvgPool2dSplitHTiling::PrintTilingData() const { PrintCommonTilingData(context_, input_, computeInfo_); }

uint64_t AdaptiveAvgPool2dSplitHTiling::GetTilingKey() const
{
    return CalCommonTilingKey(TPL_SPLIT_H_KERNEL, computeInfo_);
}

ge::graphStatus AdaptiveAvgPool2dSplitHTiling::PostTiling()
{
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2d, AdaptiveAvgPool2dSplitHTiling, 1);
} // namespace optiling
