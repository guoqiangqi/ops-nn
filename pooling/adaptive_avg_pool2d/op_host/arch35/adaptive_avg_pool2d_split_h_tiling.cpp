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
    bool isWSmall = (input_.wIn <= SPLIT_H_WIN_THRESHOLD);
    bool isWUpsampling = (input_.wOut > input_.wIn);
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
    bool isCapable = isWSmall && isWUpsampling && isNcEnough && isWOutBounded &&
                     !isSmallKernelBetter && IsMeetUbSize();

    OP_LOGI(context_->GetNodeName(),
        "AdaptiveAvgPool2dSplitHTiling IsCapable: kHMax=%lu, kWMax=%lu, wIn=%lu, wOut=%lu, hIn=%lu, hOut=%lu, "
        "NC=%lu, isSmallKernelBetter=%s, result=%s",
        computeInfo_.kernelHMax, computeInfo_.kernelWMax, input_.wIn, input_.wOut, input_.hIn, input_.hOut,
        nc, isSmallKernelBetter ? "true" : "false", isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool2dSplitHTiling::CalUbSplitSize()
{
    uint64_t wInAlign = Ops::Base::CeilAlign(input_.wIn, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t hoNum = computeInfo_.hoFactor;
    uint64_t hiNum = computeInfo_.hiFactor;
    uint64_t vlNum = computeInfo_.ncFactor;

    // inputQue: [VL, hiFactor, wInAlign] in T for batched CopyIn (whole H window at once)
    computeInfo_.inputQueSize = vlNum * hiNum * wInAlign * computeInfo_.xDtypeSize;

    // resQue1: TransOut destination [VL, outTransAlign] float
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, TILING_TRANS_ADDR_LEN);
    computeInfo_.resQue1Size = outTransAlign * vlNum * sizeof(float);

    // resQue2: CopyOut cast buffer [VL, outTransAlign] (for fp16/bf16 cast, unused for fp32)
    computeInfo_.resQue2Size = outTransAlign * vlNum * sizeof(float);
}

bool AdaptiveAvgPool2dSplitHTiling::IsMeetUbSize()
{
    CalUbSplitSize();
    uint64_t dataBlock = Ops::Base::GetUbBlockSize(context_);
    uint64_t wInAlign = Ops::Base::CeilAlign(input_.wIn, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t vlNum = computeInfo_.ncFactor;
    uint64_t hoNum = computeInfo_.hoFactor;
    uint64_t hiNum = computeInfo_.hiFactor;
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, TILING_TRANS_ADDR_LEN);

    // transBuf: transpose intermediate [hiFactor*wInAlign, VL] in T (batched window)
    uint64_t transRowAlign = Ops::Base::CeilAlign(hiNum * wInAlign, TILING_TRANS_ADDR_LEN);
    uint64_t transBufSize = transRowAlign * vlNum * computeInfo_.xDtypeSize;
    // sumBuf: [wOutAlign, VL] in float for accumulation per Ho
    uint64_t sumBufSize = wOutAlign * vlNum * sizeof(float);
    // outBuf: output for all Ho [outTransAlign, VL] in float
    uint64_t outBufSize = outTransAlign * vlNum * sizeof(float);
    // wStartBuf + wKerSizeBuf: W-direction kernel indices
    uint64_t wBufSize = Ops::Base::CeilAlign(input_.wOut * sizeof(int32_t), dataBlock) * TILING_DOUBLE;
    // wiWoStartBuf + wiWoCountBuf: reverse mapping wi→wo for W-upsampling fast path
    uint64_t wiBufSize = Ops::Base::CeilAlign(input_.wIn * sizeof(int32_t), dataBlock) * TILING_DOUBLE;

    uint64_t occupySize = computeInfo_.inputQueSize + computeInfo_.resQue1Size +
                          computeInfo_.resQue2Size + transBufSize + sumBufSize + outBufSize + wBufSize + wiBufSize;
    return occupySize <= computeInfo_.availableUbSize;
}

ge::graphStatus AdaptiveAvgPool2dSplitHTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dSplitHTiling DoOpTiling start.");

    auto meetUb = [this]() { return IsMeetUbSize(); };
    computeInfo_.ncFactor = computeInfo_.vfLen;

    ShrinkHiFactor(computeInfo_, meetUb);
    BinarySearchMaxHoFactor(computeInfo_, input_.hOut, meetUb);

    // For fp16/bf16 with large kernel, try half vfLen to fit larger hiFactor/hoFactor.
    if (computeInfo_.xDtypeSize == TILING_DOUBLE && computeInfo_.kernelHMax * computeInfo_.kernelWMax > 32) {
        TryHalfNcFactor(computeInfo_, input_.hOut, meetUb);
    }

    // Try to reduce hoFactor to better utilize cores
    OptimizeHoFactorForCores(computeInfo_);

    CalUbSplitSize();
    OP_CHECK_IF(
        SetTilingData() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool2dSplitHTiling SetTilingData failed"),
        return ge::GRAPH_FAILED);
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dSplitHTiling::SetTilingData()
{
    return FillCommonTilingData<AdaptivePool2dSplitHTilingData>(context_, input_, computeInfo_);
}

void AdaptiveAvgPool2dSplitHTiling::PrintTilingData() const
{
    PrintCommonTilingData(context_, input_, computeInfo_);
}

uint64_t AdaptiveAvgPool2dSplitHTiling::GetTilingKey() const
{
    int64_t maxIdxValue = std::max(input_.hIn * input_.hOut, input_.wIn * input_.wOut);
    uint64_t idxTypeMode = static_cast<uint64_t>(maxIdxValue) < TILING_INT32_MAX_VALUE ?
                           TPL_INT32_UINT32 : TPL_INT64_UINT64;
    uint64_t ncFactor = computeInfo_.ncFactor == Ops::Base::GetVRegSize(context_) / sizeof(float) ?
                        TPL_NC_FACTOR_64 : TPL_NC_FACTOR_128;
    return GET_TPL_TILING_KEY(TPL_SPLIT_H_KERNEL, idxTypeMode, ncFactor, TPL_BIG_KERNEL_NDDMA);
}

ge::graphStatus AdaptiveAvgPool2dSplitHTiling::PostTiling()
{
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2d, AdaptiveAvgPool2dSplitHTiling, 1);
} // namespace optiling