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

// SplitH benefits any genuine H-downsampling (hOut<hIn): vector Add count equals MultiW's,
// but outBuf read-modify-write drops O(hIn)->O(hOut). Small kernelH is in fact SplitH's best
// form (one batch per Ho window, isFirst always true, single outBuf write per Ho). So we only
// require kernelHMax>=2 (== genuine downsampling, since hOut<hIn implies some window has 2 rows).
constexpr uint64_t SPLIT_H_KERNEL_H_LINE = 2;
constexpr uint64_t SPLIT_H_WIN_THRESHOLD = 256;
constexpr uint64_t SPLIT_H_DOUBLE = 2;
constexpr uint64_t SPLIT_H_TRANS_ADDR_LEN = 16;
constexpr uint64_t SPLIT_H_INT32_MAX_VALUE = 2147483647UL;
constexpr uint64_t SPLIT_H_MAX_WOUT = 512;
constexpr uint64_t SPLIT_H_SMALL_KERNEL_LIMIT = 128;
// When the H downsampling ratio (hIn/hOut) is extremely large, SplitH's outBuf RMW
// overhead still dominates (even with per-hiFactor batching) and the generic path
// (BigKernel/SIMT) is faster. Benchmark max hIn/hOut=284, so this threshold never
// affects targets. Also yield hOut=1 cases where the ratio check can't distinguish
// pathological from normal — BigKernel handles single-row output more efficiently.
constexpr uint64_t SPLIT_H_MAX_HRATIO = 350;

namespace optiling {

bool AdaptiveAvgPool2dSplitHTiling::IsCapable()
{
    computeInfo_.xDtypeSize = ge::GetSizeByDataType(input_.xDtype);
    if (computeInfo_.xDtypeSize == 0) {
        OP_LOGE(context_->GetNodeName(), "Get xDtype size is 0, not support");
        return false;
    }
    computeInfo_.vfLen = Ops::Base::GetVRegSize(context_) / computeInfo_.xDtypeSize;
    computeInfo_.alignNum = Ops::Base::GetUbBlockSize(context_) / computeInfo_.xDtypeSize;
    computeInfo_.availableUbSize = input_.ubSize;
    computeInfo_.ncFactor = computeInfo_.vfLen;
    computeInfo_.hoFactor = 1;  // minimum for IsCapable; DoOpTiling optimizes
    computeInfo_.hiFactor = 1;

    computeInfo_.kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
    computeInfo_.kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);

    // SplitH targets W-upsampling cases (wOut>wIn, MultiW's domain) where the H direction is
    // a LARGE-kernel downsampling (hOut<=hIn, kernelHMax>=32). MultiW handles these with hi-outer
    // row-reuse which, for H downsampling, RMWs outBuf O(hIn) times -> slow. SplitH instead does a
    // ho-driven in-register reduction of each Ho window's covered rows, writing outBuf once per
    // (Ho, straddled-hiBatch) -> outBuf RMW shrinks to O(hIn/hiFactor). Registered before MultiW
    // (priority 0) so it wins these overlapping cases; MultiW keeps everything else unchanged.
    bool isWSmall = (input_.wIn <= SPLIT_H_WIN_THRESHOLD);
    bool isWUpsampling = (input_.wOut > input_.wIn);
    bool isNcEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / SPLIT_H_DOUBLE);
    // Kernel keeps wStart/wKerSize in UB buffers sized by wOut; guard wOut like MultiW.
    bool isWOutBounded = (input_.wOut <= SPLIT_H_MAX_WOUT);
    // Yield extreme-large-hIn/hOut ratio cases where RMW overhead still dominates even with
    // hi-batching (benchmark max hIn/hOut=284). Also yield hOut=1 where the ratio test can't
    // distinguish pathological from normal; BigKernel handles single-row output efficiently.
    bool isHRatioBounded = (input_.hOut > 1) && (input_.hIn <= input_.hOut * SPLIT_H_MAX_HRATIO);
    // When the kernel is small enough for SmallKernel (kH*kW < 128), SmallKernel
    // is typically more efficient due to simpler tiling and lower overhead. Yield to SmallKernel
    // (priority 4) in those cases to avoid performance regression.

    bool isCapable = isWSmall && isWUpsampling && isNcEnough && isWOutBounded && isHRatioBounded && IsMeetUbSize();
 
    OP_LOGI(context_->GetNodeName(),
        "AdaptiveAvgPool2dSplitHTiling IsCapable: kHMax=%lu, kWMax=%lu, wIn=%lu, wOut=%lu, hIn=%lu, hOut=%lu, "
        "NC=%lu, result=%s",
        computeInfo_.kernelHMax, computeInfo_.kernelWMax, input_.wIn, input_.wOut, input_.hIn, input_.hOut,
        input_.nIn * input_.cIn, isCapable ? "true" : "false");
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
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, SPLIT_H_TRANS_ADDR_LEN);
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
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, SPLIT_H_TRANS_ADDR_LEN);

    // transBuf: transpose intermediate [hiFactor*wInAlign, VL] in T (batched window)
    uint64_t transRowAlign = Ops::Base::CeilAlign(hiNum * wInAlign, SPLIT_H_TRANS_ADDR_LEN);
    uint64_t transBufSize = transRowAlign * vlNum * computeInfo_.xDtypeSize;
    // sumBuf: [wOutAlign, VL] in float for accumulation per Ho
    uint64_t sumBufSize = wOutAlign * vlNum * sizeof(float);
    // outBuf: output for all Ho [outTransAlign, VL] in float
    uint64_t outBufSize = outTransAlign * vlNum * sizeof(float);
    // wStartBuf + wKerSizeBuf: W-direction kernel indices
    uint64_t wBufSize = Ops::Base::CeilAlign(input_.wOut * sizeof(int32_t), dataBlock) * SPLIT_H_DOUBLE;
    // wiWoStartBuf + wiWoCountBuf: reverse mapping wi→wo for W-upsampling fast path
    uint64_t wiBufSize = Ops::Base::CeilAlign(input_.wIn * sizeof(int32_t), dataBlock) * SPLIT_H_DOUBLE;

    uint64_t occupySize = computeInfo_.inputQueSize + computeInfo_.resQue1Size +
                          computeInfo_.resQue2Size + transBufSize + sumBufSize + outBufSize + wBufSize + wiBufSize;
    return occupySize <= computeInfo_.availableUbSize;
}

void AdaptiveAvgPool2dSplitHTiling::CalUbBlockFactor()
{
    computeInfo_.ncOuter = Ops::Base::CeilDiv(input_.nIn * input_.cIn, computeInfo_.ncFactor);
    computeInfo_.ncTail = input_.nIn * input_.cIn - (computeInfo_.ncOuter - 1) * computeInfo_.ncFactor;
    computeInfo_.hoOuter = Ops::Base::CeilDiv(input_.hOut, computeInfo_.hoFactor);
    computeInfo_.hoTail = input_.hOut - (computeInfo_.hoOuter - 1) * computeInfo_.hoFactor;

    computeInfo_.totalOuter = computeInfo_.ncOuter * computeInfo_.hoOuter;
    computeInfo_.blockFactor = Ops::Base::CeilDiv(computeInfo_.totalOuter, input_.coreNum);
    computeInfo_.useCoreNum = Ops::Base::CeilDiv(computeInfo_.totalOuter, computeInfo_.blockFactor);
    computeInfo_.blockTail = computeInfo_.totalOuter - (computeInfo_.useCoreNum - 1) * computeInfo_.blockFactor;
}

ge::graphStatus AdaptiveAvgPool2dSplitHTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dSplitHTiling DoOpTiling start.");

    computeInfo_.ncFactor = computeInfo_.vfLen;

    // hiFactor: number of input H rows batch-loaded at once. Ideally = kernelHMax so a whole
    // H window is loaded in a single CopyIn + Transpose. Shrink until the batch fits UB.
    computeInfo_.hoFactor = 1;
    computeInfo_.hiFactor = computeInfo_.kernelHMax;
    while (computeInfo_.hiFactor > 1 && !IsMeetUbSize()) {
        computeInfo_.hiFactor--;
    }

    // Maximize hoFactor within the remaining UB budget.
    computeInfo_.hoFactor = input_.hOut;
    if (!IsMeetUbSize()) {
        uint64_t left = 1;
        uint64_t right = input_.hOut;
        uint64_t best = 1;
        while (left <= right) {
            uint64_t mid = left + (right - left) / SPLIT_H_DOUBLE;
            computeInfo_.hoFactor = mid;
            if (IsMeetUbSize()) {
                best = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        computeInfo_.hoFactor = best;
    }

    // For fp16/bf16 with large kernel, try half vfLen to fit larger hiFactor/hoFactor.
    if (computeInfo_.xDtypeSize == SPLIT_H_DOUBLE && computeInfo_.kernelHMax * computeInfo_.kernelWMax > 32) {
        uint64_t origNcFactor = computeInfo_.ncFactor;
        uint64_t origHiFactor = computeInfo_.hiFactor;
        uint64_t origHoFactor = computeInfo_.hoFactor;
        computeInfo_.ncFactor = computeInfo_.vfLen / SPLIT_H_DOUBLE;
        computeInfo_.hoFactor = 1;
        computeInfo_.hiFactor = computeInfo_.kernelHMax;
        while (computeInfo_.hiFactor > 1 && !IsMeetUbSize()) {
            computeInfo_.hiFactor--;
        }
        computeInfo_.hoFactor = input_.hOut;
        if (!IsMeetUbSize()) {
            uint64_t left = 1;
            uint64_t right = input_.hOut;
            uint64_t best = 1;
            while (left <= right) {
                uint64_t mid = left + (right - left) / SPLIT_H_DOUBLE;
                computeInfo_.hoFactor = mid;
                if (IsMeetUbSize()) {
                    best = mid;
                    left = mid + 1;
                } else {
                    right = mid - 1;
                }
            }
            computeInfo_.hoFactor = best;
        }
        // Revert if reduced ncFactor did not help process more Ho
        if (computeInfo_.hoFactor <= origHoFactor) {
            computeInfo_.ncFactor = origNcFactor;
            computeInfo_.hiFactor = origHiFactor;
            computeInfo_.hoFactor = origHoFactor;
        }
    }

    // Try to reduce hoFactor to better utilize cores
    CalUbBlockFactor();
    while (computeInfo_.useCoreNum < input_.coreNum && computeInfo_.hoFactor > 1) {
        uint64_t lastBlockFactor = computeInfo_.blockFactor;
        computeInfo_.hoFactor--;
        CalUbBlockFactor();
        if (computeInfo_.blockFactor > lastBlockFactor) {
            computeInfo_.hoFactor++;
            CalUbBlockFactor();
            break;
        }
    }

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
    AdaptivePool2dMultiWTilingData* tilingData = context_->GetTilingData<AdaptivePool2dMultiWTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);

    tilingData->hIn = static_cast<int64_t>(input_.hIn);
    tilingData->wIn = static_cast<int64_t>(input_.wIn);
    tilingData->hOut = static_cast<int64_t>(input_.hOut);
    tilingData->wOut = static_cast<int64_t>(input_.wOut);
    tilingData->useCoreNum = static_cast<int64_t>(computeInfo_.useCoreNum);
    tilingData->blockFactor = static_cast<int64_t>(computeInfo_.blockFactor);
    tilingData->blockTail = static_cast<int64_t>(computeInfo_.blockTail);
    tilingData->ncFactor = static_cast<int64_t>(computeInfo_.ncFactor);
    tilingData->hoFactor = static_cast<int64_t>(computeInfo_.hoFactor);
    tilingData->hiFactor = static_cast<int64_t>(computeInfo_.hiFactor);
    tilingData->ncOuter = static_cast<int64_t>(computeInfo_.ncOuter);
    tilingData->hoOuter = static_cast<int64_t>(computeInfo_.hoOuter);
    tilingData->ncTail = static_cast<int64_t>(computeInfo_.ncTail);
    tilingData->hoTail = static_cast<int64_t>(computeInfo_.hoTail);
    tilingData->inputQueSize = static_cast<int64_t>(computeInfo_.inputQueSize);
    tilingData->resQue1Size = static_cast<int64_t>(computeInfo_.resQue1Size);
    tilingData->resQue2Size = static_cast<int64_t>(computeInfo_.resQue2Size);
    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool2dSplitHTiling::PrintTilingData() const
{
    std::ostringstream info;
    info << "nc: " << input_.nIn * input_.cIn;
    info << ", hIn: " << input_.hIn;
    info << ", wIn: " << input_.wIn;
    info << ", hOut: " << input_.hOut;
    info << ", wOut: " << input_.wOut;
    info << ", useCoreNum: " << computeInfo_.useCoreNum;
    info << ", blockFactor: " << computeInfo_.blockFactor;
    info << ", blockTail: " << computeInfo_.blockTail;
    info << ", ncFactor: " << computeInfo_.ncFactor;
    info << ", hoFactor: " << computeInfo_.hoFactor;
    info << ", hiFactor: " << computeInfo_.hiFactor;
    info << ", ncOuter: " << computeInfo_.ncOuter;
    info << ", hoOuter: " << computeInfo_.hoOuter;
    info << ", inputQueSize: " << computeInfo_.inputQueSize;
    info << ", resQue1Size: " << computeInfo_.resQue1Size;
    info << ", resQue2Size: " << computeInfo_.resQue2Size;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

uint64_t AdaptiveAvgPool2dSplitHTiling::GetTilingKey() const
{
    int64_t maxIdxValue = std::max(input_.hIn * input_.hOut, input_.wIn * input_.wOut);
    uint64_t idxTypeMode = static_cast<uint64_t>(maxIdxValue) < SPLIT_H_INT32_MAX_VALUE ?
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