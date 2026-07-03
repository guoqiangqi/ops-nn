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
 * \brief UpsampleH tiling: optimized for H upsampling + W downsampling (hOut>hIn, wOut<=wIn).
 *        H upsampling means each input row is reused by many output rows; we batch-load
 *        input H rows (hiFactor) and for each row compute all Ho windows that cover it
 *        in a single vector pass, accumulating into a per-Ho accumulator in UB.
 *        This avoids the SmallKernel's totalOuter explosion (hoFactor=1, ncOuter*woOuter*hoOuter).
 */

#include <cstdint>
#include "adaptive_avg_pool2d_upsample_h_tiling.h"

constexpr uint64_t UPSAMPLE_H_WIN_THRESHOLD = 512;
constexpr uint64_t UPSAMPLE_H_DOUBLE = 2;
constexpr uint64_t UPSAMPLE_H_TRANS_ADDR_LEN = 16;
constexpr uint64_t UPSAMPLE_H_INT32_MAX_VALUE = 2147483647UL;
constexpr uint64_t UPSAMPLE_H_MAX_WOUT = 512;
constexpr uint64_t UPSAMPLE_H_SMALL_KERNEL_LIMIT = 128;

namespace optiling {

bool AdaptiveAvgPool2dUpsampleHTiling::IsCapable()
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

    // UpsampleH targets H-upsampling + W-downsampling cases where SmallKernel's hoFactor
    // is compressed to 1, causing totalOuter explosion and poor performance.
    // Only intercept cases with small hIn where this explosion is severe.
    // Threshold hIn <= 16: empirical boundary where SmallKernel's hoFactor=1 dominates.
    // Cases like bf16_NCL_000001 (hIn=31) and fp16_NCL_000056 (hIn=42) perform well in SmallKernel.
    bool isHUpsampling = (input_.hOut > input_.hIn);
    bool isWDownsampling = (input_.wOut <= input_.wIn);
    bool isWSmall = (input_.wIn <= UPSAMPLE_H_WIN_THRESHOLD);
    bool isWOutBounded = (input_.wOut <= UPSAMPLE_H_MAX_WOUT);
    bool isNcEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / UPSAMPLE_H_DOUBLE);
    // UB feasibility check must mirror DoOpTiling's ncFactor fallback: for fp16/bf16,
    // DoOpTiling may halve ncFactor (vfLen -> vfLen/2) to fit UB. IsCapable must try the
    // same fallback, otherwise a case that DoOpTiling could handle with ncFactor=vfLen/2
    // is wrongly rejected here (ncFactor=vfLen only) and sinks to SmallKernel.
    bool ubFit = IsMeetUbSize();
    if (!ubFit && computeInfo_.xDtypeSize == UPSAMPLE_H_DOUBLE) {
        computeInfo_.ncFactor = computeInfo_.vfLen / UPSAMPLE_H_DOUBLE;
        ubFit = IsMeetUbSize();
        computeInfo_.ncFactor = computeInfo_.vfLen;  // restore; DoOpTiling recomputes
    }
    bool isCapable = isHUpsampling && isWDownsampling && isWSmall && isWOutBounded &&
                     isNcEnough && ubFit;

    OP_LOGI(context_->GetNodeName(),
        "AdaptiveAvgPool2dUpsampleHTiling IsCapable: hIn=%lu, hOut=%lu, wIn=%lu, wOut=%lu, "
        "kHMax=%lu, kWMax=%lu, NC=%lu, ubSize=%lu, vfLen=%lu, result=%s",
        input_.hIn, input_.hOut, input_.wIn, input_.wOut,
        computeInfo_.kernelHMax, computeInfo_.kernelWMax,
        input_.nIn * input_.cIn, computeInfo_.availableUbSize, computeInfo_.vfLen,
        isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool2dUpsampleHTiling::CalUbSplitSize()
{
    uint64_t wInAlign = Ops::Base::CeilAlign(input_.wIn, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t hoNum = computeInfo_.hoFactor;
    uint64_t hiNum = computeInfo_.hiFactor;
    uint64_t vlNum = computeInfo_.ncFactor;

    // inputQue: [VL, hiFactor, wInAlign] in T for batched CopyIn (whole H window at once)
    computeInfo_.inputQueSize = vlNum * hiNum * wInAlign * computeInfo_.xDtypeSize;

    // resQue1: TransOut destination [VL, outTransAlign] float
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, UPSAMPLE_H_TRANS_ADDR_LEN);
    computeInfo_.resQue1Size = outTransAlign * vlNum * sizeof(float);

    // resQue2: CopyOut cast buffer [VL, outTransAlign] (for fp16/bf16 cast, unused for fp32)
    computeInfo_.resQue2Size = outTransAlign * vlNum * sizeof(float);
}

bool AdaptiveAvgPool2dUpsampleHTiling::IsMeetUbSize()
{
    CalUbSplitSize();
    uint64_t dataBlock = Ops::Base::GetUbBlockSize(context_);
    uint64_t wInAlign = Ops::Base::CeilAlign(input_.wIn, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t vlNum = computeInfo_.ncFactor;
    uint64_t hoNum = computeInfo_.hoFactor;
    uint64_t hiNum = computeInfo_.hiFactor;
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, UPSAMPLE_H_TRANS_ADDR_LEN);

    // transBuf: transpose intermediate [hiFactor*wInAlign, VL] in T (batched window)
    uint64_t transRowAlign = Ops::Base::CeilAlign(hiNum * wInAlign, UPSAMPLE_H_TRANS_ADDR_LEN);
    uint64_t transBufSize = transRowAlign * vlNum * computeInfo_.xDtypeSize;
    // sumBuf: [wOutAlign, VL] in float for accumulation per Ho
    uint64_t sumBufSize = wOutAlign * vlNum * sizeof(float);
    // outBuf: output for all Ho [outTransAlign, VL] in float
    uint64_t outBufSize = outTransAlign * vlNum * sizeof(float);
    // wStartBuf + wKerSizeBuf: W-direction kernel indices
    // Align to vfLen (int32 vector width) so CalWKernelInfo's zeroing-mask DataCopy
    // does not overflow when wOut is not a multiple of vfLen.
    uint64_t vfLenI32 = Ops::Base::GetVRegSize(context_) / sizeof(int32_t);
    uint64_t wBufSize = Ops::Base::CeilAlign(input_.wOut, vfLenI32) * sizeof(int32_t) * UPSAMPLE_H_DOUBLE;

    uint64_t occupySize = computeInfo_.inputQueSize + computeInfo_.resQue1Size +
                          computeInfo_.resQue2Size + transBufSize + sumBufSize + outBufSize + wBufSize;
    return occupySize <= computeInfo_.availableUbSize;
}

void AdaptiveAvgPool2dUpsampleHTiling::CalUbBlockFactor()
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

ge::graphStatus AdaptiveAvgPool2dUpsampleHTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dUpsampleHTiling DoOpTiling start.");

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
            uint64_t mid = left + (right - left) / UPSAMPLE_H_DOUBLE;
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

    // For fp16/bf16, try half vfLen (ncFactor/2) whenever hoFactor is stuck at 1.
    // This is critical for correctness on chips with smaller UB (e.g. 256KB):
    // tiling may see a larger UB at compile time but the runtime UB is smaller,
    // so ncFactor=vfLen buffers overflow. ncFactor=vfLen/2 halves buffer sizes
    // and typically allows hoFactor>1, improving both correctness and performance.
    bool hoFactorStuckAt1 = (computeInfo_.hoFactor <= 1);
    bool largeKernel = (computeInfo_.kernelHMax * computeInfo_.kernelWMax > 32);
    if (computeInfo_.xDtypeSize == UPSAMPLE_H_DOUBLE && (hoFactorStuckAt1 || largeKernel)) {
        uint64_t origNcFactor = computeInfo_.ncFactor;
        uint64_t origHiFactor = computeInfo_.hiFactor;
        uint64_t origHoFactor = computeInfo_.hoFactor;
        // Does the original ncFactor=vfLen config actually fit UB? computeInfo_ still holds
        // the orig factors here, so IsMeetUbSize() evaluates the orig config. On chips whose
        // runtime UB is smaller than compile-time, ncFactor=vfLen may overflow; in that case
        // we must NOT revert to it even if the reduced ncFactor gave no Ho benefit.
        bool origFits = IsMeetUbSize();
        computeInfo_.ncFactor = computeInfo_.vfLen / UPSAMPLE_H_DOUBLE;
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
                uint64_t mid = left + (right - left) / UPSAMPLE_H_DOUBLE;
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
        // Revert only if the reduced ncFactor gave no Ho benefit AND the original ncFactor=vfLen
        // config actually fits UB. If the original overflowed UB, keep the reduced ncFactor
        // (correctness), otherwise the final-config FATAL check below would fail.
        if (computeInfo_.hoFactor <= origHoFactor && origFits) {
            computeInfo_.ncFactor = origNcFactor;
            computeInfo_.hiFactor = origHiFactor;
            computeInfo_.hoFactor = origHoFactor;
        }
    }

    // Try to reduce hoFactor to better utilize cores, but only if totalOuter is small
    // enough that block overhead won't dominate. For large NC cases, keep hoFactor max.
    CalUbBlockFactor();
    while (computeInfo_.useCoreNum < input_.coreNum && computeInfo_.hoFactor > 1 &&
           computeInfo_.totalOuter <= input_.coreNum * 4) {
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
    // Verify final configuration fits UB
    if (!IsMeetUbSize()) {
        OP_LOGE(context_->GetNodeName(),
            "AdaptiveAvgPool2dUpsampleHTiling FATAL: final config exceeds UB! "
            "ncFactor=%lu, hoFactor=%lu, hiFactor=%lu, ubSize=%lu",
            computeInfo_.ncFactor, computeInfo_.hoFactor, computeInfo_.hiFactor,
            computeInfo_.availableUbSize);
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(
        SetTilingData() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool2dUpsampleHTiling SetTilingData failed"),
        return ge::GRAPH_FAILED);
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dUpsampleHTiling::SetTilingData()
{
    AdaptivePool2dUpsampleHTilingData* tilingData = context_->GetTilingData<AdaptivePool2dUpsampleHTilingData>();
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

void AdaptiveAvgPool2dUpsampleHTiling::PrintTilingData() const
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

uint64_t AdaptiveAvgPool2dUpsampleHTiling::GetTilingKey() const
{
    int64_t maxIdxValue = std::max(input_.hIn * input_.hOut, input_.wIn * input_.wOut);
    uint64_t idxTypeMode = static_cast<uint64_t>(maxIdxValue) < UPSAMPLE_H_INT32_MAX_VALUE ?
                           TPL_INT32_UINT32 : TPL_INT64_UINT64;
    uint64_t ncFactor = computeInfo_.ncFactor == Ops::Base::GetVRegSize(context_) / sizeof(float) ?
                        TPL_NC_FACTOR_64 : TPL_NC_FACTOR_128;
    return GET_TPL_TILING_KEY(TPL_UPSAMPLE_H_KERNEL, idxTypeMode, ncFactor, TPL_BIG_KERNEL_NDDMA);
}

ge::graphStatus AdaptiveAvgPool2dUpsampleHTiling::PostTiling()
{
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2d, AdaptiveAvgPool2dUpsampleHTiling, 0);
} // namespace optiling