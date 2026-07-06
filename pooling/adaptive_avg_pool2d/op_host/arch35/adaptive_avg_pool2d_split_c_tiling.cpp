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
constexpr uint64_t SPLIT_C_DOUBLE = 2;
constexpr uint64_t SPLIT_C_TRANS_ADDR_LEN = 16;
constexpr uint64_t SPLIT_C_INT32_MAX_VALUE = 2147483647UL;
constexpr uint64_t SPLIT_C_SMALL_KERNEL_LIMIT = 128;
// When wIn is extremely large, SplitC's wi-chunk splitting yields many tiny chunks with
// heavy per-chunk overhead and loses to the generic BigKernel/SIMT path (benchmark max
// wIn=7526). Yield such cases to the fallback templates. Threshold gives margin over 7526.
constexpr uint64_t SPLIT_C_MAX_WIN = 10000;
// When kWMax is extremely large (wIn/wOut >> 1), each output point averages over thousands
// of input positions; the per-output accumulate loop dominates and SplitC's wi-chunk
// machinery cannot amortize its overhead. Observed: all improved cases have kWMax <= 845,
// all degraded cases have kWMax >= 1790. Threshold 1000 sits in the clean gap.
constexpr uint64_t SPLIT_C_MAX_KERNEL_W = 1000;

namespace optiling {

bool AdaptiveAvgPool2dSplitCTiling::IsCapable()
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
    computeInfo_.wInFactor = 1;  // minimum wi-chunk for IsCapable; DoOpTiling maximizes

    computeInfo_.kernelHMax = CalKernelSizeOneDimMax(input_.hIn, input_.hOut);
    computeInfo_.kernelWMax = CalKernelSizeOneDimMax(input_.wIn, input_.wOut);

    // SplitC is the W-downsampling fallback (priority 5) tried after SplitW (priority 3).
    // NC must be at least vfLen/2 for vectorization to have sufficient efficiency;
    // below that threshold, the vector utilization is too low and BigKernel/SIMT
    // handles the case more efficiently. This matches SplitW's NC threshold.
    // SplitC supports both H-downsampling and H-upsampling: the kernel dispatches
    // to AccumulateWHUpsample (wi-driven scatter) for H-upsampling cases, avoiding
    // the wo-loop idle-spinning that makes the original AccumulateW slow when
    // each wi-chunk overlaps only a few wo positions.
    bool isWBigKernel = (computeInfo_.kernelWMax >= SPLIT_C_KERNEL_W_LINE);
    bool isWDownsampling = (input_.wOut <= input_.wIn);
    bool isNcEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / SPLIT_C_DOUBLE);
    // Yield extreme-large-wIn cases to the generic path (BigKernel/SIMT), where SplitC's
    // wi-chunk overhead dominates. benchmark max wIn=7526, so this never affects targets.
    bool isWinBounded = (input_.wIn <= SPLIT_C_MAX_WIN);
    // When the kernel is small enough for SmallKernel (kH*kW < 128), SmallKernel
    // is typically more efficient. Yield to SmallKernel (priority 4) in those cases.
    // Yield hOut==1 cases: single output row means the H kernel spans the full input height,
    // SplitC's ho-loop degenerates to a single iteration with maximal hi-batch overhead;
    // BigKernel/SIMT handle single-row output more efficiently.
    bool isHOutValid = (input_.hOut > 1);
    // Yield extreme W-compression cases (kWMax > 1000) where each output point averages
    // over thousands of input columns. SplitC's wi-chunk AccumulateW inner loop becomes
    // the bottleneck; BigKernel/SIMT handle these more efficiently.
    // Clean gap: improved cases kWMax <= 845, degraded cases kWMax >= 1790.
    bool isKernelWBounded = (computeInfo_.kernelWMax <= SPLIT_C_MAX_KERNEL_W);
    bool isCapable = isWBigKernel && isWDownsampling && isNcEnough && isWinBounded &&
                     isHOutValid && isKernelWBounded && IsMeetUbSize();

    OP_LOGI(context_->GetNodeName(),
        "AdaptiveAvgPool2dSplitCTiling IsCapable: kHMax=%lu, kWMax=%lu, wIn=%lu, wOut=%lu, hIn=%lu, hOut=%lu, "
        "NC=%lu, isHOutValid=%d, isKernelWBounded=%d, result=%s",
        computeInfo_.kernelHMax, computeInfo_.kernelWMax, input_.wIn, input_.wOut, input_.hIn, input_.hOut,
        input_.nIn * input_.cIn, isHOutValid, isKernelWBounded, isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool2dSplitCTiling::CalUbSplitSize()
{
    uint64_t wInFactorAlign = Ops::Base::CeilAlign(computeInfo_.wInFactor, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t hoNum = computeInfo_.hoFactor;
    uint64_t hiNum = computeInfo_.hiFactor;
    uint64_t vlNum = computeInfo_.ncFactor;

    // inputQue: [VL, hiFactor, wInFactorAlign] in T for one wi-chunk CopyIn
    computeInfo_.inputQueSize = vlNum * hiNum * wInFactorAlign * computeInfo_.xDtypeSize;

    // resQue1: TransOut destination [VL, outTransAlign] float
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, SPLIT_C_TRANS_ADDR_LEN);
    computeInfo_.resQue1Size = outTransAlign * vlNum * sizeof(float);

    // resQue2: CopyOut cast buffer [VL, outTransAlign] (for fp16/bf16 cast, unused for fp32)
    computeInfo_.resQue2Size = outTransAlign * vlNum * sizeof(float);
}

bool AdaptiveAvgPool2dSplitCTiling::IsMeetUbSize()
{
    CalUbSplitSize();
    uint64_t dataBlock = Ops::Base::GetUbBlockSize(context_);
    uint64_t wInFactorAlign = Ops::Base::CeilAlign(computeInfo_.wInFactor, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t vlNum = computeInfo_.ncFactor;
    uint64_t hoNum = computeInfo_.hoFactor;
    uint64_t hiNum = computeInfo_.hiFactor;
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, SPLIT_C_TRANS_ADDR_LEN);

    // transBuf: transpose intermediate [hiFactor*wInFactorAlign, VL] in T (one wi-chunk)
    uint64_t transRowAlign = Ops::Base::CeilAlign(hiNum * wInFactorAlign, SPLIT_C_TRANS_ADDR_LEN);
    uint64_t transBufSize = transRowAlign * vlNum * computeInfo_.xDtypeSize;
    // sumBuf: [wOutAlign, VL] in float (reserved for UB-budget parity with kernel)
    uint64_t sumBufSize = wOutAlign * vlNum * sizeof(float);
    // outBuf: output for all Ho [outTransAlign, VL] in float
    uint64_t outBufSize = outTransAlign * vlNum * sizeof(float);
    // wStartBuf + wKerSizeBuf: W-direction kernel indices
    uint64_t wBufSize = Ops::Base::CeilAlign(input_.wOut * sizeof(int32_t), dataBlock) * SPLIT_C_DOUBLE;

    uint64_t occupySize = computeInfo_.inputQueSize + computeInfo_.resQue1Size +
                          computeInfo_.resQue2Size + transBufSize + sumBufSize + outBufSize + wBufSize;
    return occupySize <= computeInfo_.availableUbSize;
}

void AdaptiveAvgPool2dSplitCTiling::CalUbBlockFactor()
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

ge::graphStatus AdaptiveAvgPool2dSplitCTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dSplitCTiling DoOpTiling start.");

    computeInfo_.ncFactor = computeInfo_.vfLen;
    computeInfo_.hiFactor = 1;   // load one input H-row per CopyIn (W is the UB bottleneck)
    computeInfo_.hoFactor = 1;

    // Maximize wInFactor (input W-chunk width) within UB. UB is decoupled from total
    // wIn: a window straddling chunk boundaries is summed across chunks in the kernel.
    computeInfo_.wInFactor = input_.wIn;
    if (!IsMeetUbSize()) {
        uint64_t left = 1;
        uint64_t right = input_.wIn;
        uint64_t best = 1;
        while (left <= right) {
            uint64_t mid = left + (right - left) / SPLIT_C_DOUBLE;
            computeInfo_.wInFactor = mid;
            if (IsMeetUbSize()) {
                best = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        computeInfo_.wInFactor = best;
    }

    // Maximize hoFactor within the remaining UB budget (wOut is small for these cases).
    computeInfo_.hoFactor = input_.hOut;
    if (!IsMeetUbSize()) {
        uint64_t left = 1;
        uint64_t right = input_.hOut;
        uint64_t best = 1;
        while (left <= right) {
            uint64_t mid = left + (right - left) / SPLIT_C_DOUBLE;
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

    // For fp16/bf16, try half vfLen (ncFactor/2) to fit larger wInFactor/hoFactor.
    // This is especially beneficial for H-upsampling cases where hoFactor=1 causes
    // repeated CopyIn of the same Hi rows across many Ho iterations.
    if (computeInfo_.xDtypeSize == SPLIT_C_DOUBLE &&
        (computeInfo_.hoFactor <= 1 || computeInfo_.kernelHMax * computeInfo_.kernelWMax > 32)) {
        uint64_t origNcFactor = computeInfo_.ncFactor;
        uint64_t origHoFactor = computeInfo_.hoFactor;
        uint64_t origWInFactor = computeInfo_.wInFactor;
        computeInfo_.ncFactor = computeInfo_.vfLen / SPLIT_C_DOUBLE;

        // Re-maximize wInFactor with smaller ncFactor
        computeInfo_.hoFactor = 1;
        computeInfo_.wInFactor = input_.wIn;
        if (!IsMeetUbSize()) {
            uint64_t left = 1;
            uint64_t right = input_.wIn;
            uint64_t best2 = 1;
            while (left <= right) {
                uint64_t mid = left + (right - left) / SPLIT_C_DOUBLE;
                computeInfo_.wInFactor = mid;
                if (IsMeetUbSize()) {
                    best2 = mid;
                    left = mid + 1;
                } else {
                    right = mid - 1;
                }
            }
            computeInfo_.wInFactor = best2;
        }

        // Re-maximize hoFactor with smaller ncFactor
        computeInfo_.hoFactor = input_.hOut;
        if (!IsMeetUbSize()) {
            uint64_t left = 1;
            uint64_t right = input_.hOut;
            uint64_t best2 = 1;
            while (left <= right) {
                uint64_t mid = left + (right - left) / SPLIT_C_DOUBLE;
                computeInfo_.hoFactor = mid;
                if (IsMeetUbSize()) {
                    best2 = mid;
                    left = mid + 1;
                } else {
                    right = mid - 1;
                }
            }
            computeInfo_.hoFactor = best2;
        }

        // Revert if reduced ncFactor did not help process more Ho
        if (computeInfo_.hoFactor <= origHoFactor) {
            computeInfo_.ncFactor = origNcFactor;
            computeInfo_.hoFactor = origHoFactor;
            computeInfo_.wInFactor = origWInFactor;
        }
    }

    // Try to reduce hoFactor to better utilize cores.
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
        OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool2dSplitCTiling SetTilingData failed"),
        return ge::GRAPH_FAILED);
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dSplitCTiling::SetTilingData()
{
    AdaptivePool2dSplitCTilingData* tilingData = context_->GetTilingData<AdaptivePool2dSplitCTilingData>();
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
    tilingData->wInFactor = static_cast<int64_t>(computeInfo_.wInFactor);
    tilingData->ncOuter = static_cast<int64_t>(computeInfo_.ncOuter);
    tilingData->hoOuter = static_cast<int64_t>(computeInfo_.hoOuter);
    tilingData->ncTail = static_cast<int64_t>(computeInfo_.ncTail);
    tilingData->hoTail = static_cast<int64_t>(computeInfo_.hoTail);
    tilingData->inputQueSize = static_cast<int64_t>(computeInfo_.inputQueSize);
    tilingData->resQue1Size = static_cast<int64_t>(computeInfo_.resQue1Size);
    tilingData->resQue2Size = static_cast<int64_t>(computeInfo_.resQue2Size);
    return ge::GRAPH_SUCCESS;
}

void AdaptiveAvgPool2dSplitCTiling::PrintTilingData() const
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
    info << ", wInFactor: " << computeInfo_.wInFactor;
    info << ", ncOuter: " << computeInfo_.ncOuter;
    info << ", hoOuter: " << computeInfo_.hoOuter;
    info << ", inputQueSize: " << computeInfo_.inputQueSize;
    info << ", resQue1Size: " << computeInfo_.resQue1Size;
    info << ", resQue2Size: " << computeInfo_.resQue2Size;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

uint64_t AdaptiveAvgPool2dSplitCTiling::GetTilingKey() const
{
    int64_t maxIdxValue = std::max(input_.hIn * input_.hOut, input_.wIn * input_.wOut);
    uint64_t idxTypeMode = static_cast<uint64_t>(maxIdxValue) < SPLIT_C_INT32_MAX_VALUE ?
                           TPL_INT32_UINT32 : TPL_INT64_UINT64;
    uint64_t ncFactor = computeInfo_.ncFactor == Ops::Base::GetVRegSize(context_) / sizeof(float) ?
                        TPL_NC_FACTOR_64 : TPL_NC_FACTOR_128;
    return GET_TPL_TILING_KEY(TPL_SPLIT_C_KERNEL, idxTypeMode, ncFactor, TPL_BIG_KERNEL_NDDMA);
}

ge::graphStatus AdaptiveAvgPool2dSplitCTiling::PostTiling()
{
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2d, AdaptiveAvgPool2dSplitCTiling, 5);
} // namespace optiling