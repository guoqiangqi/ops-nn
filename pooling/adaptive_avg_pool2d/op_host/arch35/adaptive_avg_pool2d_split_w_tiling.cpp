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
 * \file adaptive_avg_pool2d_split_w_tiling.cpp
 * \brief
 */

#include <cstdint>
#include "adaptive_avg_pool2d_split_w_tiling.h"

constexpr uint64_t SPLIT_W_KERNEL_W_LINE = 32;
constexpr uint64_t SPLIT_W_DOUBLE = 2;
constexpr uint64_t SPLIT_W_TRANS_ADDR_LEN = 16;
constexpr uint64_t SPLIT_W_INT32_MAX_VALUE = 2147483647UL;

namespace optiling {

bool AdaptiveAvgPool2dSplitWTiling::IsCapable()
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

    // SplitW targets downsampling along W with large W kernels that SmallKernel rejects.
    // It loads whole input H-rows and reduces an arbitrarily large W window via the kernel's
    // inner accumulate loop. The H direction is handled by the kernel's hi-reuse loop, so we
    // only gate on W downsampling (wOut<=wIn) regardless of H up/down sampling. This covers
    // cases like W极大下采样 + H上采样 (e.g. 000037 kW=316, 000372 kW=117).
    bool isWBigKernel = (computeInfo_.kernelWMax >= SPLIT_W_KERNEL_W_LINE);
    bool isWDownsampling = (input_.wOut <= input_.wIn);
    bool isNcEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / SPLIT_W_DOUBLE);
    bool isCapable = isWBigKernel && isWDownsampling && isNcEnough && IsMeetUbSize();

    OP_LOGI(context_->GetNodeName(),
        "AdaptiveAvgPool2dSplitWTiling IsCapable: kHMax=%lu, kWMax=%lu, wIn=%lu, wOut=%lu, hIn=%lu, hOut=%lu, "
        "NC=%lu, result=%s",
        computeInfo_.kernelHMax, computeInfo_.kernelWMax, input_.wIn, input_.wOut, input_.hIn, input_.hOut,
        input_.nIn * input_.cIn, isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool2dSplitWTiling::CalUbSplitSize()
{
    uint64_t wInAlign = Ops::Base::CeilAlign(input_.wIn, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t hoNum = computeInfo_.hoFactor;
    uint64_t hiNum = computeInfo_.hiFactor;
    uint64_t vlNum = computeInfo_.ncFactor;

    // inputQue: [VL, hiFactor, wInAlign] in T for batched CopyIn (whole H window at once)
    computeInfo_.inputQueSize = vlNum * hiNum * wInAlign * computeInfo_.xDtypeSize;

    // resQue1: TransOut destination [VL, outTransAlign] float
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, SPLIT_W_TRANS_ADDR_LEN);
    computeInfo_.resQue1Size = outTransAlign * vlNum * sizeof(float);

    // resQue2: CopyOut cast buffer [VL, outTransAlign] (for fp16/bf16 cast, unused for fp32)
    computeInfo_.resQue2Size = outTransAlign * vlNum * sizeof(float);
}

bool AdaptiveAvgPool2dSplitWTiling::IsMeetUbSize()
{
    CalUbSplitSize();
    uint64_t dataBlock = Ops::Base::GetUbBlockSize(context_);
    uint64_t wInAlign = Ops::Base::CeilAlign(input_.wIn, computeInfo_.alignNum);
    uint64_t wOutAlign = Ops::Base::CeilAlign(input_.wOut, computeInfo_.alignNum);
    uint64_t vlNum = computeInfo_.ncFactor;
    uint64_t hoNum = computeInfo_.hoFactor;
    uint64_t hiNum = computeInfo_.hiFactor;
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, SPLIT_W_TRANS_ADDR_LEN);

    // transBuf: transpose intermediate [hiFactor*wInAlign, VL] in T (batched window)
    uint64_t transRowAlign = Ops::Base::CeilAlign(hiNum * wInAlign, SPLIT_W_TRANS_ADDR_LEN);
    uint64_t transBufSize = transRowAlign * vlNum * computeInfo_.xDtypeSize;
    // sumBuf: [wOutAlign, VL] in float (reserved for UB-budget parity with kernel)
    uint64_t sumBufSize = wOutAlign * vlNum * sizeof(float);
    // outBuf: output for all Ho [outTransAlign, VL] in float
    uint64_t outBufSize = outTransAlign * vlNum * sizeof(float);
    // wStartBuf + wKerSizeBuf: W-direction kernel indices
    uint64_t wBufSize = Ops::Base::CeilAlign(input_.wOut * sizeof(int32_t), dataBlock) * SPLIT_W_DOUBLE;

    uint64_t occupySize = computeInfo_.inputQueSize + computeInfo_.resQue1Size +
                          computeInfo_.resQue2Size + transBufSize + sumBufSize + outBufSize + wBufSize;
    return occupySize <= computeInfo_.availableUbSize;
}

void AdaptiveAvgPool2dSplitWTiling::CalUbBlockFactor()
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

ge::graphStatus AdaptiveAvgPool2dSplitWTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dSplitWTiling DoOpTiling start.");

    computeInfo_.ncFactor = computeInfo_.vfLen;

    // hiFactor: number of input H rows batch-loaded at once. Ideally = kernelHMax so a
    // whole H window loads in one CopyIn + Transpose. Shrink until the batch fits UB
    // even with the minimum hoFactor=1.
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
            uint64_t mid = left + (right - left) / SPLIT_W_DOUBLE;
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

    // For fp16/bf16 with large kernel, try half vfLen to fit more Ho.
    if (computeInfo_.xDtypeSize == SPLIT_W_DOUBLE && computeInfo_.kernelHMax * computeInfo_.kernelWMax > 32) {
        uint64_t origNcFactor = computeInfo_.ncFactor;
        uint64_t origHiFactor = computeInfo_.hiFactor;
        uint64_t origHoFactor = computeInfo_.hoFactor;
        computeInfo_.ncFactor = computeInfo_.vfLen / SPLIT_W_DOUBLE;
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
                uint64_t mid = left + (right - left) / SPLIT_W_DOUBLE;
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
        if (computeInfo_.hoFactor <= origHoFactor) {
            computeInfo_.ncFactor = origNcFactor;
            computeInfo_.hiFactor = origHiFactor;
            computeInfo_.hoFactor = origHoFactor;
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
        OP_LOGE(context_->GetNodeName(), "AdaptiveAvgPool2dSplitWTiling SetTilingData failed"),
        return ge::GRAPH_FAILED);
    PrintTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dSplitWTiling::SetTilingData()
{
    AdaptivePool2dSplitWTilingData* tilingData = context_->GetTilingData<AdaptivePool2dSplitWTilingData>();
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

void AdaptiveAvgPool2dSplitWTiling::PrintTilingData() const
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

uint64_t AdaptiveAvgPool2dSplitWTiling::GetTilingKey() const
{
    int64_t maxIdxValue = std::max(input_.hIn * input_.hOut, input_.wIn * input_.wOut);
    uint64_t idxTypeMode = static_cast<uint64_t>(maxIdxValue) < SPLIT_W_INT32_MAX_VALUE ?
                           TPL_INT32_UINT32 : TPL_INT64_UINT64;
    uint64_t ncFactor = computeInfo_.ncFactor == Ops::Base::GetVRegSize(context_) / sizeof(float) ?
                        TPL_NC_FACTOR_64 : TPL_NC_FACTOR_128;
    return GET_TPL_TILING_KEY(TPL_SPLIT_W_KERNEL, idxTypeMode, ncFactor, TPL_BIG_KERNEL_NDDMA);
}

ge::graphStatus AdaptiveAvgPool2dSplitWTiling::PostTiling()
{
    context_->SetBlockDim(computeInfo_.useCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2d, AdaptiveAvgPool2dSplitWTiling, 3);
} // namespace optiling