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
constexpr uint64_t SPLIT_C_SMALL_KERNEL_LIMIT = 128;
constexpr uint64_t SPLIT_C_MIN_NC_FOR_LOW_HIN = 200;
constexpr uint64_t SPLIT_C_LOW_HIN_THRESHOLD = 4;

namespace optiling {

bool AdaptiveAvgPool2dSplitCTiling::IsCapable()
{
    if (!InitComputeBase(computeInfo_)) {
        return false;
    }
    computeInfo_.wInFactor = 1;  // minimum wi-chunk for IsCapable; DoOpTiling maximizes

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
    bool isNcEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / TILING_DOUBLE);
    // When the kernel is small enough for SmallKernel (kH*kW < 128), SmallKernel
    // is typically more efficient. Yield to SmallKernel (priority 4) in those cases.
    // Degenerate single-row output: SplitC's transpose/accumulate overhead dominates,
    // SIMT handles this more efficiently with direct scalar computation.
    bool isHOutValid = (input_.hOut > 1);
    // When hIn is very small (<=4) and NC is low (<200), the per-chunk transpose cost
    // is high relative to useful work. SIMT's simpler per-element approach wins.
    uint64_t nc = input_.nIn * input_.cIn;
    bool isShapeEfficient = !(input_.hIn <= SPLIT_C_LOW_HIN_THRESHOLD && nc < SPLIT_C_MIN_NC_FOR_LOW_HIN);
    bool isCapable = isWBigKernel && isWDownsampling && isNcEnough && isHOutValid && isShapeEfficient &&
                     IsMeetUbSize();

    OP_LOGI(context_->GetNodeName(),
        "AdaptiveAvgPool2dSplitCTiling IsCapable: kHMax=%lu, kWMax=%lu, wIn=%lu, wOut=%lu, hIn=%lu, hOut=%lu, "
        "NC=%lu, isHOutValid=%s, isShapeEfficient=%s, result=%s",
        computeInfo_.kernelHMax, computeInfo_.kernelWMax, input_.wIn, input_.wOut, input_.hIn, input_.hOut,
        nc, isHOutValid ? "true" : "false", isShapeEfficient ? "true" : "false",
        isCapable ? "true" : "false");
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
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, TILING_TRANS_ADDR_LEN);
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
    uint64_t outTransAlign = Ops::Base::CeilAlign(hoNum * wOutAlign, TILING_TRANS_ADDR_LEN);

    // transBuf: transpose intermediate [hiFactor*wInFactorAlign, VL] in T (one wi-chunk)
    uint64_t transRowAlign = Ops::Base::CeilAlign(hiNum * wInFactorAlign, TILING_TRANS_ADDR_LEN);
    uint64_t transBufSize = transRowAlign * vlNum * computeInfo_.xDtypeSize;
    // sumBuf: [wOutAlign, VL] in float (reserved for UB-budget parity with kernel)
    uint64_t sumBufSize = wOutAlign * vlNum * sizeof(float);
    // outBuf: output for all Ho [outTransAlign, VL] in float
    uint64_t outBufSize = outTransAlign * vlNum * sizeof(float);
    // wStartBuf + wKerSizeBuf: W-direction kernel indices
    uint64_t wBufSize = Ops::Base::CeilAlign(input_.wOut * sizeof(int32_t), dataBlock) * TILING_DOUBLE;

    uint64_t occupySize = computeInfo_.inputQueSize + computeInfo_.resQue1Size +
                          computeInfo_.resQue2Size + transBufSize + sumBufSize + outBufSize + wBufSize;
    return occupySize <= computeInfo_.availableUbSize;
}

ge::graphStatus AdaptiveAvgPool2dSplitCTiling::DoOpTiling()
{
    OP_LOGI(context_->GetNodeName(), "AdaptiveAvgPool2dSplitCTiling DoOpTiling start.");

    auto meetUb = [this]() { return IsMeetUbSize(); };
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
            uint64_t mid = left + (right - left) / TILING_DOUBLE;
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
    BinarySearchMaxHoFactor(computeInfo_, input_.hOut, meetUb);

    // For fp16/bf16, try half vfLen (ncFactor/2) to fit larger wInFactor/hoFactor.
    // This is especially beneficial for H-upsampling cases where hoFactor=1 causes
    // repeated CopyIn of the same Hi rows across many Ho iterations.
    if (computeInfo_.xDtypeSize == TILING_DOUBLE &&
        (computeInfo_.hoFactor <= 1 || computeInfo_.kernelHMax * computeInfo_.kernelWMax > 32)) {
        uint64_t origNcFactor = computeInfo_.ncFactor;
        uint64_t origHoFactor = computeInfo_.hoFactor;
        uint64_t origWInFactor = computeInfo_.wInFactor;
        computeInfo_.ncFactor = computeInfo_.vfLen / TILING_DOUBLE;

        // Re-maximize wInFactor with smaller ncFactor
        computeInfo_.hoFactor = 1;
        computeInfo_.wInFactor = input_.wIn;
        if (!IsMeetUbSize()) {
            uint64_t left = 1;
            uint64_t right = input_.wIn;
            uint64_t best2 = 1;
            while (left <= right) {
                uint64_t mid = left + (right - left) / TILING_DOUBLE;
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
        BinarySearchMaxHoFactor(computeInfo_, input_.hOut, meetUb);

        // Revert if reduced ncFactor did not help process more Ho
        if (computeInfo_.hoFactor <= origHoFactor) {
            computeInfo_.ncFactor = origNcFactor;
            computeInfo_.hoFactor = origHoFactor;
            computeInfo_.wInFactor = origWInFactor;
        }
    }

    // Try to reduce hoFactor to better utilize cores.
    OptimizeHoFactorForCores(computeInfo_);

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
    int64_t maxIdxValue = std::max(input_.hIn * input_.hOut, input_.wIn * input_.wOut);
    uint64_t idxTypeMode = static_cast<uint64_t>(maxIdxValue) < TILING_INT32_MAX_VALUE ?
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