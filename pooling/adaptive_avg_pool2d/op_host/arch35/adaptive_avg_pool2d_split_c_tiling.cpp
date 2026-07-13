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

constexpr uint64_t SPLIT_C_KERNEL_W_LINE = 1;
constexpr uint64_t SPLIT_C_KERNEL_W_MAX = 1000;
constexpr uint64_t SPLIT_C_SMALL_KERNEL_LIMIT = 128;
constexpr uint64_t SPLIT_C_MIN_NC_FOR_LOW_HIN = 200;
constexpr uint64_t SPLIT_C_LOW_HIN_THRESHOLD = 4;
constexpr uint64_t SPLIT_C_LOW_HIN_KW_THRESHOLD = 32;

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
    bool isWBigKernel = (computeInfo_.kernelWMax >= SPLIT_C_KERNEL_W_LINE);
    bool isWKernelBounded = (computeInfo_.kernelWMax < SPLIT_C_KERNEL_W_MAX);
    bool isWDownsampling = (input_.wOut <= input_.wIn);
    bool isNcEnough = (input_.nIn * input_.cIn >= computeInfo_.vfLen / TILING_DOUBLE);
    // When hIn is very small (<=4) and NC is low (<200), the per-chunk transpose cost
    // is high relative to useful work. SIMT's simpler per-element approach wins.
    uint64_t nc = input_.nIn * input_.cIn;
    bool isShapeEfficient = !(input_.hIn <= SPLIT_C_LOW_HIN_THRESHOLD && nc < SPLIT_C_MIN_NC_FOR_LOW_HIN &&
                              computeInfo_.kernelWMax < SPLIT_C_LOW_HIN_KW_THRESHOLD);
    bool isCapable = isWBigKernel && isWKernelBounded && isWDownsampling && isNcEnough && isShapeEfficient &&
                     IsMeetUbSize();

    OP_LOGI(context_->GetNodeName(),
            "AdaptiveAvgPool2dSplitCTiling IsCapable: kHMax=%lu, kWMax=%lu, wIn=%lu, wOut=%lu, hIn=%lu, hOut=%lu, "
            "NC=%lu, isShapeEfficient=%s, isWKernelBounded=%s, result=%s",
            computeInfo_.kernelHMax, computeInfo_.kernelWMax, input_.wIn, input_.wOut, input_.hIn, input_.hOut, nc,
            isShapeEfficient ? "true" : "false", isWKernelBounded ? "true" : "false", isCapable ? "true" : "false");
    return isCapable;
}

void AdaptiveAvgPool2dSplitCTiling::CalUbSplitSize() { CalCommonUbSplitSize(computeInfo_, computeInfo_.wInFactor); }

bool AdaptiveAvgPool2dSplitCTiling::IsMeetUbSize()
{
    CalUbSplitSize();
    return CalCommonUbOccupy(computeInfo_, computeInfo_.wInFactor) <= computeInfo_.availableUbSize;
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

    if (computeInfo_.hoFactor <= 1 || computeInfo_.kernelHMax * computeInfo_.kernelWMax > 32) {
        TryHalfNcFactorSplitC(computeInfo_, meetUb);
    }

    // Try larger hiFactor to batch multiple input rows per DMA, reducing startup overhead.
    // With hiFactor=1 (default), each row triggers a separate DMA+transpose. For cases
    // with large kernelHMax and small wIn, this makes DMA startup the bottleneck.
    // Batching rows (hiFactor>1) amortizes the fixed cost across more useful work.
    // For fp16/bf16, also try ncFactor=vfLen/2 which may allow larger hiFactor and more cores.
    auto estimateDmaPerCore = [this](const SplitCComputeInfo& ci) -> uint64_t {
        uint64_t nc = input_.nIn * input_.cIn;
        uint64_t ncOuter = Ops::Base::CeilDiv(nc, ci.ncFactor);
        uint64_t hoOuter = Ops::Base::CeilDiv(input_.hOut, ci.hoFactor);
        uint64_t totalOuter = ncOuter * hoOuter;
        uint64_t blocksPerCore = Ops::Base::CeilDiv(totalOuter, input_.coreNum);
        uint64_t chunks = Ops::Base::CeilDiv(input_.wIn, ci.wInFactor);
        uint64_t hiRange = ci.hoFactor * ci.kernelHMax;
        uint64_t hiBatches = Ops::Base::CeilDiv(hiRange, ci.hiFactor);
        return blocksPerCore * chunks * hiBatches;
    };

    if (computeInfo_.kernelHMax > 1) {
        uint64_t bestNcF = computeInfo_.ncFactor;
        uint64_t bestHiF = computeInfo_.hiFactor;
        uint64_t bestHoF = computeInfo_.hoFactor;
        uint64_t bestWiF = computeInfo_.wInFactor;
        uint64_t bestDma = estimateDmaPerCore(computeInfo_);

        auto searchHiFactor = [&](uint64_t ncFactor) {
            computeInfo_.ncFactor = ncFactor;
            computeInfo_.hiFactor = computeInfo_.kernelHMax;
            computeInfo_.wInFactor = 1;
            computeInfo_.hoFactor = 1;

            while (computeInfo_.hiFactor > 1 && !meetUb()) {
                computeInfo_.hiFactor--;
            }
            if (computeInfo_.hiFactor <= 1) {
                return;
            }
            BinarySearchMaxWInFactor(computeInfo_, input_.wIn, meetUb);
            BinarySearchMaxHoFactor(computeInfo_, input_.hOut, meetUb);

            uint64_t dma = estimateDmaPerCore(computeInfo_);
            if (dma < bestDma) {
                bestDma = dma;
                bestNcF = computeInfo_.ncFactor;
                bestHiF = computeInfo_.hiFactor;
                bestHoF = computeInfo_.hoFactor;
                bestWiF = computeInfo_.wInFactor;
            }
        };

        searchHiFactor(computeInfo_.ncFactor);
        if (computeInfo_.xDtypeSize == TILING_DOUBLE) {
            searchHiFactor(computeInfo_.vfLen / TILING_DOUBLE);
        }

        if (bestHiF > 1) {
            OP_LOGI(context_->GetNodeName(),
                    "SplitC hiFactor opt: ncF %lu->%lu, hi %lu->%lu, wIn %lu->%lu, ho %lu->%lu, dma %lu",
                    computeInfo_.ncFactor, bestNcF, computeInfo_.hiFactor, bestHiF, computeInfo_.wInFactor, bestWiF,
                    computeInfo_.hoFactor, bestHoF, bestDma);
        }

        computeInfo_.ncFactor = bestNcF;
        computeInfo_.hiFactor = bestHiF;
        computeInfo_.hoFactor = bestHoF;
        computeInfo_.wInFactor = bestWiF;
    }

    OptimizeHoFactorForCores(computeInfo_);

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
