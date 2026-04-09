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
 * \file max_pool_grad_nhwc_scatter_tiling_common.cpp
 * \brief
 */

#include "max_pool_grad_tiling.h"

namespace optiling {
using MaxPoolGradNHWCNameSpace::MaxPoolGradNHWCSmallKernelTilingData;
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESERVED_SIZE = 5120;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t DOUBLE = 2;
static constexpr int64_t CACHE_LINE_SIZE = 128;

void MaxPoolGradNHWCScatterCommonTiling::InitializationVars(
    gert::TilingContext* context, int64_t ubSize, int64_t coreNum)
{
    baseData.vRegSize = Ops::Base::GetVRegSize(context);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context);
    baseData.inputBytes = inputData->inputDtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE;
    baseData.indexBytes = inputData->isInt32Meet ? INT64_SIZE : INT32_SIZE;
    baseData.availableUb = ubSize - UB_RESERVED_SIZE;
    baseData.totalCoreNum = coreNum;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;

    int64_t oneBlockNumT1 = baseData.ubBlockSize / baseData.inputBytes;
    int64_t oneBlockNumT2 = baseData.ubBlockSize / baseData.indexBytes;

    baseData.maxDataNumInOneBlock = std::max(oneBlockNumT1, oneBlockNumT2);
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * oneBlockNumT2;
    baseData.moveDataNumCacheLineT2 = CACHE_LINE_SIZE / baseData.indexBytes;
    baseData.inputNSize = inputData->nX;

    baseData.isPad = 0;
    if (inputData->hPad != 0 || inputData->wPad != 0) {
        baseData.isPad = 1;
    }

    baseData.hProBatchSize = 1;
    if (inputData->hKernel > inputData->hStride) {
        baseData.hProBatchSize = Ops::Base::CeilDiv(inputData->hKernel, inputData->hStride);
    }

    baseData.wProBatchSize = 1;
    if (inputData->wKernel > inputData->wStride) {
        baseData.wProBatchSize = Ops::Base::CeilDiv(inputData->wKernel, inputData->wStride);
    }

    baseData.isOverlap = 0;
    if (baseData.wProBatchSize != 1 || baseData.hProBatchSize != 1) {
        baseData.isOverlap = 1;
    }
}

void MaxPoolGradNHWCScatterCommonTiling::DoBufferCalculate()
{
    int64_t cOutputAligned = Ops::Base::CeilAlign(splitData.cOutputInner, baseData.maxDataNumInOneBlock);

    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - 1, inputData->hStride);
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - 1, inputData->wStride);
    int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock);
    int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);
    int64_t wInputAligned = Ops::Base::CeilAlign(
        splitData.wOutputInner + ((inputData->wKernel - KERNEL_OFFSET) * inputData->wDilation) * DOUBLE,
        baseData.maxDataNumInOneBlock);

    int64_t ncPlaneAligned = cOutputAligned * splitData.highAxisInner;

    splitData.inputBufferSize =
        ncPlaneAligned *
        (splitData.hOutputInner + ((inputData->hKernel - KERNEL_OFFSET) * inputData->hDilation) * DOUBLE) *
        wInputAligned * baseData.inputBytes;
    splitData.gradBufferSize = ncPlaneAligned * hInputInner * wInputInnerAligned * baseData.inputBytes;
    splitData.argmaxBufferSize =
        ncPlaneAligned * hInputInner * wInputInner * (inputData->isInt32Meet ? INT64_SIZE : INT32_SIZE);
    splitData.outputBufferSize = ncPlaneAligned * splitData.hOutputInner * wOutputInnerAligned * FLOAT32_SIZE;

    int64_t tmpTotalBufferSize =
        splitData.inputBufferSize + splitData.outputBufferSize + splitData.gradBufferSize + splitData.argmaxBufferSize;
    splitData.totalBufferSize = tmpTotalBufferSize * DOUBLE_BUFFER;
    if (baseData.isPad == 1) {
        splitData.totalBufferSize += splitData.inputBufferSize;
    }
}

bool MaxPoolGradNHWCScatterCommonTiling::IsMeetTargetCoreNum() const
{
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNSize, splitData.highAxisInner);
    int64_t tmpCOutputOuter = Ops::Base::CeilDiv(inputData->cX, splitData.cOutputInner);

    return tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter * tmpCOutputOuter >=
           baseData.coreUsedForBestPerformance;
}

bool MaxPoolGradNHWCScatterCommonTiling::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool MaxPoolGradNHWCScatterCommonTiling::TrySplitN()
{
    splitData.wOutputInner = inputData->wX;
    splitData.hOutputInner = inputData->hX;
    splitData.cOutputInner = inputData->cX;
    splitData.highAxisInner = Ops::Base::CeilDiv(baseData.inputNSize, baseData.coreUsedForBestPerformance);
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }

    splitData.highAxisInner = 1;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = baseData.inputNSize;
        int64_t bestSplit = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.highAxisInner = mid;
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        splitData.highAxisInner = bestSplit;
        return true;
    }
    return false;
}

bool MaxPoolGradNHWCScatterCommonTiling::TrySplitAlignH()
{
    splitData.highAxisInner = 1;
    splitData.wOutputInner = inputData->wX;
    splitData.cOutputInner = inputData->cX;

    splitData.hOutputInner = inputData->hStride;
    int64_t halfInput = inputData->hX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(halfInput, inputData->hStride);
        int64_t bestSplit = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.hOutputInner = mid * inputData->hStride;
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        splitData.hOutputInner = bestSplit * inputData->hStride;
        return true;
    }
    return false;
}

bool MaxPoolGradNHWCScatterCommonTiling::TrySplitAlignW()
{
    splitData.highAxisInner = 1;
    splitData.hOutputInner = inputData->hStride;
    splitData.cOutputInner = inputData->cX;
    splitData.wOutputInner = inputData->wStride;
    int64_t halfInput = inputData->wX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(halfInput, inputData->wStride);
        int64_t bestSplit = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.wOutputInner = mid * inputData->wStride;
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        splitData.wOutputInner = bestSplit * inputData->wStride;
        return true;
    }
    return false;
}

bool MaxPoolGradNHWCScatterCommonTiling::TrySplitAlignC()
{
    splitData.highAxisInner = 1;
    splitData.hOutputInner = inputData->hStride;
    splitData.wOutputInner = inputData->wStride;

    int64_t tmpCAligned =
        inputData->cX < baseData.moveDataNumCacheLineT2 ? inputData->cX : baseData.moveDataNumCacheLineT2;
    splitData.cOutputInner = tmpCAligned;

    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = Ops::Base::CeilDiv(inputData->cX / 2, baseData.moveDataNumCacheLineT2);
        int64_t bestSplit = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
            splitData.cOutputInner = mid * baseData.moveDataNumCacheLineT2;
            if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }
        splitData.cOutputInner = bestSplit * baseData.moveDataNumCacheLineT2;
        return true;
    }
    return false;
}

void MaxPoolGradNHWCScatterCommonTiling::SplitUnalignHWC()
{
    splitData.highAxisInner = 1;
    if (baseData.isPad == 0 && baseData.isOverlap == 0) {
        splitData.hOutputInner = inputData->hStride;
        splitData.wOutputInner = inputData->wStride;
        int64_t tmpCAligned =
            inputData->cX < baseData.moveDataNumCacheLineT2 ? inputData->cX : baseData.moveDataNumCacheLineT2;
        splitData.cOutputInner = tmpCAligned;
    } else {
        splitData.hOutputInner = inputData->hX;
        splitData.wOutputInner = inputData->wX;
        splitData.cOutputInner = inputData->cX;
    }

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);

    while (splitData.hOutputInner != 1 || splitData.wOutputInner > baseData.proDataNumInOneBeatT2) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentHW();
        } else {
            return;
        }
    }

    splitData.wOutputInner = std::min(inputData->wX, baseData.proDataNumInOneBeatT2);

    // H/W at minimum, try splitting C if still doesn't fit
    if (IsMeetUBSize()) {
        return;
    }
    if (inputData->cX <= baseData.proDataNumInOneBeatT2) {
        return;
    }
    splitData.cOutputInner = baseData.proDataNumInOneBeatT2;
    if (IsMeetUBSize()) {
        return;
    }
    // Binary search for C split
    int64_t left = 1;
    int64_t right = Ops::Base::CeilDiv(inputData->cX / 2, baseData.proDataNumInOneBeatT2);
    int64_t bestSplit = 1;
    while (left <= right) {
        int64_t mid = left + (right - left) / 2;
        splitData.cOutputInner = mid * baseData.proDataNumInOneBeatT2;
        if (IsMeetUBSize()) {
            bestSplit = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    splitData.cOutputInner = bestSplit * baseData.proDataNumInOneBeatT2;
}

void MaxPoolGradNHWCScatterCommonTiling::DynamicAdjustmentHW()
{
    if (splitData.hOutputInner != 1) {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputOuter);
        return;
    }
    splitData.wOutputOuter++;
    splitData.wOutputInner = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputOuter);
}

void MaxPoolGradNHWCScatterCommonTiling::SearchBestTiling()
{
    splitData.isCheckRange = 0;
    if (TrySplitN()) {
        return;
    }
    if (baseData.isPad == 0 && baseData.isOverlap == 0) {
        if (TrySplitAlignH()) {
            return;
        }
        if (TrySplitAlignW()) {
            return;
        }
        if (TrySplitAlignC()) {
            return;
        }
    }
    splitData.isCheckRange = 1;
    SplitUnalignHWC();
}

void MaxPoolGradNHWCScatterCommonTiling::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    int64_t tempWOutputTail = inputData->wX % splitData.wOutputInner;
    splitData.wOutputTail = tempWOutputTail == 0 ? splitData.wOutputInner : tempWOutputTail;

    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    int64_t tempHOutputTail = inputData->hX % splitData.hOutputInner;
    splitData.hOutputTail = tempHOutputTail == 0 ? splitData.hOutputInner : tempHOutputTail;

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNSize, splitData.highAxisInner);
    int64_t tempHighAxisTail = baseData.inputNSize % splitData.highAxisInner;
    splitData.highAxisTail = tempHighAxisTail == 0 ? splitData.highAxisInner : tempHighAxisTail;

    splitData.cOutputOuter = Ops::Base::CeilDiv(inputData->cX, splitData.cOutputInner);
    int64_t tempCOutputTail = inputData->cX % splitData.cOutputInner;
    splitData.cOutputTail = tempCOutputTail == 0 ? splitData.cOutputInner : tempCOutputTail;
}

void MaxPoolGradNHWCScatterCommonTiling::DoBlockTiling()
{
    splitData.totalBaseBlockNum =
        splitData.highAxisOuter * splitData.cOutputOuter * splitData.hOutputOuter * splitData.wOutputOuter;
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

// PLACEHOLDER_PRINT_AND_SET

void MaxPoolGradNHWCScatterCommonTiling::PrintBaseData() const
{
    std::ostringstream info;
    info << "baseData.vRegSize: " << baseData.vRegSize << ", ubBlockSize: " << baseData.ubBlockSize
         << ", inputBytes: " << baseData.inputBytes << ", indexBytes: " << baseData.indexBytes
         << ", availableUb: " << baseData.availableUb << ", totalCoreNum: " << baseData.totalCoreNum
         << ", isPad: " << baseData.isPad << ", isOverlap: " << baseData.isOverlap
         << ", moveDataNumCacheLineT2: " << baseData.moveDataNumCacheLineT2;
    OP_LOGI("MaxPoolGradNHWCScatter", "%s", info.str().c_str());
}

void MaxPoolGradNHWCScatterCommonTiling::PrintSplitData() const
{
    std::ostringstream info;
    info << "isCheckRange: " << splitData.isCheckRange << ", N[" << splitData.highAxisInner << "/"
         << splitData.highAxisTail << "/" << splitData.highAxisOuter << "]"
         << ", C[" << splitData.cOutputInner << "/" << splitData.cOutputTail << "/" << splitData.cOutputOuter << "]"
         << ", H[" << splitData.hOutputInner << "/" << splitData.hOutputTail << "/" << splitData.hOutputOuter << "]"
         << ", W[" << splitData.wOutputInner << "/" << splitData.wOutputTail << "/" << splitData.wOutputOuter << "]"
         << ", cores: " << splitData.usedCoreNum << ", blocks: " << splitData.totalBaseBlockNum
         << ", buffers[in:" << splitData.inputBufferSize << " out:" << splitData.outputBufferSize
         << " grad:" << splitData.gradBufferSize << " argmax:" << splitData.argmaxBufferSize
         << " total:" << splitData.totalBufferSize << "]";
    OP_LOGI("MaxPoolGradNHWCScatter", "%s", info.str().c_str());
}

void MaxPoolGradNHWCScatterCommonTiling::SetTilingData(gert::TilingContext* context)
{
    MaxPoolGradNHWCSmallKernelTilingData* tilingData = context->GetTilingData<MaxPoolGradNHWCSmallKernelTilingData>();

    auto& common = tilingData->common;
    common.hArgmax = inputData->hGrad;
    common.wArgmax = inputData->wGrad;
    common.cOutput = inputData->cX;
    common.hOutput = inputData->hX;
    common.wOutput = inputData->wX;
    common.hKernel = inputData->hKernel;
    common.wKernel = inputData->wKernel;
    common.hStride = inputData->hStride;
    common.wStride = inputData->wStride;
    common.padH = inputData->hPad;
    common.padW = inputData->wPad;

    common.nOutputInner = splitData.highAxisInner;
    common.nOutputTail = splitData.highAxisTail;
    common.nOutputOuter = splitData.highAxisOuter;
    common.hOutputInner = splitData.hOutputInner;
    common.hOutputTail = splitData.hOutputTail;
    common.hOutputOuter = splitData.hOutputOuter;
    common.wOutputInner = splitData.wOutputInner;
    common.wOutputTail = splitData.wOutputTail;
    common.wOutputOuter = splitData.wOutputOuter;
    common.cOutputInner = splitData.cOutputInner;
    common.cOutputTail = splitData.cOutputTail;
    common.cOutputOuter = splitData.cOutputOuter;

    common.normalCoreProcessNum = splitData.normalCoreProcessNum;
    common.tailCoreProcessNum = splitData.tailCoreProcessNum;
    common.usedCoreNum = splitData.usedCoreNum;

    common.outputBufferSize = splitData.outputBufferSize;
    common.gradBufferSize = splitData.gradBufferSize;
    common.argmaxBufferSize = splitData.argmaxBufferSize;

    common.hProBatchSize = baseData.hProBatchSize;
    common.wProBatchSize = baseData.wProBatchSize;

    tilingData->hInput = inputData->hX;
    tilingData->wInput = inputData->wX;
    tilingData->cInput = inputData->cX;
    tilingData->inputBufferSize = splitData.inputBufferSize;
    tilingData->isPad = baseData.isPad;
}

ge::graphStatus MaxPoolGradNHWCScatterCommonTiling::DoOpTiling(gert::TilingContext* context)
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData(context);
    PrintBaseData();
    PrintSplitData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNHWCScatterCommonTiling::PostTiling(gert::TilingContext* context, uint64_t key)
{
    MaxPoolGradNHWCSmallKernelTilingData* tilingData = context->GetTilingData<MaxPoolGradNHWCSmallKernelTilingData>();
    context->SetTilingKey(key);
    context->SetBlockDim(tilingData->common.usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

MaxPoolGradNHWCScatterSplitInfo& MaxPoolGradNHWCScatterCommonTiling::GetSplitData()
{
    return splitData;
}

MaxPoolGradNHWCScatterBaseInfo& MaxPoolGradNHWCScatterCommonTiling::GetBaseData()
{
    return baseData;
}

} // namespace optiling