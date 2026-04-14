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
 * \file max_pool_grad_nhwc_tiling.cpp
 * \brief NHWC format MaxPoolGrad tiling
 */
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool_grad_tiling.h"

using namespace PoolGradNameSpace;

namespace optiling {

using PoolGradNameSpace::MaxPoolGradNHWCSmallKernelTilingData;
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESERVED_SIZE = 5120;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t DOUBLE = 2;
static constexpr int64_t CACHE_LINE_SIZE = 128;
static constexpr int64_t KSIZE_THRESHOLD = 4096;
static constexpr int64_t HELP_BUFFER_SIZE = 1024;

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
    int64_t indexBytes = inputData->isInt32Meet ? INT64_SIZE : INT32_SIZE;

    // --- hArgmaxMax / wArgmaxMax: max argmax range across all output blocks ---
    int64_t hArgmaxMax = 0;
    int64_t wArgmaxMax = 0;
    int64_t hOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    int64_t wOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    int64_t hKernelSpan = (inputData->hKernel - 1) * inputData->hDilation + 1;
    int64_t wKernelSpan = (inputData->wKernel - 1) * inputData->wDilation + 1;

    for (int64_t hi = 0; hi < hOutputOuter; hi++) {
        int64_t hStart = hi * splitData.hOutputInner;
        int64_t hActual = (hi == hOutputOuter - 1) ? (inputData->hX - hStart) : splitData.hOutputInner;
        int64_t hEnd = hStart + hActual - 1;
        int64_t hArgStart = (hStart + inputData->hPad < hKernelSpan) ? 0 :
            (hStart + inputData->hPad - hKernelSpan) / inputData->hStride + 1;
        int64_t hArgEnd = (hEnd + inputData->hPad) / inputData->hStride + 1;
        if (hArgEnd > inputData->hGrad) hArgEnd = inputData->hGrad;
        int64_t hArgRange = hArgEnd - hArgStart;
        if (hArgRange > hArgmaxMax) hArgmaxMax = hArgRange;
    }
    for (int64_t wi = 0; wi < wOutputOuter; wi++) {
        int64_t wStart = wi * splitData.wOutputInner;
        int64_t wActual = (wi == wOutputOuter - 1) ? (inputData->wX - wStart) : splitData.wOutputInner;
        int64_t wEnd = wStart + wActual - 1;
        int64_t wArgStart = (wStart + inputData->wPad < wKernelSpan) ? 0 :
            (wStart + inputData->wPad - wKernelSpan) / inputData->wStride + 1;
        int64_t wArgEnd = (wEnd + inputData->wPad) / inputData->wStride + 1;
        if (wArgEnd > inputData->wGrad) wArgEnd = inputData->wGrad;
        int64_t wArgRange = wArgEnd - wArgStart;
        if (wArgRange > wArgmaxMax) wArgmaxMax = wArgRange;
    }

    // --- inputBufferSize: match kernel Init() logic ---
    // hInputRange / wInputRange: input spatial range needed for forward
    int64_t hInputRange = 0;
    int64_t wInputRange = 0;
    if (hArgmaxMax > 0 && wArgmaxMax > 0) {
        hInputRange = (hArgmaxMax - 1) * inputData->hStride + inputData->hKernel;
        wInputRange = (wArgmaxMax - 1) * inputData->wStride + inputData->wKernel;
        if (hInputRange > inputData->hX) hInputRange = inputData->hX;
        if (wInputRange > inputData->wX) wInputRange = inputData->wX;
    }

    int64_t bigKernelBufSize = inputData->hKernel * inputData->wKernel * cOutputAligned * baseData.inputBytes;
    int64_t smallKernelBufSize =
        splitData.highAxisInner * hInputRange * wInputRange * cOutputAligned * baseData.inputBytes;
    splitData.inputBufferSize = std::max(bigKernelBufSize, smallKernelBufSize);

    // --- gradBufferSize: nOutputInner * hArgmaxMax * wArgmaxMax * cOutputAligned * inputBytes ---
    splitData.gradBufferSize =
        splitData.highAxisInner * hArgmaxMax * wArgmaxMax * cOutputAligned * baseData.inputBytes;

    // --- argmaxBufferSize (single buffer): same layout as grad but with indexBytes ---
    splitData.argmaxBufferSize =
        splitData.highAxisInner * hArgmaxMax * wArgmaxMax * cOutputAligned * indexBytes;

    // --- outputBufferSize: nOutputInner * hOutputInner * wOutputInner * cOutputAligned * FLOAT32_SIZE ---
    splitData.outputBufferSize =
        splitData.highAxisInner * splitData.hOutputInner * splitData.wOutputInner * cOutputAligned * FLOAT32_SIZE;

    // --- mergeBufSize: CeilAlign(cOutputAligned * inputBytes, vRegSize) + CeilAlign(cOutputAligned * indexBytes, vRegSize) ---
    int64_t vRegSize = baseData.vRegSize;
    int64_t mergeMaxBytes = Ops::Base::CeilAlign(cOutputAligned * baseData.inputBytes, vRegSize);
    int64_t mergeIndexBytes = Ops::Base::CeilAlign(cOutputAligned * indexBytes, vRegSize);
    int64_t mergeBufSize = mergeMaxBytes + mergeIndexBytes;

    // --- totalBufferSize: match kernel InitBuffer calls ---
    // inputQue_:   double buffer
    // mergeBuf_:   single buffer
    // outputQue_:  double buffer
    // gradQue_:    double buffer
    // argmaxBuf_:  single buffer
    // helpBuf_:    single buffer (1024 bytes)
    splitData.totalBufferSize =
        splitData.inputBufferSize * DOUBLE_BUFFER +
        mergeBufSize +
        splitData.outputBufferSize * DOUBLE_BUFFER +
        splitData.gradBufferSize * DOUBLE_BUFFER +
        splitData.argmaxBufferSize +
        HELP_BUFFER_SIZE;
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
        // When padding exists, IS_CHECK_RANGE is reused as IS_PAD in the kernel template.
        // Must set isCheckRange=1 so that Forward does pad correction and Backward does range check.
        if (baseData.isPad == 1) {
            splitData.isCheckRange = 1;
        }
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

bool MaxPoolGradNHWCTiling::IsCapable()
{
    if (inputData.inputFormat != ge::Format::FORMAT_NHWC) {
        OP_LOGI("IsCapable", "inputFormat error, expected NHWC");
        return false;
    }
    if (inputData.hDilation != 1 || inputData.wDilation != 1) {
        OP_LOGI("IsCapable", "hDilation:%ld, wDilation:%ld", inputData.hDilation, inputData.wDilation);
        return false;
    }

    base->InitializationVars(context_, ubSize_, coreNum_);

    bool ksizeCheck = true;
    if (base->GetBaseData().hProBatchSize == 1 && base->GetBaseData().wProBatchSize == 1) {
        ksizeCheck = inputData.hKernel * inputData.wKernel < KSIZE_THRESHOLD;
    }
    // Minimum UB check: highAxisInner=1, hOutputInner=1, wOutputInner=min(wX, proDataNumInOneBeatT2)
    base->GetSplitData().highAxisInner = 1;
    base->GetSplitData().hOutputInner = 1;
    base->GetSplitData().wOutputInner = std::min(inputData.wX, base->GetBaseData().proDataNumInOneBeatT2);
    base->GetSplitData().cOutputInner = inputData.cX;
    base->DoBufferCalculate();
    OP_LOGI(
        "IsCapable", "ksizeCheck:%d, totalBufferSize:%ld, availableUb:%ld", ksizeCheck,
        base->GetSplitData().totalBufferSize, base->GetBaseData().availableUb);
    return ksizeCheck && base->GetSplitData().totalBufferSize <= base->GetBaseData().availableUb;
}

uint64_t MaxPoolGradNHWCTiling::GetTilingKey() const
{
    int64_t outDataCount = inputData.cX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 1;
    uint32_t isSimt = 0;
    uint32_t isBiggerThanInt32 = IsGreaterThanInt32MaxNHWC(inputData);
    int64_t concurrentCount = base->GetBaseData().vRegSize / base->GetBaseData().inputBytes;
    uint32_t isBigKernel = DOUBLE * inputData.cX > concurrentCount ? 1 : 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, base->GetSplitData().isCheckRange, isBiggerThanInt32, isBigKernel);
}

ge::graphStatus MaxPoolGradNHWCTiling::DoOpTiling()
{
    return base->DoOpTiling(context_);
}

ge::graphStatus MaxPoolGradNHWCTiling::PostTiling()
{
    return base->PostTiling(context_, GetTilingKey());
}

ge::graphStatus MaxPoolGradNHWCTiling::GetShapeAttrsInfo()
{
    auto ret = MaxPoolGradTilingBase::GetShapeAttrsInfo();
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    if (inputData.inputFormat != ge::Format::FORMAT_NHWC) {
        OP_LOGI("GetShapeAttrsInfo", "inputFormat error, expected NHWC");
        return ge::GRAPH_PARAM_INVALID;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNHWCTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const MaxPoolGradWithArgmaxCompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(
            compileInfoPtr == nullptr, OP_LOGE(context_->GetNodeName(), "compile info is null"),
            return ge::GRAPH_FAILED);
        coreNum_ = compileInfoPtr->coreNum;
        ubSize_ = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum_ = ascendcPlatform.GetCoreNumAiv();

        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize_ = static_cast<int64_t>(ubSizePlatform);
    }

    OP_CHECK_IF(coreNum_ == 0, OP_LOGE(context_->GetNodeName(), "coreNum is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNHWCTiling::GetWorkspaceSize()
{
    size_t* workspaceSize = context_->GetWorkspaceSizes(1);
    workspaceSize[0] = 0;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNHWCTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPoolGrad", MaxPoolGradNHWCTiling, 10);

} // namespace optiling