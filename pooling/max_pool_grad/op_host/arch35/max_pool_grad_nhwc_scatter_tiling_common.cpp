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

 #include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool_grad_nhwc_scatter_tiling_common.h"
#include "../../op_kernel/arch35/max_pool_grad_struct.h"

namespace optiling {
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESERVED_SIZE = 5120;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t KERNEL_OFFSET = 1;
static constexpr int64_t DOUBLE = 2;
static constexpr uint32_t MAX_INT32 = 2147483647;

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
    int64_t hInputInner = Ops::Base::CeilDiv(
        splitData.hOutputInner + inputData->hKernel - 1, inputData->hStride);
    int64_t wInputInner = Ops::Base::CeilDiv(
        splitData.wOutputInner + inputData->wKernel - 1, inputData->wStride);
    int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock);
    int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);
    int64_t wInputAligned = Ops::Base::CeilAlign(
        splitData.wOutputInner + ((inputData->wKernel - KERNEL_OFFSET) * inputData->wDilation) * DOUBLE,
        baseData.maxDataNumInOneBlock);

    splitData.inputBufferSize = splitData.highAxisInner *
        (splitData.hOutputInner + ((inputData->hKernel - KERNEL_OFFSET) * inputData->hDilation) * DOUBLE) *
        wInputAligned * baseData.inputBytes;
    splitData.gradBufferSize = splitData.highAxisInner * hInputInner * wInputInnerAligned * baseData.inputBytes;
    splitData.argmaxBufferSize = splitData.highAxisInner * hInputInner * wInputInner *
        (inputData->isInt32Meet ? INT64_SIZE : INT32_SIZE);
    splitData.outputBufferSize = splitData.highAxisInner *
        splitData.hOutputInner * wOutputInnerAligned * FLOAT32_SIZE;

    int64_t tmpTotalBufferSize = splitData.inputBufferSize + splitData.outputBufferSize +
        splitData.gradBufferSize + splitData.argmaxBufferSize;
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

    return tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter >= baseData.coreUsedForBestPerformance;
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
    } else {
        return false;
    }
}

bool MaxPoolGradNHWCScatterCommonTiling::TrySplitAlignH()
{
    splitData.highAxisInner = 1;
    splitData.wOutputInner = inputData->wX;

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
    } else {
        return false;
    }
}

bool MaxPoolGradNHWCScatterCommonTiling::TrySplitAlignW()
{
    splitData.highAxisInner = 1;
    splitData.hOutputInner = inputData->hStride;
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
    } else {
        return false;
    }
}

void MaxPoolGradNHWCScatterCommonTiling::SplitUnalignHW()
{
    splitData.highAxisInner = 1;
    if (baseData.isPad == 0 && baseData.isOverlap == 0) {
        splitData.hOutputInner = inputData->hStride;
        splitData.wOutputInner = inputData->wStride;
    } else {
        splitData.hOutputInner = inputData->hX;
        splitData.wOutputInner = inputData->wX;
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
    return;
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
    }
    splitData.isCheckRange = 1;
    SplitUnalignHW();
    return;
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
}

void MaxPoolGradNHWCScatterCommonTiling::DoBlockTiling()
{
    splitData.totalBaseBlockNum = splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter;
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void MaxPoolGradNHWCScatterCommonTiling::PrintBaseData() const
{
    OP_LOGD("MaxPoolGradNHWCScatter", "[MaxPoolGradNHWCScatter] PrintBaseData start running");

    std::ostringstream info;
    info << "baseData.vRegSize: " << baseData.vRegSize << std::endl;
    info << "baseData.ubBlockSize: " << baseData.ubBlockSize << std::endl;
    info << "baseData.inputBytes: " << baseData.inputBytes << std::endl;
    info << "baseData.indexBytes: " << baseData.indexBytes << std::endl;
    info << "baseData.availableUb: " << baseData.availableUb << std::endl;
    info << "baseData.maxDataNumInOneBlock: " << baseData.maxDataNumInOneBlock << std::endl;
    info << "baseData.proDataNumInOneBeatT2: " << baseData.proDataNumInOneBeatT2 << std::endl;
    info << "baseData.totalCoreNum: " << baseData.totalCoreNum << std::endl;
    info << "baseData.coreUsedForBestPerformance: " << baseData.coreUsedForBestPerformance << std::endl;
    info << "baseData.isPad: " << baseData.isPad << std::endl;
    info << "baseData.isOverlap: " << baseData.isOverlap << std::endl;
    info << "baseData.hProBatchSize: " << baseData.hProBatchSize << std::endl;
    info << "baseData.wProBatchSize: " << baseData.wProBatchSize << std::endl;
    info << "baseData.inputNSize: " << baseData.inputNSize << std::endl;

    OP_LOGI("MaxPoolGradNHWCScatter", "%s", info.str().c_str());
}

void MaxPoolGradNHWCScatterCommonTiling::PrintSplitData() const
{
    OP_LOGD("MaxPoolGradNHWCScatter", "[MaxPoolGradNHWCScatter] PrintSplitData start running");

    std::ostringstream info;
    info << "splitData.isCheckRange: " << splitData.isCheckRange << std::endl;

    info << "splitData.highAxisInner: " << splitData.highAxisInner << std::endl;
    info << "splitData.highAxisTail: " << splitData.highAxisTail << std::endl;
    info << "splitData.highAxisOuter: " << splitData.highAxisOuter << std::endl;

    info << "splitData.hOutputInner: " << splitData.hOutputInner << std::endl;
    info << "splitData.hOutputTail: " << splitData.hOutputTail << std::endl;
    info << "splitData.hOutputOuter: " << splitData.hOutputOuter << std::endl;

    info << "splitData.wOutputInner: " << splitData.wOutputInner << std::endl;
    info << "splitData.wOutputTail: " << splitData.wOutputTail << std::endl;
    info << "splitData.wOutputOuter: " << splitData.wOutputOuter << std::endl;

    info << "splitData.normalCoreProcessNum: " << splitData.normalCoreProcessNum << std::endl;
    info << "splitData.tailCoreProcessNum: " << splitData.tailCoreProcessNum << std::endl;
    info << "splitData.usedCoreNum: " << splitData.usedCoreNum << std::endl;
    info << "splitData.totalBaseBlockNum: " << splitData.totalBaseBlockNum << std::endl;

    info << "splitData.inputBufferSize: " << splitData.inputBufferSize << std::endl;
    info << "splitData.outputBufferSize: " << splitData.outputBufferSize << std::endl;
    info << "splitData.gradBufferSize: " << splitData.gradBufferSize << std::endl;
    info << "splitData.argmaxBufferSize: " << splitData.argmaxBufferSize << std::endl;
    info << "splitData.totalBufferSize: " << splitData.totalBufferSize << std::endl;

    OP_LOGI("MaxPoolGradNHWCScatter", "%s", info.str().c_str());
}

void MaxPoolGradNHWCScatterCommonTiling::SetTilingData(gert::TilingContext* context)
{
    MaxPoolGradNHWCSmallKernelTilingData* tilingData =
        context->GetTilingData<MaxPoolGradNHWCSmallKernelTilingData>();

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
    // No C tiling in scatter mode
    common.cOutputInner = inputData->cX;
    common.cOutputTail = inputData->cX;
    common.cOutputOuter = 1;

    common.normalCoreProcessNum = splitData.normalCoreProcessNum;
    common.tailCoreProcessNum = splitData.tailCoreProcessNum;
    common.usedCoreNum = splitData.usedCoreNum;

    common.outputBufferSize = splitData.outputBufferSize;
    common.gradBufferSize = splitData.gradBufferSize;
    common.argmaxBufferSize = splitData.argmaxBufferSize;

    common.hProBatchSize = baseData.hProBatchSize;
    common.wProBatchSize = baseData.wProBatchSize;

    // Extended fields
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
    MaxPoolGradNHWCSmallKernelTilingData* tilingData =
        context->GetTilingData<MaxPoolGradNHWCSmallKernelTilingData>();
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