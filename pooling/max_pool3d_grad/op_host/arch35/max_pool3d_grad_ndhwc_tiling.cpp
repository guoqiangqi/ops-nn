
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
 * \file max_pool3d_grad_ndhwc_tiling.cpp
 * \brief
 */

#include "max_pool3d_grad_ndhwc_tiling.h"
#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESERVED_SIZE = 2048; // helpbuffer
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t THRESHOLD = 4 * 4 * 4;
static constexpr int64_t DOUBLE = 2;

void MaxPool3DGradNDHWCTiling::InitializationVars()
{
    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = inputData.inputDtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE;
    int64_t outDataCount = inputData.nX * inputData.dX * inputData.hX * inputData.wX * inputData.cX;
    baseData.indexBytes = outDataCount <= static_cast<int64_t>(MAX_INT32) ? INT32_SIZE : INT64_SIZE;
    baseData.availableUb = ubSize_ - UB_RESERVED_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;

    int64_t oneBlockNumT1 = baseData.ubBlockSize / baseData.inputBytes;
    int64_t oneBlockNumT2 = baseData.ubBlockSize / baseData.indexBytes;

    baseData.maxDataNumInOneBlock = std::max(oneBlockNumT1, oneBlockNumT2);
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * oneBlockNumT2;
    baseData.minCSplitNum = baseData.vRegSize / DOUBLE / oneBlockNumT2;

    baseData.isPad = 0;
    if (inputData.hPad != 0 || inputData.wPad != 0 || inputData.dPad != 0) {
        baseData.isPad = 1;
    }
    baseData.dProBatchSize = 1;
    if (inputData.dKernel > inputData.dStride) {
        baseData.dProBatchSize = Ops::Base::CeilDiv(inputData.dKernel, inputData.dStride);
    }

    baseData.hProBatchSize = 1;
    if (inputData.hKernel > inputData.hStride) {
        baseData.hProBatchSize = Ops::Base::CeilDiv(inputData.hKernel, inputData.hStride);
    }

    baseData.wProBatchSize = 1;
    if (inputData.wKernel > inputData.wStride) {
        baseData.wProBatchSize = Ops::Base::CeilDiv(inputData.wKernel, inputData.wStride);
    }

    baseData.isOverlap = 0;
    if (baseData.wProBatchSize != 1 || baseData.hProBatchSize != 1 || baseData.dProBatchSize != 1) {
        baseData.isOverlap = 1;
    }
}

bool MaxPool3DGradNDHWCTiling::IsCapable()
{
    InitializationVars();
    if (inputData.inputFormat != ge::Format::FORMAT_NDHWC) {
        return false;
    }
    if (baseData.hProBatchSize >= inputData.hGrad && baseData.wProBatchSize >= inputData.wGrad &&
        baseData.dProBatchSize >= inputData.dGrad) {
        return false;
    }

    if (inputData.cX >= baseData.minCSplitNum) {
        templateMode_ = TPL_NDHWC_BIG_C;
    } else if (inputData.dKernel * inputData.hKernel * inputData.wKernel >= THRESHOLD) {
        templateMode_ = TPL_NDHWC_SMALL_C_BIG_KERNEL;
    } else {
        templateMode_ = TPL_NDHWC_SMALL_C_SMALL_KERNEL;
    }

    // ub is not enough
    splitData.nOutputInner = 1;
    splitData.dOutputInner = 1;
    splitData.hOutputInner = 1;
    splitData.wOutputInner = 1;
    splitData.cOutputInner = std::min(inputData.cX, baseData.proDataNumInOneBeatT2);
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

uint64_t MaxPool3DGradNDHWCTiling::GetTilingKey() const
{
    uint32_t idxDtype = baseData.indexBytes == INT32_SIZE ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 1;
    uint32_t useINT64Index = 0;
    return GET_TPL_TILING_KEY(
        templateMode_, idxDtype, isChannelLast, splitData.isCheckRange, useINT64Index, baseData.isPad,
        splitData.isSpiltN);
}

void MaxPool3DGradNDHWCTiling::DoBufferCalculate()
{
    int64_t dGradInner = Ops::Base::CeilDiv(splitData.dOutputInner + inputData.dKernel - 1, inputData.dStride);
    int64_t hGradInner = Ops::Base::CeilDiv(splitData.hOutputInner + inputData.hKernel - 1, inputData.hStride);
    int64_t wGradInner = Ops::Base::CeilDiv(splitData.wOutputInner + inputData.wKernel - 1, inputData.wStride);
    int64_t dinputInner = (dGradInner - 1) * inputData.dStride + inputData.dKernel;
    int64_t hinputInner = (hGradInner - 1) * inputData.hStride + inputData.hKernel;
    int64_t winputInner = (wGradInner - 1) * inputData.wStride + inputData.wKernel;
    int64_t cOutputInnerAligned = Ops::Base::CeilAlign(splitData.cOutputInner, baseData.maxDataNumInOneBlock);

    int64_t gradPlaneSize = splitData.nOutputInner * dGradInner * hGradInner * wGradInner * cOutputInnerAligned;
    int64_t inputPlaneSize = splitData.nOutputInner * dinputInner * hinputInner * winputInner * cOutputInnerAligned;
    int64_t outputPlaneSize = splitData.nOutputInner * splitData.dOutputInner * splitData.hOutputInner *
                              splitData.wOutputInner * cOutputInnerAligned;

    splitData.inputBufferSize = inputPlaneSize * baseData.inputBytes;
    splitData.gradBufferSize = gradPlaneSize * baseData.inputBytes;
    splitData.argmaxBufferSize = gradPlaneSize * baseData.indexBytes;
    splitData.outputBufferSize = outputPlaneSize * FLOAT32_SIZE;

    // 不同模板分配的空间不一样
    int64_t tmpTotalBufferSize =
        splitData.inputBufferSize + splitData.gradBufferSize + splitData.argmaxBufferSize + splitData.outputBufferSize;
    splitData.totalBufferSize = tmpTotalBufferSize * DOUBLE_BUFFER;
}

bool MaxPool3DGradNDHWCTiling::IsMeetTargetCoreNum() const
{
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(inputData.dX, splitData.dOutputInner);
    int64_t tmpCOutputOuter = Ops::Base::CeilDiv(inputData.cX, splitData.cOutputInner);
    int64_t tmpNOutputOuter = Ops::Base::CeilDiv(inputData.nX, splitData.nOutputInner);

    return tmpDOutputOuter * tmpWOutputOuter * tmpHOutputOuter * tmpCOutputOuter * tmpNOutputOuter >=
           baseData.coreUsedForBestPerformance;
}

bool MaxPool3DGradNDHWCTiling::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

void MaxPool3DGradNDHWCTiling::BinarySearch(int64_t start, int64_t end, int64_t* value, int64_t rate)
{
    int64_t left = start;
    int64_t right = end;
    int64_t bestSplit = 1;

    while (left <= right) {
        int64_t mid = left + (right - left) / DOUBLE;
        *value = mid * rate;

        if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
            bestSplit = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    *value = bestSplit * rate;
}

bool MaxPool3DGradNDHWCTiling::TrySplitN()
{
    splitData.cOutputInner = inputData.cX;
    splitData.wOutputInner = inputData.wX;
    splitData.hOutputInner = inputData.hX;
    splitData.dOutputInner = inputData.dX;
    splitData.nOutputInner = Ops::Base::CeilDiv(inputData.nX, baseData.coreUsedForBestPerformance);
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }

    splitData.nOutputInner = 1;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        BinarySearch(1, inputData.nX, &splitData.nOutputInner);
        return true;
    }
    return false;
}

bool MaxPool3DGradNDHWCTiling::TrySplitAlignD()
{
    splitData.nOutputInner = 1;
    splitData.hOutputInner = inputData.hX;
    splitData.wOutputInner = inputData.wX;
    splitData.cOutputInner = inputData.cX;
    int64_t halfInput = inputData.dX / 2;
    splitData.dOutputInner = inputData.dStride;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t end = Ops::Base::CeilDiv(halfInput, inputData.dStride);
        BinarySearch(1, end, &splitData.dOutputInner, inputData.dStride);
        return true;
    } else {
        return false;
    }
}

bool MaxPool3DGradNDHWCTiling::TrySplitAlignH()
{
    splitData.nOutputInner = 1;
    splitData.dOutputInner = inputData.dStride;
    splitData.wOutputInner = inputData.wX;
    splitData.cOutputInner = inputData.cX;

    splitData.hOutputInner = inputData.hStride;
    int64_t halfInput = inputData.hX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t end = Ops::Base::CeilDiv(halfInput, inputData.hStride);
        BinarySearch(1, end, &splitData.hOutputInner, inputData.hStride);
        return true;
    } else {
        return false;
    }
}

bool MaxPool3DGradNDHWCTiling::TrySplitAlignW()
{
    splitData.nOutputInner = 1;
    splitData.hOutputInner = inputData.hStride;
    splitData.dOutputInner = inputData.dStride;
    splitData.cOutputInner = inputData.cX;
    splitData.wOutputInner = inputData.wStride;
    int64_t halfInput = inputData.wX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t end = Ops::Base::CeilDiv(halfInput, inputData.wStride);
        BinarySearch(1, end, &splitData.wOutputInner, inputData.wStride);
        return true;
    } else {
        return false;
    }
}

bool MaxPool3DGradNDHWCTiling::TrySplitAlignC()
{
    splitData.nOutputInner = 1;
    splitData.hOutputInner = inputData.hStride;
    splitData.dOutputInner = inputData.dStride;
    splitData.wOutputInner = inputData.wStride;

    splitData.cOutputInner = baseData.minCSplitNum;
    int64_t halfInput = inputData.cX / 2;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t end = Ops::Base::CeilDiv(halfInput, baseData.minCSplitNum);
        BinarySearch(1, end, &splitData.cOutputInner, baseData.minCSplitNum);
        return true;
    } else {
        return false;
    }
}

void MaxPool3DGradNDHWCTiling::SplitUnalignDHWC()
{
    splitData.nOutputInner = 1;
    if (baseData.isPad == 0 && baseData.isOverlap == 0) {
        splitData.hOutputInner = inputData.hStride;
        splitData.wOutputInner = inputData.wStride;
        splitData.dOutputInner = inputData.dStride;
        splitData.cOutputInner = baseData.minCSplitNum;
    } else {
        splitData.hOutputInner = inputData.hX;
        splitData.wOutputInner = inputData.wX;
        splitData.dOutputInner = inputData.dX;
        splitData.cOutputInner = inputData.cX;
    }

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    splitData.dOutputOuter = Ops::Base::CeilDiv(inputData.dX, splitData.dOutputInner);

    while (splitData.hOutputInner != 1 || splitData.dOutputInner != 1 || splitData.wOutputInner != 1) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentDWH();
        } else {
            return;
        }
    }

    // NDHW全切为1  C 超大场景 或者 NDHW超小场景
    if (inputData.cX <= baseData.minCSplitNum) {
        return;
    } else if (IsMeetUBSize()) {
        splitData.cOutputInner = baseData.minCSplitNum;
        return;
    } else {
        int64_t halfInput = inputData.cX / 2;
        int64_t end = Ops::Base::CeilDiv(halfInput, baseData.minCSplitNum);
        BinarySearch(1, end, &splitData.cOutputInner, baseData.minCSplitNum);
        return;
    }
}

void MaxPool3DGradNDHWCTiling::DynamicAdjustmentDWH()
{
    if (splitData.dOutputInner != 1) {
        splitData.dOutputOuter++;
        splitData.dOutputInner = Ops::Base::CeilDiv(inputData.dX, splitData.dOutputOuter);
        return;
    }
    if (splitData.hOutputInner != 1) {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputOuter);
        return;
    }
    splitData.wOutputOuter++;
    splitData.wOutputInner = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputOuter);
}

void MaxPool3DGradNDHWCTiling::SearchBestTiling()
{
    splitData.isCheckRange = 0;
    splitData.isSpiltN = 0;
    if (TrySplitN()) {
        splitData.isSpiltN = 1;
        return;
    }
    if (baseData.isPad == 0 && baseData.isOverlap == 0) {
        if (TrySplitAlignD()) {
            return;
        }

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
    SplitUnalignDHWC();
}

void MaxPool3DGradNDHWCTiling::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();
    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
    int64_t tempWOutputTail = inputData.wX % splitData.wOutputInner;
    splitData.wOutputTail = tempWOutputTail == 0 ? splitData.wOutputInner : tempWOutputTail;

    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    int64_t tempHOutputTail = inputData.hX % splitData.hOutputInner;
    splitData.hOutputTail = tempHOutputTail == 0 ? splitData.hOutputInner : tempHOutputTail;

    splitData.dOutputOuter = Ops::Base::CeilDiv(inputData.dX, splitData.dOutputInner);
    int64_t tempDOutputTail = inputData.dX % splitData.dOutputInner;
    splitData.dOutputTail = tempDOutputTail == 0 ? splitData.dOutputInner : tempDOutputTail;

    splitData.nOutputOuter = Ops::Base::CeilDiv(inputData.nX, splitData.nOutputInner);
    int64_t tempNOutputTail = inputData.nX % splitData.nOutputInner;
    splitData.nOutputTail = tempNOutputTail == 0 ? splitData.nOutputInner : tempNOutputTail;

    splitData.cOutputOuter = Ops::Base::CeilDiv(inputData.cX, splitData.cOutputInner);
    int64_t tempCOutputTail = inputData.cX % splitData.cOutputInner;
    splitData.cOutputTail = tempCOutputTail == 0 ? splitData.cOutputInner : tempCOutputTail;
}

void MaxPool3DGradNDHWCTiling::DoBlockTiling()
{
    splitData.totalBaseBlockNum = splitData.nOutputOuter * splitData.dOutputOuter * splitData.hOutputOuter *
                                  splitData.wOutputOuter * splitData.cOutputOuter;
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void MaxPool3DGradNDHWCTiling::PrintBaseData() const
{
    OP_LOGI(context_->GetNodeName(), "PrintBaseData start running");

    std::ostringstream info;
    info << "baseData.vRegSize: " << baseData.vRegSize << std::endl;
    info << "baseData.ubBlockSize: " << baseData.ubBlockSize << std::endl;
    info << "baseData.inputBytes: " << baseData.inputBytes << std::endl;
    info << "baseData.indexBytes: " << baseData.indexBytes << std::endl;
    info << "baseData.availableUb: " << baseData.availableUb << std::endl;
    info << "baseData.totalCoreNum: " << baseData.totalCoreNum << std::endl;
    info << "baseData.coreUsedForBestPerformance: " << baseData.coreUsedForBestPerformance << std::endl;
    info << "baseData.dProBatchSize: " << baseData.dProBatchSize << std::endl;
    info << "baseData.hProBatchSize: " << baseData.hProBatchSize << std::endl;
    info << "baseData.wProBatchSize: " << baseData.wProBatchSize << std::endl;
    info << "baseData.minCSplitNum: " << baseData.minCSplitNum << std::endl;
    info << "baseData.maxDataNumInOneBlock: " << baseData.maxDataNumInOneBlock << std::endl;
    info << "baseData.proDataNumInOneBeatT2: " << baseData.proDataNumInOneBeatT2 << std::endl;
    info << "baseData.isPad: " << baseData.isPad << std::endl;
    info << "baseData.isOverlap: " << baseData.isOverlap << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

void MaxPool3DGradNDHWCTiling::PrintSplitData() const
{
    OP_LOGI(context_->GetNodeName(), "PrintSplitData start running");

    std::ostringstream info;
    info << "splitData.isCheckRange: " << splitData.isCheckRange << std::endl;
    info << "splitData.isSpiltN: " << splitData.isSpiltN << std::endl;

    info << "splitData.nOutputInner: " << splitData.nOutputInner << std::endl;
    info << "splitData.nOutputTail: " << splitData.nOutputTail << std::endl;
    info << "splitData.nOutputOuter: " << splitData.nOutputOuter << std::endl;

    info << "splitData.dOutputInner: " << splitData.dOutputInner << std::endl;
    info << "splitData.dOutputTail: " << splitData.dOutputTail << std::endl;
    info << "splitData.dOutputOuter: " << splitData.dOutputOuter << std::endl;

    info << "splitData.hOutputInner: " << splitData.hOutputInner << std::endl;
    info << "splitData.hOutputTail: " << splitData.hOutputTail << std::endl;
    info << "splitData.hOutputOuter: " << splitData.hOutputOuter << std::endl;

    info << "splitData.wOutputInner: " << splitData.wOutputInner << std::endl;
    info << "splitData.wOutputTail: " << splitData.wOutputTail << std::endl;
    info << "splitData.wOutputOuter: " << splitData.wOutputOuter << std::endl;

    info << "splitData.cOutputInner: " << splitData.cOutputInner << std::endl;
    info << "splitData.cOutputTail: " << splitData.cOutputTail << std::endl;
    info << "splitData.cOutputOuter: " << splitData.cOutputOuter << std::endl;

    info << "splitData.normalCoreProcessNum: " << splitData.normalCoreProcessNum << std::endl;
    info << "splitData.tailCoreProcessNum: " << splitData.tailCoreProcessNum << std::endl;
    info << "splitData.usedCoreNum: " << splitData.usedCoreNum << std::endl;
    info << "splitData.totalBaseBlockNum: " << splitData.totalBaseBlockNum << std::endl;

    info << "splitData.inputBufferSize: " << splitData.inputBufferSize << std::endl;
    info << "splitData.outputBufferSize: " << splitData.outputBufferSize << std::endl;
    info << "splitData.gradBufferSize: " << splitData.gradBufferSize << std::endl;
    info << "splitData.argmaxBufferSize: " << splitData.argmaxBufferSize << std::endl;
    info << "splitData.totalBufferSize: " << splitData.totalBufferSize << std::endl;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

ge::graphStatus MaxPool3DGradNDHWCTiling::SetTilingData()
{
    Pool3DGradNameSpace::Pool3DGradNDHWCTilingData* tilingData =
        context_->GetTilingData<Pool3DGradNameSpace::Pool3DGradNDHWCTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);

    tilingData->dGrad = inputData.dGrad;
    tilingData->hGrad = inputData.hGrad;
    tilingData->wGrad = inputData.wGrad;
    tilingData->dOutput = inputData.dX;
    tilingData->hOutput = inputData.hX;
    tilingData->wOutput = inputData.wX;
    tilingData->cOutput = inputData.cX;
    tilingData->dKernel = inputData.dKernel;
    tilingData->hKernel = inputData.hKernel;
    tilingData->wKernel = inputData.wKernel;
    tilingData->dStride = inputData.dStride;
    tilingData->hStride = inputData.hStride;
    tilingData->wStride = inputData.wStride;
    tilingData->padD = inputData.dPad;
    tilingData->padH = inputData.hPad;
    tilingData->padW = inputData.wPad;
    tilingData->dilationD = inputData.dDilation;
    tilingData->dilationH = inputData.hDilation;
    tilingData->dilationW = inputData.wDilation;
    tilingData->nOutputInner = splitData.nOutputInner;
    tilingData->nOutputTail = splitData.nOutputTail;
    tilingData->nOutputOuter = splitData.nOutputOuter;
    tilingData->dOutputInner = splitData.dOutputInner;
    tilingData->dOutputTail = splitData.dOutputTail;
    tilingData->dOutputOuter = splitData.dOutputOuter;
    tilingData->hOutputInner = splitData.hOutputInner;
    tilingData->hOutputTail = splitData.hOutputTail;
    tilingData->hOutputOuter = splitData.hOutputOuter;
    tilingData->wOutputInner = splitData.wOutputInner;
    tilingData->wOutputTail = splitData.wOutputTail;
    tilingData->wOutputOuter = splitData.wOutputOuter;
    tilingData->cOutputInner = splitData.cOutputInner;
    tilingData->cOutputTail = splitData.cOutputTail;
    tilingData->cOutputOuter = splitData.cOutputOuter;
    tilingData->normalCoreProcessNum = splitData.normalCoreProcessNum;
    tilingData->tailCoreProcessNum = splitData.tailCoreProcessNum;
    tilingData->usedCoreNum = splitData.usedCoreNum;
    tilingData->inputBufferSize = splitData.inputBufferSize;
    tilingData->outputBufferSize = splitData.outputBufferSize;
    tilingData->gradBufferSize = splitData.gradBufferSize;
    tilingData->argmaxBufferSize = splitData.argmaxBufferSize;
    tilingData->dProBatchSize = baseData.dProBatchSize;
    tilingData->hProBatchSize = baseData.hProBatchSize;
    tilingData->wProBatchSize = baseData.wProBatchSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCTiling::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    OP_CHECK_IF(
        SetTilingData() != ge::GRAPH_SUCCESS,
        OP_LOGE(context_->GetNodeName(), "MaxPool3DGradNDHWCTiling SetTilingData failed"), return ge::GRAPH_FAILED);
    PrintBaseData();
    PrintSplitData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DGradNDHWCTiling::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(splitData.usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPool3DGrad", MaxPool3DGradNDHWCTiling, 5);

} // namespace optiling
