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
 * \file adaptive_avg_pool3d_grad_ncdhw_small_tiling.cpp
 * \brief
 */

#include "adaptive_avg_pool3d_grad_ncdhw_small_tiling.h"

namespace optiling {
using namespace AdaptiveAvgPool3dGradOp;

namespace {
constexpr int64_t FLOAT16_SIZE = 2;
constexpr int64_t FLOAT32_SIZE = 4;
constexpr int64_t INT32_SIZE = 4;
constexpr int64_t INT64_SIZE = 8;

constexpr int64_t ALIGN_NUM = 32;
constexpr int64_t UB_RESERVED_SIZE = 0;
constexpr int64_t SMALL_KERNEL_THRESHOLD = 256;
constexpr int64_t SMALL_KERNEL_W_THRESHOLD = 64;
} // namespace

void AdaptiveAvgPool3dGradTilingSmallKernel::InitializationVars()
{
    gradInputN = inputData.nGrad;
    gradInputC = inputData.cGrad;
    gradInputD = inputData.dGrad;
    gradInputH = inputData.hGrad;
    gradInputW = inputData.wGrad;

    gradOutputN = inputData.nX;
    gradOutputC = inputData.cX;
    gradOutputD = inputData.dX;
    gradOutputH = inputData.hX;
    gradOutputW = inputData.wX;

    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = inputData.inputDtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE;
    baseData.indexBytes = CalcIndexBytes();
    baseData.availableUb = ubSize_ - UB_RESERVED_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;

    const int64_t oneBlockNum = baseData.ubBlockSize / baseData.inputBytes;
    baseData.maxDataNumInOneBlock = oneBlockNum;
    baseData.proDataNumInOneBeatT = baseData.vRegSize / baseData.inputBytes;
    baseData.inputNCSize = gradOutputN * gradOutputC;
}

uint64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalcIndexBytes() const
{
    const int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    return outDataCount <= static_cast<int64_t>(MAX_INT32) ? INT32_SIZE : INT64_SIZE;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsSmallKernel() const
{
    const int64_t kernelD = Ops::Base::CeilDiv(gradOutputD, gradInputD);
    const int64_t kernelH = Ops::Base::CeilDiv(gradOutputH, gradInputH);
    const int64_t kernelW = Ops::Base::CeilDiv(gradOutputW, gradInputW);
    return (kernelD * kernelH * kernelW < SMALL_KERNEL_THRESHOLD) || (kernelW < SMALL_KERNEL_W_THRESHOLD);
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsCapable()
{
    InitializationVars();
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }
    if (!IsSmallKernel()) {
        return false;
    }

    splitData.highAxisInner = std::min<int64_t>(baseData.inputNCSize, baseData.proDataNumInOneBeatT);
    splitData.dOutputInner = 1;
    splitData.hOutputInner = 1;
    splitData.wOutputInner = 1;
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBufferCalculate()
{
    const int64_t dInputInner = Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD) + 1;
    const int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    const int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;

    const int64_t ncAligned =
        Ops::Base::CeilAlign(splitData.highAxisInner, static_cast<int64_t>(baseData.maxDataNumInOneBlock));
    const int64_t wInputAlign =
        Ops::Base::CeilAlign(wInputInner, static_cast<int64_t>(baseData.maxDataNumInOneBlock));
    const int64_t wOutputAlign =
        Ops::Base::CeilAlign(splitData.wOutputInner, static_cast<int64_t>(baseData.maxDataNumInOneBlock));

    const int64_t dhwInput = dInputInner * hInputInner * wInputAlign;
    const int64_t dhwOutput = splitData.dOutputInner * splitData.hOutputInner * wOutputAlign;

    splitData.dInputInner = dInputInner;
    splitData.hInputInner = hInputInner;
    splitData.wInputInner = wInputInner;
    splitData.wInputAligned = wInputAlign;
    splitData.wOutputAligned = wOutputAlign;
    splitData.highAxisAligned = ncAligned;

    splitData.inputBufferSize =
        Ops::Base::CeilAlign(splitData.highAxisInner * dhwInput * baseData.inputBytes, ALIGN_NUM);
    splitData.inputTransBufferSize =
        Ops::Base::CeilAlign(dInputInner * hInputInner * wInputAlign * ncAligned * baseData.inputBytes, ALIGN_NUM);
    splitData.outputBufferSize =
        Ops::Base::CeilAlign(
            splitData.dOutputInner * splitData.hOutputInner * wOutputAlign * ncAligned * FLOAT32_SIZE, ALIGN_NUM);
    splitData.outputTransBufferSize =
        Ops::Base::CeilAlign(splitData.highAxisInner * dhwOutput * FLOAT32_SIZE, ALIGN_NUM);

    splitData.totalBufferSize =
        splitData.inputBufferSize +
        splitData.inputTransBufferSize +
        splitData.outputBufferSize +
        splitData.outputTransBufferSize;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetTargetCoreNum()
{
    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    const int64_t tmpDOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    const int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpDOutputOuter * tmpHOutputOuter * tmpWOutputOuter * tmpHighAxisOutputOuter >=
           baseData.coreUsedForBestPerformance;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SearchBestTiling()
{
    splitData.dOutputInner = gradOutputD;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;
    splitData.highAxisInner = std::min<int64_t>(baseData.inputNCSize, baseData.proDataNumInOneBeatT);

    int64_t leftNc = 1;
    int64_t rightNc = baseData.inputNCSize;
    int64_t bestNc = splitData.highAxisInner;
    while (leftNc <= rightNc) {
        const int64_t mid = leftNc + (rightNc - leftNc) / 2;
        splitData.highAxisInner = mid;
        if (IsMeetUBSize()) {
            bestNc = mid;
            leftNc = mid + 1;
        } else {
            rightNc = mid - 1;
        }
    }
    splitData.highAxisInner = bestNc;

    while ((!IsMeetUBSize()) || (!IsMeetTargetCoreNum())) {
        if (splitData.wOutputInner > 1) {
            splitData.wOutputInner = Ops::Base::CeilDiv(splitData.wOutputInner, static_cast<int64_t>(2));
            continue;
        }
        if (splitData.hOutputInner > 1) {
            splitData.hOutputInner = Ops::Base::CeilDiv(splitData.hOutputInner, static_cast<int64_t>(2));
            continue;
        }
        if (splitData.dOutputInner > 1) {
            splitData.dOutputInner = Ops::Base::CeilDiv(splitData.dOutputInner, static_cast<int64_t>(2));
            continue;
        }
        if (splitData.highAxisInner > 1) {
            splitData.highAxisInner = Ops::Base::CeilDiv(splitData.highAxisInner, static_cast<int64_t>(2));
            continue;
        }
        break;
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    {
        const int64_t tempTail = gradOutputW % splitData.wOutputInner;
        splitData.wOutputTail = tempTail == 0 ? splitData.wOutputInner : tempTail;
    }

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    {
        const int64_t tempTail = gradOutputH % splitData.hOutputInner;
        splitData.hOutputTail = tempTail == 0 ? splitData.hOutputInner : tempTail;
    }

    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    {
        const int64_t tempTail = gradOutputD % splitData.dOutputInner;
        splitData.dOutputTail = tempTail == 0 ? splitData.dOutputInner : tempTail;
    }

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    {
        const int64_t tempTail = baseData.inputNCSize % splitData.highAxisInner;
        splitData.highAxisTail = tempTail == 0 ? splitData.highAxisInner : tempTail;
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBlockTiling()
{
    splitData.totalBaseBlockNum =
        splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter * splitData.dOutputOuter;
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SetTilingData()
{
    auto *tilingData = context_->GetTilingData<AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35>();

    tilingData->dInput = gradInputD;
    tilingData->hInput = gradInputH;
    tilingData->wInput = gradInputW;

    tilingData->dOutput = gradOutputD;
    tilingData->hOutput = gradOutputH;
    tilingData->wOutput = gradOutputW;

    tilingData->highAxisInner = splitData.highAxisInner;
    tilingData->highAxisTail = splitData.highAxisTail;
    tilingData->highAxisOuter = splitData.highAxisOuter;
    tilingData->highAxisAligned = splitData.highAxisAligned;

    tilingData->dOutputInner = splitData.dOutputInner;
    tilingData->dOutputTail = splitData.dOutputTail;
    tilingData->dOutputOuter = splitData.dOutputOuter;

    tilingData->hOutputInner = splitData.hOutputInner;
    tilingData->hOutputTail = splitData.hOutputTail;
    tilingData->hOutputOuter = splitData.hOutputOuter;

    tilingData->wOutputInner = splitData.wOutputInner;
    tilingData->wOutputTail = splitData.wOutputTail;
    tilingData->wOutputOuter = splitData.wOutputOuter;
    tilingData->wOutputAligned = splitData.wOutputAligned;

    tilingData->dInputInner = splitData.dInputInner;
    tilingData->hInputInner = splitData.hInputInner;
    tilingData->wInputInner = splitData.wInputInner;
    tilingData->wInputAligned = splitData.wInputAligned;

    tilingData->normalCoreProcessNum = splitData.normalCoreProcessNum;
    tilingData->tailCoreProcessNum = splitData.tailCoreProcessNum;
    tilingData->usedCoreNum = splitData.usedCoreNum;

    tilingData->inputBufferSize = splitData.inputBufferSize;
    tilingData->inputTransBufferSize = splitData.inputTransBufferSize;
    tilingData->outputBufferSize = splitData.outputBufferSize;
    tilingData->outputTransBufferSize = splitData.outputTransBufferSize;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::GetWorkspaceSize()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dGradTilingSmallKernel::GetTilingKey() const
{
    const int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    const uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    const uint32_t isSimt = 0;
    const uint32_t isChannelLast = 0;
    const uint32_t isCheckRange = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange);
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    auto *tilingData = context_->GetTilingData<AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35>();
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradTilingSmallKernel, 11);

} // namespace optiling