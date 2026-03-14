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

constexpr uint64_t SMALL_KERNEL_THRESHOLD = 256;
constexpr uint64_t SMALL_KERNEL_W_THRESHOLD = 64;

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

    int64_t oneBlockNum = baseData.ubBlockSize / baseData.inputBytes;
    baseData.maxDataNumInOneBlock = oneBlockNum;
    baseData.proDataNumInOneBeatT = baseData.vRegSize / baseData.inputBytes;
    baseData.inputNCSize = gradOutputN * gradOutputC;
}

uint64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalcIndexBytes() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    return outDataCount <= static_cast<int64_t>(MAX_INT32) ? INT32_SIZE : INT64_SIZE;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsSmallKernel() const
{
    int64_t kernelD = Ops::Base::CeilDiv(gradOutputD, gradInputD);
    int64_t kernelH = Ops::Base::CeilDiv(gradOutputH, gradInputH);
    int64_t kernelW = Ops::Base::CeilDiv(gradOutputW, gradInputW);
    return (kernelD * kernelH * kernelW < SMALL_KERNEL_THRESHOLD) || (kernelW < SMALL_KERNEL_W_THRESHOLD);
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsCapable()
{
    InitializationVars();
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        OP_LOGD(context_->GetNodeName(), "SmallKernel IsCapable false, format is not NCDHW.");
        return false;
    }
    if (!IsSmallKernel()) {
        OP_LOGD(context_->GetNodeName(), "SmallKernel IsCapable false, kernel is not small kernel scene.");
        return false;
    }

    splitData.highAxisInner = std::min<int64_t>(baseData.inputNCSize, baseData.proDataNumInOneBeatT);
    splitData.dOutputInner = 1;
    splitData.hOutputInner = 1;
    splitData.wOutputInner = 1;
    DoBufferCalculate();

    bool isCapable = splitData.totalBufferSize <= baseData.availableUb;
    OP_LOGD(context_->GetNodeName(),
        "SmallKernel IsCapable result=%s, totalBufferSize=%ld, availableUb=%ld",
        isCapable ? "true" : "false",
        splitData.totalBufferSize, baseData.availableUb);
    return isCapable;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBufferCalculate()
{
    int64_t dInputInner = Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD) + 1;
    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;

    int64_t ncAligned = Ops::Base::CeilAlign(splitData.highAxisInner,
                                             static_cast<int64_t>(baseData.maxDataNumInOneBlock));
    int64_t wInputAlign = Ops::Base::CeilAlign(wInputInner,
                                               static_cast<int64_t>(baseData.maxDataNumInOneBlock));
    int64_t wOutputAlign = Ops::Base::CeilAlign(splitData.wOutputInner,
                                                static_cast<int64_t>(baseData.maxDataNumInOneBlock));

    int64_t dhwInput = dInputInner * hInputInner * wInputAlign;
    int64_t dhwOutput = splitData.dOutputInner * splitData.hOutputInner * wOutputAlign;

    splitData.dInputInner = dInputInner;
    splitData.hInputInner = hInputInner;
    splitData.wInputInner = wInputInner;
    splitData.wInputAligned = wInputAlign;
    splitData.wOutputAligned = wOutputAlign;
    splitData.highAxisAligned = ncAligned;

    // 单 buffer 大小
    int64_t inputBufferSizeSingle =
        Ops::Base::CeilAlign(splitData.highAxisInner * dhwInput * baseData.inputBytes, ALIGN_NUM);
    int64_t inputTransBufferSizeSingle =
        Ops::Base::CeilAlign(dInputInner * hInputInner * wInputAlign * ncAligned * baseData.inputBytes, ALIGN_NUM);
    int64_t outputBufferSizeSingle =
        Ops::Base::CeilAlign(splitData.dOutputInner * splitData.hOutputInner * wOutputAlign * ncAligned * FLOAT32_SIZE,
                             ALIGN_NUM);
    int64_t outputTransBufferSizeSingle =
        Ops::Base::CeilAlign(splitData.highAxisInner * dhwOutput * FLOAT32_SIZE, ALIGN_NUM);

    // kernel 双缓冲：queue 里的 input/output 两套，trans buffer 常驻一套
    splitData.inputBufferSize = inputBufferSizeSingle;
    splitData.inputTransBufferSize = inputTransBufferSizeSingle;
    splitData.outputBufferSize = outputBufferSizeSingle;
    splitData.outputTransBufferSize = outputTransBufferSizeSingle;

    splitData.totalBufferSize =
        inputBufferSizeSingle * DOUBLE_BUFFER +
        outputTransBufferSizeSingle * DOUBLE_BUFFER +
        inputTransBufferSizeSingle +
        outputBufferSizeSingle;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetTargetCoreNum()
{
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpDOutputOuter * tmpHOutputOuter * tmpWOutputOuter * tmpHighAxisOutputOuter
        >= baseData.coreUsedForBestPerformance;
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
        int64_t mid = leftNc + (rightNc - leftNc) / 2;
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
    int64_t tempWOutputTail = gradOutputW % splitData.wOutputInner;
    splitData.wOutputTail = tempWOutputTail == 0 ? splitData.wOutputInner : tempWOutputTail;

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    int64_t tempHOutputTail = gradOutputH % splitData.hOutputInner;
    splitData.hOutputTail = tempHOutputTail == 0 ? splitData.hOutputInner : tempHOutputTail;

    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    int64_t tempDOutputTail = gradOutputD % splitData.dOutputInner;
    splitData.dOutputTail = tempDOutputTail == 0 ? splitData.dOutputInner : tempDOutputTail;

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    int64_t tempHighAxisTail = baseData.inputNCSize % splitData.highAxisInner;
    splitData.highAxisTail = tempHighAxisTail == 0 ? splitData.highAxisInner : tempHighAxisTail;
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
    auto* tilingData =
        context_->GetTilingData<AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35>();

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

void AdaptiveAvgPool3dGradTilingSmallKernel::PrintBaseData()
{
    std::ostringstream info;
    info << "AdaptiveAvgPool3dGrad SmallKernel BaseData: ";
    info << "vRegSize=" << baseData.vRegSize;
    info << ", ubBlockSize=" << baseData.ubBlockSize;
    info << ", inputBytes=" << baseData.inputBytes;
    info << ", indexBytes=" << baseData.indexBytes;
    info << ", availableUb=" << baseData.availableUb;
    info << ", totalCoreNum=" << baseData.totalCoreNum;
    info << ", coreUsedForBestPerformance=" << baseData.coreUsedForBestPerformance;
    info << ", maxDataNumInOneBlock=" << baseData.maxDataNumInOneBlock;
    info << ", proDataNumInOneBeatT=" << baseData.proDataNumInOneBeatT;
    info << ", inputNCSize=" << baseData.inputNCSize;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

void AdaptiveAvgPool3dGradTilingSmallKernel::PrintSplitData()
{
    std::ostringstream info;
    info << "AdaptiveAvgPool3dGrad SmallKernel SplitData: ";
    info << "highAxisInner=" << splitData.highAxisInner;
    info << ", highAxisTail=" << splitData.highAxisTail;
    info << ", highAxisOuter=" << splitData.highAxisOuter;
    info << ", highAxisAligned=" << splitData.highAxisAligned;

    info << ", dOutputInner=" << splitData.dOutputInner;
    info << ", dOutputTail=" << splitData.dOutputTail;
    info << ", dOutputOuter=" << splitData.dOutputOuter;

    info << ", hOutputInner=" << splitData.hOutputInner;
    info << ", hOutputTail=" << splitData.hOutputTail;
    info << ", hOutputOuter=" << splitData.hOutputOuter;

    info << ", wOutputInner=" << splitData.wOutputInner;
    info << ", wOutputTail=" << splitData.wOutputTail;
    info << ", wOutputOuter=" << splitData.wOutputOuter;
    info << ", wOutputAligned=" << splitData.wOutputAligned;

    info << ", dInputInner=" << splitData.dInputInner;
    info << ", hInputInner=" << splitData.hInputInner;
    info << ", wInputInner=" << splitData.wInputInner;
    info << ", wInputAligned=" << splitData.wInputAligned;

    info << ", inputBufferSize(single)=" << splitData.inputBufferSize;
    info << ", inputTransBufferSize(single)=" << splitData.inputTransBufferSize;
    info << ", outputBufferSize(single)=" << splitData.outputBufferSize;
    info << ", outputTransBufferSize(single)=" << splitData.outputTransBufferSize;
    info << ", totalBufferSize(double_buffer)=" << splitData.totalBufferSize;

    info << ", totalBaseBlockNum=" << splitData.totalBaseBlockNum;
    info << ", normalCoreProcessNum=" << splitData.normalCoreProcessNum;
    info << ", usedCoreNum=" << splitData.usedCoreNum;
    info << ", tailCoreProcessNum=" << splitData.tailCoreProcessNum;

    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoOpTiling()
{
    OP_LOGD(context_->GetNodeName(), "AdaptiveAvgPool3dGradTilingSmallKernel DoOpTiling start.");

    DoUBTiling();
    DoBlockTiling();
    SetTilingData();

    PrintBaseData();
    PrintSplitData();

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
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 0;
    uint32_t isCheckRange = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange);
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::PostTiling()
{
    auto* tilingData =
        context_->GetTilingData<AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35>();
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradTilingSmallKernel, 11);

} // namespace optiling