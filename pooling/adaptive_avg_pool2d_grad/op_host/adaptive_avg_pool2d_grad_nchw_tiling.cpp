/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "adaptive_avg_pool2d_grad_nchw_tiling.h"
#include <algorithm>
#include <sstream>

namespace optiling {
using namespace AdaptiveAvgPool2dGradOp;

void AdaptiveAvgPool2dGradTilingNCHW::InitializationVars()
{
    gradInputN = inputData.nGrad;
    gradInputC = inputData.cGrad;
    gradInputH = inputData.hGrad;
    gradInputW = inputData.wGrad;

    gradOutputN = inputData.nX;
    gradOutputC = inputData.cX;
    gradOutputH = inputData.hX;
    gradOutputW = inputData.wX;

    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = inputData.inputDtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE;
    baseData.availableUb = ubSize_ - UB_RESERVED_SIZE - UB_TEMP_BUFF_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;
    baseData.maxDataNumInOneBlock = baseData.ubBlockSize / baseData.inputBytes;
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * baseData.maxDataNumInOneBlock;
    baseData.inputNCSize = gradOutputN * gradOutputC;
}

void AdaptiveAvgPool2dGradTilingNCHW::DoBufferCalculate()
{
    splitData.gradInputBufferSize = 0;
    splitData.outputBufferSize = 0;
    splitData.totalBufferSize = 0;

    const int64_t transColAlign = baseData.maxDataNumInOneBlock;

    const int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    const int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;

    const int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, transColAlign);

    const int64_t inputPlaneSize = hInputInner * wInputInner;
    const int64_t outputPlaneSize = splitData.hOutputInner * wOutputInnerAligned;

    splitData.gradInputBufferSize =
        Ops::Base::CeilAlign(splitData.highAxisInner * inputPlaneSize * baseData.inputBytes, ALIGN_NUM);
    splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSize * FLOAT32_SIZE;

    const int64_t tmpTotalBufferSize = splitData.gradInputBufferSize + splitData.outputBufferSize;
    splitData.totalBufferSize = tmpTotalBufferSize * DOUBLE_BUFFER;
}

bool AdaptiveAvgPool2dGradTilingNCHW::IsCapable()
{
    InitializationVars();
    if (inputData.inputFormat != ge::Format::FORMAT_NCHW) {
        return false;
    }

    kernelH = Ops::Base::CeilDiv(gradOutputH, gradInputH);
    kernelW = Ops::Base::CeilDiv(gradOutputW, gradInputW);

    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.hOutputInner = 1;
    splitData.wOutputInner = 1;

    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool2dGradTilingNCHW::IsMeetTargetCoreNum()
{
    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    const int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpHOutputOuter * tmpWOutputOuter * tmpHighAxisOutputOuter >= baseData.coreUsedForBestPerformance;
}

bool AdaptiveAvgPool2dGradTilingNCHW::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool2dGradTilingNCHW::TrySplitNC()
{
    splitData.wOutputInner = gradOutputW;
    splitData.hOutputInner = gradOutputH;
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;

    return IsMeetUBSize() && IsMeetTargetCoreNum();
}

void AdaptiveAvgPool2dGradTilingNCHW::DoUBTiling()
{
    if (TrySplitNC()) {
        DoBufferCalculate();

        splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
        splitData.wOutputTail = (gradOutputW % splitData.wOutputInner == 0) ? splitData.wOutputInner :
                                                                              (gradOutputW % splitData.wOutputInner);

        splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
        splitData.hOutputTail = (gradOutputH % splitData.hOutputInner == 0) ? splitData.hOutputInner :
                                                                              (gradOutputH % splitData.hOutputInner);

        splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
        splitData.highAxisTail = (baseData.inputNCSize % splitData.highAxisInner == 0) ?
                                     splitData.highAxisInner :
                                     (baseData.inputNCSize % splitData.highAxisInner);
        return;
    }

    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    while (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
        if (splitData.wOutputInner > 1) {
            splitData.wOutputInner--;
            continue;
        }
        if (splitData.hOutputInner > 1) {
            splitData.hOutputInner--;
            continue;
        }
        break;
    }

    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    splitData.wOutputTail =
        (gradOutputW % splitData.wOutputInner == 0) ? splitData.wOutputInner : (gradOutputW % splitData.wOutputInner);

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    splitData.hOutputTail =
        (gradOutputH % splitData.hOutputInner == 0) ? splitData.hOutputInner : (gradOutputH % splitData.hOutputInner);

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    splitData.highAxisTail = (baseData.inputNCSize % splitData.highAxisInner == 0) ?
                                 splitData.highAxisInner :
                                 (baseData.inputNCSize % splitData.highAxisInner);
}

void AdaptiveAvgPool2dGradTilingNCHW::DoBlockTiling()
{
    splitData.totalBaseBlockNum = splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter;

    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void AdaptiveAvgPool2dGradTilingNCHW::SetTilingData()
{
    tilingData->hInput = gradInputH;
    tilingData->wInput = gradInputW;
    tilingData->hOutput = gradOutputH;
    tilingData->wOutput = gradOutputW;
    tilingData->highAxisInner = splitData.highAxisInner;
    tilingData->highAxisTail = splitData.highAxisTail;
    tilingData->highAxisOuter = splitData.highAxisOuter;
    tilingData->hOutputInner = splitData.hOutputInner;
    tilingData->hOutputTail = splitData.hOutputTail;
    tilingData->hOutputOuter = splitData.hOutputOuter;
    tilingData->wOutputInner = splitData.wOutputInner;
    tilingData->wOutputTail = splitData.wOutputTail;
    tilingData->wOutputOuter = splitData.wOutputOuter;
    tilingData->normalCoreProcessNum = splitData.normalCoreProcessNum;
    tilingData->tailCoreProcessNum = splitData.tailCoreProcessNum;
    tilingData->usedCoreNum = splitData.usedCoreNum;
    tilingData->gradInputBufferSize = splitData.gradInputBufferSize;
    tilingData->outputBufferSize = splitData.outputBufferSize;
}

void AdaptiveAvgPool2dGradTilingNCHW::PrintSplitData() const
{
    OP_LOGD("AdaptiveAvgPool2dGradNCHW", "[AdaptiveAvgPool2dGradNCHW] PrintSplitData start");

    std::ostringstream info;
    info << "baseData.availableUb: " << baseData.availableUb << std::endl;
    info << "splitData.highAxisInner: " << splitData.highAxisInner << std::endl;
    info << "splitData.hOutputInner: " << splitData.hOutputInner << std::endl;
    info << "splitData.wOutputInner: " << splitData.wOutputInner << std::endl;
    info << "splitData.normalCoreProcessNum: " << splitData.normalCoreProcessNum << std::endl;
    info << "splitData.usedCoreNum: " << splitData.usedCoreNum << std::endl;
    info << "splitData.gradInputBufferSize: " << splitData.gradInputBufferSize << std::endl;
    info << "splitData.outputBufferSize: " << splitData.outputBufferSize << std::endl;
    info << "splitData.totalBufferSize: " << splitData.totalBufferSize << std::endl;

    OP_LOGI("AdaptiveAvgPool2dGradNCHW", "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool2dGradTilingNCHW::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    PrintSplitData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingNCHW::GetWorkspaceSize()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool2dGradTilingNCHW::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 0;
    return GET_TPL_TILING_KEY(TPL_SMALL_KERNEL, idxDtype, isChannelLast);
}

ge::graphStatus AdaptiveAvgPool2dGradTilingNCHW::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(splitData.usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingNCHW::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2dGrad, AdaptiveAvgPool2dGradTilingNCHW, 20);

} // namespace optiling