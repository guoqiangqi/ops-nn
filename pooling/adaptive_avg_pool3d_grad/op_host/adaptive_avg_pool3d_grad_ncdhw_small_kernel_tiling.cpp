/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_grad_tiling.cpp
 * \brief
 *
 */

#include "adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.h"

namespace optiling {
using namespace AdaptiveAvgPool3dGradOp;

constexpr uint64_t TRANS_ADDR_LEN = 16;
constexpr uint64_t DOUBLE = 2;

void AdaptiveAvgPool3dGradTilingBigKernel::InitializationVars()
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
    baseData.availableUb = ubSize_ - UB_RESVERVED_SIZE - UB_TEMP_BUFF_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;

    const int64_t oneBlockNum = baseData.ubBlockSize / baseData.inputBytes;

    // 32B 对齐最小单元（按 T 元素个数）
    baseData.maxDataNumInOneBlock = oneBlockNum;
    // 一个 vreg 能装下多少个 T
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.inputBytes;

    // N * C
    baseData.inputNCSize = gradOutputN * gradOutputC;
}

void AdaptiveAvgPool3dGradTilingBigKernel::DoBufferCalculate()
{
    const int64_t transRowAlign = TRANS_ADDR_LEN;                 // 16
    const int64_t transColAlign = baseData.maxDataNumInOneBlock; // fp32=8, fp16/bf16=16

    // 当前 output inner tile 覆盖到的 source patch 最大尺寸（按 inner 估算，tail 不会更大）
    const int64_t dInputInner =
        Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD) + 1;
    const int64_t hInputInner =
        Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    const int64_t wInputInner =
        Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;

    const int64_t highAxisInnerAligned =
        Ops::Base::CeilAlign(splitData.highAxisInner, transRowAlign);

    const int64_t wInputInnerAligned =
        Ops::Base::CeilAlign(wInputInner, transColAlign);

    const int64_t wOutputInnerAligned =
        Ops::Base::CeilAlign(splitData.wOutputInner, transColAlign);

    // ========= 各阶段真实需要的元素数 =========
    // 1) CopyIn 后 / TransInput 前: [NC][source_rows]
    //    source_rows = dInputInner * hInputInner * wInputInnerAligned
    const int64_t inputColNum =
        dInputInner * hInputInner * wInputInnerAligned;
    const int64_t inputElemCnt =
        highAxisInnerAligned * inputColNum;

    // 2) W 阶段输出: [id][ih][owAlign][nc]
    const int64_t wStageElemCnt =
        highAxisInnerAligned *
        (dInputInner * hInputInner * wOutputInnerAligned);

    // 3) H 阶段输出: [id][oh][owAlign][nc]
    const int64_t hStageElemCnt =
        highAxisInnerAligned *
        (dInputInner * splitData.hOutputInner * wOutputInnerAligned);

    // 4) D 阶段输出 / TransOut 输入: [od][oh][owAlign][nc]
    //    TransOut 需要 row 按 16 对齐
    const int64_t outputRowNum =
        splitData.dOutputInner * splitData.hOutputInner * wOutputInnerAligned;
    const int64_t outputRowNumAligned =
        Ops::Base::CeilAlign(outputRowNum, transRowAlign);
    const int64_t dStageElemCnt =
        highAxisInnerAligned * outputRowNumAligned;

    const int64_t inputBytes = inputElemCnt * baseData.inputBytes;
    const int64_t wStageBytes = wStageElemCnt * baseData.inputBytes;
    const int64_t hStageBytes = hStageElemCnt * baseData.inputBytes;
    const int64_t dStageBytes = dStageElemCnt * baseData.inputBytes;

    // gradInputQue_ : CopyIn 原始输入 + TransOut 后最终输出
    // transQue_     : TransInput 后转置输入 + H阶段中间结果
    // 由于 kernel 当前只下发 gradInputBufferSize / outputBufferSize 两个字段，
    // 这里让 gradInputBufferSize 同时兜住 gradInputQue_ 和 transQue_。
    splitData.gradInputBufferSize =
        std::max(std::max(inputBytes, hStageBytes), dStageBytes);

    // outputQue_ : W阶段结果 + D阶段结果
    splitData.outputBufferSize =
        std::max(wStageBytes, dStageBytes);

    // BUFFER_NUM=2，三个队列分别是：
    //   gradInputQue_ : 2 * gradInputBufferSize
    //   transQue_     : 2 * gradInputBufferSize
    //   outputQue_    : 2 * outputBufferSize
    splitData.totalBufferSize =
        DOUBLE * (splitData.gradInputBufferSize +
                  splitData.gradInputBufferSize +
                  splitData.outputBufferSize);
}

bool AdaptiveAvgPool3dGradTilingBigKernel::IsCapable()
{
    InitializationVars();
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }

    kernelD = Ops::Base::CeilDiv(gradOutputD, gradInputD);
    kernelH = Ops::Base::CeilDiv(gradOutputH, gradInputH);
    kernelW = Ops::Base::CeilDiv(gradOutputW, gradInputW);

    if (kernelD * kernelH * kernelW >= 256) {
        return false;
    }

    // 初始尝试：NC 尽量贴一个 vreg；D/H 先取 1，W 取不超过一个 beat
    splitData.highAxisInner = std::min<int64_t>(baseData.inputNCSize, baseData.proDataNumInOneBeatT2);
    splitData.dOutputInner = 1;
    splitData.hOutputInner = 1;
    splitData.wOutputInner = std::min<int64_t>(gradOutputW, baseData.proDataNumInOneBeatT2);

    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingBigKernel::IsMeetTargetCoreNum()
{
    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    const int64_t tmpDOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    const int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpDOutputOuter * tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter >=
           baseData.coreUsedForBestPerformance;
}

bool AdaptiveAvgPool3dGradTilingBigKernel::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingBigKernel::TrySplitNC()
{
    // 尽量让 D/H/W 吃满，优先看 NC 能否直接成立
    splitData.wOutputInner = gradOutputW;
    splitData.hOutputInner = gradOutputH;
    splitData.dOutputInner = gradOutputD;

    splitData.highAxisInner =
        std::min<int64_t>(baseData.inputNCSize, baseData.proDataNumInOneBeatT2);
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }

    // UB 不够时，对 NC 做二分
    int64_t right =
        std::min<int64_t>(baseData.inputNCSize, baseData.proDataNumInOneBeatT2);
    splitData.highAxisInner = 1;
    if (!(IsMeetUBSize() && IsMeetTargetCoreNum())) {
        return false;
    }

    int64_t left = 1;
    int64_t bestSplit = 1;
    while (left <= right) {
        const int64_t mid = left + (right - left) / 2;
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

void AdaptiveAvgPool3dGradTilingBigKernel::DynamicAdjustmentAlignDWH()
{
    if (splitData.dOutputInner > kernelD) {
        splitData.dOutputInner -= kernelD;
        splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
        return;
    }
    if (splitData.hOutputInner > kernelH) {
        splitData.hOutputInner -= kernelH;
        splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
        return;
    }
    if (splitData.wOutputInner > kernelW) {
        splitData.wOutputInner -= kernelW;
        splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
        return;
    }
}

void AdaptiveAvgPool3dGradTilingBigKernel::SplitAlignDHW()
{
    splitData.highAxisInner =
        std::min<int64_t>(baseData.inputNCSize, baseData.proDataNumInOneBeatT2);
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;
    splitData.dOutputInner = gradOutputD;

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);

    while (splitData.dOutputInner > kernelD ||
           splitData.hOutputInner > kernelH ||
           splitData.wOutputInner > baseData.proDataNumInOneBeatT2) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentAlignDWH();
        } else {
            return;
        }
    }

    splitData.wOutputInner =
        std::min<int64_t>(gradOutputW, baseData.proDataNumInOneBeatT2);
}

void AdaptiveAvgPool3dGradTilingBigKernel::DynamicAdjustmentDWH()
{
    if (splitData.dOutputInner != 1) {
        splitData.dOutputOuter++;
        splitData.dOutputInner = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputOuter);
        return;
    }
    if (splitData.hOutputInner != 1) {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputOuter);
        return;
    }
    splitData.wOutputOuter++;
    splitData.wOutputInner = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputOuter);
}

void AdaptiveAvgPool3dGradTilingBigKernel::SplitUnalignDHW()
{
    splitData.highAxisInner =
        std::min<int64_t>(baseData.inputNCSize, baseData.proDataNumInOneBeatT2);
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;
    splitData.dOutputInner = gradOutputD;

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);

    while (splitData.hOutputInner != 1 ||
           splitData.dOutputInner != 1 ||
           splitData.wOutputInner > baseData.proDataNumInOneBeatT2) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentDWH();
        } else {
            return;
        }
    }

    splitData.wOutputInner =
        std::min<int64_t>(gradOutputW, baseData.proDataNumInOneBeatT2);
}

void AdaptiveAvgPool3dGradTilingBigKernel::SearchBestTiling()
{
    if (TrySplitNC()) {
        return;
    }

    SplitAlignDHW();
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return;
    }

    SplitUnalignDHW();
}

void AdaptiveAvgPool3dGradTilingBigKernel::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    {
        const int64_t tempWOutputTail = gradOutputW % splitData.wOutputInner;
        splitData.wOutputTail = tempWOutputTail == 0 ? splitData.wOutputInner : tempWOutputTail;
    }

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    {
        const int64_t tempHOutputTail = gradOutputH % splitData.hOutputInner;
        splitData.hOutputTail = tempHOutputTail == 0 ? splitData.hOutputInner : tempHOutputTail;
    }

    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    {
        const int64_t tempDOutputTail = gradOutputD % splitData.dOutputInner;
        splitData.dOutputTail = tempDOutputTail == 0 ? splitData.dOutputInner : tempDOutputTail;
    }

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    {
        const int64_t tempHighAxisTail = baseData.inputNCSize % splitData.highAxisInner;
        splitData.highAxisTail = tempHighAxisTail == 0 ? splitData.highAxisInner : tempHighAxisTail;
    }
}

void AdaptiveAvgPool3dGradTilingBigKernel::DoBlockTiling()
{
    splitData.totalBaseBlockNum =
        splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter * splitData.dOutputOuter;

    splitData.normalCoreProcessNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum -
        splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void AdaptiveAvgPool3dGradTilingBigKernel::SetTilingData()
{
    tilingData->dInput = gradInputD;
    tilingData->hInput = gradInputH;
    tilingData->wInput = gradInputW;

    tilingData->dOutput = gradOutputD;
    tilingData->hOutput = gradOutputH;
    tilingData->wOutput = gradOutputW;

    tilingData->highAxisInner = splitData.highAxisInner;
    tilingData->highAxisTail = splitData.highAxisTail;
    tilingData->highAxisOuter = splitData.highAxisOuter;

    tilingData->dOutputInner = splitData.dOutputInner;
    tilingData->dOutputTail = splitData.dOutputTail;
    tilingData->dOutputOuter = splitData.dOutputOuter;

    tilingData->hOutputInner = splitData.hOutputInner;
    tilingData->hOutputTail = splitData.hOutputTail;
    tilingData->hOutputOuter = splitData.hOutputOuter;

    tilingData->wOutputInner = splitData.wOutputInner;
    tilingData->wOutputTail = splitData.wOutputTail;
    tilingData->wOutputOuter = splitData.wOutputOuter;

    tilingData->normalCoreProcessNum = splitData.normalCoreProcessNum;
    tilingData->tailCoreProcessNum = splitData.tailCoreProcessNum;
    tilingData->usedCoreNum = splitData.usedCoreNum;

    tilingData->outputBufferSize = splitData.outputBufferSize;
    tilingData->gradInputBufferSize = splitData.gradInputBufferSize;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::GetWorkspaceSize()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dGradTilingBigKernel::GetTilingKey() const
{
    const int64_t outDataCount =
        inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    const uint32_t idxDtype =
        outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    const uint32_t isChannelLast = 0;
    const uint32_t isSimt = 0;
    const uint32_t isCheckRange = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange);
}

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradTilingBigKernel, 10);
} // namespace optiling