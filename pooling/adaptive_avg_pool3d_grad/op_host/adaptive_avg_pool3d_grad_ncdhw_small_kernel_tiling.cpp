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
#include <iostream>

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

    // N*C
    baseData.inputNCSize = gradOutputN * gradOutputC;
}

void AdaptiveAvgPool3dGradTilingBigKernel::DoBufferCalculate()
{
    const int64_t transRowAlign = TRANS_ADDR_LEN;                // 16
    const int64_t transColAlign = baseData.maxDataNumInOneBlock; // fp32=8, fp16/bf16=16

    // 当前输出 tile 反推覆盖到的 gradInput patch 尺寸
    const int64_t dInputInner =
        Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD) + 1;
    const int64_t hInputInner =
        Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    const int64_t wInputInner =
        Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;

    // ===== 1) CopyIn / TransInput 使用的输入矩阵 =====
    // CopyIn 后 UB 中布局目标：
    // [highAxisAligned][dInputInner * hInputInner * wInputInnerAligned]
    const int64_t highAxisInnerAligned =
        Ops::Base::CeilAlign(splitData.highAxisInner, transRowAlign);
    const int64_t wInputInnerAligned =
        Ops::Base::CeilAlign(wInputInner, transColAlign);

    const int64_t inputColNum =
        dInputInner * hInputInner * wInputInnerAligned;
    const int64_t inputColNumAligned =
        Ops::Base::CeilAlign(inputColNum, transColAlign);

    const int64_t inputTransposeFriendlyElemCnt =
        highAxisInnerAligned * inputColNumAligned;

    // gradInputQue_ / transQue_ 都按这个大小申请
    splitData.gradInputBufferSize =
        inputTransposeFriendlyElemCnt * baseData.inputBytes;

    // ===== 2) TransOut / CopyOut 使用的输出矩阵 =====
    // 中间计算（先占位）约定输出布局为 [ROW][NC]
    // 其中：
    //   ROW = dOutputInner * hOutputInner * wOutputInnerAligned
    // 为了能直接喂 TransOut：
    //   rowNum 需要按 16 对齐
    const int64_t wOutputInnerAligned =
        Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);
    const int64_t outputRowNum =
        splitData.dOutputInner * splitData.hOutputInner * wOutputInnerAligned;
    const int64_t outputRowNumAligned =
        Ops::Base::CeilAlign(outputRowNum, transRowAlign);

    // outputQue_ 存的还是 T，不混 float
    // 矩阵语义：[outputRowNumAligned][highAxisInnerAligned]
    // 实际元素总数一样是 row * col
    splitData.outputBufferSize =
        outputRowNumAligned * highAxisInnerAligned * baseData.inputBytes;

    // ===== 3) 总 buffer =====
    // 当前 kernel 使用 3 组 queue：
    //  - gradInputQue_ : BUFFER_NUM=2
    //  - transQue_     : BUFFER_NUM=2
    //  - outputQue_    : BUFFER_NUM=2
    const int64_t oneBufferGroupSize =
        splitData.gradInputBufferSize + splitData.gradInputBufferSize + splitData.outputBufferSize + splitData.outputBufferSize;
    splitData.totalBufferSize = oneBufferGroupSize * DOUBLE;
    int64_t inputBytes =
        highAxisAligned_ * inputColNum_ * sizeof(T);

    int64_t wStageBytes =
        highAxisAligned_ *
        (dGradInputActual_ * hGradInputActual_ *
        CeilAlign(wOutputActual_, (int64_t)MAX_DATA_NUM_IN_ONE_BLOCK)) * sizeof(T);

    int64_t hStageBytes =
        highAxisAligned_ *
        (dGradInputActual_ * hOutputActual_ *
        CeilAlign(wOutputActual_, (int64_t)MAX_DATA_NUM_IN_ONE_BLOCK)) * sizeof(T);

    int64_t dStageBytes =
        highAxisAligned_ * outputRowNumAligned_ * sizeof(T);

    std::cout << "[UBCheck] inputBytes=" << inputBytes
            << ", wStageBytes=" << wStageBytes
            << ", hStageBytes=" << hStageBytes
            << ", dStageBytes=" << dStageBytes
            << ", gradInputBufferSize_=" << splitData.gradInputBufferSize
            << ", outputBufferSize_=" << splitData.outputBufferSize
            << std::endl;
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