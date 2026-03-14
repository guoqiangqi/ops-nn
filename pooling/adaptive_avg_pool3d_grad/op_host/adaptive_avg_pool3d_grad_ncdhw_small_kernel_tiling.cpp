/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.cpp
 * \brief
 */
#include "adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.h"

namespace optiling {
using namespace AdaptiveAvgPool3dGradOp;

namespace {
constexpr int64_t FLOAT16_SIZE = 2;
constexpr int64_t FLOAT32_SIZE = 4;
constexpr int64_t UB_RESERVED_SIZE = 0;
constexpr int64_t UB_TEMP_BUFF_SIZE = 0;
constexpr int64_t TRANS_ADDR_LEN = 16;
constexpr int64_t SMALL_KERNEL_SIZE_LIMIT = 128;
constexpr int64_t DOUBLE_BUFFER = 1;
}  // namespace

void AdaptiveAvgPool3dGradTilingSmallKernel::InitializationVars()
{
    // 与 big-kernel 统一语义：
    // dInput/hInput/wInput   -> y_grad
    // dOutput/hOutput/wOutput -> x_grad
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
    baseData.inputBytes = (inputData.inputDtype == ge::DT_FLOAT) ? FLOAT32_SIZE : FLOAT16_SIZE;
    baseData.availableUb = ubSize_ - UB_RESERVED_SIZE - UB_TEMP_BUFF_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = coreNum_;

    baseData.maxDataNumInOneBlockT = baseData.ubBlockSize / baseData.inputBytes;
    baseData.maxDataNumInOneBlockF = baseData.ubBlockSize / FLOAT32_SIZE;
    baseData.floatVfLen = baseData.vRegSize / FLOAT32_SIZE;
    baseData.inputNCSize = gradOutputN * gradOutputC;

    // small-kernel 判定仍基于单个 y_grad window 覆盖到的 x_grad kernel size
    kernelD = Ops::Base::CeilDiv(gradOutputD, gradInputD);
    kernelH = Ops::Base::CeilDiv(gradOutputH, gradInputH);
    kernelW = Ops::Base::CeilDiv(gradOutputW, gradInputW);
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsCapable()
{
    InitializationVars();

    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }
    if (baseData.inputNCSize <= 0) {
        return false;
    }
    if (kernelD <= 0 || kernelH <= 0 || kernelW <= 0) {
        return false;
    }
    if (kernelD * kernelH * kernelW >= SMALL_KERNEL_SIZE_LIMIT) {
        return false;
    }
    if (baseData.inputNCSize < (baseData.floatVfLen / 2)) {
        return false;
    }

    // 与 big-kernel 统一：d/h/w inner 表示 x_grad owner tile
    splitData.highAxisInner = std::min(baseData.inputNCSize, baseData.floatVfLen);
    splitData.dOutputInner = gradOutputD;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalCoverInputSpan(
    int64_t outOwnerInner, int64_t gradInputSize, int64_t gradOutputSize) const
{
    // 这和 big-kernel DoBufferCalculate 语义一致：
    // 给定 x_grad owner tile 大小，反推覆盖的 y_grad 读域上界
    return Ops::Base::CeilDiv(outOwnerInner * gradInputSize, gradOutputSize) + 1;
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalWInputAlignT(int64_t wInputInner) const
{
    return Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlockT);
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalWInputAlignF(int64_t wInputInner) const
{
    return Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlockF);
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::CalWOutputAlignF(int64_t wOutputInner) const
{
    return Ops::Base::CeilAlign(wOutputInner, baseData.maxDataNumInOneBlockF);
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBufferCalculate()
{
    // 注意：
    // dOutputInner/hOutputInner/wOutputInner 是 x_grad owner tile
    // 覆盖的 y_grad slab 是 dInputInner/hInputInner/wInputInner
    int64_t dInputInner = CalCoverInputSpan(splitData.dOutputInner, gradInputD, gradOutputD);
    int64_t hInputInner = CalCoverInputSpan(splitData.hOutputInner, gradInputH, gradOutputH);
    int64_t wInputInner = CalCoverInputSpan(splitData.wOutputInner, gradInputW, gradOutputW);

    int64_t wInputAlignT = CalWInputAlignT(wInputInner);
    int64_t wInputAlignF = CalWInputAlignF(wInputInner);
    int64_t wOutputAlignF = CalWOutputAlignF(splitData.wOutputInner);

    int64_t inputRows = dInputInner * hInputInner * wInputAlignF;     // y_grad cover rows
    int64_t outputRows = splitData.dOutputInner * splitData.hOutputInner * wOutputAlignF; // x_grad tile rows

    int64_t inputRowsAlign16 = Ops::Base::CeilAlign(inputRows, TRANS_ADDR_LEN);
    int64_t outputRowsAlign16 = Ops::Base::CeilAlign(outputRows, TRANS_ADDR_LEN);
    int64_t maxRowsAlign16 = std::max(inputRowsAlign16, outputRowsAlign16);

    // gradBufferSize: 从 GM copy in 的 y_grad cover 区，按 T 存
    splitData.gradBufferSize =
        splitData.highAxisInner * dInputInner * hInputInner * wInputAlignT * baseData.inputBytes;

    // outputBufferSize: TransOut 后准备写回 x_grad owner tile，按 T 存
    splitData.outputBufferSize =
        splitData.highAxisInner * outputRowsAlign16 * baseData.inputBytes;

    // avgValueBufferSize: tempBuf0/tempBuf1/tempBuf2 都按 float 算
    splitData.avgValueBufferSize =
        splitData.highAxisInner * maxRowsAlign16 * FLOAT32_SIZE;

    splitData.totalBufferSize =
        (splitData.gradBufferSize + splitData.outputBufferSize + splitData.avgValueBufferSize * 3) * DOUBLE_BUFFER;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetUBSize() const
{
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetTargetCoreNum() const
{
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    int64_t tmpHighAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpDOutputOuter * tmpHOutputOuter * tmpWOutputOuter * tmpHighAxisOuter >= baseData.coreUsedForBestPerformance;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::BinarySearchOneFactor(int64_t& factor, char dimTag)
{
    if (factor <= 1) {
        return;
    }

    int64_t left = 1;
    int64_t right = factor;
    int64_t best = 1;

    while (left <= right) {
        int64_t mid = left + (right - left) / 2;
        int64_t backup = factor;
        factor = mid;

        switch (dimTag) {
            case 'd':
                splitData.dOutputInner = factor;
                break;
            case 'h':
                splitData.hOutputInner = factor;
                break;
            case 'w':
                splitData.wOutputInner = factor;
                break;
            default:
                factor = backup;
                return;
        }

        DoBufferCalculate();
        if (IsMeetUBSize()) {
            best = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
        factor = backup;
    }

    factor = best;
    switch (dimTag) {
        case 'd':
            splitData.dOutputInner = factor;
            break;
        case 'h':
            splitData.hOutputInner = factor;
            break;
        case 'w':
            splitData.wOutputInner = factor;
            break;
        default:
            break;
    }
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::TrySplitNC()
{
    splitData.wOutputInner = gradOutputW;
    splitData.hOutputInner = gradOutputH;
    splitData.dOutputInner = gradOutputD;
    splitData.highAxisInner = Ops::Base::CeilDiv(baseData.inputNCSize, baseData.coreUsedForBestPerformance);

    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }

    splitData.highAxisInner = 1;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = baseData.inputNCSize;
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

void AdaptiveAvgPool3dGradTilingSmallKernel::SearchBestTiling()
{
    if (TrySplitNC()) {
        return;
    }

    splitData.highAxisInner = std::min(baseData.inputNCSize, baseData.floatVfLen);
    splitData.dOutputInner = gradOutputD;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    DoBufferCalculate();
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return;
    }

    BinarySearchOneFactor(splitData.wOutputInner, 'w');
    DoBufferCalculate();
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return;
    }

    BinarySearchOneFactor(splitData.hOutputInner, 'h');
    DoBufferCalculate();
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return;
    }

    BinarySearchOneFactor(splitData.dOutputInner, 'd');
    DoBufferCalculate();

    if (splitData.wOutputInner < 1) {
        splitData.wOutputInner = 1;
    }
    if (splitData.hOutputInner < 1) {
        splitData.hOutputInner = 1;
    }
    if (splitData.dOutputInner < 1) {
        splitData.dOutputInner = 1;
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    int64_t tempWOutputTail = gradOutputW % splitData.wOutputInner;
    splitData.wOutputTail = (tempWOutputTail == 0) ? splitData.wOutputInner : tempWOutputTail;

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    int64_t tempHOutputTail = gradOutputH % splitData.hOutputInner;
    splitData.hOutputTail = (tempHOutputTail == 0) ? splitData.hOutputInner : tempHOutputTail;

    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    int64_t tempDOutputTail = gradOutputD % splitData.dOutputInner;
    splitData.dOutputTail = (tempDOutputTail == 0) ? splitData.dOutputInner : tempDOutputTail;

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    int64_t tempHighAxisTail = baseData.inputNCSize % splitData.highAxisInner;
    splitData.highAxisTail = (tempHighAxisTail == 0) ? splitData.highAxisInner : tempHighAxisTail;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBlockTiling()
{
    splitData.totalBaseBlockNum =
        splitData.highAxisOuter * splitData.dOutputOuter * splitData.hOutputOuter * splitData.wOutputOuter;

    splitData.normalCoreProcessNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);

    splitData.usedCoreNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);

    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum -
        splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SetTilingData()
{
    // 与 big-kernel 对齐：
    // dInput = y_grad dims
    // dOutput = x_grad dims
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
    tilingData->gradBufferSize = splitData.gradBufferSize;
    tilingData->avgValueBufferSize = splitData.avgValueBufferSize;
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
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isSimt = 0;
    uint32_t isChannelLast = 0;
    uint32_t isCheckRange = 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange);
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradTilingSmallKernel, 11);

}  // namespace optiling