/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_grad_tiling.cpp
 * \brief
 *
 */

#include "adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.h"
#include <algorithm>
#include <sstream>

namespace optiling {
using namespace AdaptiveAvgPool3dGradOp;

constexpr uint64_t TRANS_ADDR_LEN = 16;
constexpr uint64_t BUFFER_NUM = 1;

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
    baseData.maxDataNumInOneBlock = oneBlockNum;
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.inputBytes;

    baseData.inputNCSize = gradOutputN * gradOutputC;
}

void AdaptiveAvgPool3dGradTilingBigKernel::DoBufferCalculate()
{
    splitData.inputQueBufferSize = 0;
    splitData.transQueBufferSize = 0;
    splitData.transOutQueBufferSize = 0;
    splitData.computeSrcBufferSize = 0;
    splitData.computeAccumBufferSize = 0;
    splitData.totalBufferSize = 0;

    const int64_t transRowAlign = TRANS_ADDR_LEN;
    const int64_t transColAlign = baseData.maxDataNumInOneBlock;
    const int64_t queueAlign = baseData.ubBlockSize;
    const int64_t fp32Bytes = FLOAT32_SIZE;
    const bool needFp32Scratch = (inputData.inputDtype != ge::DT_FLOAT);

    // 根据当前 output tile 估算需要覆盖的 gradInput patch
    const int64_t dInputInner =
        Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD) + 1;
    const int64_t hInputInner =
        Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    const int64_t wInputInner =
        Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;

    const int64_t highAxisInnerAligned = splitData.highAxisInner;
    const int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, transColAlign);
    const int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, transColAlign);

    const int64_t inputColNum = dInputInner * hInputInner * wInputInnerAligned;
    const int64_t inputBytes = highAxisInnerAligned * inputColNum * baseData.inputBytes;
    const int64_t transInputBytes = inputColNum * highAxisInnerAligned * baseData.inputBytes;

    const int64_t outputRowNum =
        splitData.dOutputInner * splitData.hOutputInner * wOutputInnerAligned;
    const int64_t outputRowNumAligned = Ops::Base::CeilAlign(outputRowNum, transRowAlign);
    const int64_t outputBytes =
        outputRowNumAligned * highAxisInnerAligned * baseData.inputBytes;

    const int64_t rawInputQueBufferSize = std::max(inputBytes, transInputBytes);
    const int64_t rawTransQueBufferSize = std::max(transInputBytes, outputBytes);
    const int64_t rawTransOutQueBufferSize = outputBytes;

    splitData.inputQueBufferSize =
        Ops::Base::CeilAlign(rawInputQueBufferSize, queueAlign);
    splitData.transQueBufferSize =
        Ops::Base::CeilAlign(rawTransQueBufferSize, queueAlign);
    splitData.transOutQueBufferSize =
        Ops::Base::CeilAlign(rawTransOutQueBufferSize, queueAlign);

    // 只有 half / bfloat16 才预算 fp32 scratch
    if (needFp32Scratch) {
        splitData.computeSrcBufferSize =
            Ops::Base::CeilAlign(
                (splitData.transQueBufferSize / baseData.inputBytes) * fp32Bytes,
                queueAlign);

        splitData.computeAccumBufferSize =
            Ops::Base::CeilAlign(
                (splitData.transOutQueBufferSize / baseData.inputBytes) * fp32Bytes,
                queueAlign);
    }

    splitData.totalBufferSize =
        BUFFER_NUM * (
            splitData.inputQueBufferSize +
            splitData.transQueBufferSize +
            splitData.transOutQueBufferSize
        ) +
        splitData.computeSrcBufferSize +
        splitData.computeAccumBufferSize;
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

    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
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
    const int64_t tmpHighAxisOutputOuter =
        Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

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
    // fast path:
    // fixed NC = one full-lane, D/H/W 全开
    InitUbFactor();
    return IsMeetUBSize() && IsMeetTargetCoreNum();
}

void AdaptiveAvgPool3dGradTilingBigKernel::InitUbFactor()
{
    // 仿 adaptive_max_pool3d_para_pool:
    // highAxis 固定 lane，D/H/W 从 full tile 开始
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.dOutputInner = gradOutputD;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;
}

void AdaptiveAvgPool3dGradTilingBigKernel::BinarySearchUbFactor(int64_t& factor)
{
    if (factor <= 1) {
        return;
    }

    int64_t left = 1;
    int64_t right = factor;
    int64_t bestSplit = 1;

    while (left <= right) {
        const int64_t mid = left + (right - left) / 2;
        factor = mid;

        if (IsMeetUBSize()) {
            bestSplit = mid;
            left = mid + 1; // 找最大的可行 inner
        } else {
            right = mid - 1;
        }
    }

    factor = bestSplit;
}

void AdaptiveAvgPool3dGradTilingBigKernel::SearchUbFactor()
{
    if (IsMeetUBSize()) {
        return;
    }

    // 仿 adaptive_max_pool3d_para_pool，按 D -> H -> W 顺序收缩
    BinarySearchUbFactor(splitData.dOutputInner);
    if (IsMeetUBSize()) {
        return;
    }

    BinarySearchUbFactor(splitData.hOutputInner);
    if (IsMeetUBSize()) {
        return;
    }

    BinarySearchUbFactor(splitData.wOutputInner);
}

void AdaptiveAvgPool3dGradTilingBigKernel::CalcSearchBlockInfo(
    int64_t& totalOuter,
    int64_t& blockFactor,
    int64_t& useCoreNum) const
{
    const int64_t dOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    const int64_t hOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    const int64_t wOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t highOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    totalOuter = highOuter * dOuter * hOuter * wOuter;
    blockFactor = Ops::Base::CeilDiv(totalOuter, baseData.totalCoreNum);
    useCoreNum = Ops::Base::CeilDiv(totalOuter, blockFactor);
}

void AdaptiveAvgPool3dGradTilingBigKernel::SearchOuterSingle(int64_t& factor)
{
    if (factor <= 1) {
        return;
    }

    while (factor > 1) {
        int64_t totalOuter = 0;
        int64_t lastBlockFactor = 0;
        int64_t useCoreNum = 0;
        CalcSearchBlockInfo(totalOuter, lastBlockFactor, useCoreNum);

        if (useCoreNum >= baseData.totalCoreNum) {
            break;
        }

        factor -= 1;

        int64_t newTotalOuter = 0;
        int64_t newBlockFactor = 0;
        int64_t newUseCoreNum = 0;
        CalcSearchBlockInfo(newTotalOuter, newBlockFactor, newUseCoreNum);

        if (newBlockFactor > lastBlockFactor) {
            factor += 1;
            break;
        }
    }
}

void AdaptiveAvgPool3dGradTilingBigKernel::SearchOuter()
{
    int64_t totalOuter = 0;
    int64_t blockFactor = 0;
    int64_t useCoreNum = 0;
    CalcSearchBlockInfo(totalOuter, blockFactor, useCoreNum);

    if (useCoreNum >= baseData.totalCoreNum) {
        return;
    }

    SearchOuterSingle(splitData.dOutputInner);
    CalcSearchBlockInfo(totalOuter, blockFactor, useCoreNum);
    if (useCoreNum >= baseData.totalCoreNum) {
        return;
    }

    SearchOuterSingle(splitData.hOutputInner);
    CalcSearchBlockInfo(totalOuter, blockFactor, useCoreNum);
    if (useCoreNum >= baseData.totalCoreNum) {
        return;
    }

    SearchOuterSingle(splitData.wOutputInner);
}

void AdaptiveAvgPool3dGradTilingBigKernel::SearchBestTiling()
{
    // 1) fast path：fixed NC + full DHW
    if (TrySplitNC()) {
        return;
    }

    // 2) 固定 highAxisInner 为一个 lane，只搜索 D/H/W
    InitUbFactor();

    // 先为了 UB fit 搜最大可行 D/H/W inner
    SearchUbFactor();

    // UB 满足后，再为了铺核继续优化 outer
    if (IsMeetUBSize()) {
        SearchOuter();
    }
}

void AdaptiveAvgPool3dGradTilingBigKernel::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    splitData.wOutputTail =
        (gradOutputW % splitData.wOutputInner == 0) ? splitData.wOutputInner :
                                                      (gradOutputW % splitData.wOutputInner);

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    splitData.hOutputTail =
        (gradOutputH % splitData.hOutputInner == 0) ? splitData.hOutputInner :
                                                      (gradOutputH % splitData.hOutputInner);

    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    splitData.dOutputTail =
        (gradOutputD % splitData.dOutputInner == 0) ? splitData.dOutputInner :
                                                      (gradOutputD % splitData.dOutputInner);

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    splitData.highAxisTail =
        (baseData.inputNCSize % splitData.highAxisInner == 0) ? splitData.highAxisInner :
                                                                (baseData.inputNCSize % splitData.highAxisInner);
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
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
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

    tilingData->inputQueBufferSize = splitData.inputQueBufferSize;
    tilingData->transQueBufferSize = splitData.transQueBufferSize;
    tilingData->transOutQueBufferSize = splitData.transOutQueBufferSize;
}

void AdaptiveAvgPool3dGradTilingBigKernel::PrintSplitData() const
{
    OP_LOGD("AdaptiveAvgPool3dGradNCDHW", "[AdaptiveAvgPool3dGradNCDHW] PrintSplitData start running");

    std::ostringstream info;
    info << "baseData.availableUb: " << baseData.availableUb << std::endl;

    info << "splitData.highAxisInner: " << splitData.highAxisInner << std::endl;
    info << "splitData.highAxisTail: " << splitData.highAxisTail << std::endl;
    info << "splitData.highAxisOuter: " << splitData.highAxisOuter << std::endl;

    info << "splitData.dOutputInner: " << splitData.dOutputInner << std::endl;
    info << "splitData.dOutputTail: " << splitData.dOutputTail << std::endl;
    info << "splitData.dOutputOuter: " << splitData.dOutputOuter << std::endl;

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

    info << "splitData.inputQueBufferSize: " << splitData.inputQueBufferSize << std::endl;
    info << "splitData.transQueBufferSize: " << splitData.transQueBufferSize << std::endl;
    info << "splitData.transOutQueBufferSize: " << splitData.transOutQueBufferSize << std::endl;
    info << "splitData.computeSrcBufferSize: " << splitData.computeSrcBufferSize << std::endl;
    info << "splitData.computeAccumBufferSize: " << splitData.computeAccumBufferSize << std::endl;
    info << "splitData.totalBufferSize: " << splitData.totalBufferSize << std::endl;

    OP_LOGI("AdaptiveAvgPool3dGradNCDHW", "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool3dGradTilingBigKernel::DoOpTiling()
{
    DoUBTiling();

    if (splitData.totalBufferSize > baseData.availableUb) {
        OP_LOGE("AdaptiveAvgPool3dGradNCDHW",
            "Tiling failed: totalBufferSize[%ld] > availableUb[%ld], "
            "highAxisInner[%ld], dOutputInner[%ld], hOutputInner[%ld], wOutputInner[%ld]",
            splitData.totalBufferSize,
            baseData.availableUb,
            splitData.highAxisInner,
            splitData.dOutputInner,
            splitData.hOutputInner,
            splitData.wOutputInner);
        return ge::GRAPH_FAILED;
    }

    DoBlockTiling();
    SetTilingData();
    PrintSplitData();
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
    const uint32_t isSimt = 0;
    const uint32_t isChannelLast = 0;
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