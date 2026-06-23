/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS", BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool2d_grad_nchw_small_kernel_tiling.cpp
 * \brief
 */

#include "adaptive_avg_pool2d_grad_nchw_small_kernel_tiling.h"
#include <algorithm>
#include <sstream>
#include <vector>

namespace optiling {
using namespace AdaptiveAvgPool2dGradOp;

constexpr int64_t TRANS_ADDR_LEN = 16;
constexpr int64_t BUFFER_NUM = 2;
constexpr int64_t KERNEL_SIZE_MAX = 256;
constexpr int64_t HIGH_THRESHOLD = 128;
constexpr int64_t WINSIZE_THRESHOLD = 16;
constexpr int64_t INPUTW_FLOAT_THRESHOLD = 8;
constexpr int64_t INPUTW_BFLOAT_THRESHOLD = 16;
constexpr int64_t LIMIT = 1;

static inline int64_t ShrinkInnerStrict(int64_t total, int64_t curInner)
{
    if (curInner <= LIMIT) {
        return LIMIT;
    }

    const int64_t curOuter = Ops::Base::CeilDiv(total, curInner);
    int64_t nextInner = Ops::Base::CeilDiv(total, curOuter + 1);

    if (nextInner >= curInner) {
        nextInner = curInner - 1;
    }

    return std::max<int64_t>(static_cast<int64_t>(LIMIT), nextInner);
}

void AdaptiveAvgPool2dGradTilingSmallKernel::InitializationVars()
{
    gradInputN = inputData_.nGrad;
    gradInputC = inputData_.cGrad;
    gradInputH = inputData_.hGrad;
    gradInputW = inputData_.wGrad;

    gradOutputN = inputData_.nX;
    gradOutputC = inputData_.cX;
    gradOutputH = inputData_.hX;
    gradOutputW = inputData_.wX;

    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = inputData_.inputDtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE;
    baseData.availableUb = ubSize_ - UB_RESVERVED_SIZE - UB_TEMP_BUFF_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;
    baseData.maxDataNumInOneBlock = baseData.ubBlockSize / baseData.inputBytes;
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.inputBytes;
    baseData.inputNCSize = gradOutputN * gradOutputC;
}

void AdaptiveAvgPool2dGradTilingSmallKernel::DoBufferCalculate()
{
    splitData.inputQueBufferSize = 0;
    splitData.transQueBufferSize = 0;
    splitData.transOutQueBufferSize = 0;
    splitData.totalBufferSize = 0;

    const int64_t transRowAlign = TRANS_ADDR_LEN;
    const int64_t transColAlign = baseData.maxDataNumInOneBlock;

    const int64_t hInputInner =
        Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    const int64_t wInputInner =
        Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;

    const int64_t highAxisInner = splitData.highAxisInner;
    const int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, transColAlign);
    const int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, transColAlign);

    const int64_t inputColNum = hInputInner * wInputInnerAligned;
    const int64_t inputElemNum = highAxisInner * inputColNum;
    const int64_t inputBytes = inputElemNum * baseData.inputBytes;

    const int64_t outputRowNum = splitData.hOutputInner * wOutputInnerAligned;
    const int64_t outputRowNumAligned = Ops::Base::CeilAlign(outputRowNum, transRowAlign);
    const int64_t outputElemNum = outputRowNumAligned * highAxisInner;

    const int64_t transQueBytes = std::max(inputElemNum, outputElemNum) * FLOAT32_SIZE;
    const int64_t transOutQueBytes = outputElemNum * FLOAT32_SIZE;

    splitData.inputQueBufferSize = Ops::Base::CeilAlign(inputBytes, baseData.ubBlockSize);
    splitData.transQueBufferSize = Ops::Base::CeilAlign(transQueBytes, baseData.ubBlockSize);
    splitData.transOutQueBufferSize = Ops::Base::CeilAlign(transOutQueBytes, baseData.ubBlockSize);

    splitData.totalBufferSize =
        BUFFER_NUM * (splitData.inputQueBufferSize +
                      splitData.transQueBufferSize +
                      splitData.transOutQueBufferSize);
}

bool AdaptiveAvgPool2dGradTilingSmallKernel::IsCapable()
{
    InitializationVars();

    const bool preferSimtInputAsGradY =
        gradInputH > gradOutputH &&
        gradInputW <= gradOutputW &&
        gradInputW <= 4 &&
        (gradInputH >= gradOutputH * 4 || gradOutputH <= 64);

    const bool preferSimtOutputAsGradY =
        gradOutputH > gradInputH &&
        gradOutputW <= gradInputW &&
        gradOutputW <= 4 &&
        (gradOutputH >= gradInputH * 4 || gradInputH <= 64);

    if (preferSimtInputAsGradY || preferSimtOutputAsGradY) {
        return false;
    }

    kernelH = Ops::Base::CeilDiv(gradOutputH, gradInputH);
    kernelW = Ops::Base::CeilDiv(gradOutputW, gradInputW);

    if (kernelH * kernelW >= KERNEL_SIZE_MAX ||
        baseData.inputNCSize < HIGH_THRESHOLD ||
        gradInputW * gradInputH < WINSIZE_THRESHOLD) {
        return false;
    }

    if (inputData_.inputDtype == ge::DT_FLOAT) {
        if (gradInputW < INPUTW_FLOAT_THRESHOLD) {
            return false;
        }
    } else {
        if (gradInputW < INPUTW_BFLOAT_THRESHOLD) {
            return false;
        }
    }

    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.hOutputInner = LIMIT;
    splitData.wOutputInner = LIMIT;
    DoBufferCalculate();

    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool2dGradTilingSmallKernel::IsMeetTargetCoreNum()
{
    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    const int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter >=
           baseData.coreUsedForBestPerformance;
}

bool AdaptiveAvgPool2dGradTilingSmallKernel::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool2dGradTilingSmallKernel::TrySplitNC()
{
    splitData.wOutputInner = gradOutputW;
    splitData.hOutputInner = gradOutputH;
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;

    return IsMeetUBSize() && IsMeetTargetCoreNum();
}

void AdaptiveAvgPool2dGradTilingSmallKernel::DynamicAdjustmentHW()
{
    if (splitData.hOutputInner > LIMIT) {
        splitData.hOutputInner = ShrinkInnerStrict(gradOutputH, splitData.hOutputInner);
        return;
    }

    if (splitData.wOutputInner > LIMIT) {
        splitData.wOutputInner = ShrinkInnerStrict(gradOutputW, splitData.wOutputInner);
        return;
    }
}

void AdaptiveAvgPool2dGradTilingSmallKernel::SplitUnalignHW()
{
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    while (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
        const int64_t oldH = splitData.hOutputInner;
        const int64_t oldW = splitData.wOutputInner;

        DynamicAdjustmentHW();

        if (oldH == splitData.hOutputInner &&
            oldW == splitData.wOutputInner) {
            break;
        }
    }

    DoBufferCalculate();
}

void AdaptiveAvgPool2dGradTilingSmallKernel::SearchBestTiling()
{
    if (TrySplitNC()) {
        return;
    }

    const bool preferHReduceWExpand =
        inputData_.inputDtype != ge::DT_FLOAT &&
        gradInputH > gradOutputH * 2 &&
        gradInputH <= gradOutputH * 4 &&
        gradOutputW > gradInputW &&
        gradOutputW >= gradInputW * 3 / 2 &&
        gradOutputW <= gradInputW * 3 &&
        gradInputW >= INPUTW_BFLOAT_THRESHOLD;

    if (preferHReduceWExpand && gradOutputH * gradOutputW <= 200000) {
        splitData.highAxisInner = baseData.proDataNumInOneBeatT2;

        int64_t bestHOutputInner = 0;
        int64_t bestWOutputInner = 0;
        int64_t bestCost = 0x7fffffffffffffffLL;
        int64_t bestBlockNum = 0;
        int64_t bestBufferSize = 0;

        const int64_t highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
        const int64_t targetBlockNum = baseData.coreUsedForBestPerformance;

        for (int64_t hOutputInner = LIMIT; hOutputInner <= gradOutputH; ++hOutputInner) {
            for (int64_t wOutputInner = LIMIT; wOutputInner <= gradOutputW; ++wOutputInner) {
                splitData.hOutputInner = hOutputInner;
                splitData.wOutputInner = wOutputInner;
                DoBufferCalculate();

                if (splitData.totalBufferSize > baseData.availableUb) {
                    continue;
                }

                const int64_t hOutputOuter = Ops::Base::CeilDiv(gradOutputH, hOutputInner);
                const int64_t wOutputOuter = Ops::Base::CeilDiv(gradOutputW, wOutputInner);
                const int64_t blockNum = highAxisOuter * hOutputOuter * wOutputOuter;

                if (blockNum < targetBlockNum) {
                    continue;
                }

                const int64_t oneBufferSize =
                    splitData.inputQueBufferSize +
                    splitData.transQueBufferSize +
                    splitData.transOutQueBufferSize;

                const int64_t blockOverhead = baseData.ubBlockSize * 64;
                const int64_t blockPenalty = blockNum > targetBlockNum * 8 ?
                    (blockNum - targetBlockNum * 8) * baseData.ubBlockSize * 4 : 0;
                const int64_t hTileBonus = hOutputInner * baseData.ubBlockSize * 2;
                const int64_t cost = blockNum * (oneBufferSize + blockOverhead) + blockPenalty - hTileBonus;

                if (bestHOutputInner == 0 ||
                    cost < bestCost ||
                    (cost == bestCost && splitData.totalBufferSize < bestBufferSize) ||
                    (cost == bestCost && splitData.totalBufferSize == bestBufferSize && blockNum < bestBlockNum)) {
                    bestCost = cost;
                    bestBlockNum = blockNum;
                    bestBufferSize = splitData.totalBufferSize;
                    bestHOutputInner = hOutputInner;
                    bestWOutputInner = wOutputInner;
                }
            }
        }

        if (bestHOutputInner > 0) {
            splitData.hOutputInner = bestHOutputInner;
            splitData.wOutputInner = bestWOutputInner;
            DoBufferCalculate();
            return;
        }
    }

    const int64_t baseHighAxis = baseData.proDataNumInOneBeatT2;
    std::vector<int64_t> highAxisCandidates;
    if (baseData.inputBytes == FLOAT16_SIZE) {
        highAxisCandidates = {baseHighAxis, baseHighAxis / 2, baseHighAxis / 4};
    } else {
        highAxisCandidates = {baseHighAxis, baseHighAxis / 2, baseHighAxis / 4};
    }
    std::sort(highAxisCandidates.begin(), highAxisCandidates.end());
    highAxisCandidates.erase(
        std::unique(highAxisCandidates.begin(), highAxisCandidates.end()), highAxisCandidates.end());

    static const std::vector<int64_t> hCandidates = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64};
    static const std::vector<int64_t> wCandidates = {1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32};

    int64_t bestH = 0;
    int64_t bestW = 0;
    int64_t bestHA = baseHighAxis;
    int64_t bestCost = 0x7fffffffffffffffLL;
    int64_t bestBlocks = 0;

    for (int64_t highVal : highAxisCandidates) {
        if (highVal <= 0) {
            continue;
        }
        const int64_t highOuter = Ops::Base::CeilDiv(baseData.inputNCSize, highVal);
        if (highOuter > baseData.totalCoreNum * 4) {
            continue;
        }
        splitData.highAxisInner = highVal;

        for (int64_t hVal : hCandidates) {
            if (hVal > gradOutputH) {
                continue;
            }
            splitData.hOutputInner = (hVal == gradOutputH) ? hVal : hVal;
            for (int64_t wVal : wCandidates) {
                if (wVal > gradOutputW) {
                    continue;
                }
                splitData.wOutputInner = wVal;
                DoBufferCalculate();

                if (splitData.totalBufferSize > baseData.availableUb) {
                    continue;
                }

                const int64_t hOuter = Ops::Base::CeilDiv(gradOutputH, hVal);
                const int64_t wOuter = Ops::Base::CeilDiv(gradOutputW, wVal);
                const int64_t blockNum = highOuter * hOuter * wOuter;

                if (blockNum < baseData.coreUsedForBestPerformance) {
                    continue;
                }

                const int64_t oneBufferSize =
                    splitData.inputQueBufferSize +
                    splitData.transQueBufferSize +
                    splitData.transOutQueBufferSize;
                const int64_t blockOverhead = baseData.ubBlockSize * 64;
                const int64_t blockPenalty = blockNum > baseData.coreUsedForBestPerformance * 8 ?
                    (blockNum - baseData.coreUsedForBestPerformance * 8) * baseData.ubBlockSize * 4 : 0;
                const int64_t hTileBonus = hVal * baseData.ubBlockSize * 2;
                const int64_t costVal = blockNum * (oneBufferSize + blockOverhead) + blockPenalty - hTileBonus;

                if (costVal < bestCost) {
                    bestCost = costVal;
                    bestBlocks = blockNum;
                    bestH = hVal;
                    bestW = wVal;
                    bestHA = highVal;
                }
            }
        }
    }

    if (bestH > 0) {
        splitData.highAxisInner = bestHA;
        splitData.hOutputInner = bestH;
        splitData.wOutputInner = bestW;
        DoBufferCalculate();
        return;
    }

    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    while (splitData.hOutputInner > kernelH || splitData.wOutputInner > kernelW) {
        if (IsMeetTargetCoreNum() && IsMeetUBSize()) {
            return;
        }

        if (splitData.hOutputInner > kernelH) {
            splitData.hOutputInner -= kernelH;
            continue;
        }

        if (splitData.wOutputInner > kernelW) {
            splitData.wOutputInner -= kernelW;
            continue;
        }
    }

    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return;
    }

    SplitUnalignHW();
}

void AdaptiveAvgPool2dGradTilingSmallKernel::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    splitData.wOutputTail =
        (gradOutputW % splitData.wOutputInner == 0) ? splitData.wOutputInner : (gradOutputW % splitData.wOutputInner);

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    splitData.hOutputTail =
        (gradOutputH % splitData.hOutputInner == 0) ? splitData.hOutputInner : (gradOutputH % splitData.hOutputInner);

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    splitData.highAxisTail =
        (baseData.inputNCSize % splitData.highAxisInner == 0) ?
            splitData.highAxisInner :
            (baseData.inputNCSize % splitData.highAxisInner);
}

void AdaptiveAvgPool2dGradTilingSmallKernel::DoBlockTiling()
{
    splitData.totalBaseBlockNum =
        splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter;

    splitData.usedCoreNum =
        std::min(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.normalCoreProcessNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.usedCoreNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void AdaptiveAvgPool2dGradTilingSmallKernel::SetTilingData()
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

    tilingData->inputQueBufferSize = splitData.inputQueBufferSize;
    tilingData->transQueBufferSize = splitData.transQueBufferSize;
    tilingData->transOutQueBufferSize = splitData.transOutQueBufferSize;
}

void AdaptiveAvgPool2dGradTilingSmallKernel::PrintSplitData() const
{
    OP_LOGD("AdaptiveAvgPool2dGradNCHW", "[AdaptiveAvgPool2dGradNCHW] PrintSplitData start running");

    std::ostringstream info;
    info << "baseData.availableUb: " << baseData.availableUb << std::endl;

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

    info << "splitData.inputQueBufferSize: " << splitData.inputQueBufferSize << std::endl;
    info << "splitData.transQueBufferSize: " << splitData.transQueBufferSize << std::endl;
    info << "splitData.transOutQueBufferSize: " << splitData.transOutQueBufferSize << std::endl;
    info << "splitData.totalBufferSize: " << splitData.totalBufferSize << std::endl;

    OP_LOGI("AdaptiveAvgPool2dGradNCHW", "%s", info.str().c_str());
}

ge::graphStatus AdaptiveAvgPool2dGradTilingSmallKernel::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    PrintSplitData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingSmallKernel::GetWorkspaceSize()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool2dGradTilingSmallKernel::GetTilingKey() const
{
    const int64_t outDataCount = inputData_.nX * inputData_.cX * inputData_.hX * inputData_.wX;
    const uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    const uint32_t isChannelLast = 0;
    return GET_TPL_TILING_KEY(TPL_SMALL_KERNEL, idxDtype, isChannelLast);
}

ge::graphStatus AdaptiveAvgPool2dGradTilingSmallKernel::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingSmallKernel::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2dGrad, AdaptiveAvgPool2dGradTilingSmallKernel, 20);
} // namespace optiling
