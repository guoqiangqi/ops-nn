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
constexpr uint64_t BUFFER_NUM = 2;
constexpr uint64_t KERNEL_SIZE_MAX = 256;
constexpr uint64_t HIGH_THRESHOLD = 128;
constexpr uint64_t WINSIZE_THRESHOLD = 16;
constexpr uint64_t INPUTW_FLOAT_THRESHOLD = 8;
constexpr uint64_t INPUTW_BFLOAT_THRESHOLD = 16;
constexpr uint64_t LIMIT = 1;

//保证 nextInner 一定严格变小，避免 while 卡死。
static inline int64_t ShrinkInnerStrict(int64_t total, int64_t curInner)
{
    if (curInner <= LIMIT) {
        return LIMIT;
    }

    const int64_t curOuter = Ops::Base::CeilDiv(total, curInner);
    int64_t nextInner = Ops::Base::CeilDiv(total, curOuter + 1);
    // 反推结果如果没有变小，就强制减 1，保证循环一定前进
    if (nextInner >= curInner) {
        nextInner = curInner - 1;
    }

    return std::max<int64_t>(static_cast<int64_t>(LIMIT), nextInner);
}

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
    baseData.availableUb = ubSize_ - UB_RESVERVED_SIZE - UB_TEMP_BUFF_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;
    baseData.maxDataNumInOneBlock = baseData.ubBlockSize / baseData.inputBytes;
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.inputBytes;
    baseData.inputNCSize = gradOutputN * gradOutputC;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBufferCalculate()
{
    splitData.inputQueBufferSize = 0;
    splitData.transQueBufferSize = 0;
    splitData.transOutQueBufferSize = 0;
    splitData.computeSrcBufferSize = 0;
    splitData.computeAccumBufferSize = 0;
    splitData.totalBufferSize = 0;

    const int64_t transRowAlign = TRANS_ADDR_LEN;
    const int64_t transColAlign = baseData.maxDataNumInOneBlock;
    const bool needFp32Scratch = (inputData.inputDtype != ge::DT_FLOAT);

    const int64_t dInputInner = Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD) + 1;
    const int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    const int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;

    const int64_t highAxisInner = splitData.highAxisInner;
    const int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, transColAlign);
    const int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, transColAlign);

    const int64_t inputColNum = dInputInner * hInputInner * wInputInnerAligned;
    const int64_t inputBytes = highAxisInner * inputColNum * baseData.inputBytes;

    const int64_t outputRowNum = splitData.dOutputInner * splitData.hOutputInner * wOutputInnerAligned;
    const int64_t outputRowNumAligned = Ops::Base::CeilAlign(outputRowNum, transRowAlign);
    const int64_t outputBytes = outputRowNumAligned * highAxisInner * baseData.inputBytes;

    splitData.inputQueBufferSize = Ops::Base::CeilAlign(inputBytes, baseData.ubBlockSize);
    splitData.transQueBufferSize = Ops::Base::CeilAlign(std::max(inputBytes, outputBytes), baseData.ubBlockSize);
    splitData.transOutQueBufferSize = Ops::Base::CeilAlign(outputBytes, baseData.ubBlockSize);

    if (needFp32Scratch) {
        splitData.computeSrcBufferSize = Ops::Base::CeilAlign(
            (splitData.transQueBufferSize / baseData.inputBytes) * FLOAT32_SIZE, baseData.ubBlockSize);

        splitData.computeAccumBufferSize = Ops::Base::CeilAlign(
            (splitData.transOutQueBufferSize / baseData.inputBytes) * FLOAT32_SIZE, baseData.ubBlockSize);
    }

    splitData.totalBufferSize = BUFFER_NUM * (splitData.inputQueBufferSize + splitData.transQueBufferSize +
                                              splitData.transOutQueBufferSize) +
                                splitData.computeSrcBufferSize + splitData.computeAccumBufferSize;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsCapable()
{
    InitializationVars();
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }

    kernelD = Ops::Base::CeilDiv(gradOutputD, gradInputD);
    kernelH = Ops::Base::CeilDiv(gradOutputH, gradInputH);
    kernelW = Ops::Base::CeilDiv(gradOutputW, gradInputW);
    if (kernelD * kernelH * kernelW >= KERNEL_SIZE_MAX || baseData.inputNCSize < HIGH_THRESHOLD ||
        gradInputW * gradInputH * gradInputD < WINSIZE_THRESHOLD) {
        return false;
    }

    if (inputData.inputDtype == ge::DT_FLOAT) {
        if (gradInputW < INPUTW_FLOAT_THRESHOLD) {
            return false;
        }
    } else {
        if (gradInputW < INPUTW_BFLOAT_THRESHOLD) {
            return false;
        }
    }

    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.dOutputInner = 1;
    splitData.hOutputInner = 1;
    splitData.wOutputInner = 1;
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetTargetCoreNum()
{
    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    const int64_t tmpDOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    const int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpDOutputOuter * tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter >=
           baseData.coreUsedForBestPerformance;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::TrySplitNC()
{
    // 固定DHW面，只切NC -- NC长度固定64或者128
    splitData.wOutputInner = gradOutputW;
    splitData.hOutputInner = gradOutputH;
    splitData.dOutputInner = gradOutputD;
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;

    return IsMeetUBSize() && IsMeetTargetCoreNum();
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DynamicAdjustmentAlignDWH()
{
    if (splitData.dOutputInner > kernelD) {
        splitData.dOutputInner -= kernelD;
        return;
    }
    if (splitData.hOutputInner > kernelH) {
        splitData.hOutputInner -= kernelH;
        return;
    }
    if (splitData.wOutputInner > kernelW) {
        splitData.wOutputInner -= kernelW;
        return;
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SplitAlignDHW()
{
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.dOutputInner = gradOutputD;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    while (splitData.dOutputInner > kernelD || splitData.hOutputInner > kernelH || splitData.wOutputInner > kernelW) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentAlignDWH();
        } else {
            return;
        }
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DynamicAdjustmentDWH()
{
    if (splitData.dOutputInner > LIMIT) {
        splitData.dOutputInner = ShrinkInnerStrict(gradOutputD, splitData.dOutputInner);
        return;
    }
    if (splitData.hOutputInner > LIMIT) {
        splitData.hOutputInner = ShrinkInnerStrict(gradOutputH, splitData.hOutputInner);
        return;
    }
    if (splitData.wOutputInner > LIMIT) {
        splitData.wOutputInner = ShrinkInnerStrict(gradOutputW, splitData.wOutputInner);
        return;
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SplitUnalignDHW()
{
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.dOutputInner = gradOutputD;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    while (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
        const int64_t oldD = splitData.dOutputInner;
        const int64_t oldH = splitData.hOutputInner;
        const int64_t oldW = splitData.wOutputInner;

        DynamicAdjustmentDWH();

        if (oldD == splitData.dOutputInner && oldH == splitData.hOutputInner && oldW == splitData.wOutputInner) {
            break;
        }
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SearchBestTiling()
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

void AdaptiveAvgPool3dGradTilingSmallKernel::ExhaustiveSearchBestTiling()
{
    const int64_t computeVl = baseData.proDataNumInOneBeatT2;
    const int64_t ncSearchMax = std::min(baseData.inputNCSize, NC_SEARCH_MAX);
    const int64_t dhwProduct = gradOutputD * gradOutputH * gradOutputW;

    if (dhwProduct > SEARCH_DHW_SIZE_LIMIT) {
        ApplyCoarseFallback();
        return;
    }

    splitData.bestCost = std::numeric_limits<double>::max();
    bool found = false;

    for (int64_t highAxisInner = computeVl; highAxisInner <= ncSearchMax; highAxisInner += TRANS_ADDR_LEN) {
        splitData.highAxisInner = highAxisInner;
        const int64_t highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, highAxisInner);

        for (int64_t dOutputInner = LIMIT; dOutputInner <= gradOutputD; ++dOutputInner) {
            splitData.dOutputInner = dOutputInner;
            const int64_t dOutputOuter = Ops::Base::CeilDiv(gradOutputD, dOutputInner);

            for (int64_t hOutputInner = LIMIT; hOutputInner <= gradOutputH; ++hOutputInner) {
                splitData.hOutputInner = hOutputInner;
                const int64_t hOutputOuter = Ops::Base::CeilDiv(gradOutputH, hOutputInner);

                for (int64_t wOutputInner = LIMIT; wOutputInner <= gradOutputW; ++wOutputInner) {
                    splitData.wOutputInner = wOutputInner;

                    DoBufferCalculate();
                    if (splitData.totalBufferSize > baseData.availableUb) {
                        continue;
                    }

                    const int64_t wOutputOuter = Ops::Base::CeilDiv(gradOutputW, wOutputInner);
                    const int64_t blockNum = highAxisOuter * dOutputOuter * hOutputOuter * wOutputOuter;

                    if (blockNum < baseData.coreUsedForBestPerformance) {
                        continue;
                    }

                    const int64_t normalCoreProcessNum = Ops::Base::CeilDiv(blockNum, baseData.totalCoreNum);
                    double cost = EvalTilingCandidate();

                    if (cost < 0.0) {
                        continue;
                    }

                    if (TryRecordBetterTiling(cost)) {
                        found = true;
                    }
                }
            }
        }
    }

    if (found) {
        splitData.highAxisInner = splitData.bestHighAxisInner;
        splitData.dOutputInner = splitData.bestDOutputInner;
        splitData.hOutputInner = splitData.bestHOutputInner;
        splitData.wOutputInner = splitData.bestWOutputInner;
        DoBufferCalculate();
    } else {
        ApplyCoarseFallback();
    }
}

double AdaptiveAvgPool3dGradTilingSmallKernel::EvalTilingCandidate()
{
    const int64_t oneBufferSize = splitData.inputQueBufferSize + splitData.transQueBufferSize +
                                  splitData.transOutQueBufferSize;
    const int64_t dInputInner = Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD) + 1;
    const int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    const int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;
    const int64_t actualInputElem = splitData.highAxisInner * dInputInner * hInputInner * wInputInner;
    const int64_t actualOutputElem = splitData.highAxisInner * splitData.dOutputInner *
                                     splitData.hOutputInner * splitData.wOutputInner;

    const int64_t oneBlockWork = oneBufferSize +
                                 actualInputElem * (baseData.inputBytes + FLOAT32_SIZE) +
                                 actualOutputElem * FLOAT32_SIZE * 2 +
                                 baseData.ubBlockSize * 4;

    const int64_t blockNum = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner) *
                             Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner) *
                             Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner) *
                             Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t normalCoreProcessNum = Ops::Base::CeilDiv(blockNum, baseData.totalCoreNum);

    double cost = static_cast<double>(normalCoreProcessNum) * static_cast<double>(oneBlockWork);

    const int64_t highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    const int64_t highAxisPadding = highAxisOuter * splitData.highAxisInner - baseData.inputNCSize;
    cost += static_cast<double>(highAxisPadding) * static_cast<double>(gradOutputD) *
            static_cast<double>(gradOutputH) * static_cast<double>(gradOutputW) *
            COST_HIGH_AXIS_PADDING_FACTOR;

    cost = AddCostPenalties(cost);
    return cost;
}

double AdaptiveAvgPool3dGradTilingSmallKernel::AddCostPenalties(double baseCost)
{
    double cost = baseCost;
    const int64_t computeVl = baseData.proDataNumInOneBeatT2;
    const int64_t highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    const int64_t highAxisTail = (baseData.inputNCSize % splitData.highAxisInner == 0) ?
                                  splitData.highAxisInner :
                                  (baseData.inputNCSize % splitData.highAxisInner);
    const int64_t blockNum = highAxisOuter *
                             Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner) *
                             Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner) *
                             Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t normalCoreProcessNum = Ops::Base::CeilDiv(blockNum, baseData.totalCoreNum);
    const int64_t oneBufferSize = splitData.inputQueBufferSize + splitData.transQueBufferSize +
                                  splitData.transOutQueBufferSize;
    const int64_t dInputInner = Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD) + 1;
    const int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    const int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;
    const int64_t actualInputElem = splitData.highAxisInner * dInputInner * hInputInner * wInputInner;
    const int64_t actualOutputElem = splitData.highAxisInner * splitData.dOutputInner *
                                     splitData.hOutputInner * splitData.wOutputInner;
    const int64_t oneBlockWork = oneBufferSize +
                                 actualInputElem * (baseData.inputBytes + FLOAT32_SIZE) +
                                 actualOutputElem * FLOAT32_SIZE * 2 +
                                 baseData.ubBlockSize * 4;

    if (highAxisOuter > 1 && highAxisTail < computeVl) {
        cost += static_cast<double>(normalCoreProcessNum) * static_cast<double>(oneBlockWork);
    }

    if (computeVl > 0 && splitData.highAxisInner % computeVl != 0) {
        cost += static_cast<double>(splitData.highAxisInner % computeVl) *
                static_cast<double>(normalCoreProcessNum) * COST_PARTIAL_VL_FACTOR;
    }

    if (gradInputW > gradOutputW) {
        const int64_t alignedOutputRow = Ops::Base::CeilAlign(
            splitData.dOutputInner * splitData.hOutputInner *
            Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock),
            static_cast<int64_t>(TRANS_ADDR_LEN));
        cost += static_cast<double>(blockNum) * static_cast<double>(alignedOutputRow) *
                static_cast<double>(splitData.highAxisInner) * COST_TRANS_ALIGN_FACTOR;
    }

    const int64_t idleCoreNum = baseData.totalCoreNum - Ops::Base::CeilDiv(blockNum, normalCoreProcessNum);
    cost += static_cast<double>(std::max<int64_t>(0, idleCoreNum)) *
            static_cast<double>(oneBlockWork) * COST_IDLE_CORE_FACTOR;

    if (splitData.dOutputInner == static_cast<int64_t>(LIMIT) && gradOutputD > static_cast<int64_t>(LIMIT)) {
        cost += static_cast<double>(normalCoreProcessNum) * static_cast<double>(oneBlockWork);
    }
    if (splitData.hOutputInner == static_cast<int64_t>(LIMIT) && gradOutputH > static_cast<int64_t>(LIMIT)) {
        cost += static_cast<double>(normalCoreProcessNum) * static_cast<double>(oneBlockWork);
    }

    return cost;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::TryRecordBetterTiling(double candidateCost)
{
    bool better = false;

    const int64_t blockNum = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner) *
                             Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner) *
                             Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner) *
                             Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t bestBlockNum = (splitData.bestHighAxisInner > 0) ?
                                 (Ops::Base::CeilDiv(baseData.inputNCSize, splitData.bestHighAxisInner) *
                                  Ops::Base::CeilDiv(gradOutputD, splitData.bestDOutputInner) *
                                  Ops::Base::CeilDiv(gradOutputH, splitData.bestHOutputInner) *
                                  Ops::Base::CeilDiv(gradOutputW, splitData.bestWOutputInner)) : 0;

    if (splitData.bestCost == std::numeric_limits<double>::max() || candidateCost < splitData.bestCost) {
        better = true;
    } else if (candidateCost == splitData.bestCost) {
        const int64_t curArea = splitData.dOutputInner * splitData.hOutputInner * splitData.wOutputInner;
        const int64_t bestArea = splitData.bestDOutputInner * splitData.bestHOutputInner * splitData.bestWOutputInner;

        const int64_t highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
        const int64_t highAxisPadding = highAxisOuter * splitData.highAxisInner - baseData.inputNCSize;
        const int64_t bestHighAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.bestHighAxisInner);
        const int64_t bestHighAxisPadding = bestHighAxisOuter * splitData.bestHighAxisInner - baseData.inputNCSize;

        if (blockNum < bestBlockNum ||
            (blockNum == bestBlockNum && curArea > bestArea) ||
            (blockNum == bestBlockNum && curArea == bestArea && highAxisPadding < bestHighAxisPadding)) {
            better = true;
        }
    }

    if (!better) {
        return false;
    }

    splitData.bestCost = candidateCost;
    splitData.bestHighAxisInner = splitData.highAxisInner;
    splitData.bestDOutputInner = splitData.dOutputInner;
    splitData.bestHOutputInner = splitData.hOutputInner;
    splitData.bestWOutputInner = splitData.wOutputInner;

    return true;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::ApplyCoarseFallback()
{
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.dOutputInner = gradOutputD;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    while (splitData.dOutputInner > kernelD || splitData.hOutputInner > kernelH || splitData.wOutputInner > kernelW) {
        if (IsMeetTargetCoreNum() && IsMeetUBSize()) {
            return;
        }

        if (splitData.dOutputInner > kernelD) {
            splitData.dOutputInner -= kernelD;
            continue;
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

    SplitUnalignDHW();
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoUBTiling()
{
    ExhaustiveSearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    splitData.wOutputTail = (gradOutputW % splitData.wOutputInner == 0) ? splitData.wOutputInner :
                                                                          (gradOutputW % splitData.wOutputInner);

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    splitData.hOutputTail = (gradOutputH % splitData.hOutputInner == 0) ? splitData.hOutputInner :
                                                                          (gradOutputH % splitData.hOutputInner);

    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    splitData.dOutputTail = (gradOutputD % splitData.dOutputInner == 0) ? splitData.dOutputInner :
                                                                          (gradOutputD % splitData.dOutputInner);

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    splitData.highAxisTail = (baseData.inputNCSize % splitData.highAxisInner == 0) ?
                                 splitData.highAxisInner :
                                 (baseData.inputNCSize % splitData.highAxisInner);
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBlockTiling()
{
    splitData.totalBaseBlockNum = splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter *
                                  splitData.dOutputOuter;

    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum = splitData.totalBaseBlockNum -
                                   splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SetTilingData()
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

void AdaptiveAvgPool3dGradTilingSmallKernel::PrintSplitData() const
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

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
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
    uint32_t isChannelLast = 0;
    return GET_TPL_TILING_KEY(TPL_SMALL_KERNEL, idxDtype, isChannelLast);
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool3dGradTilingSmallKernel::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool3dGrad, AdaptiveAvgPool3dGradTilingSmallKernel, 20);
} // namespace optiling
