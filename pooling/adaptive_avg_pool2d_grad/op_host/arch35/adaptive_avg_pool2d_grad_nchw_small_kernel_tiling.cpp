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
#include <iostream>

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

    std::cout << "[AAP2D_SMALL][InitializationVars]"
              << " gradInput(N,C,H,W)=(" << gradInputN << "," << gradInputC << "," << gradInputH << "," << gradInputW << ")"
              << " gradOutput(N,C,H,W)=(" << gradOutputN << "," << gradOutputC << "," << gradOutputH << "," << gradOutputW << ")"
              << " inputDtype=" << static_cast<int64_t>(inputData_.inputDtype)
              << " vRegSize=" << baseData.vRegSize
              << " ubBlockSize=" << baseData.ubBlockSize
              << " ubSize=" << ubSize_
              << " availableUb=" << baseData.availableUb
              << " totalCoreNum=" << baseData.totalCoreNum
              << " coreUsedForBestPerformance=" << baseData.coreUsedForBestPerformance
              << " inputBytes=" << baseData.inputBytes
              << " maxDataNumInOneBlock=" << baseData.maxDataNumInOneBlock
              << " proDataNumInOneBeatT2=" << baseData.proDataNumInOneBeatT2
              << " inputNCSize=" << baseData.inputNCSize
              << std::endl;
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

    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    const int64_t tmpHighAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    const int64_t tmpBlockNum = tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOuter;
    const int64_t highAxisTotalCapacity = tmpHighAxisOuter * splitData.highAxisInner;
    const int64_t highAxisPadding = highAxisTotalCapacity - baseData.inputNCSize;
    const int64_t ubRemain = baseData.availableUb - splitData.totalBufferSize;
    const double ubUseRate = baseData.availableUb == 0 ? 0.0 :
        static_cast<double>(splitData.totalBufferSize) / static_cast<double>(baseData.availableUb);
    const double highAxisValidRate = highAxisTotalCapacity == 0 ? 0.0 :
        static_cast<double>(baseData.inputNCSize) / static_cast<double>(highAxisTotalCapacity);

    std::cout << "[AAP2D_SMALL][DoBufferCalculate]"
              << " highAxisInner=" << highAxisInner
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << " transRowAlign=" << transRowAlign
              << " transColAlign=" << transColAlign
              << " hInputInner=" << hInputInner
              << " wInputInner=" << wInputInner
              << " wInputInnerAligned=" << wInputInnerAligned
              << " wOutputInnerAligned=" << wOutputInnerAligned
              << " inputColNum=" << inputColNum
              << " inputElemNum=" << inputElemNum
              << " inputBytesRaw=" << inputBytes
              << " outputRowNum=" << outputRowNum
              << " outputRowNumAligned=" << outputRowNumAligned
              << " outputElemNum=" << outputElemNum
              << " transQueBytesRaw=" << transQueBytes
              << " transOutQueBytesRaw=" << transOutQueBytes
              << " inputQueBufferSize=" << splitData.inputQueBufferSize
              << " transQueBufferSize=" << splitData.transQueBufferSize
              << " transOutQueBufferSize=" << splitData.transOutQueBufferSize
              << " totalBufferSize=" << splitData.totalBufferSize
              << " availableUb=" << baseData.availableUb
              << " ubRemain=" << ubRemain
              << " ubUseRate=" << ubUseRate
              << " tmpHighAxisOuter=" << tmpHighAxisOuter
              << " tmpHOutputOuter=" << tmpHOutputOuter
              << " tmpWOutputOuter=" << tmpWOutputOuter
              << " tmpBlockNum=" << tmpBlockNum
              << " highAxisTotalCapacity=" << highAxisTotalCapacity
              << " highAxisPadding=" << highAxisPadding
              << " highAxisValidRate=" << highAxisValidRate
              << std::endl;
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

    std::cout << "[AAP2D_SMALL][IsCapable][preferSimtCheck]"
              << " preferSimtInputAsGradY=" << preferSimtInputAsGradY
              << " preferSimtOutputAsGradY=" << preferSimtOutputAsGradY
              << " gradInputH=" << gradInputH
              << " gradInputW=" << gradInputW
              << " gradOutputH=" << gradOutputH
              << " gradOutputW=" << gradOutputW
              << std::endl;

    if (preferSimtInputAsGradY || preferSimtOutputAsGradY) {
        std::cout << "[AAP2D_SMALL][IsCapable][return false] reason=prefer_simt" << std::endl;
        return false;
    }

    kernelH = Ops::Base::CeilDiv(gradOutputH, gradInputH);
    kernelW = Ops::Base::CeilDiv(gradOutputW, gradInputW);

    const int64_t kernelSize = kernelH * kernelW;
    const int64_t inputWinSize = gradInputW * gradInputH;
    std::cout << "[AAP2D_SMALL][IsCapable][kernelCheck]"
              << " kernelH=" << kernelH
              << " kernelW=" << kernelW
              << " kernelSize=" << kernelSize
              << " KERNEL_SIZE_MAX=" << KERNEL_SIZE_MAX
              << " inputNCSize=" << baseData.inputNCSize
              << " HIGH_THRESHOLD=" << HIGH_THRESHOLD
              << " inputWinSize=" << inputWinSize
              << " WINSIZE_THRESHOLD=" << WINSIZE_THRESHOLD
              << std::endl;

    if (kernelSize >= KERNEL_SIZE_MAX) {
        std::cout << "[AAP2D_SMALL][IsCapable][return false] reason=kernel_size_too_large" << std::endl;
        return false;
    }
    if (baseData.inputNCSize < HIGH_THRESHOLD) {
        std::cout << "[AAP2D_SMALL][IsCapable][return false] reason=input_nc_less_than_threshold" << std::endl;
        return false;
    }
    if (inputWinSize < WINSIZE_THRESHOLD) {
        std::cout << "[AAP2D_SMALL][IsCapable][return false] reason=input_window_less_than_threshold" << std::endl;
        return false;
    }

    if (inputData_.inputDtype == ge::DT_FLOAT) {
        if (gradInputW < INPUTW_FLOAT_THRESHOLD) {
            std::cout << "[AAP2D_SMALL][IsCapable][return false] reason=fp32_input_w_less_than_threshold"
                      << " gradInputW=" << gradInputW
                      << " threshold=" << INPUTW_FLOAT_THRESHOLD
                      << std::endl;
            return false;
        }
    } else {
        if (gradInputW < INPUTW_BFLOAT_THRESHOLD) {
            std::cout << "[AAP2D_SMALL][IsCapable][return false] reason=fp16_bf16_input_w_less_than_threshold"
                      << " gradInputW=" << gradInputW
                      << " threshold=" << INPUTW_BFLOAT_THRESHOLD
                      << std::endl;
            return false;
        }
    }

    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.hOutputInner = LIMIT;
    splitData.wOutputInner = LIMIT;
    DoBufferCalculate();

    const bool capable = splitData.totalBufferSize <= baseData.availableUb;
    std::cout << "[AAP2D_SMALL][IsCapable][final]"
              << " initHighAxisInner=" << splitData.highAxisInner
              << " initHOutputInner=" << splitData.hOutputInner
              << " initWOutputInner=" << splitData.wOutputInner
              << " totalBufferSize=" << splitData.totalBufferSize
              << " availableUb=" << baseData.availableUb
              << " capable=" << capable
              << std::endl;
    return capable;
}

bool AdaptiveAvgPool2dGradTilingSmallKernel::IsMeetTargetCoreNum()
{
    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    const int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    const int64_t tmpBlockNum = tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter;
    const bool meet = tmpBlockNum >= baseData.coreUsedForBestPerformance;

    std::cout << "[AAP2D_SMALL][IsMeetTargetCoreNum]"
              << " highAxisInner=" << splitData.highAxisInner
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << " tmpHighAxisOuter=" << tmpHighAxisOutputOuter
              << " tmpHOutputOuter=" << tmpHOutputOuter
              << " tmpWOutputOuter=" << tmpWOutputOuter
              << " tmpBlockNum=" << tmpBlockNum
              << " targetCoreNum=" << baseData.coreUsedForBestPerformance
              << " meet=" << meet
              << std::endl;

    return meet;
}

bool AdaptiveAvgPool2dGradTilingSmallKernel::IsMeetUBSize()
{
    DoBufferCalculate();
    const bool meet = splitData.totalBufferSize <= baseData.availableUb;
    std::cout << "[AAP2D_SMALL][IsMeetUBSize]"
              << " totalBufferSize=" << splitData.totalBufferSize
              << " availableUb=" << baseData.availableUb
              << " ubRemain=" << (baseData.availableUb - splitData.totalBufferSize)
              << " meet=" << meet
              << std::endl;
    return meet;
}

bool AdaptiveAvgPool2dGradTilingSmallKernel::TrySplitNC()
{
    splitData.wOutputInner = gradOutputW;
    splitData.hOutputInner = gradOutputH;
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;

    std::cout << "[AAP2D_SMALL][TrySplitNC][start]"
              << " highAxisInner=" << splitData.highAxisInner
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << std::endl;

    const bool meetUb = IsMeetUBSize();
    const bool meetCore = IsMeetTargetCoreNum();
    const bool ret = meetUb && meetCore;

    std::cout << "[AAP2D_SMALL][TrySplitNC][end]"
              << " meetUb=" << meetUb
              << " meetCore=" << meetCore
              << " ret=" << ret
              << std::endl;
    return ret;
}

void AdaptiveAvgPool2dGradTilingSmallKernel::DynamicAdjustmentHW()
{
    const int64_t oldH = splitData.hOutputInner;
    const int64_t oldW = splitData.wOutputInner;
    if (splitData.hOutputInner > LIMIT) {
        splitData.hOutputInner = ShrinkInnerStrict(gradOutputH, splitData.hOutputInner);
        std::cout << "[AAP2D_SMALL][DynamicAdjustmentHW]"
                  << " adjust=H"
                  << " oldH=" << oldH
                  << " newH=" << splitData.hOutputInner
                  << " oldW=" << oldW
                  << " newW=" << splitData.wOutputInner
                  << std::endl;
        return;
    }

    if (splitData.wOutputInner > LIMIT) {
        splitData.wOutputInner = ShrinkInnerStrict(gradOutputW, splitData.wOutputInner);
        std::cout << "[AAP2D_SMALL][DynamicAdjustmentHW]"
                  << " adjust=W"
                  << " oldH=" << oldH
                  << " newH=" << splitData.hOutputInner
                  << " oldW=" << oldW
                  << " newW=" << splitData.wOutputInner
                  << std::endl;
        return;
    }

    std::cout << "[AAP2D_SMALL][DynamicAdjustmentHW] adjust=NONE"
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << std::endl;
}

void AdaptiveAvgPool2dGradTilingSmallKernel::SplitUnalignHW()
{
    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    std::cout << "[AAP2D_SMALL][SplitUnalignHW][start]"
              << " highAxisInner=" << splitData.highAxisInner
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << std::endl;

    int64_t iter = 0;
    while (true) {
        const bool meetCore = IsMeetTargetCoreNum();
        const bool meetUb = IsMeetUBSize();
        std::cout << "[AAP2D_SMALL][SplitUnalignHW][iter]"
                  << " iter=" << iter
                  << " meetCore=" << meetCore
                  << " meetUb=" << meetUb
                  << " highAxisInner=" << splitData.highAxisInner
                  << " hOutputInner=" << splitData.hOutputInner
                  << " wOutputInner=" << splitData.wOutputInner
                  << std::endl;
        if (meetCore && meetUb) {
            break;
        }

        const int64_t oldH = splitData.hOutputInner;
        const int64_t oldW = splitData.wOutputInner;

        DynamicAdjustmentHW();
        ++iter;

        if (oldH == splitData.hOutputInner &&
            oldW == splitData.wOutputInner) {
            std::cout << "[AAP2D_SMALL][SplitUnalignHW][break] reason=no_change" << std::endl;
            break;
        }
    }

    DoBufferCalculate();
    std::cout << "[AAP2D_SMALL][SplitUnalignHW][end]"
              << " highAxisInner=" << splitData.highAxisInner
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << " totalBufferSize=" << splitData.totalBufferSize
              << std::endl;
}

void AdaptiveAvgPool2dGradTilingSmallKernel::SearchBestTiling()
{
    std::cout << "[AAP2D_SMALL][SearchBestTiling][start]"
              << " kernelH=" << kernelH
              << " kernelW=" << kernelW
              << " gradOutputH=" << gradOutputH
              << " gradOutputW=" << gradOutputW
              << " proDataNumInOneBeatT2=" << baseData.proDataNumInOneBeatT2
              << std::endl;

    if (TrySplitNC()) {
        std::cout << "[AAP2D_SMALL][SearchBestTiling][return] reason=TrySplitNC_success"
                  << " highAxisInner=" << splitData.highAxisInner
                  << " hOutputInner=" << splitData.hOutputInner
                  << " wOutputInner=" << splitData.wOutputInner
                  << std::endl;
        return;
    }

    splitData.highAxisInner = baseData.proDataNumInOneBeatT2;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;

    int64_t iter = 0;
    while (splitData.hOutputInner > kernelH || splitData.wOutputInner > kernelW) {
        const bool meetCore = IsMeetTargetCoreNum();
        const bool meetUb = IsMeetUBSize();
        std::cout << "[AAP2D_SMALL][SearchBestTiling][iter]"
                  << " iter=" << iter
                  << " meetCore=" << meetCore
                  << " meetUb=" << meetUb
                  << " highAxisInner=" << splitData.highAxisInner
                  << " hOutputInner=" << splitData.hOutputInner
                  << " wOutputInner=" << splitData.wOutputInner
                  << " totalBufferSize=" << splitData.totalBufferSize
                  << std::endl;
        if (meetCore && meetUb) {
            std::cout << "[AAP2D_SMALL][SearchBestTiling][return] reason=meet_core_and_ub_in_kernel_step_loop" << std::endl;
            return;
        }

        if (splitData.hOutputInner > kernelH) {
            const int64_t oldH = splitData.hOutputInner;
            splitData.hOutputInner -= kernelH;
            std::cout << "[AAP2D_SMALL][SearchBestTiling][adjust]"
                      << " adjust=H_BY_KERNEL"
                      << " oldH=" << oldH
                      << " newH=" << splitData.hOutputInner
                      << " kernelH=" << kernelH
                      << std::endl;
            ++iter;
            continue;
        }

        if (splitData.wOutputInner > kernelW) {
            const int64_t oldW = splitData.wOutputInner;
            splitData.wOutputInner -= kernelW;
            std::cout << "[AAP2D_SMALL][SearchBestTiling][adjust]"
                      << " adjust=W_BY_KERNEL"
                      << " oldW=" << oldW
                      << " newW=" << splitData.wOutputInner
                      << " kernelW=" << kernelW
                      << std::endl;
            ++iter;
            continue;
        }
        ++iter;
    }

    const bool finalMeetUb = IsMeetUBSize();
    const bool finalMeetCore = IsMeetTargetCoreNum();
    std::cout << "[AAP2D_SMALL][SearchBestTiling][after_kernel_step_loop]"
              << " finalMeetUb=" << finalMeetUb
              << " finalMeetCore=" << finalMeetCore
              << " highAxisInner=" << splitData.highAxisInner
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << std::endl;
    if (finalMeetUb && finalMeetCore) {
        std::cout << "[AAP2D_SMALL][SearchBestTiling][return] reason=final_meet_core_and_ub" << std::endl;
        return;
    }

    std::cout << "[AAP2D_SMALL][SearchBestTiling] call SplitUnalignHW" << std::endl;
    SplitUnalignHW();
}

void AdaptiveAvgPool2dGradTilingSmallKernel::DoUBTiling()
{
    std::cout << "[AAP2D_SMALL][DoUBTiling][start]" << std::endl;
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

    const int64_t highAxisTotalCapacity = splitData.highAxisOuter * splitData.highAxisInner;
    const int64_t highAxisPadding = highAxisTotalCapacity - baseData.inputNCSize;
    const double highAxisValidRate = highAxisTotalCapacity == 0 ? 0.0 :
        static_cast<double>(baseData.inputNCSize) / static_cast<double>(highAxisTotalCapacity);

    std::cout << "[AAP2D_SMALL][DoUBTiling][end]"
              << " highAxisInner=" << splitData.highAxisInner
              << " highAxisOuter=" << splitData.highAxisOuter
              << " highAxisTail=" << splitData.highAxisTail
              << " highAxisTotalCapacity=" << highAxisTotalCapacity
              << " highAxisPadding=" << highAxisPadding
              << " highAxisValidRate=" << highAxisValidRate
              << " hOutputInner=" << splitData.hOutputInner
              << " hOutputOuter=" << splitData.hOutputOuter
              << " hOutputTail=" << splitData.hOutputTail
              << " wOutputInner=" << splitData.wOutputInner
              << " wOutputOuter=" << splitData.wOutputOuter
              << " wOutputTail=" << splitData.wOutputTail
              << " inputQueBufferSize=" << splitData.inputQueBufferSize
              << " transQueBufferSize=" << splitData.transQueBufferSize
              << " transOutQueBufferSize=" << splitData.transOutQueBufferSize
              << " totalBufferSize=" << splitData.totalBufferSize
              << " availableUb=" << baseData.availableUb
              << std::endl;
}

void AdaptiveAvgPool2dGradTilingSmallKernel::DoBlockTiling()
{
    splitData.totalBaseBlockNum =
        splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter;

    splitData.normalCoreProcessNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum =
        Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);

    const int64_t idleCoreNum = baseData.totalCoreNum - splitData.usedCoreNum;
    const double coreUseRate = baseData.totalCoreNum == 0 ? 0.0 :
        static_cast<double>(splitData.usedCoreNum) / static_cast<double>(baseData.totalCoreNum);

    std::cout << "[AAP2D_SMALL][DoBlockTiling]"
              << " totalBaseBlockNum=" << splitData.totalBaseBlockNum
              << " totalCoreNum=" << baseData.totalCoreNum
              << " usedCoreNum=" << splitData.usedCoreNum
              << " idleCoreNum=" << idleCoreNum
              << " coreUseRate=" << coreUseRate
              << " normalCoreProcessNum=" << splitData.normalCoreProcessNum
              << " tailCoreProcessNum=" << splitData.tailCoreProcessNum
              << " highAxisOuter=" << splitData.highAxisOuter
              << " hOutputOuter=" << splitData.hOutputOuter
              << " wOutputOuter=" << splitData.wOutputOuter
              << std::endl;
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

    std::cout << "[AAP2D_SMALL][SetTilingData]"
              << " hInput=" << tilingData->hInput
              << " wInput=" << tilingData->wInput
              << " hOutput=" << tilingData->hOutput
              << " wOutput=" << tilingData->wOutput
              << " highAxisInner=" << tilingData->highAxisInner
              << " highAxisTail=" << tilingData->highAxisTail
              << " highAxisOuter=" << tilingData->highAxisOuter
              << " hOutputInner=" << tilingData->hOutputInner
              << " hOutputTail=" << tilingData->hOutputTail
              << " hOutputOuter=" << tilingData->hOutputOuter
              << " wOutputInner=" << tilingData->wOutputInner
              << " wOutputTail=" << tilingData->wOutputTail
              << " wOutputOuter=" << tilingData->wOutputOuter
              << " normalCoreProcessNum=" << tilingData->normalCoreProcessNum
              << " tailCoreProcessNum=" << tilingData->tailCoreProcessNum
              << " usedCoreNum=" << tilingData->usedCoreNum
              << " inputQueBufferSize=" << tilingData->inputQueBufferSize
              << " transQueBufferSize=" << tilingData->transQueBufferSize
              << " transOutQueBufferSize=" << tilingData->transOutQueBufferSize
              << std::endl;
}

void AdaptiveAvgPool2dGradTilingSmallKernel::PrintSplitData() const
{
    std::cout << "[AAP2D_SMALL][PrintSplitData][final]"
              << " availableUb=" << baseData.availableUb
              << " totalCoreNum=" << baseData.totalCoreNum
              << " inputNCSize=" << baseData.inputNCSize
              << " highAxisInner=" << splitData.highAxisInner
              << " highAxisTail=" << splitData.highAxisTail
              << " highAxisOuter=" << splitData.highAxisOuter
              << " hOutputInner=" << splitData.hOutputInner
              << " hOutputTail=" << splitData.hOutputTail
              << " hOutputOuter=" << splitData.hOutputOuter
              << " wOutputInner=" << splitData.wOutputInner
              << " wOutputTail=" << splitData.wOutputTail
              << " wOutputOuter=" << splitData.wOutputOuter
              << " normalCoreProcessNum=" << splitData.normalCoreProcessNum
              << " tailCoreProcessNum=" << splitData.tailCoreProcessNum
              << " usedCoreNum=" << splitData.usedCoreNum
              << " totalBaseBlockNum=" << splitData.totalBaseBlockNum
              << " inputQueBufferSize=" << splitData.inputQueBufferSize
              << " transQueBufferSize=" << splitData.transQueBufferSize
              << " transOutQueBufferSize=" << splitData.transOutQueBufferSize
              << " totalBufferSize=" << splitData.totalBufferSize
              << std::endl;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingSmallKernel::DoOpTiling()
{
    std::cout << "[AAP2D_SMALL][DoOpTiling][start]" << std::endl;
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    PrintSplitData();
    std::cout << "[AAP2D_SMALL][DoOpTiling][end]" << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingSmallKernel::GetWorkspaceSize()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    std::cout << "[AAP2D_SMALL][GetWorkspaceSize] WORKSPACE_SIZE=" << WORKSPACE_SIZE << std::endl;
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool2dGradTilingSmallKernel::GetTilingKey() const
{
    const int64_t outDataCount = inputData_.nX * inputData_.cX * inputData_.hX * inputData_.wX;
    const uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    const uint32_t isChannelLast = 0;
    const uint64_t tilingKey = GET_TPL_TILING_KEY(TPL_SMALL_KERNEL, idxDtype, isChannelLast);
    std::cout << "[AAP2D_SMALL][GetTilingKey]"
              << " outDataCount=" << outDataCount
              << " MAX_INT32=" << MAX_INT32
              << " idxDtype=" << idxDtype
              << " isChannelLast=" << isChannelLast
              << " tilingKey=" << tilingKey
              << std::endl;
    return tilingKey;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingSmallKernel::PostTiling()
{
    const uint64_t tilingKey = GetTilingKey();
    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(tilingData->usedCoreNum);
    std::cout << "[AAP2D_SMALL][PostTiling]"
              << " tilingKey=" << tilingKey
              << " blockDim=" << tilingData->usedCoreNum
              << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveAvgPool2dGradTilingSmallKernel::DoLibApiTiling()
{
    std::cout << "[AAP2D_SMALL][DoLibApiTiling] return GRAPH_SUCCESS" << std::endl;
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveAvgPool2dGrad, AdaptiveAvgPool2dGradTilingSmallKernel, 20);
} // namespace optiling
