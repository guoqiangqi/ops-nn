/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file max_pool_grad_nchw_big_kernel_tiling.cpp
 */

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <iostream>

#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool_grad_tiling.h"

namespace optiling {
using namespace ge;
using namespace PoolGradNameSpace;

void MaxPoolGradNCHWBigTilingCommon::InitializationVars()
{
    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = inputData.inputDtype == ge::DT_FLOAT ? BIG_FLOAT32_SIZE : BIG_FLOAT16_SIZE;
    baseData.indexBytes = inputData.indexDtype == ge::DT_INT32 ? BIG_INT32_SIZE : BIG_INT64_SIZE;
    baseData.availableUb = ubSize_ - BIG_UB_RESERVED_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;

    const int64_t oneBlockNumT1 = baseData.ubBlockSize / baseData.inputBytes;
    const int64_t oneBlockNumT2 = baseData.ubBlockSize / baseData.indexBytes;
    baseData.maxDataNumInOneBlock = std::max(oneBlockNumT1, oneBlockNumT2);

    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * oneBlockNumT2;
    baseData.inputNCSize = inputData.nX * inputData.cX;

    baseData.isPad = (inputData.hPad != 0 || inputData.wPad != 0) ? 1 : 0;

    baseData.hProBatchSize = 1;
    if (inputData.hKernel > inputData.hStride) {
        baseData.hProBatchSize = Ops::Base::CeilDiv(inputData.hKernel, inputData.hStride);
    }

    baseData.wProBatchSize = 1;
    if (inputData.wKernel > inputData.wStride) {
        baseData.wProBatchSize = Ops::Base::CeilDiv(inputData.wKernel, inputData.wStride);
    }

    baseData.isOverlap = 0;
    if (baseData.hProBatchSize != 1 || baseData.wProBatchSize != 1) {
        baseData.isOverlap = 1;
    }

    std::cout << "[DBG][InitializationVars] "
              << "nX=" << inputData.nX
              << " cX=" << inputData.cX
              << " hGrad=" << inputData.hGrad
              << " wGrad=" << inputData.wGrad
              << " hX=" << inputData.hX
              << " wX=" << inputData.wX
              << " hKernel=" << inputData.hKernel
              << " wKernel=" << inputData.wKernel
              << " hStride=" << inputData.hStride
              << " wStride=" << inputData.wStride
              << " hPad=" << inputData.hPad
              << " wPad=" << inputData.wPad
              << " hDilation=" << inputData.hDilation
              << " wDilation=" << inputData.wDilation
              << " vRegSize=" << baseData.vRegSize
              << " ubBlockSize=" << baseData.ubBlockSize
              << " inputBytes=" << baseData.inputBytes
              << " indexBytes=" << baseData.indexBytes
              << " availableUb=" << baseData.availableUb
              << " totalCoreNum=" << baseData.totalCoreNum
              << " coreUsedForBestPerformance=" << baseData.coreUsedForBestPerformance
              << " maxDataNumInOneBlock=" << baseData.maxDataNumInOneBlock
              << " proDataNumInOneBeatT2=" << baseData.proDataNumInOneBeatT2
              << " inputNCSize=" << baseData.inputNCSize
              << " isPad=" << baseData.isPad
              << " hProBatchSize=" << baseData.hProBatchSize
              << " wProBatchSize=" << baseData.wProBatchSize
              << " isOverlap=" << baseData.isOverlap
              << std::endl;
}

bool MaxPoolGradNCHWBigTilingCommon::IsCapable()
{
    InitializationVars();

    if (inputData.inputFormat != ge::Format::FORMAT_NCHW) {
        std::cout << "[DBG][IsCapable] return false, inputFormat is not NCHW" << std::endl;
        return false;
    }

    if (inputData.hDilation != 1 || inputData.wDilation != 1) {
        std::cout << "[DBG][IsCapable] return false, dilation is not 1"
                  << " hDilation=" << inputData.hDilation
                  << " wDilation=" << inputData.wDilation
                  << std::endl;
        return false;
    }

    const int64_t fullKernelCount = inputData.hKernel * inputData.wKernel;
    if (fullKernelCount <= BIG_KERNEL_THRESHOLD) {
        std::cout << "[DBG][IsCapable] return false, fullKernelCount <= BIG_KERNEL_THRESHOLD"
                  << " fullKernelCount=" << fullKernelCount
                  << " BIG_KERNEL_THRESHOLD=" << BIG_KERNEL_THRESHOLD
                  << std::endl;
        return false;
    }

    const bool ret = CheckUBSize();
    std::cout << "[DBG][IsCapable] "
              << "fullKernelCount=" << fullKernelCount
              << " ret=" << ret
              << std::endl;
    return ret;
}

bool MaxPoolGradNCHWBigTilingCommon::CheckUBSize()
{
    splitData.highAxisInner = 1;

    if (baseData.isOverlap != 0) {
        const int64_t wGradAligned =
            Ops::Base::CeilAlign(inputData.wGrad, baseData.maxDataNumInOneBlock);
        const int64_t gradIndexPlaneBytes =
            inputData.hGrad * wGradAligned * (baseData.inputBytes + baseData.indexBytes);

        std::cout << "[DBG][CheckUBSize][Overlap] "
                  << "wGradAligned=" << wGradAligned
                  << " gradIndexPlaneBytes=" << gradIndexPlaneBytes
                  << " availableUb/2=" << (baseData.availableUb / 2)
                  << std::endl;

        if (gradIndexPlaneBytes > (baseData.availableUb / 2)) {
            std::cout << "[DBG][CheckUBSize][Overlap] return false, gradIndexPlaneBytes too large" << std::endl;
            return false;
        }

        splitData.hOutputInner = inputData.hX;
        splitData.wOutputInner = inputData.wX;

        DoBufferCalculate();

        const bool ret = splitData.totalBufferSize <= baseData.availableUb;
        std::cout << "[DBG][CheckUBSize][Overlap] "
                  << "hOutputInner=" << splitData.hOutputInner
                  << " wOutputInner=" << splitData.wOutputInner
                  << " totalBufferSize=" << splitData.totalBufferSize
                  << " availableUb=" << baseData.availableUb
                  << " ret=" << ret
                  << std::endl;
        return ret;
    }

    splitData.hOutputInner = 1;
    splitData.wOutputInner = std::min<int64_t>(inputData.wX, baseData.proDataNumInOneBeatT2);

    DoBufferCalculate();

    const bool ret = splitData.totalBufferSize <= baseData.availableUb;
    std::cout << "[DBG][CheckUBSize][NoOverlap] "
              << "hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << " totalBufferSize=" << splitData.totalBufferSize
              << " availableUb=" << baseData.availableUb
              << " ret=" << ret
              << std::endl;
    return ret;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();

    std::cout << "[DBG][DoOpTiling] "
              << "highAxisInner=" << splitData.highAxisInner
              << " highAxisTail=" << splitData.highAxisTail
              << " highAxisOuter=" << splitData.highAxisOuter
              << " hOutputInner=" << splitData.hOutputInner
              << " hOutputTail=" << splitData.hOutputTail
              << " hOutputOuter=" << splitData.hOutputOuter
              << " wOutputInner=" << splitData.wOutputInner
              << " wOutputTail=" << splitData.wOutputTail
              << " wOutputOuter=" << splitData.wOutputOuter
              << " totalBaseBlockNum=" << splitData.totalBaseBlockNum
              << " normalCoreProcessNum=" << splitData.normalCoreProcessNum
              << " tailCoreProcessNum=" << splitData.tailCoreProcessNum
              << " usedCoreNum=" << splitData.usedCoreNum
              << std::endl;

    return SetTilingData();
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::GetWorkspaceSize()
{
    std::cout << "[DBG][GetWorkspaceSize] return GRAPH_SUCCESS" << std::endl;
    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPoolGradNCHWBigTilingCommon::GetTilingKey() const
{
    int64_t planeSize = (inputData.inputFormat == ge::Format::FORMAT_NHWC) ?
                            inputData.cX * inputData.hX * inputData.wX :
                            inputData.hX * inputData.wX;
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.hX * inputData.wX;

    uint32_t idxDtype = planeSize <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isBiggerThanInt32 = outDataCount > static_cast<int64_t>(MAX_INT32) ? 1U : 0U;
    uint32_t isChannelLast = (inputData.inputFormat == ge::Format::FORMAT_NHWC) ? 1U : 0U;
    uint32_t isSimt = 0U;
    uint32_t isCheckRange = (splitData.isCheckRange != 0) ? 1U : 0U;

    uint64_t key = GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange, isBiggerThanInt32, 1);

    std::cout << "[DBG][GetTilingKey] "
              << "planeSize=" << planeSize
              << " outDataCount=" << outDataCount
              << " idxDtype=" << idxDtype
              << " isBiggerThanInt32=" << isBiggerThanInt32
              << " isChannelLast=" << isChannelLast
              << " isSimt=" << isSimt
              << " isCheckRange=" << isCheckRange
              << " key=" << key
              << std::endl;

    return key;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::PostTiling()
{
    uint64_t key = GetTilingKey();
    context_->SetTilingKey(key);
    context_->SetBlockDim(splitData.usedCoreNum);

    std::cout << "[DBG][PostTiling] "
              << "tilingKey=" << key
              << " blockDim=" << splitData.usedCoreNum
              << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::DoLibApiTiling()
{
    std::cout << "[DBG][DoLibApiTiling] return GRAPH_SUCCESS" << std::endl;
    return ge::GRAPH_SUCCESS;
}

bool MaxPoolGradNCHWBigTilingCommon::IsMeetTargetCoreNum() const
{
    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    const int64_t tmpHighAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    bool ret = (tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOuter) >= baseData.coreUsedForBestPerformance;

    std::cout << "[DBG][IsMeetTargetCoreNum] "
              << "tmpWOutputOuter=" << tmpWOutputOuter
              << " tmpHOutputOuter=" << tmpHOutputOuter
              << " tmpHighAxisOuter=" << tmpHighAxisOuter
              << " product=" << (tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOuter)
              << " coreUsedForBestPerformance=" << baseData.coreUsedForBestPerformance
              << " ret=" << ret
              << std::endl;

    return ret;
}

void MaxPoolGradNCHWBigTilingCommon::DoBufferCalculate()
{
    const int64_t hArgmaxInner =
        std::min<int64_t>(inputData.hGrad,
                          Ops::Base::CeilDiv(splitData.hOutputInner + inputData.hKernel - 1, inputData.hStride));
    const int64_t wArgmaxInner =
        std::min<int64_t>(inputData.wGrad,
                          Ops::Base::CeilDiv(splitData.wOutputInner + inputData.wKernel - 1, inputData.wStride));

    const int64_t wArgmaxInnerAligned = Ops::Base::CeilAlign(wArgmaxInner, baseData.maxDataNumInOneBlock);
    const int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);

    const int64_t argmaxPlaneSizeHW = hArgmaxInner * wArgmaxInnerAligned;
    const int64_t outputPlaneSizeHW = splitData.hOutputInner * wOutputInnerAligned;

    const int64_t fullKernelCount = inputData.hKernel * inputData.wKernel;
    const int64_t maxCount = std::min<int64_t>(fullKernelCount, BIG_MAX_KERNEL_COUNT);
    splitData.inputBufferSize = maxCount * baseData.inputBytes;

    splitData.gradBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.inputBytes;
    splitData.argmaxBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.indexBytes;
    splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeHW * BIG_FLOAT32_SIZE;

    splitData.totalBufferSize =
        splitData.inputBufferSize * BIG_DOUBLE_BUFFER +
        splitData.gradBufferSize * BIG_DOUBLE_BUFFER +
        splitData.outputBufferSize * BIG_DOUBLE_BUFFER +
        splitData.argmaxBufferSize +
        BIG_MERGE_BUF_ALIGN;

    std::cout << "[DBG][DoBufferCalculate] "
              << "hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << " highAxisInner=" << splitData.highAxisInner
              << " hArgmaxInner=" << hArgmaxInner
              << " wArgmaxInner=" << wArgmaxInner
              << " wArgmaxInnerAligned=" << wArgmaxInnerAligned
              << " wOutputInnerAligned=" << wOutputInnerAligned
              << " argmaxPlaneSizeHW=" << argmaxPlaneSizeHW
              << " outputPlaneSizeHW=" << outputPlaneSizeHW
              << " fullKernelCount=" << fullKernelCount
              << " maxCount=" << maxCount
              << " inputBufferSize=" << splitData.inputBufferSize
              << " gradBufferSize=" << splitData.gradBufferSize
              << " argmaxBufferSize=" << splitData.argmaxBufferSize
              << " outputBufferSize=" << splitData.outputBufferSize
              << " totalBufferSize=" << splitData.totalBufferSize
              << std::endl;
}

bool MaxPoolGradNCHWBigTilingCommon::IsMeetUBSize()
{
    DoBufferCalculate();
    bool ret = splitData.totalBufferSize <= baseData.availableUb;
    std::cout << "[DBG][IsMeetUBSize] "
              << "totalBufferSize=" << splitData.totalBufferSize
              << " availableUb=" << baseData.availableUb
              << " ret=" << ret
              << std::endl;
    return ret;
}

bool MaxPoolGradNCHWBigTilingCommon::TrySplitNC()
{
    splitData.hOutputInner = inputData.hX;
    splitData.wOutputInner = inputData.wX;

    splitData.highAxisInner = Ops::Base::CeilDiv(baseData.inputNCSize, baseData.coreUsedForBestPerformance);
    std::cout << "[DBG][TrySplitNC] first try "
              << "highAxisInner=" << splitData.highAxisInner
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << std::endl;

    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        std::cout << "[DBG][TrySplitNC] success in first try" << std::endl;
        return true;
    }

    splitData.highAxisInner = 1;
    if (!(IsMeetUBSize() && IsMeetTargetCoreNum())) {
        std::cout << "[DBG][TrySplitNC] failed when highAxisInner=1" << std::endl;
        return false;
    }

    int64_t left = 1;
    int64_t right = baseData.inputNCSize;
    int64_t bestSplit = 1;

    while (left <= right) {
        const int64_t mid = left + (right - left) / 2;
        splitData.highAxisInner = mid;
        bool meetUb = IsMeetUBSize();
        bool meetCore = IsMeetTargetCoreNum();

        std::cout << "[DBG][TrySplitNC][BinarySearch] "
                  << "left=" << left
                  << " right=" << right
                  << " mid=" << mid
                  << " meetUb=" << meetUb
                  << " meetCore=" << meetCore
                  << std::endl;

        if (meetUb && meetCore) {
            bestSplit = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    splitData.highAxisInner = bestSplit;
    std::cout << "[DBG][TrySplitNC] final bestSplit=" << bestSplit << std::endl;
    return true;
}

bool MaxPoolGradNCHWBigTilingCommon::TrySplitAlignH()
{
    splitData.highAxisInner = 1;
    splitData.wOutputInner = inputData.wX;
    splitData.hOutputInner = inputData.hStride;

    std::cout << "[DBG][TrySplitAlignH] init "
              << "highAxisInner=" << splitData.highAxisInner
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << std::endl;

    if (!(IsMeetUBSize() && IsMeetTargetCoreNum())) {
        std::cout << "[DBG][TrySplitAlignH] init failed" << std::endl;
        return false;
    }

    int64_t left = 1;
    int64_t right = Ops::Base::CeilDiv(inputData.hX, inputData.hStride);
    int64_t bestSplit = 1;

    while (left <= right) {
        const int64_t mid = left + (right - left) / 2;
        splitData.hOutputInner = mid * inputData.hStride;
        if (splitData.hOutputInner > inputData.hX) {
            splitData.hOutputInner = inputData.hX;
        }

        bool meetUb = IsMeetUBSize();
        bool meetCore = IsMeetTargetCoreNum();

        std::cout << "[DBG][TrySplitAlignH][BinarySearch] "
                  << "left=" << left
                  << " right=" << right
                  << " mid=" << mid
                  << " hOutputInner=" << splitData.hOutputInner
                  << " meetUb=" << meetUb
                  << " meetCore=" << meetCore
                  << std::endl;

        if (meetUb && meetCore) {
            bestSplit = splitData.hOutputInner;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    splitData.hOutputInner = bestSplit;
    std::cout << "[DBG][TrySplitAlignH] final bestSplit=" << bestSplit << std::endl;
    return true;
}

bool MaxPoolGradNCHWBigTilingCommon::TrySplitAlignW()
{
    splitData.highAxisInner = 1;
    splitData.hOutputInner = std::min<int64_t>(inputData.hX, inputData.hStride);
    splitData.wOutputInner = inputData.wStride;

    std::cout << "[DBG][TrySplitAlignW] init "
              << "highAxisInner=" << splitData.highAxisInner
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << std::endl;

    if (!(IsMeetUBSize() && IsMeetTargetCoreNum())) {
        std::cout << "[DBG][TrySplitAlignW] init failed" << std::endl;
        return false;
    }

    int64_t left = 1;
    int64_t right = Ops::Base::CeilDiv(inputData.wX, inputData.wStride);
    int64_t bestSplit = 1;

    while (left <= right) {
        const int64_t mid = left + (right - left) / 2;
        splitData.wOutputInner = mid * inputData.wStride;
        if (splitData.wOutputInner > inputData.wX) {
            splitData.wOutputInner = inputData.wX;
        }

        bool meetUb = IsMeetUBSize();
        bool meetCore = IsMeetTargetCoreNum();

        std::cout << "[DBG][TrySplitAlignW][BinarySearch] "
                  << "left=" << left
                  << " right=" << right
                  << " mid=" << mid
                  << " wOutputInner=" << splitData.wOutputInner
                  << " meetUb=" << meetUb
                  << " meetCore=" << meetCore
                  << std::endl;

        if (meetUb && meetCore) {
            bestSplit = splitData.wOutputInner;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    splitData.wOutputInner = bestSplit;
    std::cout << "[DBG][TrySplitAlignW] final bestSplit=" << bestSplit << std::endl;
    return true;
}

void MaxPoolGradNCHWBigTilingCommon::DynamicAdjustmentWH()
{
    int64_t oldHOutputInner = splitData.hOutputInner;
    int64_t oldWOutputInner = splitData.wOutputInner;
    int64_t oldHOutputOuter = splitData.hOutputOuter;
    int64_t oldWOutputOuter = splitData.wOutputOuter;

    if (splitData.hOutputInner == 1) {
        splitData.wOutputOuter++;
        splitData.wOutputInner = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputOuter);
    } else {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputOuter);
    }

    splitData.hOutputInner = std::max<int64_t>(1, splitData.hOutputInner);
    splitData.wOutputInner = std::max<int64_t>(1, splitData.wOutputInner);

    std::cout << "[DBG][DynamicAdjustmentWH] "
              << "oldHOutputInner=" << oldHOutputInner
              << " oldWOutputInner=" << oldWOutputInner
              << " oldHOutputOuter=" << oldHOutputOuter
              << " oldWOutputOuter=" << oldWOutputOuter
              << " newHOutputInner=" << splitData.hOutputInner
              << " newWOutputInner=" << splitData.wOutputInner
              << " newHOutputOuter=" << splitData.hOutputOuter
              << " newWOutputOuter=" << splitData.wOutputOuter
              << std::endl;
}

void MaxPoolGradNCHWBigTilingCommon::SplitUnalignHW()
{
    splitData.highAxisInner = 1;

    if (baseData.isPad == 0) {
        splitData.hOutputInner = std::min<int64_t>(inputData.hX, inputData.hStride);
        splitData.wOutputInner = std::min<int64_t>(inputData.wX, inputData.wStride);
    } else {
        splitData.hOutputInner = inputData.hX;
        splitData.wOutputInner = inputData.wX;
    }

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);

    std::cout << "[DBG][SplitUnalignHW] init "
              << "highAxisInner=" << splitData.highAxisInner
              << " hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << " hOutputOuter=" << splitData.hOutputOuter
              << " wOutputOuter=" << splitData.wOutputOuter
              << std::endl;

    while (splitData.hOutputInner != 1 || splitData.wOutputInner > baseData.proDataNumInOneBeatT2) {
        bool meetCore = IsMeetTargetCoreNum();
        bool meetUb = IsMeetUBSize();

        std::cout << "[DBG][SplitUnalignHW][Loop] "
                  << "hOutputInner=" << splitData.hOutputInner
                  << " wOutputInner=" << splitData.wOutputInner
                  << " hOutputOuter=" << splitData.hOutputOuter
                  << " wOutputOuter=" << splitData.wOutputOuter
                  << " meetCore=" << meetCore
                  << " meetUb=" << meetUb
                  << std::endl;

        if (!meetCore || !meetUb) {
            DynamicAdjustmentWH();
        } else {
            std::cout << "[DBG][SplitUnalignHW] success before fallback end" << std::endl;
            return;
        }
    }

    splitData.wOutputInner = std::min<int64_t>(inputData.wX, baseData.proDataNumInOneBeatT2);

    std::cout << "[DBG][SplitUnalignHW] final fallback "
              << "hOutputInner=" << splitData.hOutputInner
              << " wOutputInner=" << splitData.wOutputInner
              << std::endl;
}

void MaxPoolGradNCHWBigTilingCommon::SearchBestTiling()
{
    splitData.isCheckRange = 0;

    std::cout << "[DBG][SearchBestTiling] start "
              << "isOverlap=" << baseData.isOverlap
              << " isPad=" << baseData.isPad
              << std::endl;

    if (baseData.isOverlap != 0) {
        splitData.isCheckRange = 1;
        splitData.hOutputInner = inputData.hX;
        splitData.wOutputInner = inputData.wX;

        int64_t left = 1;
        int64_t right = baseData.inputNCSize;
        int64_t bestSplit = 1;

        while (left <= right) {
            const int64_t mid = left + (right - left) / 2;
            splitData.highAxisInner = mid;
            bool meetUb = IsMeetUBSize();

            std::cout << "[DBG][SearchBestTiling][Overlap][BinarySearch] "
                      << "left=" << left
                      << " right=" << right
                      << " mid=" << mid
                      << " meetUb=" << meetUb
                      << std::endl;

            if (meetUb) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }

        splitData.highAxisInner = bestSplit;
        std::cout << "[DBG][SearchBestTiling][Overlap] final bestSplit=" << bestSplit << std::endl;
        return;
    }

    if (TrySplitNC()) {
        std::cout << "[DBG][SearchBestTiling] use TrySplitNC" << std::endl;
        return;
    }

    if (baseData.isPad == 0) {
        if (TrySplitAlignH()) {
            std::cout << "[DBG][SearchBestTiling] use TrySplitAlignH" << std::endl;
            return;
        }
        if (TrySplitAlignW()) {
            std::cout << "[DBG][SearchBestTiling] use TrySplitAlignW" << std::endl;
            return;
        }
    }

    splitData.isCheckRange = 1;
    std::cout << "[DBG][SearchBestTiling] fallback SplitUnalignHW, set isCheckRange=1" << std::endl;
    SplitUnalignHW();
}

void MaxPoolGradNCHWBigTilingCommon::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
    {
        const int64_t tempWOutputTail = inputData.wX % splitData.wOutputInner;
        splitData.wOutputTail = (tempWOutputTail == 0) ? splitData.wOutputInner : tempWOutputTail;
    }

    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    {
        const int64_t tempHOutputTail = inputData.hX % splitData.hOutputInner;
        splitData.hOutputTail = (tempHOutputTail == 0) ? splitData.hOutputInner : tempHOutputTail;
    }

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    {
        const int64_t tempHighAxisTail = baseData.inputNCSize % splitData.highAxisInner;
        splitData.highAxisTail = (tempHighAxisTail == 0) ? splitData.highAxisInner : tempHighAxisTail;
    }

    std::cout << "[DBG][DoUBTiling] "
              << "isCheckRange=" << splitData.isCheckRange
              << " highAxisInner=" << splitData.highAxisInner
              << " highAxisTail=" << splitData.highAxisTail
              << " highAxisOuter=" << splitData.highAxisOuter
              << " hOutputInner=" << splitData.hOutputInner
              << " hOutputTail=" << splitData.hOutputTail
              << " hOutputOuter=" << splitData.hOutputOuter
              << " wOutputInner=" << splitData.wOutputInner
              << " wOutputTail=" << splitData.wOutputTail
              << " wOutputOuter=" << splitData.wOutputOuter
              << std::endl;
}

void MaxPoolGradNCHWBigTilingCommon::DoBlockTiling()
{
    splitData.totalBaseBlockNum = splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter;
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);

    std::cout << "[DBG][DoBlockTiling] "
              << "totalBaseBlockNum=" << splitData.totalBaseBlockNum
              << " normalCoreProcessNum=" << splitData.normalCoreProcessNum
              << " usedCoreNum=" << splitData.usedCoreNum
              << " tailCoreProcessNum=" << splitData.tailCoreProcessNum
              << std::endl;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::SetTilingData()
{
    auto* tilingData =
        context_->GetTilingData<MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingData);

    tilingData->hArgmax = inputData.hGrad;
    tilingData->wArgmax = inputData.wGrad;
    tilingData->hOutput = inputData.hX;
    tilingData->wOutput = inputData.wX;
    tilingData->hKernel = inputData.hKernel;
    tilingData->wKernel = inputData.wKernel;
    tilingData->hStride = inputData.hStride;
    tilingData->wStride = inputData.wStride;
    tilingData->padH = inputData.hPad;
    tilingData->padW = inputData.wPad;
    tilingData->dilationH = inputData.hDilation;
    tilingData->dilationW = inputData.wDilation;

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

    tilingData->inputBufferSize = splitData.inputBufferSize;
    tilingData->outputBufferSize = splitData.outputBufferSize;
    tilingData->gradBufferSize = splitData.gradBufferSize;
    tilingData->argmaxBufferSize = splitData.argmaxBufferSize;

    tilingData->hProBatchSize = baseData.hProBatchSize;
    tilingData->wProBatchSize = baseData.wProBatchSize;

    std::cout << "[DBG][SetTilingData] "
              << "hArgmax=" << tilingData->hArgmax
              << " wArgmax=" << tilingData->wArgmax
              << " hOutput=" << tilingData->hOutput
              << " wOutput=" << tilingData->wOutput
              << " hKernel=" << tilingData->hKernel
              << " wKernel=" << tilingData->wKernel
              << " hStride=" << tilingData->hStride
              << " wStride=" << tilingData->wStride
              << " padH=" << tilingData->padH
              << " padW=" << tilingData->padW
              << " dilationH=" << tilingData->dilationH
              << " dilationW=" << tilingData->dilationW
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
              << " inputBufferSize=" << tilingData->inputBufferSize
              << " outputBufferSize=" << tilingData->outputBufferSize
              << " gradBufferSize=" << tilingData->gradBufferSize
              << " argmaxBufferSize=" << tilingData->argmaxBufferSize
              << " hProBatchSize=" << tilingData->hProBatchSize
              << " wProBatchSize=" << tilingData->wProBatchSize
              << std::endl;

    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPoolGrad", MaxPoolGradNCHWBigTilingCommon, 0);
} // namespace optiling