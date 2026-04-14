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
#include <iostream>
#include <sstream>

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

    std::cout << "big_init_format=" << static_cast<int64_t>(inputData.inputFormat) << std::endl;
    std::cout << "big_init_hX=" << inputData.hX << std::endl;
    std::cout << "big_init_wX=" << inputData.wX << std::endl;
    std::cout << "big_init_hGrad=" << inputData.hGrad << std::endl;
    std::cout << "big_init_wGrad=" << inputData.wGrad << std::endl;
    std::cout << "big_init_hKernel=" << inputData.hKernel << std::endl;
    std::cout << "big_init_wKernel=" << inputData.wKernel << std::endl;
    std::cout << "big_init_hStride=" << inputData.hStride << std::endl;
    std::cout << "big_init_wStride=" << inputData.wStride << std::endl;
    std::cout << "big_init_inputBytes=" << baseData.inputBytes << std::endl;
    std::cout << "big_init_indexBytes=" << baseData.indexBytes << std::endl;
    std::cout << "big_init_availableUb=" << baseData.availableUb << std::endl;
    std::cout << "big_init_maxDataNumInOneBlock=" << baseData.maxDataNumInOneBlock << std::endl;
    std::cout << "big_init_proDataNumInOneBeatT2=" << baseData.proDataNumInOneBeatT2 << std::endl;
    std::cout << "big_init_inputNCSize=" << baseData.inputNCSize << std::endl;
    std::cout << "big_init_hProBatchSize=" << baseData.hProBatchSize << std::endl;
    std::cout << "big_init_wProBatchSize=" << baseData.wProBatchSize << std::endl;
    std::cout << "big_init_isOverlap=" << baseData.isOverlap << std::endl;
}

bool MaxPoolGradNCHWBigTilingCommon::IsCapable()
{
    std::cout << "big_IsCapable_enter=1" << std::endl;
    InitializationVars();

    if (inputData.inputFormat != ge::Format::FORMAT_NCHW) {
        std::cout << "big_IsCapable_fail_format=1" << std::endl;
        std::cout << "big_IsCapable_inputFormat=" << static_cast<int64_t>(inputData.inputFormat) << std::endl;
        std::cout << "big_IsCapable_expectNCHW=" << static_cast<int64_t>(ge::Format::FORMAT_NCHW) << std::endl;
        return false;
    }

    const int64_t fullKernelCount = inputData.hKernel * inputData.wKernel;
    std::cout << "big_IsCapable_fullKernelCount=" << fullKernelCount << std::endl;
    std::cout << "big_IsCapable_threshold=" << BIG_KERNEL_THRESHOLD << std::endl;
    if (fullKernelCount <= BIG_KERNEL_THRESHOLD) {
        std::cout << "big_IsCapable_fail_kernel_threshold=1" << std::endl;
        return false;
    }

    const bool ret = CheckUBSize();
    std::cout << "big_IsCapable_CheckUBSize_ret=" << ret << std::endl;
    return ret;
}

bool MaxPoolGradNCHWBigTilingCommon::CheckUBSize()
{
    std::cout << "big_CheckUBSize_enter=1" << std::endl;
    splitData.highAxisInner = 1;

    if (baseData.isOverlap != 0) {
        std::cout << "big_CheckUBSize_overlap_branch=1" << std::endl;

        const int64_t wGradAligned =
            Ops::Base::CeilAlign(inputData.wGrad, baseData.maxDataNumInOneBlock);
        const int64_t gradIndexPlaneBytes =
            inputData.hGrad * wGradAligned * (baseData.inputBytes + baseData.indexBytes);

        std::cout << "big_CheckUBSize_wGradAligned=" << wGradAligned << std::endl;
        std::cout << "big_CheckUBSize_gradIndexPlaneBytes=" << gradIndexPlaneBytes << std::endl;
        std::cout << "big_CheckUBSize_availableUbHalf=" << (baseData.availableUb / 2) << std::endl;

        if (gradIndexPlaneBytes > (baseData.availableUb / 2)) {
            std::cout << "big_CheckUBSize_fail_gradIndexPlane=1" << std::endl;
            return false;
        }

        splitData.hOutputInner = inputData.hX;
        splitData.wOutputInner = inputData.wX;

        std::cout << "big_CheckUBSize_overlap_hOutputInner=" << splitData.hOutputInner << std::endl;
        std::cout << "big_CheckUBSize_overlap_wOutputInner=" << splitData.wOutputInner << std::endl;

        DoBufferCalculate();

        std::cout << "big_CheckUBSize_overlap_inputBufferSize=" << splitData.inputBufferSize << std::endl;
        std::cout << "big_CheckUBSize_overlap_gradBufferSize=" << splitData.gradBufferSize << std::endl;
        std::cout << "big_CheckUBSize_overlap_argmaxBufferSize=" << splitData.argmaxBufferSize << std::endl;
        std::cout << "big_CheckUBSize_overlap_outputBufferSize=" << splitData.outputBufferSize << std::endl;
        std::cout << "big_CheckUBSize_overlap_totalBufferSize=" << splitData.totalBufferSize << std::endl;
        std::cout << "big_CheckUBSize_overlap_availableUb=" << baseData.availableUb << std::endl;

        const bool ret = splitData.totalBufferSize <= baseData.availableUb;
        std::cout << "big_CheckUBSize_overlap_ret=" << ret << std::endl;
        return ret;
    }

    std::cout << "big_CheckUBSize_nonoverlap_branch=1" << std::endl;

    splitData.hOutputInner = 1;
    splitData.wOutputInner = std::min<int64_t>(inputData.wX, baseData.proDataNumInOneBeatT2);

    std::cout << "big_CheckUBSize_nonoverlap_hOutputInner=" << splitData.hOutputInner << std::endl;
    std::cout << "big_CheckUBSize_nonoverlap_wOutputInner=" << splitData.wOutputInner << std::endl;

    DoBufferCalculate();

    std::cout << "big_CheckUBSize_nonoverlap_inputBufferSize=" << splitData.inputBufferSize << std::endl;
    std::cout << "big_CheckUBSize_nonoverlap_gradBufferSize=" << splitData.gradBufferSize << std::endl;
    std::cout << "big_CheckUBSize_nonoverlap_argmaxBufferSize=" << splitData.argmaxBufferSize << std::endl;
    std::cout << "big_CheckUBSize_nonoverlap_outputBufferSize=" << splitData.outputBufferSize << std::endl;
    std::cout << "big_CheckUBSize_nonoverlap_totalBufferSize=" << splitData.totalBufferSize << std::endl;
    std::cout << "big_CheckUBSize_nonoverlap_availableUb=" << baseData.availableUb << std::endl;

    const bool ret = splitData.totalBufferSize <= baseData.availableUb;
    std::cout << "big_CheckUBSize_nonoverlap_ret=" << ret << std::endl;
    return ret;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::DoOpTiling()
{
    std::cout << "big_DoOpTiling_enter=1" << std::endl;
    DoUBTiling();
    DoBlockTiling();
    PrintBaseData();
    PrintSplitData();
    return SetTilingData();
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::GetWorkspaceSize()
{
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
    std::cout << "big_GetTilingKey_planeSize=" << planeSize << std::endl;
    std::cout << "big_GetTilingKey_outDataCount=" << outDataCount << std::endl;
    std::cout << "big_GetTilingKey_idxDtype=" << idxDtype << std::endl;
    std::cout << "big_GetTilingKey_isBiggerThanInt32=" << isBiggerThanInt32 << std::endl;
    std::cout << "big_GetTilingKey_isChannelLast=" << isChannelLast << std::endl;
    std::cout << "big_GetTilingKey_isSimt=" << isSimt << std::endl;
    std::cout << "big_GetTilingKey_isCheckRange=" << isCheckRange << std::endl;
    std::cout << "big_GetTilingKey_key=" << key << std::endl;
    return key;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::PostTiling()
{
    std::cout << "big_PostTiling_enter=1" << std::endl;
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(splitData.usedCoreNum);
    std::cout << "big_PostTiling_blockDim=" << splitData.usedCoreNum << std::endl;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

bool MaxPoolGradNCHWBigTilingCommon::IsMeetTargetCoreNum() const
{
    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputInner);
    const int64_t tmpHighAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return (tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOuter) >= baseData.coreUsedForBestPerformance;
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
}

bool MaxPoolGradNCHWBigTilingCommon::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool MaxPoolGradNCHWBigTilingCommon::TrySplitNC()
{
    splitData.hOutputInner = inputData.hX;
    splitData.wOutputInner = inputData.wX;

    splitData.highAxisInner = Ops::Base::CeilDiv(baseData.inputNCSize, baseData.coreUsedForBestPerformance);
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }

    splitData.highAxisInner = 1;
    if (!(IsMeetUBSize() && IsMeetTargetCoreNum())) {
        return false;
    }

    int64_t left = 1;
    int64_t right = baseData.inputNCSize;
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

bool MaxPoolGradNCHWBigTilingCommon::TrySplitAlignH()
{
    splitData.highAxisInner = 1;
    splitData.wOutputInner = inputData.wX;
    splitData.hOutputInner = inputData.hStride;

    if (!(IsMeetUBSize() && IsMeetTargetCoreNum())) {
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

        if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
            bestSplit = splitData.hOutputInner;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    splitData.hOutputInner = bestSplit;
    return true;
}

bool MaxPoolGradNCHWBigTilingCommon::TrySplitAlignW()
{
    splitData.highAxisInner = 1;
    splitData.hOutputInner = std::min<int64_t>(inputData.hX, inputData.hStride);
    splitData.wOutputInner = inputData.wStride;

    if (!(IsMeetUBSize() && IsMeetTargetCoreNum())) {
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

        if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
            bestSplit = splitData.wOutputInner;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    splitData.wOutputInner = bestSplit;
    return true;
}

void MaxPoolGradNCHWBigTilingCommon::DynamicAdjustmentWH()
{
    if (splitData.hOutputInner == 1) {
        splitData.wOutputOuter++;
        splitData.wOutputInner = Ops::Base::CeilDiv(inputData.wX, splitData.wOutputOuter);
    } else {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(inputData.hX, splitData.hOutputOuter);
    }

    splitData.hOutputInner = std::max<int64_t>(1, splitData.hOutputInner);
    splitData.wOutputInner = std::max<int64_t>(1, splitData.wOutputInner);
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

    while (splitData.hOutputInner != 1 || splitData.wOutputInner > baseData.proDataNumInOneBeatT2) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentWH();
        } else {
            return;
        }
    }

    splitData.wOutputInner = std::min<int64_t>(inputData.wX, baseData.proDataNumInOneBeatT2);
}

void MaxPoolGradNCHWBigTilingCommon::SearchBestTiling()
{
    splitData.isCheckRange = 0;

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
            if (IsMeetUBSize()) {
                bestSplit = mid;
                left = mid + 1;
            } else {
                right = mid - 1;
            }
        }

        splitData.highAxisInner = bestSplit;
        return;
    }

    if (TrySplitNC()) {
        return;
    }

    if (baseData.isPad == 0) {
        if (TrySplitAlignH()) {
            return;
        }
        if (TrySplitAlignW()) {
            return;
        }
    }

    splitData.isCheckRange = 1;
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
}

void MaxPoolGradNCHWBigTilingCommon::DoBlockTiling()
{
    splitData.totalBaseBlockNum = splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter;
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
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

    return ge::GRAPH_SUCCESS;
}

void MaxPoolGradNCHWBigTilingCommon::PrintBaseData() const
{
    OP_LOGD("MaxPoolGradNCHW", "[MaxPoolGradNCHWBigKernel] PrintBaseData start running");

    std::ostringstream info;
    info << "baseData.vRegSize: " << baseData.vRegSize << std::endl;
    info << "baseData.ubBlockSize: " << baseData.ubBlockSize << std::endl;
    info << "baseData.inputBytes: " << baseData.inputBytes << std::endl;
    info << "baseData.indexBytes: " << baseData.indexBytes << std::endl;
    info << "baseData.availableUb: " << baseData.availableUb << std::endl;
    info << "baseData.maxDataNumInOneBlock: " << baseData.maxDataNumInOneBlock << std::endl;
    info << "baseData.proDataNumInOneBeatT2: " << baseData.proDataNumInOneBeatT2 << std::endl;
    info << "baseData.totalCoreNum: " << baseData.totalCoreNum << std::endl;
    info << "baseData.coreUsedForBestPerformance: " << baseData.coreUsedForBestPerformance << std::endl;
    info << "baseData.isPad: " << baseData.isPad << std::endl;
    info << "baseData.isOverlap: " << baseData.isOverlap << std::endl;
    info << "baseData.hProBatchSize: " << baseData.hProBatchSize << std::endl;
    info << "baseData.wProBatchSize: " << baseData.wProBatchSize << std::endl;
    info << "baseData.inputNCSize: " << baseData.inputNCSize << std::endl;

    OP_LOGI("MaxPoolGradNCHW", "%s", info.str().c_str());
}

void MaxPoolGradNCHWBigTilingCommon::PrintSplitData() const
{
    OP_LOGD("MaxPoolGradNCHW", "[MaxPoolGradNCHWBigKernel] PrintSplitData start running");

    std::ostringstream info;
    info << "splitData.isCheckRange: " << splitData.isCheckRange << std::endl;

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

    info << "splitData.inputBufferSize: " << splitData.inputBufferSize << std::endl;
    info << "splitData.outputBufferSize: " << splitData.outputBufferSize << std::endl;
    info << "splitData.gradBufferSize: " << splitData.gradBufferSize << std::endl;
    info << "splitData.argmaxBufferSize: " << splitData.argmaxBufferSize << std::endl;
    info << "splitData.totalBufferSize: " << splitData.totalBufferSize << std::endl;

    OP_LOGI("MaxPoolGradNCHW", "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("MaxPoolGrad", MaxPoolGradNCHWBigTilingCommon, 0);
} // namespace optiling