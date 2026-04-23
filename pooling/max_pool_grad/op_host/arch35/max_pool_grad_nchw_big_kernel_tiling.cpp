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

#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool_grad_tiling.h"

namespace optiling {
using namespace ge;
using namespace PoolGradNameSpace;

void MaxPoolGradNCHWBigTilingCommon::InitializationVars()
{
    std::cout << "[MaxPoolGradNCHWBigTilingCommon::InitializationVars] begin" << std::endl;
    std::cout << "  inputData.inputFormat=" << static_cast<int64_t>(inputData.inputFormat)
              << ", inputData.inputDtype=" << static_cast<int64_t>(inputData.inputDtype)
              << ", inputData.isInt32Meet=" << inputData.isInt32Meet << std::endl;
    std::cout << "  input shape: nX=" << inputData.nX
              << ", cX=" << inputData.cX
              << ", hX=" << inputData.hX
              << ", wX=" << inputData.wX << std::endl;
    std::cout << "  grad shape: hGrad=" << inputData.hGrad
              << ", wGrad=" << inputData.wGrad << std::endl;
    std::cout << "  kernel/stride/pad/dilation: hKernel=" << inputData.hKernel
              << ", wKernel=" << inputData.wKernel
              << ", hStride=" << inputData.hStride
              << ", wStride=" << inputData.wStride
              << ", hPad=" << inputData.hPad
              << ", wPad=" << inputData.wPad
              << ", hDilation=" << inputData.hDilation
              << ", wDilation=" << inputData.wDilation << std::endl;
    std::cout << "  ubSize_=" << ubSize_ << ", coreNum_=" << coreNum_ << std::endl;
    auto compileInfoPtr = context_->GetCompiledInfo<MaxPoolGradWithArgmaxCompileInfo>();
    if (compileInfoPtr != nullptr) {
        ubSize_ = compileInfoPtr->ubSize;
        coreNum_ = compileInfoPtr->coreNum;
    }
    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = inputData.inputDtype == ge::DT_FLOAT ? BIG_FLOAT32_SIZE : BIG_FLOAT16_SIZE;
    baseData.indexBytes = inputData.isInt32Meet ? BIG_INT32_SIZE : BIG_INT64_SIZE;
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

    std::cout << "  baseData.vRegSize=" << baseData.vRegSize
              << ", baseData.ubBlockSize=" << baseData.ubBlockSize
              << ", baseData.inputBytes=" << baseData.inputBytes
              << ", baseData.indexBytes=" << baseData.indexBytes
              << ", baseData.availableUb=" << baseData.availableUb << std::endl;
    std::cout << "  oneBlockNumT1=" << oneBlockNumT1
              << ", oneBlockNumT2=" << oneBlockNumT2
              << ", baseData.maxDataNumInOneBlock=" << baseData.maxDataNumInOneBlock
              << ", baseData.proDataNumInOneBeatT2=" << baseData.proDataNumInOneBeatT2 << std::endl;
    std::cout << "  baseData.inputNCSize=" << baseData.inputNCSize
              << ", baseData.isPad=" << baseData.isPad
              << ", baseData.hProBatchSize=" << baseData.hProBatchSize
              << ", baseData.wProBatchSize=" << baseData.wProBatchSize
              << ", baseData.isOverlap=" << baseData.isOverlap << std::endl;
    std::cout << "[MaxPoolGradNCHWBigTilingCommon::InitializationVars] end" << std::endl;
}

bool MaxPoolGradNCHWBigTilingCommon::IsCapable()
{
    std::cout << "[MaxPoolGradNCHWBigTilingCommon::IsCapable] begin" << std::endl;
    InitializationVars();

    if (inputData.inputFormat != ge::Format::FORMAT_NCHW) {
        std::cout << "  IsCapable return false: input format is not NCHW, inputFormat="
                  << static_cast<int64_t>(inputData.inputFormat) << std::endl;
        return false;
    }

    if (inputData.hDilation != 1 || inputData.wDilation != 1) {
        std::cout << "  IsCapable return false: dilation is not 1, hDilation=" << inputData.hDilation
                  << ", wDilation=" << inputData.wDilation << std::endl;
        return false;
    }

    const int64_t fullKernelCount = inputData.hKernel * inputData.wKernel;
    std::cout << "  fullKernelCount=" << fullKernelCount
              << ", BIG_KERNEL_THRESHOLD=" << BIG_KERNEL_THRESHOLD << std::endl;
    if (fullKernelCount <= BIG_KERNEL_THRESHOLD) {
        std::cout << "  IsCapable return false: fullKernelCount <= BIG_KERNEL_THRESHOLD" << std::endl;
        return false;
    }

    bool ret = CheckUBSize();
    std::cout << "  CheckUBSize ret=" << ret << std::endl;
    std::cout << "[MaxPoolGradNCHWBigTilingCommon::IsCapable] end" << std::endl;
    return ret;
}

bool MaxPoolGradNCHWBigTilingCommon::CheckUBSize()
{
    std::cout << "[MaxPoolGradNCHWBigTilingCommon::CheckUBSize] begin" << std::endl;
    splitData.highAxisInner = 1;
    std::cout << "  init splitData.highAxisInner=" << splitData.highAxisInner
              << ", baseData.isOverlap=" << baseData.isOverlap << std::endl;

    if (baseData.isOverlap != 0) {
        splitData.hOutputInner = inputData.hX;
        splitData.wOutputInner = inputData.wX;
        std::cout << "  overlap branch: hOutputInner=" << splitData.hOutputInner
                  << ", wOutputInner=" << splitData.wOutputInner << std::endl;
        DoBufferCalculate();

        bool ret = splitData.totalBufferSize <= baseData.availableUb;
        std::cout << "  overlap branch result: totalBufferSize=" << splitData.totalBufferSize
                  << ", availableUb=" << baseData.availableUb
                  << ", ret=" << ret << std::endl;
        std::cout << "[MaxPoolGradNCHWBigTilingCommon::CheckUBSize] end" << std::endl;
        return ret;
    }

    splitData.hOutputInner = 1;
    splitData.wOutputInner = std::min<int64_t>(inputData.wX, baseData.proDataNumInOneBeatT2);
    std::cout << "  no-overlap branch: hOutputInner=" << splitData.hOutputInner
              << ", wOutputInner=" << splitData.wOutputInner
              << ", inputData.wX=" << inputData.wX
              << ", baseData.proDataNumInOneBeatT2=" << baseData.proDataNumInOneBeatT2 << std::endl;
    DoBufferCalculate();

    bool ret = splitData.totalBufferSize <= baseData.availableUb;
    std::cout << "  no-overlap branch result: totalBufferSize=" << splitData.totalBufferSize
              << ", availableUb=" << baseData.availableUb
              << ", ret=" << ret << std::endl;
    std::cout << "[MaxPoolGradNCHWBigTilingCommon::CheckUBSize] end" << std::endl;
    return ret;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    ge::graphStatus ret = SetTilingData();
    return ret;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::GetWorkspaceSize()
{
    size_t* workspaceSize = context_->GetWorkspaceSizes(1);
    workspaceSize[0] = 0;
    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPoolGradNCHWBigTilingCommon::GetTilingKey() const
{
    const int64_t planeSize = inputData.hX * inputData.wX;
    const int64_t outDataCount = inputData.nX * inputData.cX * inputData.hX * inputData.wX;

    uint32_t idxDtype = planeSize <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isBiggerThanInt32 = outDataCount > static_cast<int64_t>(MAX_INT32) ? 1U : 0U;
    uint32_t isChannelLast = 0U;
    uint32_t isSimt = 0U;
    uint32_t isCheckRange = (splitData.isCheckRange != 0) ? 1U : 0U;
    uint64_t key = GET_TPL_TILING_KEY(isSimt, isChannelLast, isCheckRange, 1, isBiggerThanInt32);
    return key;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::PostTiling()
{
    uint64_t key = GetTilingKey();
    context_->SetTilingKey(key);
    context_->SetBlockDim(splitData.usedCoreNum);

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
    std::cout << "[MaxPoolGradNCHWBigTilingCommon::DoBufferCalculate] begin" << std::endl;
    std::cout << "  splitData.highAxisInner=" << splitData.highAxisInner
              << ", splitData.hOutputInner=" << splitData.hOutputInner
              << ", splitData.wOutputInner=" << splitData.wOutputInner << std::endl;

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

    splitData.gradBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.inputBytes;
    splitData.argmaxBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.indexBytes;
    splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeHW * BIG_FLOAT32_SIZE;

    const int64_t fullKernelCount = inputData.hKernel * inputData.wKernel;
    const int64_t fullKernelBytes = fullKernelCount * baseData.inputBytes;
    const int64_t forwardInputAvailableBytes =
        std::max<int64_t>(0, baseData.availableUb - splitData.argmaxBufferSize - BIG_MERGE_BUF_ALIGN);
    const int64_t maxLoadCount = std::max<int64_t>(1, forwardInputAvailableBytes / baseData.inputBytes);

    if (fullKernelBytes <= forwardInputAvailableBytes) {
        splitData.inputBufferSize = fullKernelBytes;
    } else {
        splitData.inputBufferSize = maxLoadCount * baseData.inputBytes;
    }

    const int64_t forwardStageBufferSize = splitData.inputBufferSize * BIG_DOUBLE_BUFFER + BIG_MERGE_BUF_ALIGN;
    const int64_t backwardStageBufferSize =
        splitData.gradBufferSize * BIG_DOUBLE_BUFFER +
        splitData.outputBufferSize * BIG_DOUBLE_BUFFER;

    splitData.totalBufferSize =
        splitData.argmaxBufferSize + std::max<int64_t>(forwardStageBufferSize, backwardStageBufferSize);

    std::cout << "  hArgmaxInner=" << hArgmaxInner
              << ", wArgmaxInner=" << wArgmaxInner
              << ", wArgmaxInnerAligned=" << wArgmaxInnerAligned
              << ", wOutputInnerAligned=" << wOutputInnerAligned << std::endl;
    std::cout << "  argmaxPlaneSizeHW=" << argmaxPlaneSizeHW
              << ", outputPlaneSizeHW=" << outputPlaneSizeHW << std::endl;
    std::cout << "  gradBufferSize=" << splitData.gradBufferSize
              << ", argmaxBufferSize=" << splitData.argmaxBufferSize
              << ", outputBufferSize=" << splitData.outputBufferSize << std::endl;
    std::cout << "  fullKernelCount=" << fullKernelCount
              << ", fullKernelBytes=" << fullKernelBytes
              << ", forwardInputAvailableBytes=" << forwardInputAvailableBytes
              << ", maxLoadCount=" << maxLoadCount << std::endl;
    std::cout << "  inputBufferSize=" << splitData.inputBufferSize
              << ", forwardStageBufferSize=" << forwardStageBufferSize
              << ", backwardStageBufferSize=" << backwardStageBufferSize
              << ", totalBufferSize=" << splitData.totalBufferSize
              << ", availableUb=" << baseData.availableUb << std::endl;
    std::cout << "[MaxPoolGradNCHWBigTilingCommon::DoBufferCalculate] end" << std::endl;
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
        bool meetUb = IsMeetUBSize();
        bool meetCore = IsMeetTargetCoreNum();

        if (meetUb && meetCore) {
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

        bool meetUb = IsMeetUBSize();
        bool meetCore = IsMeetTargetCoreNum();
        if (meetUb && meetCore) {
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

        bool meetUb = IsMeetUBSize();
        bool meetCore = IsMeetTargetCoreNum();
        if (meetUb && meetCore) {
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
            break;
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
            bool meetUb = IsMeetUBSize();
            if (meetUb) {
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

    uint64_t tilingKey = GetTilingKey();
    tilingData->tilingKey = static_cast<int64_t>(tilingKey);

    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPoolGrad", MaxPoolGradNCHWBigTilingCommon, 0);

} // namespace optiling
