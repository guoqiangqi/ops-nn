/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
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
#include "max_pool_grad_nchw_big_kernel_tiling.h"

namespace optiling {
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESERVED_SIZE = 1024;
static constexpr int64_t DOUBLE_BUFFER = 2;

static constexpr int64_t BIG_KERNEL_THRESHOLD = 128;
static constexpr int64_t MAX_KERNEL_COUNT = 512;
static constexpr int64_t MERGE_BUF_ALIGN = 32;

static constexpr uint64_t BIG_NO_OVERLAP_TILING_KEY_NCHW_NO_CHECK = 201;
static constexpr uint64_t BIG_NO_OVERLAP_TILING_KEY_NCHW_CHECK = 202;

bool MaxPoolGradNCHWBigTilingCommon::IsCapable()
{
    if (inputData->inputFormat != ge::Format::FORMAT_NCHW) {
        return false;
    }

    const int64_t fullKernelCount = inputData->hKernel * inputData->wKernel;
    if (fullKernelCount <= BIG_KERNEL_THRESHOLD) {
        return false;
    }

    // big kernel 同时支持 overlap / no-overlap；
    // 真正的 UB 可行性由 CheckUBSize() 决定。
    return true;
}

void MaxPoolGradNCHWBigTilingCommon::InitializationVars(
    gert::TilingContext* contextIn, MaxPoolGradWithArgmaxHardwareInfo* hardwareData)
{
    context_ = contextIn;
    hardwareData_ = *hardwareData;

    baseData.vRegSize = Ops::Base::GetVRegSize(context_);
    baseData.ubBlockSize = Ops::Base::GetUbBlockSize(context_);
    baseData.inputBytes = inputData->inputDtype == ge::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_SIZE;
    baseData.indexBytes = inputData->indexDtype == ge::DT_INT32 ? INT32_SIZE : INT64_SIZE;
    baseData.availableUb = hardwareData->ubSize - UB_RESERVED_SIZE;
    baseData.totalCoreNum = hardwareData->coreNum;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;

    const int64_t oneBlockNumT1 = baseData.ubBlockSize / baseData.inputBytes;
    const int64_t oneBlockNumT2 = baseData.ubBlockSize / baseData.indexBytes;
    baseData.maxDataNumInOneBlock = std::max(oneBlockNumT1, oneBlockNumT2);

    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * oneBlockNumT2;
    baseData.inputNCSize = inputData->nX * inputData->cX;

    baseData.isPad = (inputData->hPad != 0 || inputData->wPad != 0) ? 1 : 0;

    baseData.hProBatchSize = 1;
    if (inputData->hKernel > inputData->hStride) {
        baseData.hProBatchSize = Ops::Base::CeilDiv(inputData->hKernel, inputData->hStride);
    }

    baseData.wProBatchSize = 1;
    if (inputData->wKernel > inputData->wStride) {
        baseData.wProBatchSize = Ops::Base::CeilDiv(inputData->wKernel, inputData->wStride);
    }

    baseData.isOverlap = 0;
    if (baseData.hProBatchSize != 1 || baseData.wProBatchSize != 1) {
        baseData.isOverlap = 1;
    }
}

bool MaxPoolGradNCHWBigTilingCommon::CheckUBSize()
{
    splitData.highAxisInner = 1;

    if (baseData.isOverlap != 0) {
        // overlap 场景：按设计文档，big kernel 需要整 HW 面处理，
        // 并且至少要保证一个 HW 面的 grad + index footprint 满足 UB 约束。
        const int64_t wGradAligned =
            Ops::Base::CeilAlign(inputData->wGrad, baseData.maxDataNumInOneBlock);
        const int64_t gradIndexPlaneBytes =
            inputData->hGrad * wGradAligned * (baseData.inputBytes + baseData.indexBytes);

        if (gradIndexPlaneBytes > (baseData.availableUb / 2)) {
            return false;
        }

        splitData.hOutputInner = inputData->hX;
        splitData.wOutputInner = inputData->wX;
        DoBufferCalculate();
        return splitData.totalBufferSize <= baseData.availableUb;
    }

    // no-overlap 场景：参照通用模板，先用最小切块判断是否存在可行解。
    splitData.hOutputInner = 1;
    splitData.wOutputInner = std::min<int64_t>(inputData->wX, baseData.proDataNumInOneBeatT2);
    DoBufferCalculate();
    std::cout<<"进入到大kernel模板中"<<std::endl;
    return splitData.totalBufferSize <= baseData.availableUb;
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::DoOpTiling(gert::TilingContext* context, uint64_t)
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData(context);
    PrintBaseData();
    PrintSplitData();
    return ge::GRAPH_SUCCESS;
}

bool MaxPoolGradNCHWBigTilingCommon::IsMeetTargetCoreNum() const
{
    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    const int64_t tmpHighAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return (tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOuter) >= baseData.coreUsedForBestPerformance;
}

void MaxPoolGradNCHWBigTilingCommon::DoBufferCalculate()
{
    const int64_t hArgmaxInner =
        std::min<int64_t>(inputData->hGrad,
                          Ops::Base::CeilDiv(splitData.hOutputInner + inputData->hKernel - 1, inputData->hStride));
    const int64_t wArgmaxInner =
        std::min<int64_t>(inputData->wGrad,
                          Ops::Base::CeilDiv(splitData.wOutputInner + inputData->wKernel - 1, inputData->wStride));

    const int64_t wArgmaxInnerAligned = Ops::Base::CeilAlign(wArgmaxInner, baseData.maxDataNumInOneBlock);
    const int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);

    const int64_t argmaxPlaneSizeHW = hArgmaxInner * wArgmaxInnerAligned;
    const int64_t outputPlaneSizeHW = splitData.hOutputInner * wOutputInnerAligned;

    // 保留当前 big kernel 的正向输入队列模型：只容纳一个 split chunk。
    const int64_t fullKernelCount = inputData->hKernel * inputData->wKernel;
    const int64_t maxCount = std::min<int64_t>(fullKernelCount, MAX_KERNEL_COUNT);
    splitData.inputBufferSize = maxCount * baseData.inputBytes;

    // 对 overlap 场景，由于 SearchBestTiling 会固定为整 HW 面，
    // 此处计算出来的 argmax / grad / output footprint 自然就是整面大小；
    // 对 no-overlap 场景，则仍是当前 tile footprint。
    splitData.gradBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.inputBytes;
    splitData.argmaxBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.indexBytes;
    splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeHW * FLOAT32_SIZE;

    splitData.totalBufferSize =
        splitData.inputBufferSize * DOUBLE_BUFFER +
        splitData.gradBufferSize * DOUBLE_BUFFER +
        splitData.outputBufferSize * DOUBLE_BUFFER +
        splitData.argmaxBufferSize +
        MERGE_BUF_ALIGN;
}

bool MaxPoolGradNCHWBigTilingCommon::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool MaxPoolGradNCHWBigTilingCommon::TrySplitNC()
{
    splitData.hOutputInner = inputData->hX;
    splitData.wOutputInner = inputData->wX;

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
    splitData.wOutputInner = inputData->wX;
    splitData.hOutputInner = inputData->hStride;

    if (!(IsMeetUBSize() && IsMeetTargetCoreNum())) {
        return false;
    }

    int64_t left = 1;
    int64_t right = Ops::Base::CeilDiv(inputData->hX, inputData->hStride);
    int64_t bestSplit = 1;

    while (left <= right) {
        const int64_t mid = left + (right - left) / 2;
        splitData.hOutputInner = mid * inputData->hStride;
        if (splitData.hOutputInner > inputData->hX) {
            splitData.hOutputInner = inputData->hX;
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
    splitData.hOutputInner = std::min<int64_t>(inputData->hX, inputData->hStride);
    splitData.wOutputInner = inputData->wStride;

    if (!(IsMeetUBSize() && IsMeetTargetCoreNum())) {
        return false;
    }

    int64_t left = 1;
    int64_t right = Ops::Base::CeilDiv(inputData->wX, inputData->wStride);
    int64_t bestSplit = 1;

    while (left <= right) {
        const int64_t mid = left + (right - left) / 2;
        splitData.wOutputInner = mid * inputData->wStride;
        if (splitData.wOutputInner > inputData->wX) {
            splitData.wOutputInner = inputData->wX;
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
        splitData.wOutputInner = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputOuter);
    } else {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputOuter);
    }

    splitData.hOutputInner = std::max<int64_t>(1, splitData.hOutputInner);
    splitData.wOutputInner = std::max<int64_t>(1, splitData.wOutputInner);
}

void MaxPoolGradNCHWBigTilingCommon::SplitUnalignHW()
{
    splitData.highAxisInner = 1;

    if (baseData.isPad == 0) {
        splitData.hOutputInner = std::min<int64_t>(inputData->hX, inputData->hStride);
        splitData.wOutputInner = std::min<int64_t>(inputData->wX, inputData->wStride);
    } else {
        splitData.hOutputInner = inputData->hX;
        splitData.wOutputInner = inputData->wX;
    }

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);

    while (splitData.hOutputInner != 1 || splitData.wOutputInner > baseData.proDataNumInOneBeatT2) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentWH();
        } else {
            return;
        }
    }

    splitData.wOutputInner = std::min<int64_t>(inputData->wX, baseData.proDataNumInOneBeatT2);
}

void MaxPoolGradNCHWBigTilingCommon::SearchBestTiling()
{
    splitData.isCheckRange = 0;

    // overlap：按设计文档，big kernel 需要整 HW 面，不能再按 HW 切。
    if (baseData.isOverlap != 0) {
        splitData.isCheckRange = 1;
        splitData.hOutputInner = inputData->hX;
        splitData.wOutputInner = inputData->wX;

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

    // no-overlap：保留当前原始搜索策略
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

    splitData.wOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    {
        const int64_t tempWOutputTail = inputData->wX % splitData.wOutputInner;
        splitData.wOutputTail = (tempWOutputTail == 0) ? splitData.wOutputInner : tempWOutputTail;
    }

    splitData.hOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    {
        const int64_t tempHOutputTail = inputData->hX % splitData.hOutputInner;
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

void MaxPoolGradNCHWBigTilingCommon::SetTilingData(gert::TilingContext* contextIn)
{
    auto* tilingData =
        contextIn->GetTilingData<MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData>();

    tilingData->hArgmax = inputData->hGrad;
    tilingData->wArgmax = inputData->wGrad;
    tilingData->hOutput = inputData->hX;
    tilingData->wOutput = inputData->wX;
    tilingData->hKernel = inputData->hKernel;
    tilingData->wKernel = inputData->wKernel;
    tilingData->hStride = inputData->hStride;
    tilingData->wStride = inputData->wStride;
    tilingData->padH = inputData->hPad;
    tilingData->padW = inputData->wPad;
    tilingData->dilationH = inputData->hDilation;
    tilingData->dilationW = inputData->wDilation;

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

    // 当前 kernel 实现仍复用现有 big kernel key。
    // overlap 场景统一走 check-range 版本更稳妥。
    tilingData->tilingKey =
        splitData.isCheckRange ? BIG_NO_OVERLAP_TILING_KEY_NCHW_CHECK : BIG_NO_OVERLAP_TILING_KEY_NCHW_NO_CHECK;
}

uint64_t MaxPoolGradNCHWTiling::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 0;
    uint32_t isSimt = 0;
    uint32_t isCheckRange = commonTiling.GetSplitData().isCheckRange;
    uint32_t useINT64Index = inputData.isInt32Meet;
    uint32_t isBigKernel = inputData.hKernel * inputData.wKernel >= KSIZE_THRESHOLD ? 1 : 0;
    return GET_TPL_TILING_KEY(idxDtype, isSimt, isChannelLast, isCheckRange, useINT64Index, isBigKernel);
}

ge::graphStatus MaxPoolGradNCHWBigTilingCommon::PostTiling(gert::TilingContext* contextIn)
{
    auto* tilingData =
        contextIn->GetTilingData<MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData>();
    contextIn->SetTilingKey(tilingData->tilingKey);
    contextIn->SetBlockDim(tilingData->usedCoreNum);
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