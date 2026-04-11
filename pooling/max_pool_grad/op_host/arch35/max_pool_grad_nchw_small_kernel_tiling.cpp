/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file max_pool_grad_nchw_big_no_overlap_tiling_common.cpp
 * \brief NCHW MaxPoolGrad big-kernel no-overlap host tiling
 */

#include <algorithm>
#include <cstdint>
#include <sstream>

#include "platform/platform_info.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool_grad_nchw_big_no_overlap_tiling_common.h"

namespace optiling {
static constexpr int64_t FLOAT16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESERVED_SIZE = 1024;
static constexpr int64_t DOUBLE_BUFFER = 2;

static constexpr uint64_t BIG_NO_OVERLAP_TILING_KEY_NCHW_NO_CHECK = 201;
static constexpr uint64_t BIG_NO_OVERLAP_TILING_KEY_NCHW_CHECK = 202;

bool MaxPoolGradNCHWBigNoOverlapTilingCommon::IsCapable()
{
    if (inputData->inputFormat != ge::Format::FORMAT_NCHW) {
        return false;
    }

    int64_t hProBatchSize = 1;
    if (inputData->hKernel > inputData->hStride) {
        hProBatchSize = Ops::Base::CeilDiv(inputData->hKernel, inputData->hStride);
    }

    int64_t wProBatchSize = 1;
    if (inputData->wKernel > inputData->wStride) {
        wProBatchSize = Ops::Base::CeilDiv(inputData->wKernel, inputData->wStride);
    }

    // no-overlap 专用
    return (hProBatchSize == 1 && wProBatchSize == 1);
}

void MaxPoolGradNCHWBigNoOverlapTilingCommon::InitializationVars(
    gert::TilingContext* context_, MaxPoolGradWithArgmaxHardwareInfo* hardwareData)
{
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

    // 反向 index 侧按一个 beat 的自然对齐量
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * oneBlockNumT2;
    baseData.inputNCSize = inputData->nX * inputData->cX;

    baseData.isPad = 0;
    if (inputData->hPad != 0 || inputData->wPad != 0) {
        baseData.isPad = 1;
    }

    baseData.hProBatchSize = 1;
    if (inputData->hKernel > inputData->hStride) {
        baseData.hProBatchSize = Ops::Base::CeilDiv(inputData->hKernel, inputData->hStride);
    }

    baseData.wProBatchSize = 1;
    if (inputData->wKernel > inputData->wStride) {
        baseData.wProBatchSize = Ops::Base::CeilDiv(inputData->wKernel, inputData->wStride);
    }

    // no-overlap 专用类，固定为 0
    baseData.isOverlap = 0;
}

ge::graphStatus MaxPoolGradNCHWBigNoOverlapTilingCommon::DoOpTiling(gert::TilingContext* context, uint64_t)
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData(context);
    PrintBaseData();
    PrintSplitData();
    return ge::GRAPH_SUCCESS;
}

bool MaxPoolGradNCHWBigNoOverlapTilingCommon::IsMeetTargetCoreNum() const
{
    const int64_t tmpWOutputOuter = Ops::Base::CeilDiv(inputData->wX, splitData.wOutputInner);
    const int64_t tmpHOutputOuter = Ops::Base::CeilDiv(inputData->hX, splitData.hOutputInner);
    const int64_t tmpHighAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return (tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOuter) >= baseData.coreUsedForBestPerformance;
}

void MaxPoolGradNCHWBigNoOverlapTilingCommon::DoBufferCalculate()
{
    // 当前 output tile 覆盖的 grad/argmax footprint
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

    // no-overlap：这里只保“当前 tile”的正向输入/argmax，不保整 HW 面整 NC 面 argmax
    splitData.inputBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.inputBytes;
    splitData.argmaxBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.indexBytes;

    // 为了复用 backward scatter 逻辑，给一个 curArgmaxBuffer；运行时可和 argmaxBuffer 复用同一块 UB
    splitData.curArgmaxBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.indexBytes;
    splitData.gradBufferSize = splitData.highAxisInner * argmaxPlaneSizeHW * baseData.inputBytes;
    splitData.outputBufferSize = splitData.highAxisInner * outputPlaneSizeHW * FLOAT32_SIZE; // 累加用 fp32

    // inputQue / outputQue 走 queue，按双缓冲；argmax 与 curArgmax 运行时允许 alias，故取 max
    const int64_t ioQueueSize = std::max(splitData.inputBufferSize, splitData.outputBufferSize) * DOUBLE_BUFFER;
    const int64_t argmaxRelatedSize =
        splitData.gradBufferSize + std::max(splitData.argmaxBufferSize, splitData.curArgmaxBufferSize);

    splitData.totalBufferSize = ioQueueSize + argmaxRelatedSize;

    // pad 场景前向若需要额外 pad 中转，可以再预留一份 input scratch
    if (baseData.isPad == 1) {
        splitData.totalBufferSize += splitData.inputBufferSize;
    }
}

bool MaxPoolGradNCHWBigNoOverlapTilingCommon::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

// 先尝试：只切 NC，整个 HW tile 一次处理
bool MaxPoolGradNCHWBigNoOverlapTilingCommon::TrySplitNC()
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

// no-pad + no-overlap 时，优先按 stride 对齐切 H
bool MaxPoolGradNCHWBigNoOverlapTilingCommon::TrySplitAlignH()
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

// no-pad + no-overlap 时，优先按 stride 对齐切 W
bool MaxPoolGradNCHWBigNoOverlapTilingCommon::TrySplitAlignW()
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

void MaxPoolGradNCHWBigNoOverlapTilingCommon::DynamicAdjustmentWH()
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

// 最后兜底：允许更细粒度的 HW 非整切
void MaxPoolGradNCHWBigNoOverlapTilingCommon::SplitUnalignHW()
{
    splitData.highAxisInner = 1;

    // 没 pad 时从 stride 粒度起步；有 pad 时直接从整图开始收缩，更稳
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

void MaxPoolGradNCHWBigNoOverlapTilingCommon::SearchBestTiling()
{
    splitData.isCheckRange = 0;

    // 1. 先尝试只切 NC
    if (TrySplitNC()) {
        return;
    }

    // 2. 无 pad 时，优先按 stride 对齐切 H / W
    if (baseData.isPad == 0) {
        if (TrySplitAlignH()) {
            return;
        }

        if (TrySplitAlignW()) {
            return;
        }
    }

    // 3. 最后退化成更细粒度 HW 切分
    splitData.isCheckRange = 1;
    SplitUnalignHW();
}

void MaxPoolGradNCHWBigNoOverlapTilingCommon::DoUBTiling()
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

void MaxPoolGradNCHWBigNoOverlapTilingCommon::DoBlockTiling()
{
    splitData.totalBaseBlockNum = splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter;
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void MaxPoolGradNCHWBigNoOverlapTilingCommon::SetTilingData(gert::TilingContext* context_)
{
    MaxPoolGradNCHWBigNoOverlapTilingCommonData* tilingData =
        context_->GetTilingData<MaxPoolGradNCHWBigNoOverlapTilingCommonData>();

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
    tilingData->curArgmaxBufferSize = splitData.curArgmaxBufferSize;

    tilingData->hProBatchSize = baseData.hProBatchSize;
    tilingData->wProBatchSize = baseData.wProBatchSize;
    tilingData->isCheckRange = splitData.isCheckRange;
    tilingData->tilingKey = splitData.isCheckRange ? BIG_NO_OVERLAP_TILING_KEY_NCHW_CHECK
                                                   : BIG_NO_OVERLAP_TILING_KEY_NCHW_NO_CHECK;
}

ge::graphStatus MaxPoolGradNCHWBigNoOverlapTilingCommon::PostTiling(gert::TilingContext* context_)
{
    MaxPoolGradNCHWBigNoOverlapTilingCommonData* tilingData =
        context_->GetTilingData<MaxPoolGradNCHWBigNoOverlapTilingCommonData>();
    context_->SetTilingKey(tilingData->tilingKey);
    context_->SetBlockDim(tilingData->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

void MaxPoolGradNCHWBigNoOverlapTilingCommon::PrintBaseData() const
{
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
    OP_LOGI("MaxPoolGradNCHWBigNoOverlap", "%s", info.str().c_str());
}

void MaxPoolGradNCHWBigNoOverlapTilingCommon::PrintSplitData() const
{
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
    info << "splitData.curArgmaxBufferSize: " << splitData.curArgmaxBufferSize << std::endl;
    info << "splitData.totalBufferSize: " << splitData.totalBufferSize << std::endl;

    OP_LOGI("MaxPoolGradNCHWBigNoOverlap", "%s", info.str().c_str());
}


REGISTER_OPS_TILING_TEMPLATE(MaxPoolGrad, MaxPoolGradNCHWBigNoOverlapTilingCommon, 30);

} // namespace optiling