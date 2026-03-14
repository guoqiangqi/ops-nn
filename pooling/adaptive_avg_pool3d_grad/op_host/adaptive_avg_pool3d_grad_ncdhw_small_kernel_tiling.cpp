/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.cpp
 * \brief
 */

#include "adaptive_avg_pool3d_grad_ncdhw_small_kernel_tiling.h"

namespace optiling {
using namespace AdaptiveAvgPool3dGradOp;

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::GetStartFromOutputInputSize(
    int64_t idx, int64_t sizeA, int64_t sizeB) const
{
    return (idx * sizeA) / sizeB;
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::GetEndFromOutputInputSize(
    int64_t idx, int64_t sizeA, int64_t sizeB) const
{
    return ((idx + 1) * sizeA + sizeB - 1) / sizeB;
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
    baseData.inputBytes = inputData.inputDtype == ge::DT_FLOAT ? SK_FLOAT32_SIZE : SK_FLOAT16_SIZE;
    baseData.availableUb = ubSize_ - SK_UB_RESERVED_SIZE - SK_UB_TEMP_BUFF_SIZE;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;

    int64_t oneBlockNum = baseData.ubBlockSize / baseData.inputBytes;
    baseData.maxDataNumInOneBlock = oneBlockNum;
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * oneBlockNum;
    baseData.inputNCSize = gradOutputN * gradOutputC;
    baseData.ncVectorNum = baseData.vRegSize / baseData.inputBytes;

    approxKernelD = Ops::Base::CeilDiv(gradOutputD, gradInputD);
    approxKernelH = Ops::Base::CeilDiv(gradOutputH, gradInputH);
    approxKernelW = Ops::Base::CeilDiv(gradOutputW, gradInputW);
}

int64_t AdaptiveAvgPool3dGradTilingSmallKernel::EstimateMaxKernelSize() const
{
    int64_t maxKD = 0;
    int64_t maxKH = 0;
    int64_t maxKW = 0;

    for (int64_t d = 0; d < gradOutputD; ++d) {
        int64_t st = GetStartFromOutputInputSize(d, gradInputD, gradOutputD);
        int64_t ed = GetEndFromOutputInputSize(d, gradInputD, gradOutputD);
        maxKD = std::max(maxKD, ed - st);
    }
    for (int64_t h = 0; h < gradOutputH; ++h) {
        int64_t st = GetStartFromOutputInputSize(h, gradInputH, gradOutputH);
        int64_t ed = GetEndFromOutputInputSize(h, gradInputH, gradOutputH);
        maxKH = std::max(maxKH, ed - st);
    }
    for (int64_t w = 0; w < gradOutputW; ++w) {
        int64_t st = GetStartFromOutputInputSize(w, gradInputW, gradOutputW);
        int64_t ed = GetEndFromOutputInputSize(w, gradInputW, gradOutputW);
        maxKW = std::max(maxKW, ed - st);
    }
    return maxKD * maxKH * maxKW;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsCapable()
{
    InitializationVars();
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }

    // small-kernel 走这条
    if (approxKernelD * approxKernelH * approxKernelW >= 256 && approxKernelW >= 64) {
        return false;
    }

    splitData.highAxisInner = std::min(baseData.inputNCSize, baseData.ncVectorNum);
    splitData.dOutputInner = std::max<int64_t>(1, std::min<int64_t>(gradOutputD, 4));
    splitData.hOutputInner = std::max<int64_t>(1, std::min<int64_t>(gradOutputH, 8));
    splitData.wOutputInner = std::max<int64_t>(1, std::min<int64_t>(gradOutputW, baseData.proDataNumInOneBeatT2));

    splitData.maxKernelSize = EstimateMaxKernelSize();
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveAvgPool3dGradTilingSmallKernel::IsMeetTargetCoreNum()
{
    int64_t tmpWOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    int64_t tmpHOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    int64_t tmpDOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    int64_t tmpHighOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    return tmpWOuter * tmpHOuter * tmpDOuter * tmpHighOuter >= baseData.coreUsedForBestPerformance;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoBufferCalculate()
{
    // 运行时仍然按精确 start/end 算，tiling 这里只做保守估算
    int64_t dInputInner = Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD) + 1;
    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;

    int64_t wInputInnerAligned =
        Ops::Base::CeilAlign(wInputInner, static_cast<int64_t>(baseData.maxDataNumInOneBlock));

    int64_t gradTileElems =
        splitData.highAxisInner * dInputInner * hInputInner * wInputInnerAligned;
    int64_t outputTileElems =
        splitData.highAxisInner * dInputInner * hInputInner * wInputInnerAligned;

    int64_t rowNum =
        splitData.dOutputInner * splitData.hOutputInner * splitData.wOutputInner;
    int64_t ncAligned =
        Ops::Base::CeilAlign(splitData.highAxisInner, static_cast<int64_t>(baseData.maxDataNumInOneBlock));
    int64_t rowAligned =
        Ops::Base::CeilAlign(rowNum, static_cast<int64_t>(16));

    splitData.rowNum = rowNum;
    splitData.rowAligned = rowAligned;
    splitData.ncInner = splitData.highAxisInner;
    splitData.ncTail = splitData.highAxisInner;
    splitData.ncAligned = ncAligned;

    splitData.gradBufferSize =
        Ops::Base::CeilAlign(gradTileElems * baseData.inputBytes, static_cast<int64_t>(SK_ALIGN_NUM));
    splitData.outputBufferSize =
        Ops::Base::CeilAlign(outputTileElems * SK_FLOAT32_SIZE, static_cast<int64_t>(SK_ALIGN_NUM));
    splitData.transBufferSize =
        Ops::Base::CeilAlign(rowAligned * ncAligned * baseData.inputBytes, static_cast<int64_t>(SK_ALIGN_NUM));

    // scratch: kernelSize + d/h/w start/end + scale
    int64_t scratchPerRowBytes =
        (SK_INT64_SIZE * 7 + SK_FLOAT32_SIZE) * rowAligned;
    splitData.scratchBufferSize =
        Ops::Base::CeilAlign(scratchPerRowBytes, static_cast<int64_t>(SK_ALIGN_NUM));

    splitData.totalBufferSize =
        (splitData.gradBufferSize + splitData.outputBufferSize +
         splitData.transBufferSize + splitData.scratchBufferSize) * SK_DOUBLE_BUFFER;
}K_DOUBLE_BUFFER;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::TrySplitNCFirst()
{
    splitData.dOutputInner = std::min<int64_t>(gradOutputD, 4);
    splitData.hOutputInner = std::min<int64_t>(gradOutputH, 8);
    splitData.wOutputInner = std::min<int64_t>(gradOutputW, baseData.proDataNumInOneBeatT2);

    int64_t bestNc = 1;
    int64_t left = 1;
    int64_t right = std::min<int64_t>(baseData.inputNCSize, baseData.ncVectorNum * 4);
    while (left <= right) {
        int64_t mid = left + (right - left) / 2;
        splitData.highAxisInner = mid;
        if (IsMeetUBSize()) {
            bestNc = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }
    splitData.highAxisInner = bestNc;
}

void AdaptiveAvgPool3dGradTilingSmallKernel::ShrinkDHWIfNeeded()
{
    while ((!IsMeetUBSize() || !IsMeetTargetCoreNum()) &&
           (splitData.dOutputInner > 1 || splitData.hOutputInner > 1 || splitData.wOutputInner > 1)) {
        if (splitData.wOutputInner > 1) {
            splitData.wOutputInner = std::max<int64_t>(1, splitData.wOutputInner / 2);
            continue;
        }
        if (splitData.hOutputInner > 1) {
            splitData.hOutputInner = std::max<int64_t>(1, splitData.hOutputInner / 2);
            continue;
        }
        if (splitData.dOutputInner > 1) {
            splitData.dOutputInner = std::max<int64_t>(1, splitData.dOutputInner / 2);
            continue;
        }
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::SearchBestTiling()
{
    TrySplitNCFirst();
    ShrinkDHWIfNeeded();

    if (!IsMeetUBSize()) {
        splitData.highAxisInner = 1;
        splitData.dOutputInner = 1;
        splitData.hOutputInner = 1;
        splitData.wOutputInner = std::min<int64_t>(gradOutputW, baseData.proDataNumInOneBeatT2);
        ShrinkDHWIfNeeded();
    }
}

void AdaptiveAvgPool3dGradTilingSmallKernel::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    int64_t tempWTail = gradOutputW % splitData.wOutputInner;
    splitData.wOutputTail = tempWTail == 0 ? splitData.wOutputInner : tempWTail;

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    int64_t tempHTail = gradOutputH % splitData.hOutputInner;
    splitData.hOutputTail = tempHTail == 0 ? splitData.hOutputInner : tempHTail;

    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    int64_t tempDTail = gradOutputD % splitData.dOutputInner;
    splitData.dOutputTail = tempDTail == 0 ? splitData.dOutputInner : tempDTail;

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    int64_t tempHighTail = baseData.inputNCSize % splitData.highAxisInner;
    splitData.highAxisTail = tempHighTail == 0 ? splitData.highAxisInner : tempHighTail;
    splitData.ncTail = splitData.highAxisTail;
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

    tilingData->gradBufferSize = splitData.gradBufferSize;
    tilingData->outputBufferSize = splitData.outputBufferSize;
    tilingData->transBufferSize = splitData.transBufferSize;
    tilingData->scratchBufferSize = splitData.scratchBufferSize;

    tilingData->ncInner = splitData.ncInner;
    tilingData->ncTail = splitData.ncTail;
    tilingData->ncAligned = splitData.ncAligned;
    tilingData->rowNum = splitData.rowNum;
    tilingData->rowAligned = splitData.rowAligned;
    tilingData->maxKernelSize = splitData.maxKernelSize;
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
    workspaces[0] = SK_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveAvgPool3dGradTilingSmallKernel::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    uint32_t idxDtype = outDataCount <= static_cast<int64_t>(SK_MAX_INT32) ? TPL_INT32 : TPL_INT64;
    uint32_t isChannelLast = 0;
    uint32_t isSimt = 0;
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

} // namespace optiling