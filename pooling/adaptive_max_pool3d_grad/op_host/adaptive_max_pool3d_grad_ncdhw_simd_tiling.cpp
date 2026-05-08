/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
         
/*!
 * \file adaptive_max_pool3d_grad_ncdhw_simd_tiling.cpp
 * \brief Unified SIMD tiling for adaptive_max_pool3d_grad
 *
 * Reference: max_pool3d_grad_with_argmax_simd_tiling.cpp
 */

#include "adaptive_max_pool3d_grad_ncdhw_simd_tiling.h"

namespace optiling {
using namespace AdaptiveMaxPool3dGradOp;

constexpr int64_t FLOAT16_SIZE = 2;
constexpr int64_t FLOAT32_SIZE = 4;
constexpr int64_t INT32_SIZE = 4;
constexpr int64_t INT64_SIZE = 8;
constexpr int64_t WORKSPACE_SIZE = 16 * 1024 * 1024;
constexpr int64_t MAX_INT32 = 2147483647;
constexpr uint32_t SMID_BUFFER_NUM = 2;
constexpr uint32_t SIMD_DOUBLE = 2;
void AdaptiveMaxPool3DGradSimdTiling::InitializationVars()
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

    int64_t outDataCount = gradOutputN * gradOutputC * gradOutputD * gradOutputH * gradOutputW;
    int64_t inputPlaneSize = gradInputD * gradInputH * gradInputW;
    baseData.indexBytes = (outDataCount > static_cast<int64_t>(MAX_INT32) ||
                           inputPlaneSize > static_cast<int64_t>(MAX_INT32)) ? INT64_SIZE : INT32_SIZE;

    baseData.availableUb = ubSize_ - MAX_POOL3D_GRAD_SIMD_UB_RESERVED;
    baseData.totalCoreNum = coreNum_;
    baseData.coreUsedForBestPerformance = baseData.totalCoreNum;

    int64_t oneBlockNumT1 = baseData.ubBlockSize / baseData.inputBytes;
    int64_t oneBlockNumT2 = baseData.ubBlockSize / baseData.indexBytes;
    baseData.maxDataNumInOneBlock = std::max(oneBlockNumT1, oneBlockNumT2);
    baseData.proDataNumInOneBeatT2 = baseData.vRegSize / baseData.ubBlockSize * oneBlockNumT2;
    baseData.inputNCSize = gradOutputN * gradOutputC;

    baseData.isOverlap = 0;
    if (gradInputD % gradOutputD != 0 || gradInputH % gradOutputH != 0 || gradInputW % gradOutputW != 0) {
        baseData.isOverlap = 1;
    }
}

void AdaptiveMaxPool3DGradSimdTiling::DoBufferCalculate()
{
    int64_t dInputInner = Ops::Base::CeilDiv(splitData.dOutputInner * gradInputD, gradOutputD) + 1;
    int64_t hInputInner = Ops::Base::CeilDiv(splitData.hOutputInner * gradInputH, gradOutputH) + 1;
    int64_t wInputInner = Ops::Base::CeilDiv(splitData.wOutputInner * gradInputW, gradOutputW) + 1;

    int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData.wOutputInner, baseData.maxDataNumInOneBlock);
    int64_t wInputInnerAligned = Ops::Base::CeilAlign(wInputInner, baseData.maxDataNumInOneBlock);

    int64_t outputPlaneSizeDHW = splitData.dOutputInner * splitData.hOutputInner * wOutputInnerAligned;
    int64_t inputPlaneSizeDHW = dInputInner * hInputInner * wInputInnerAligned;

    splitData.gradBufferSize = splitData.highAxisInner * outputPlaneSizeDHW * baseData.inputBytes;
    splitData.argmaxBufferSize = splitData.highAxisInner * outputPlaneSizeDHW * baseData.indexBytes;
    splitData.outputBufferSize = splitData.highAxisInner * inputPlaneSizeDHW * FLOAT32_SIZE;

    splitData.totalBufferSize = splitData.outputBufferSize +
        (splitData.gradBufferSize + splitData.argmaxBufferSize) * MAX_POOL3D_GRAD_SIMD_DOUBLE_BUFFER;
}

bool AdaptiveMaxPool3DGradSimdTiling::IsCapable()
{
    InitializationVars();
    if (inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return false;
    }

    splitData.highAxisInner = 1;
    splitData.dOutputInner = 1;
    splitData.hOutputInner = 1;
    splitData.wOutputInner = std::min(gradOutputW, baseData.proDataNumInOneBeatT2);
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveMaxPool3DGradSimdTiling::IsMeetTargetCoreNum() const
{
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    int64_t tmpHighAxisOutputOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);

    return tmpDOutputOuter * tmpWOutputOuter * tmpHOutputOuter * tmpHighAxisOutputOuter >=
           baseData.coreUsedForBestPerformance;
}

bool AdaptiveMaxPool3DGradSimdTiling::IsMeetUBSize()
{
    DoBufferCalculate();
    return splitData.totalBufferSize <= baseData.availableUb;
}

bool AdaptiveMaxPool3DGradSimdTiling::TrySplitNC()
{
    splitData.wOutputInner = gradOutputW;
    splitData.hOutputInner = gradOutputH;
    splitData.dOutputInner = gradOutputD;
    splitData.highAxisInner = Ops::Base::CeilDiv(baseData.inputNCSize, baseData.coreUsedForBestPerformance);
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }

    splitData.highAxisInner = 1;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        int64_t left = 1;
        int64_t right = baseData.inputNCSize;
        int64_t bestSplit = 1;
        while (left <= right) {
            int64_t mid = left + (right - left) / 2;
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
    } else {
        return false;
    }
}

void AdaptiveMaxPool3DGradSimdTiling::DynamicAdjustmentDWH()
{
    if (splitData.dOutputInner != 1) {
        splitData.dOutputOuter++;
        splitData.dOutputInner = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputOuter);
        return;
    }
    if (splitData.hOutputInner != 1) {
        splitData.hOutputOuter++;
        splitData.hOutputInner = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputOuter);
        return;
    }
    splitData.wOutputOuter++;
    splitData.wOutputInner = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputOuter);
}

void AdaptiveMaxPool3DGradSimdTiling::SplitUnalignDHW()
{
    splitData.highAxisInner = 1;
    splitData.hOutputInner = gradOutputH;
    splitData.wOutputInner = gradOutputW;
    splitData.dOutputInner = gradOutputD;

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);

    while (splitData.hOutputInner != 1 || splitData.dOutputInner != 1 ||
           splitData.wOutputInner > baseData.proDataNumInOneBeatT2) {
        if (!IsMeetTargetCoreNum() || !IsMeetUBSize()) {
            DynamicAdjustmentDWH();
        } else {
            return;
        }
    }

    splitData.wOutputInner = std::min(gradOutputW, baseData.proDataNumInOneBeatT2);
}

void AdaptiveMaxPool3DGradSimdTiling::SearchBestTiling()
{
    splitData.isCheckRange = 0;
    if (TrySplitNC()) {
        return;
    }
    splitData.isCheckRange = 1;
    SplitUnalignDHW();
}

void AdaptiveMaxPool3DGradSimdTiling::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();

    splitData.wOutputOuter = Ops::Base::CeilDiv(gradOutputW, splitData.wOutputInner);
    int64_t tempWOutputTail = gradOutputW % splitData.wOutputInner;
    splitData.wOutputTail = tempWOutputTail == 0 ? splitData.wOutputInner : tempWOutputTail;

    splitData.hOutputOuter = Ops::Base::CeilDiv(gradOutputH, splitData.hOutputInner);
    int64_t tempHOutputTail = gradOutputH % splitData.hOutputInner;
    splitData.hOutputTail = tempHOutputTail == 0 ? splitData.hOutputInner : tempHOutputTail;

    splitData.dOutputOuter = Ops::Base::CeilDiv(gradOutputD, splitData.dOutputInner);
    int64_t tempDOutputTail = gradOutputD % splitData.dOutputInner;
    splitData.dOutputTail = tempDOutputTail == 0 ? splitData.dOutputInner : tempDOutputTail;

    splitData.highAxisOuter = Ops::Base::CeilDiv(baseData.inputNCSize, splitData.highAxisInner);
    int64_t tempHighAxisTail = baseData.inputNCSize % splitData.highAxisInner;
    splitData.highAxisTail = tempHighAxisTail == 0 ? splitData.highAxisInner : tempHighAxisTail;

    splitData.wProBatchSize = 1;
    splitData.hProBatchSize = 1;
    splitData.dProBatchSize = 1;

    int64_t wFullBatchCount = splitData.wOutputInner / splitData.wProBatchSize;
    if (wFullBatchCount * SIMD_DOUBLE * baseData.indexBytes > baseData.vRegSize) {
        return;
    }

    int64_t hFullBatchCount = splitData.hOutputInner / splitData.hProBatchSize;
    int64_t hConcurrentCount = baseData.vRegSize / (wFullBatchCount * baseData.indexBytes);
    if (hConcurrentCount > hFullBatchCount) {
        hConcurrentCount = hFullBatchCount;
    }
    while (hFullBatchCount % hConcurrentCount != 0 && hConcurrentCount > 1) {
        hConcurrentCount--;
    }
    splitData.hProBatchSize = hFullBatchCount / hConcurrentCount;
    if (splitData.hProBatchSize < 1) {
        splitData.hProBatchSize = 1;
    }

    int64_t dFullBatchCount = splitData.dOutputInner / splitData.dProBatchSize;
    int64_t hwFullBatchCount = wFullBatchCount * hFullBatchCount;
    int64_t dConcurrentCount = baseData.vRegSize / (hwFullBatchCount * baseData.indexBytes);
    if (dConcurrentCount > dFullBatchCount) {
        dConcurrentCount = dFullBatchCount;
    }
    while (dFullBatchCount % dConcurrentCount != 0 && dConcurrentCount > 1) {
        dConcurrentCount--;
    }
    splitData.dProBatchSize = dFullBatchCount / dConcurrentCount;
    if (splitData.dProBatchSize < 1) {
        splitData.dProBatchSize = 1;
    }
}

void AdaptiveMaxPool3DGradSimdTiling::DoBlockTiling()
{
    splitData.totalBaseBlockNum =
        splitData.highAxisOuter * splitData.hOutputOuter * splitData.wOutputOuter * splitData.dOutputOuter;
    splitData.normalCoreProcessNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, baseData.totalCoreNum);
    splitData.usedCoreNum = Ops::Base::CeilDiv(splitData.totalBaseBlockNum, splitData.normalCoreProcessNum);
    splitData.tailCoreProcessNum =
        splitData.totalBaseBlockNum - splitData.normalCoreProcessNum * (splitData.usedCoreNum - 1);
}

void AdaptiveMaxPool3DGradSimdTiling::SetTilingData()
{
    AdaptiveMaxPool3dGradOp::AdaptiveMaxPool3dNCDHWSimdTilingDataV35* tilingData =
        context_->GetTilingData<AdaptiveMaxPool3dGradOp::AdaptiveMaxPool3dNCDHWSimdTilingDataV35>();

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
    tilingData->outputBufferSize = splitData.outputBufferSize;
    tilingData->gradBufferSize = splitData.gradBufferSize;
    tilingData->isOverLap = baseData.isOverlap;
    tilingData->wProBatchSize = splitData.wProBatchSize;
    tilingData->hProBatchSize = splitData.hProBatchSize;
    tilingData->dProBatchSize = splitData.dProBatchSize;
}

void AdaptiveMaxPool3DGradSimdTiling::PrintSimdTilingData()
{
    OP_LOGI(context_->GetNodeName(),
        "SimdTilingData dInput: %ld, hInput: %ld, wInput: %ld, "
        "dOutput: %ld, hOutput: %ld, wOutput: %ld.",
        splitData.dOutputInner > 0 ? gradInputD : 0,
        splitData.dOutputInner > 0 ? gradInputH : 0,
        splitData.dOutputInner > 0 ? gradInputW : 0,
        splitData.dOutputInner > 0 ? gradOutputD : 0,
        splitData.dOutputInner > 0 ? gradOutputH : 0,
        splitData.dOutputInner > 0 ? gradOutputW : 0);

    OP_LOGI(context_->GetNodeName(),
        "SimdTilingData highAxisInner: %ld, highAxisTail: %ld, highAxisOuter: %ld.",
        splitData.highAxisInner, splitData.highAxisTail, splitData.highAxisOuter);

    OP_LOGI(context_->GetNodeName(),
        "SimdTilingData dOutputInner: %ld, dOutputTail: %ld, dOutputOuter: %ld.",
        splitData.dOutputInner, splitData.dOutputTail, splitData.dOutputOuter);

    OP_LOGI(context_->GetNodeName(),
        "SimdTilingData hOutputInner: %ld, hOutputTail: %ld, hOutputOuter: %ld.",
        splitData.hOutputInner, splitData.hOutputTail, splitData.hOutputOuter);

    OP_LOGI(context_->GetNodeName(),
        "SimdTilingData wOutputInner: %ld, wOutputTail: %ld, wOutputOuter: %ld.",
        splitData.wOutputInner, splitData.wOutputTail, splitData.wOutputOuter);

    OP_LOGI(context_->GetNodeName(),
        "SimdTilingData normalCoreProcessNum: %ld, tailCoreProcessNum: %ld, usedCoreNum: %ld.",
        splitData.normalCoreProcessNum, splitData.tailCoreProcessNum, splitData.usedCoreNum);

    OP_LOGI(context_->GetNodeName(),
        "SimdTilingData outputBufferSize: %ld, gradBufferSize: %ld, isOverLap: %ld.",
        splitData.outputBufferSize, splitData.gradBufferSize, baseData.isOverlap);

    OP_LOGI(context_->GetNodeName(),
        "SimdTilingData wProBatchSize: %u, hProBatchSize: %u, dProBatchSize: %u, isCheckRange: %u.",
        splitData.wProBatchSize, splitData.hProBatchSize, splitData.dProBatchSize, splitData.isCheckRange);
}

ge::graphStatus AdaptiveMaxPool3DGradSimdTiling::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    PrintSimdTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveMaxPool3DGradSimdTiling::GetWorkspaceSize()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptiveMaxPool3DGradSimdTiling::GetTilingKey() const
{
    int64_t outDataCount = inputData.nX * inputData.cX * inputData.dX * inputData.hX * inputData.wX;
    int64_t inputPlaneSize = inputData.dGrad * inputData.hGrad * inputData.wGrad;
    uint32_t idxDtype = (outDataCount <= static_cast<int64_t>(MAX_INT32) &&
                         inputPlaneSize <= static_cast<int64_t>(MAX_INT32)) ? TPL_INT32 : TPL_INT64;
    return GET_TPL_TILING_KEY(TPL_SIMD_KERNEL, idxDtype, splitData.isCheckRange);
}

ge::graphStatus AdaptiveMaxPool3DGradSimdTiling::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    context_->SetBlockDim(static_cast<uint32_t>(splitData.usedCoreNum));
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptiveMaxPool3DGradSimdTiling::DoLibApiTiling()
{
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(AdaptiveMaxPool3DGrad, AdaptiveMaxPool3DGradSimdTiling, 0);
} // namespace optiling
