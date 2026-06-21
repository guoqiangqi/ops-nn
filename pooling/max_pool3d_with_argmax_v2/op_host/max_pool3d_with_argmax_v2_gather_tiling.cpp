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
 * \file max_pool_with_argmax_v3_gather_tiling.cpp
 * \brief
 */

#include <cctype>
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "max_pool3d_with_argmax_v2_gather_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "op_host/tiling_util.h"

namespace optiling {
static constexpr int64_t FLOAT16_OR_BF16_SIZE = 2;
static constexpr int64_t FLOAT32_SIZE = 4;
static constexpr int64_t INT32_SIZE = 4;
static constexpr int64_t INT64_SIZE = 8;
static constexpr int64_t UB_RESERVED_SIZE = 0;
static constexpr int64_t HELPER_BUFFER_SIZE = 1024;
static constexpr int64_t NO_PADDING_TILING_KEY = 400001;
static constexpr int64_t PADDING_TILING_KEY = 400002;
static constexpr int64_t MAX_BANDWIDTH_COEFFICIENTS = 2;
static constexpr int64_t DOUBLE = 2;
static constexpr int64_t CACHE_LINE_SIZE = 128;
static constexpr int64_t MIN_OUTPUT_THRESHOLD = 4;
static constexpr int64_t DILATION_THRESHOLD = 1;
static constexpr int64_t BYTE_SIZE_TWO = 2;
static constexpr int64_t INT16_INDEX_MAX = 32767;
constexpr int64_t INT32_INDEX_MAX = 2147483647;
static constexpr int64_t SMALL_KERNEL_THRESHOLD_FP16 = 2;
static constexpr int64_t SMALL_KERNEL_THRESHOLD_FP32 = 3;
static constexpr int64_t NUM_TWO_THRESHOLD = 2;
static constexpr int64_t PADDING_THRESHOLD = 2;
static constexpr int64_t KERNEL_ELEMENTS_LIMIT = 25;
static constexpr int64_t BIG_KERNEL_DEGENERATE_THRESHOLD = 256;
static constexpr int64_t OVERLAP_SPARSE_LIMIT = 64;
static constexpr uint64_t NUM_TEN = 10;

void MaxPool3DWithArgmaxV2GatherTiling::InitializationVars()
{
    baseData_.inputBytes = dtype == ge::DataType::DT_FLOAT ? FLOAT32_SIZE : FLOAT16_OR_BF16_SIZE;
    baseData_.indexBytes = inputData.indexDtype == ge::DataType::DT_INT32 ? INT32_SIZE : INT64_SIZE;
    baseData_.availableUb = ubSize - UB_RESERVED_SIZE;
    baseData_.totalCoreNum = coreNum;
    baseData_.coreUsedForBestPerformance = baseData_.inputBytes == FLOAT32_SIZE ?
                                               baseData_.totalCoreNum / MAX_BANDWIDTH_COEFFICIENTS :
                                               baseData_.totalCoreNum;
    baseData_.coreUsedForBestPerformance = coreNum;
    baseData_.padFront = inputData.pad[D_DIM];
    baseData_.padTop = inputData.pad[H_DIM];
    baseData_.padLeft = inputData.pad[W_DIM];
    baseData_.dInput = inputData.inputShape[D_DIM];
    baseData_.hInput = inputData.inputShape[H_DIM];
    baseData_.wInput = inputData.inputShape[W_DIM];
    baseData_.dOutput = inputData.outShape[D_DIM];
    baseData_.hOutput = inputData.outShape[H_DIM];
    baseData_.wOutput = inputData.outShape[W_DIM];
    baseData_.dStride = inputData.stride[D_DIM];
    baseData_.hStride = inputData.stride[H_DIM];
    baseData_.wStride = inputData.stride[W_DIM];
    baseData_.dKernel = inputData.kernelSize[D_DIM];
    baseData_.hKernel = inputData.kernelSize[H_DIM];
    baseData_.wKernel = inputData.kernelSize[W_DIM];
    baseData_.highAxisTotal = inputData.batches;
    baseData_.dDilation = inputData.dilation[D_DIM];
    baseData_.hDilation = inputData.dilation[H_DIM];
    baseData_.wDilation = inputData.dilation[W_DIM];
    baseData_.isPad = 0;
    if (baseData_.padTop != 0 || baseData_.padFront != 0 || baseData_.padLeft != 0) {
        baseData_.isPad = 1;
    }
    if (inputData.ceilMode && baseData_.isPad == 0) {
        if (((baseData_.wOutput - 1) * baseData_.wStride + baseData_.wKernel) != baseData_.wInput ||
            ((baseData_.hOutput - 1) * baseData_.hStride + baseData_.hKernel) != baseData_.hInput ||
            ((baseData_.dOutput - 1) * baseData_.dStride + baseData_.dKernel) != baseData_.dInput) {
            baseData_.isPad = 1;
        }
    }

    baseData_.oneBlockNumT1 = Ops::Base::GetUbBlockSize(context_) / baseData_.inputBytes;
    baseData_.oneBlockNumT2 = Ops::Base::GetUbBlockSize(context_) / baseData_.indexBytes;

    int64_t gmPlaneSize = baseData_.dInput * baseData_.hInput * baseData_.wInput;
    bool isFloat32 = (baseData_.inputBytes == FLOAT32_SIZE);
    calIndexType_ = isFloat32 ? 0 : 1;

    if (calIndexType_ == 1 && gmPlaneSize > INT16_INDEX_MAX && gmPlaneSize <= INT32_INDEX_MAX) {
        calIndexType_ = 0;
    } else if (calIndexType_ == 1 && gmPlaneSize > INT32_INDEX_MAX) {
        calIndexType_ = 2;
    }

    if (calIndexType_ == 0 && gmPlaneSize > INT32_INDEX_MAX) {
        calIndexType_ = 2;
    }
}

bool MaxPool3DWithArgmaxV2GatherTiling::IsBasicConfigUnsupported() const
{
    if (inputData.kernelSize[D_DIM] == 1 && inputData.kernelSize[H_DIM] == 1 && inputData.kernelSize[W_DIM] == 1 &&
        inputData.stride[D_DIM] == 1 && inputData.stride[H_DIM] == 1 && inputData.stride[W_DIM] == 1) {
        return true;
    }

    if (inputData.dilation[D_DIM] > DILATION_THRESHOLD || inputData.dilation[H_DIM] > DILATION_THRESHOLD ||
        inputData.dilation[W_DIM] > DILATION_THRESHOLD || inputData.inputFormat != ge::Format::FORMAT_NCDHW) {
        return true;
    }

    if (inputData.inputShape[W_DIM] <= 1) {
        return true;
    }

    return false;
}

bool MaxPool3DWithArgmaxV2GatherTiling::IsExcludedByDegenerateCheck(
    int64_t noOverlapCount, int64_t degenerateCount, bool wDegenerate, int64_t kernelElements) const
{
    bool allNonOverlap = (noOverlapCount == DHW_DIMS);

    if (degenerateCount >= NUM_TWO_THRESHOLD && allNonOverlap) {
        return true;
    }
    bool hwDegenerate =
        (inputData.outShape[H_DIM] == 1 && inputData.inputShape[H_DIM] < inputData.kernelSize[H_DIM] &&
         inputData.outShape[W_DIM] == 1 && inputData.inputShape[W_DIM] < inputData.kernelSize[W_DIM]);
    if (hwDegenerate && dtype != ge::DataType::DT_FLOAT) {
        return true;
    }
    if (degenerateCount >= 1 && !wDegenerate && kernelElements > BIG_KERNEL_DEGENERATE_THRESHOLD) {
        if (dtype == ge::DataType::DT_FLOAT || (degenerateCount >= NUM_TWO_THRESHOLD && noOverlapCount <= 1)) {
            return true;
        }
    }

    return false;
}

bool MaxPool3DWithArgmaxV2GatherTiling::IsExcludedByKernelHeuristics(
    int64_t noOverlapCount, int64_t strictNoOverlap, int64_t kernelElements, bool allNonOverlap,
    int64_t degenerateCount) const
{
    int64_t conversionCost = baseData_.indexBytes / baseData_.inputBytes;
    int64_t padPenalty = (inputData.ceilMode && baseData_.isPad == 1) ? PADDING_THRESHOLD : 1;
    int64_t effectiveCost = conversionCost * padPenalty;
    bool isFp16OrBf16 = (baseData_.inputBytes <= FLOAT16_OR_BF16_SIZE);

    int64_t smallKernelThreshold = isFp16OrBf16 ? SMALL_KERNEL_THRESHOLD_FP16 : SMALL_KERNEL_THRESHOLD_FP32;
    bool smallKernel = (kernelElements > effectiveCost) && (kernelElements / effectiveCost < smallKernelThreshold);
    bool sparseKernel = false;

    int64_t sparseLimit =
        (!allNonOverlap && isFp16OrBf16 && degenerateCount == 0) ? OVERLAP_SPARSE_LIMIT : KERNEL_ELEMENTS_LIMIT;
    if (isFp16OrBf16) {
        sparseKernel = (strictNoOverlap >= NUM_TWO_THRESHOLD) && (kernelElements < sparseLimit);
    } else {
        sparseKernel = (noOverlapCount >= NUM_TWO_THRESHOLD) && (kernelElements < KERNEL_ELEMENTS_LIMIT);
    }

    bool skipSmallKernelCheck = allNonOverlap && isFp16OrBf16 && (strictNoOverlap < DHW_DIMS);
    if ((smallKernel || sparseKernel) && !skipSmallKernelCheck) {
        return true;
    }

    if (baseData_.wKernel * baseData_.inputBytes >= CACHE_LINE_SIZE) {
        return true;
    }

    return false;
}

bool MaxPool3DWithArgmaxV2GatherTiling::IsCapable()
{
    if (IsBasicConfigUnsupported()) {
        return false;
    }

    int64_t noOverlapCount = 0;
    int64_t strictNoOverlap = 0;
    for (int64_t dim = 0; dim < DHW_DIMS; dim++) {
        if (inputData.stride[dim] >= inputData.kernelSize[dim]) {
            noOverlapCount++;
        }
        if (inputData.stride[dim] > inputData.kernelSize[dim]) {
            strictNoOverlap++;
        }
    }
    bool allNonOverlap = (noOverlapCount == DHW_DIMS);
    int64_t kernelElements = inputData.kernelSize[D_DIM] * inputData.kernelSize[H_DIM] * inputData.kernelSize[W_DIM];

    int64_t degenerateCount = 0;
    if (inputData.outShape[D_DIM] == 1 && inputData.inputShape[D_DIM] < inputData.kernelSize[D_DIM]) {
        degenerateCount++;
    }
    if (inputData.outShape[H_DIM] == 1 && inputData.inputShape[H_DIM] < inputData.kernelSize[H_DIM]) {
        degenerateCount++;
    }
    if (inputData.outShape[W_DIM] == 1 && inputData.inputShape[W_DIM] < inputData.kernelSize[W_DIM]) {
        degenerateCount++;
    }
    bool wDegenerate = (inputData.outShape[W_DIM] == 1 && inputData.inputShape[W_DIM] < inputData.kernelSize[W_DIM]);

    if (IsExcludedByDegenerateCheck(noOverlapCount, degenerateCount, wDegenerate, kernelElements)) {
        return false;
    }

    InitializationVars();

    if (IsExcludedByKernelHeuristics(noOverlapCount, strictNoOverlap, kernelElements, allNonOverlap, degenerateCount)) {
        return false;
    }

    splitData_.dOutputInner = 1;
    splitData_.hOutputInner = 1;
    splitData_.wOutputInner = 1;
    splitData_.highAxisInner = 1;
    DoBufferCalculate();

    int64_t dRate = (baseData_.dOutput == 1 || (baseData_.dStride / baseData_.dKernel) < 1) ?
                        1 :
                        Ops::Base::CeilDiv(baseData_.dStride, baseData_.dKernel);
    int64_t hRate = (baseData_.hOutput == 1 || (baseData_.hStride / baseData_.hKernel) < 1) ?
                        1 :
                        Ops::Base::CeilDiv(baseData_.hStride, baseData_.hKernel);
    int64_t wRate = (baseData_.wOutput == 1 || (baseData_.wStride / baseData_.wKernel) < 1) ?
                        1 :
                        Ops::Base::CeilDiv(baseData_.wStride, baseData_.wKernel);

    return splitData_.totalBufferSize <= baseData_.availableUb / (MIN_OUTPUT_THRESHOLD * dRate * hRate * wRate);
}

uint64_t MaxPool3DWithArgmaxV2GatherTiling::GetTilingKey() const
{
    uint64_t tilingKey = NO_PADDING_TILING_KEY;
    if (baseData_.isPad == 1) {
        tilingKey = PADDING_TILING_KEY;
    }
    uint64_t calTypeKey = static_cast<uint64_t>(calIndexType_) * NUM_TEN;
    return tilingKey + calTypeKey;
}

void MaxPool3DWithArgmaxV2GatherTiling::DoBufferCalculate()
{
    splitData_.dInputInner =
        (splitData_.dOutputInner - 1) * baseData_.dStride + (baseData_.dKernel - 1) * baseData_.dDilation + 1;
    splitData_.hInputInner =
        (splitData_.hOutputInner - 1) * baseData_.hStride + (baseData_.hKernel - 1) * baseData_.hDilation + 1;
    splitData_.wInputInner =
        (splitData_.wOutputInner - 1) * baseData_.wStride + (baseData_.wKernel - 1) * baseData_.wDilation + 1;
    int64_t maxDataNumInOneBlock = std::max(baseData_.oneBlockNumT1, baseData_.oneBlockNumT2);
    int64_t wInputInnerAligned = Ops::Base::CeilAlign(splitData_.wInputInner, baseData_.oneBlockNumT1);
    int64_t wOutputInnerAligned = Ops::Base::CeilAlign(splitData_.wOutputInner, maxDataNumInOneBlock);
    int64_t inputBufferSize = splitData_.highAxisInner * splitData_.dInputInner * splitData_.hInputInner *
                              wInputInnerAligned * baseData_.inputBytes;
    splitData_.inputBufferSize = inputBufferSize;

    if (baseData_.isPad == 1) {
        inputBufferSize *= DOUBLE;
    }
    int64_t outputDataSize =
        splitData_.highAxisInner * splitData_.dOutputInner * splitData_.hOutputInner * wOutputInnerAligned;
    splitData_.maxValueBufferSize = outputDataSize * baseData_.inputBytes;
    splitData_.argmaxBufferSize = outputDataSize * baseData_.indexBytes;

    int64_t tmpTotalBufferSize =
        inputBufferSize + splitData_.maxValueBufferSize + splitData_.argmaxBufferSize + HELPER_BUFFER_SIZE;

    splitData_.totalBufferSize = tmpTotalBufferSize * DOUBLE;
    if (baseData_.isPad == 1) {
        splitData_.totalBufferSize -= splitData_.inputBufferSize;
    }
}

bool MaxPool3DWithArgmaxV2GatherTiling::IsMeetTargetCoreNum() const
{
    int64_t tmpWOutputOuter = Ops::Base::CeilDiv(baseData_.wOutput, splitData_.wOutputInner);
    int64_t tmpHOutputOuter = Ops::Base::CeilDiv(baseData_.hOutput, splitData_.hOutputInner);
    int64_t tmpDOutputOuter = Ops::Base::CeilDiv(baseData_.dOutput, splitData_.dOutputInner);
    int64_t tmpNCOutputOuter = Ops::Base::CeilDiv(baseData_.highAxisTotal, splitData_.highAxisInner);
    return tmpWOutputOuter * tmpHOutputOuter * tmpDOutputOuter * tmpNCOutputOuter >=
           baseData_.coreUsedForBestPerformance;
}

bool MaxPool3DWithArgmaxV2GatherTiling::IsMeetUBSize()
{
    DoBufferCalculate();
    if (baseData_.inputBytes == BYTE_SIZE_TWO) {
        int64_t inputElementCount = splitData_.inputBufferSize / baseData_.inputBytes;
        if (inputElementCount > INT16_INDEX_MAX) {
            return false;
        }
    }
    return splitData_.totalBufferSize <= baseData_.availableUb;
}

void MaxPool3DWithArgmaxV2GatherTiling::BinarySearch(int64_t start, int64_t end, int64_t* value)
{
    int64_t left = start;
    int64_t right = end;
    int64_t bestSplit = 1;

    while (left <= right) {
        int64_t mid = left + (right - left) / DOUBLE;
        *value = mid;
        if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
            bestSplit = mid;
            left = mid + 1;
        } else {
            right = mid - 1;
        }
    }

    *value = bestSplit;
}

bool MaxPool3DWithArgmaxV2GatherTiling::TrySplitNC()
{
    splitData_.dOutputInner = baseData_.dOutput;
    splitData_.hOutputInner = baseData_.hOutput;
    splitData_.wOutputInner = baseData_.wOutput;
    splitData_.highAxisInner = Ops::Base::CeilDiv(baseData_.highAxisTotal, baseData_.coreUsedForBestPerformance);
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        return true;
    }
    splitData_.highAxisInner = 1;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        BinarySearch(1, baseData_.highAxisTotal, &splitData_.highAxisInner);
        return true;
    } else {
        return false;
    }
}

bool MaxPool3DWithArgmaxV2GatherTiling::TrySplitD()
{
    splitData_.highAxisInner = 1;
    splitData_.dOutputInner = 1;
    splitData_.hOutputInner = baseData_.hOutput;
    splitData_.wOutputInner = baseData_.wOutput;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        BinarySearch(1, baseData_.dOutput, &splitData_.dOutputInner);
        return true;
    } else {
        return false;
    }
}

bool MaxPool3DWithArgmaxV2GatherTiling::TrySplitH()
{
    splitData_.highAxisInner = 1;
    splitData_.dOutputInner = 1;
    splitData_.hOutputInner = 1;
    splitData_.wOutputInner = baseData_.wOutput;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        BinarySearch(1, baseData_.hOutput, &splitData_.hOutputInner);
        return true;
    } else {
        return false;
    }
}

bool MaxPool3DWithArgmaxV2GatherTiling::TrySplitW()
{
    splitData_.highAxisInner = 1;
    splitData_.dOutputInner = 1;
    splitData_.hOutputInner = 1;
    splitData_.wOutputInner = 1;
    if (IsMeetUBSize() && IsMeetTargetCoreNum()) {
        BinarySearch(1, baseData_.wOutput, &splitData_.wOutputInner);
        return true;
    } else {
        return false;
    }
}

void MaxPool3DWithArgmaxV2GatherTiling::SearchBestTiling()
{
    if (TrySplitNC()) {
        return;
    }
    if (TrySplitD()) {
        return;
    }
    if (TrySplitH()) {
        return;
    }
    if (TrySplitW()) {
        return;
    }
}

void MaxPool3DWithArgmaxV2GatherTiling::DoUBTiling()
{
    SearchBestTiling();
    DoBufferCalculate();
    splitData_.wOutputOuter = Ops::Base::CeilDiv(baseData_.wOutput, splitData_.wOutputInner);
    int64_t tempWOutputTail = baseData_.wOutput % splitData_.wOutputInner;
    splitData_.wOutputTail = tempWOutputTail == 0 ? splitData_.wOutputInner : tempWOutputTail;

    splitData_.hOutputOuter = Ops::Base::CeilDiv(baseData_.hOutput, splitData_.hOutputInner);
    int64_t tempHOutputTail = baseData_.hOutput % splitData_.hOutputInner;
    splitData_.hOutputTail = tempHOutputTail == 0 ? splitData_.hOutputInner : tempHOutputTail;

    splitData_.dOutputOuter = Ops::Base::CeilDiv(baseData_.dOutput, splitData_.dOutputInner);
    int64_t tempDOutputTail = baseData_.dOutput % splitData_.dOutputInner;
    splitData_.dOutputTail = tempDOutputTail == 0 ? splitData_.dOutputInner : tempDOutputTail;

    splitData_.highAxisOuter = Ops::Base::CeilDiv(baseData_.highAxisTotal, splitData_.highAxisInner);
    int64_t tempNOutputTail = baseData_.highAxisTotal % splitData_.highAxisInner;
    splitData_.highAxisTail = tempNOutputTail == 0 ? splitData_.highAxisInner : tempNOutputTail;
}

void MaxPool3DWithArgmaxV2GatherTiling::DoBlockTiling()
{
    splitData_.totalBaseBlockNum =
        splitData_.highAxisOuter * splitData_.dOutputOuter * splitData_.hOutputOuter * splitData_.wOutputOuter;
    splitData_.normalCoreProcessNum = Ops::Base::CeilDiv(splitData_.totalBaseBlockNum, baseData_.totalCoreNum);
    splitData_.usedCoreNum = Ops::Base::CeilDiv(splitData_.totalBaseBlockNum, splitData_.normalCoreProcessNum);
    splitData_.tailCoreProcessNum =
        splitData_.totalBaseBlockNum - splitData_.normalCoreProcessNum * (splitData_.usedCoreNum - 1);
}

void MaxPool3DWithArgmaxV2GatherTiling::PrintBaseData() const
{
    OP_LOGI("PrintBaseData", "%s", baseData_.ToString().c_str());
}

void MaxPool3DWithArgmaxV2GatherTiling::PrintSplitData() const
{
    OP_LOGI("PrintSplitData", "%s", splitData_.ToString().c_str());
}

void MaxPool3DWithArgmaxV2GatherTiling::SetTilingData()
{
    tilingData_->dInput = baseData_.dInput;
    tilingData_->hInput = baseData_.hInput;
    tilingData_->wInput = baseData_.wInput;
    tilingData_->dOutput = baseData_.dOutput;
    tilingData_->hOutput = baseData_.hOutput;
    tilingData_->wOutput = baseData_.wOutput;
    tilingData_->dKernel = baseData_.dKernel;
    tilingData_->hKernel = baseData_.hKernel;
    tilingData_->wKernel = baseData_.wKernel;
    tilingData_->dStride = baseData_.dStride;
    tilingData_->hStride = baseData_.hStride;
    tilingData_->wStride = baseData_.wStride;
    tilingData_->padFront = baseData_.padFront;
    tilingData_->padTop = baseData_.padTop;
    tilingData_->padLeft = baseData_.padLeft;
    tilingData_->highAxisInner = splitData_.highAxisInner;
    tilingData_->highAxisTail = splitData_.highAxisTail;
    tilingData_->highAxisOuter = splitData_.highAxisOuter;
    tilingData_->dOutputInner = splitData_.dOutputInner;
    tilingData_->dOutputTail = splitData_.dOutputTail;
    tilingData_->dOutputOuter = splitData_.dOutputOuter;
    tilingData_->hOutputInner = splitData_.hOutputInner;
    tilingData_->hOutputTail = splitData_.hOutputTail;
    tilingData_->hOutputOuter = splitData_.hOutputOuter;
    tilingData_->wOutputInner = splitData_.wOutputInner;
    tilingData_->wOutputTail = splitData_.wOutputTail;
    tilingData_->wOutputOuter = splitData_.wOutputOuter;
    tilingData_->normalCoreProcessNum = splitData_.normalCoreProcessNum;
    tilingData_->tailCoreProcessNum = splitData_.tailCoreProcessNum;
    tilingData_->usedCoreNum = splitData_.usedCoreNum;
    tilingData_->inputBufferSize = splitData_.inputBufferSize;
    tilingData_->maxValueBufferSize = splitData_.maxValueBufferSize;
    tilingData_->argmaxBufferSize = splitData_.argmaxBufferSize;
    tilingData_->isPad = baseData_.isPad;
    tilingData_->dDilation = baseData_.dDilation;
    tilingData_->hDilation = baseData_.hDilation;
    tilingData_->wDilation = baseData_.wDilation;
}

ge::graphStatus MaxPool3DWithArgmaxV2GatherTiling::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    SetTilingData();
    PrintBaseData();
    PrintSplitData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPool3DWithArgmaxV2GatherTiling::PostTiling()
{
    context_->SetBlockDim(tilingData_->usedCoreNum);
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("MaxPool3DWithArgmaxV2", MaxPool3DWithArgmaxV2GatherTiling, 2);

} // namespace optiling