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
 * \file ctc_loss_v3_tiling_arch35.cpp
 * \brief ctc_loss_v3_tiling_arch35
 */
#include <cmath>
#include <climits>
#include "log/log.h"
#include "util/math_util.h"
#include "loss/ctc_loss_v3/op_kernel/arch35/ctc_loss_v3_tiling_key.h"
#include "ctc_loss_v3_tiling_arch35.h"
#include "register/op_impl_registry.h"

using namespace std;
using namespace ge;
using namespace AscendC;

namespace optiling {
const std::string OP_NAME = "CTCLossV3";
static const size_t LOG_PROBS_IDX = 0;
static const size_t TARGETS_IDX = 1;
static const size_t INPUT_LENGTHS_IDX = 2;
static const size_t TARGET_LENGTHS_IDX = 3;
static const size_t LOG_ALPHA_IDX = 1;
static const size_t ZERO_INFINITY_IDX = 2;

static const size_t INT64_SIZE = 8;
static const size_t DIM0 = 0;
static const size_t DIM1 = 1;
static const size_t DIM2 = 2;
static const size_t DIM3 = 3;
static const size_t FLOAT32_SIZE = 4;
static const size_t BLOCK = 32;
constexpr int32_t SIMT_RESERVED_SIZE = 32 * 1024;
constexpr int32_t THREAD_NUM_64 = 64;
constexpr int32_t THREAD_NUM_512 = 512;
constexpr int32_t THREAD_NUM_1024 = 1024;
constexpr uint32_t SCHEDULE_MODE = 1; // batchmode

static const vector<DataType> SUPPORTED_DTYPE = {DT_FLOAT, DT_FLOAT16, DT_BF16};

inline static ge::graphStatus CTCLossV3SetTilingData(gert::TilingContext* context,
                                                     CTCLossV3TilingData4AscendC& tilingData)
{
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

static inline void PrintTilingData(CTCLossV3TilingData4AscendC& tilingData)
{
    OP_LOGI("CTCLossV3", "maxInputLength: %ld", tilingData.get_maxInputLength());
    OP_LOGI("CTCLossV3", "maxTargetLength: %ld", tilingData.get_maxTargetLength());
    OP_LOGI("CTCLossV3", "lpInputStride: %ld", tilingData.get_lpInputStride());
    OP_LOGI("CTCLossV3", "lpBatchStride: %ld", tilingData.get_lpBatchStride());
    OP_LOGI("CTCLossV3", "lpCharStride: %ld", tilingData.get_lpCharStride());
    OP_LOGI("CTCLossV3", "laBatchStride: %ld", tilingData.get_laBatchStride());
    OP_LOGI("CTCLossV3", "laInputStride: %ld", tilingData.get_laInputStride());
    OP_LOGI("CTCLossV3", "laTargetStride: %ld", tilingData.get_laTargetStride());
    OP_LOGI("CTCLossV3", "tgTargetStride: %ld", tilingData.get_tgTargetStride());
    OP_LOGI("CTCLossV3", "batchSize: %ld", tilingData.get_batchSize());
    OP_LOGI("CTCLossV3", "blank: %ld", tilingData.get_blank());
    OP_LOGI("CTCLossV3", "zeroInfinity: %ld", tilingData.get_zeroInfinity());
    OP_LOGI("CTCLossV3", "blockDimX: %ld", tilingData.get_blockDimX());
    OP_LOGI("CTCLossV3", "blockDimY: %ld", tilingData.get_blockDimY());
    OP_LOGI("CTCLossV3", "targetsDim: %ld", tilingData.get_targetsDim());
    OP_LOGI("CTCLossV3", "tgBatchStride: %ld", tilingData.get_tgBatchStride());
    OP_LOGI("CTCLossV3", "workspaceSize: %ld", tilingData.get_workspaceSize());
    OP_LOGI("CTCLossV3", "gridY: %ld", tilingData.get_gridY());
    OP_LOGI("CTCLossV3", "usedCoreNum: %ld", tilingData.get_usedCoreNum());
}

template <typename T>
inline static ge::graphStatus GetTargetLengthsInfo(gert::TilingContext* context, const T* targetLengthsData,
                                                   int64_t batchSize, int64_t& maxTargetLength,
                                                   int64_t& targetLengthsSum, int64_t fallbackMax)
{
    if (targetLengthsData == nullptr) {
        OP_LOGI(context->GetNodeName(), "target_lengths data unavailable in binary compilation, using shape fallback");
        maxTargetLength = fallbackMax;
        return ge::GRAPH_SUCCESS;
    }
    for (int64_t i = 0; i < batchSize; i++) {
        int64_t targetLength = static_cast<int64_t>(targetLengthsData[i]);
        OP_CHECK_IF(targetLength < 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "target_lengths", "negative",
                                                          "each element must be greater than or equal to 0"),
                    return ge::GRAPH_FAILED);
        if (maxTargetLength < targetLength) {
            maxTargetLength = targetLength;
        }
        targetLengthsSum += targetLength;
    }
    return ge::GRAPH_SUCCESS;
}

template <typename T>
inline static ge::graphStatus CheckInputLengthValid(gert::TilingContext* context, const T* inputLengthsData,
                                                    int64_t batchSize, int64_t maxInputLength)
{
    if (inputLengthsData == nullptr) {
        OP_LOGI(context->GetNodeName(), "input_lengths data unavailable in binary compilation, skip validation");
        return ge::GRAPH_SUCCESS;
    }
    for (int64_t b = 0; b < batchSize; b++) {
        int64_t inputLength = static_cast<int64_t>(inputLengthsData[b]);
        OP_CHECK_IF(inputLength < 0 || inputLength > maxInputLength,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "input_lengths", "out of range",
                                                          "each element must be in [0, T]"),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

inline static bool IsLargeSize(int64_t logProbsDimSize0, int64_t logProbsDimSize1, int64_t logProbsDimSize2,
                               int64_t maxTargetLength)
{
    return (logProbsDimSize0 > INT32_MAX) || (logProbsDimSize1 > INT32_MAX) || (logProbsDimSize2 > INT32_MAX) ||
           (maxTargetLength > INT32_MAX) || (logProbsDimSize0 * logProbsDimSize1 > INT32_MAX) ||
           (logProbsDimSize0 * logProbsDimSize1 * logProbsDimSize2 > INT32_MAX) ||
           (logProbsDimSize0 * logProbsDimSize1 * (DIM2 * maxTargetLength + DIM1) > INT32_MAX);
}

inline static int64_t GetFallbackMaxTargetFromOutput(gert::TilingContext* context, int64_t batchSize,
                                                     int64_t maxInputLength, int64_t shapeFallback)
{
    auto logAlphaShape = context->GetOutputShape(LOG_ALPHA_IDX);
    if (logAlphaShape == nullptr) {
        OP_LOGI(context->GetNodeName(), "log_alpha output shape unavailable, using input shape fallback");
        return shapeFallback;
    }
    const auto logAlphaStorageShape = logAlphaShape->GetStorageShape();
    if (logAlphaStorageShape.GetDimNum() != DIM3 || logAlphaStorageShape.GetDim(DIM0) != batchSize ||
        logAlphaStorageShape.GetDim(DIM1) != maxInputLength || logAlphaStorageShape.GetDim(DIM2) <= 0) {
        OP_LOGI(context->GetNodeName(), "log_alpha output shape is not static N,T,S, using input shape fallback");
        return shapeFallback;
    }
    return (logAlphaStorageShape.GetDim(DIM2) - 1) / static_cast<int64_t>(DIM2);
}

ge::graphStatus Tiling4CTCLossV3ForAscendC(gert::TilingContext* context)
{
    OP_LOGD(context->GetNodeName(), "Tiling4CTCLossV3ForAscendC running begin");
    CTCLossV3TilingData4AscendC tilingData;
    // set lpInputStride, lpBatchStride, lpCharStride
    auto logProbs = context->GetInputShape(LOG_PROBS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, logProbs);
    auto logProbsDesc = context->GetInputDesc(LOG_PROBS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, logProbsDesc);
    DataType logProbsDtype = logProbsDesc->GetDataType();
    OP_CHECK_IF(find(SUPPORTED_DTYPE.begin(), SUPPORTED_DTYPE.end(), logProbsDtype) == SUPPORTED_DTYPE.end(),
                OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "log_probs",
                                          Ops::Base::ToString(logProbsDtype).c_str(), "float32, float16 or bfloat16"),
                return ge::GRAPH_FAILED);
    auto logProbsShape = logProbs->GetStorageShape();
    size_t logProbsDimNum = logProbsShape.GetDimNum();
    int64_t logProbsDimSize0 = 0;
    int64_t logProbsDimSize1 = 0;
    int64_t logProbsDimSize2 = 0;
    OP_CHECK_IF(
        logProbsDimNum != DIM2 && logProbsDimNum != DIM3,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "log_probs", "log_probs rank must be 2 or 3"),
        return ge::GRAPH_FAILED);
    // log_prob = (T, C)
    if (logProbsDimNum == DIM2) {
        logProbsDimSize0 = logProbsShape.GetDim(DIM0);
        logProbsDimSize1 = 1; // N = 1
        logProbsDimSize2 = logProbsShape.GetDim(DIM1);
        // log_prob = (T, N, C)
    } else if (logProbsDimNum == DIM3) {
        logProbsDimSize0 = logProbsShape.GetDim(DIM0);
        logProbsDimSize1 = logProbsShape.GetDim(DIM1);
        logProbsDimSize2 = logProbsShape.GetDim(DIM2);
    }
    OP_CHECK_IF(logProbsDimSize0 <= 0 || logProbsDimSize1 <= 0 || logProbsDimSize2 <= 0,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "log_probs",
                                                         "all dimensions of log_probs must be greater than 0"),
                return ge::GRAPH_FAILED);
    tilingData.set_lpInputStride(logProbsDimSize1 * logProbsDimSize2);
    tilingData.set_lpBatchStride(logProbsDimSize2);
    tilingData.set_lpCharStride(1);
    // set batchSize
    int64_t batchSize = logProbsDimSize1;
    tilingData.set_batchSize(batchSize);
    // set maxInputLength
    int64_t maxInputLength = logProbsDimSize0;
    auto inputLengthsShape = context->GetInputShape(INPUT_LENGTHS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputLengthsShape);
    auto inputLengthsStorageShape = inputLengthsShape->GetStorageShape();
    OP_CHECK_IF(inputLengthsStorageShape.GetDimNum() != DIM1 || inputLengthsStorageShape.GetDim(DIM0) != batchSize,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "input_lengths", "shape must be (N,)"),
                return ge::GRAPH_FAILED);
    auto inputLengths = context->GetInputTensor(INPUT_LENGTHS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputLengths);
    auto inputLengthsDesc = context->GetInputDesc(INPUT_LENGTHS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputLengthsDesc);
    DataType inputLengthsDtype = inputLengthsDesc->GetDataType();
    if (inputLengthsDtype == DT_INT32) {
        const auto inputLengthsData = inputLengths->GetData<int32_t>();
        OP_CHECK_IF(
            CheckInputLengthValid<int32_t>(context, inputLengthsData, batchSize, maxInputLength) != ge::GRAPH_SUCCESS,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "input_lengths",
                                                     "input_lengths validation failed"),
            return ge::GRAPH_FAILED);
    } else if (inputLengthsDtype == DT_INT64) {
        const auto inputLengthsData = inputLengths->GetData<int64_t>();
        OP_CHECK_IF(
            CheckInputLengthValid<int64_t>(context, inputLengthsData, batchSize, maxInputLength) != ge::GRAPH_SUCCESS,
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "input_lengths",
                                                     "input_lengths validation failed"),
            return ge::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "input_lengths",
                                  Ops::Base::ToString(inputLengthsDtype).c_str(), "int32 or int64");
        return ge::GRAPH_FAILED;
    }
    tilingData.set_maxInputLength(maxInputLength);
    // read targets shape first (needed for binary compilation fallback)
    int64_t targetsDim = 0;
    int64_t tgBatchStride = 0;
    int64_t tgSDim = 0;
    auto targets = context->GetInputShape(TARGETS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, targets);
    auto targetsShape = targets->GetStorageShape();
    targetsDim = targetsShape.GetDimNum();
    if (targetsDim == DIM2) {
        tgSDim = targetsShape.GetDim(DIM1);
        tgBatchStride = tgSDim;
    } else if (targetsDim == DIM1) {
        tgBatchStride = 1;
    } else {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "targets", "targets rank must be 1 or 2");
        return ge::GRAPH_FAILED;
    }
    tilingData.set_targetsDim(targetsDim);

    // set maxTargetLength
    int64_t maxTargetLength = 0;
    int64_t targetLengthsSum = 0;
    auto targetLengthsShape = context->GetInputShape(TARGET_LENGTHS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetLengthsShape);
    auto targetLengthsStorageShape = targetLengthsShape->GetStorageShape();
    OP_CHECK_IF(
        targetLengthsStorageShape.GetDimNum() != DIM1 || targetLengthsStorageShape.GetDim(DIM0) != batchSize,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "target_lengths", "shape must be (N,)"),
        return ge::GRAPH_FAILED);
    auto targetLengths = context->GetInputTensor(TARGET_LENGTHS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetLengths);
    auto targetLengthsDesc = context->GetInputDesc(TARGET_LENGTHS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetLengthsDesc);
    DataType targetLengthsDtype = targetLengthsDesc->GetDataType();
    bool hasTargetLengthsData = false;
    // For 1D targets: maxTargetLength <= sum(target_lengths) = targetsShapeSize, and <= maxInputLength
    // For 2D targets: maxTargetLength <= tgSDim (exact upper bound)
    int64_t shapeFallbackMaxTarget = (targetsDim == DIM2) ? tgSDim :
                                                            std::min(targetsShape.GetShapeSize(), logProbsDimSize0);
    int64_t fallbackMaxTarget = GetFallbackMaxTargetFromOutput(context, batchSize, maxInputLength,
                                                               shapeFallbackMaxTarget);
    if (targetLengthsDtype == DT_INT32) {
        const auto targetLengthsDataInt32 = targetLengths->GetData<int32_t>();
        hasTargetLengthsData = (targetLengthsDataInt32 != nullptr);
        OP_CHECK_IF(GetTargetLengthsInfo<int32_t>(context, targetLengthsDataInt32, batchSize, maxTargetLength,
                                                  targetLengthsSum, fallbackMaxTarget) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "target_lengths",
                                                             "target_lengths validation failed"),
                    return ge::GRAPH_FAILED);
    } else if (targetLengthsDtype == DT_INT64) {
        const auto targetLengthsDataInt64 = targetLengths->GetData<int64_t>();
        hasTargetLengthsData = (targetLengthsDataInt64 != nullptr);
        OP_CHECK_IF(GetTargetLengthsInfo<int64_t>(context, targetLengthsDataInt64, batchSize, maxTargetLength,
                                                  targetLengthsSum, fallbackMaxTarget) != ge::GRAPH_SUCCESS,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "target_lengths",
                                                             "target_lengths validation failed"),
                    return ge::GRAPH_FAILED);
    } else {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "target_lengths",
                                  Ops::Base::ToString(targetLengthsDtype).c_str(), "int32 or int64");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(maxTargetLength > (INT32_MAX - 1) / static_cast<int64_t>(DIM2),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "target_lengths", "too large",
                                                      "2 * max(target_lengths) + 1 must not overflow int32"),
                return ge::GRAPH_FAILED);
    tilingData.set_maxTargetLength(maxTargetLength);

    if (hasTargetLengthsData) {
        if (targetsDim == DIM1) {
            OP_CHECK_IF(targetsShape.GetShapeSize() != targetLengthsSum,
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "targets",
                                                                 "1D targets size must equal sum(target_lengths)"),
                        return ge::GRAPH_FAILED);
        } else {
            OP_CHECK_IF(
                targetsShape.GetDim(DIM0) != batchSize || tgSDim < maxTargetLength,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                    context->GetNodeName(), "targets", "2D targets shape must be (N, S) with S >= max(target_lengths)"),
                return ge::GRAPH_FAILED);
        }
    } else {
        if (targetsDim == DIM2) {
            OP_CHECK_IF(targetsShape.GetDim(DIM0) != batchSize,
                        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "targets",
                                                                 "2D targets N dim must equal batchSize"),
                        return ge::GRAPH_FAILED);
        }
    }
    tilingData.set_tgBatchStride(tgBatchStride);
    // set laBatchStride, laInputStride, laTargetStride
    int64_t dim1 = logProbsDimSize0;
    int64_t dim2 = 2 * maxTargetLength + 1;
    tilingData.set_laBatchStride(dim1 * dim2);
    tilingData.set_laInputStride(dim2);
    tilingData.set_laTargetStride(1);
    // set tgTargetStride
    int64_t tgTargetStride = 1;
    tilingData.set_tgTargetStride(tgTargetStride);
    // set blank
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* blankPtr = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_IF(blankPtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context->GetNodeName(), "blank", "blank attr is null"),
                return ge::GRAPH_FAILED);
    int64_t blank = *blankPtr;
    OP_CHECK_IF(blank < 0 || blank >= logProbsDimSize2,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "blank", "out of range",
                                                      "blank must be in [0, C)"),
                return ge::GRAPH_FAILED);
    tilingData.set_blank(blank);
    // set zero_infinity (attr index 2)
    const bool* zeroInfinityPtr = attrs->GetAttrPointer<bool>(ZERO_INFINITY_IDX);
    int64_t zeroInfinity = (zeroInfinityPtr != nullptr && *zeroInfinityPtr) ? 1 : 0;
    tilingData.set_zeroInfinity(zeroInfinity);

    // set Local Memory Size and Total Core Num
    uint64_t ubSize = 0;
    auto compileInfo = static_cast<const CTCLossV3ForCompileInfo*>(context->GetCompileInfo());
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    int32_t totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    context->SetLocalMemorySize(ubSize - SIMT_RESERVED_SIZE);
    context->SetScheduleMode(SCHEDULE_MODE);

    // set TilingKey
#ifdef DAVID_FPGA
    int64_t MAX_THREAD = THREAD_NUM_64;
#else
    int64_t MAX_THREAD = THREAD_NUM_512;
#endif
    size_t EXTRA_WORKSPACE_SIZE = 0;
    uint64_t threadTypeInt32 = CTC_LOSS_V3_TPL_KEY_FALSE;
    uint64_t isFP32 = CTC_LOSS_V3_TPL_KEY_FALSE;
    if (logProbsDtype == DT_FLOAT) {
        isFP32 = CTC_LOSS_V3_TPL_KEY_TRUE;
    } else {
        EXTRA_WORKSPACE_SIZE = Ops::Base::CeilAlign(
            (DIM2 * maxTargetLength + 1) * FLOAT32_SIZE * batchSize * logProbsDimSize0, BLOCK);
    }
    if (!IsLargeSize(logProbsDimSize0, logProbsDimSize1, logProbsDimSize2, maxTargetLength)) {
        MAX_THREAD = THREAD_NUM_1024;
        threadTypeInt32 = CTC_LOSS_V3_TPL_KEY_TRUE;
    }
    int32_t blockDimX = 0;
    int32_t blockDimY = 0;
    int32_t threadsTarget = MAX_THREAD;
    int32_t threadsBatch = 0;
    if (threadsTarget >= dim2) {
        threadsTarget = DIM2 * maxTargetLength + 1;
    }
    blockDimX = Ops::Base::CeilAlign(threadsTarget, static_cast<int32_t>(BLOCK));
    int32_t threadsMaxBatch = MAX_THREAD / blockDimX;
    OP_CHECK_IF(totalCoreNum == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("Tiling4CTCLossV3ForAscendC", "parameter", "invalid",
                                                      "totalCoreNum is zero."),
                return ge::GRAPH_FAILED);
    int32_t threadsPerBlockBatch = (logProbsDimSize1 + totalCoreNum - 1) / totalCoreNum;
    blockDimY = threadsPerBlockBatch < threadsMaxBatch ? threadsPerBlockBatch : threadsMaxBatch;
    threadsBatch = blockDimY;
    tilingData.set_blockDimX(blockDimX);
    tilingData.set_blockDimY(blockDimY);
    OP_LOGI(context->GetNodeName(), "isFP32 is %lu, threadTypeInt32 is %lu", isFP32, threadTypeInt32);
    const uint64_t tilingKey = GET_TPL_TILING_KEY(isFP32, threadTypeInt32);
    OP_LOGI(context->GetNodeName(), "tilingKey is %lu", tilingKey);
    context->SetTilingKey(tilingKey);
    context->SetScheduleMode(1);
    int32_t gridY = (batchSize + threadsBatch - 1) / threadsBatch;
    tilingData.set_gridY(gridY);
    int32_t usedCoreNum = min(gridY, totalCoreNum);
    tilingData.set_usedCoreNum(usedCoreNum);
    context->SetBlockDim(usedCoreNum);

    // set workspace
    size_t SYSTEM_WORKSPACE_SIZE = 16 * 1024 * 1024;
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    currentWorkspace[0] = SYSTEM_WORKSPACE_SIZE + EXTRA_WORKSPACE_SIZE;
    tilingData.set_workspaceSize(currentWorkspace[0]);
    OP_CHECK_IF(CTCLossV3SetTilingData(context, tilingData) != ge::GRAPH_SUCCESS,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid",
                                                      "CTCLossV3SetTilingData set tiling data fail."),
                return ge::GRAPH_FAILED);
    PrintTilingData(tilingData);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingPrepare4CTCLossV3ForAscendC(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(OP_NAME.c_str(), "context", "nullptr", "context is nullptr.");
        return ge::GRAPH_FAILED;
    }
    auto compileInfo = context->GetCompiledInfo<CTCLossV3ForCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo->ubSize);
    OP_CHECK_IF(compileInfo->totalCoreNum <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "totalCoreNum",
                                                      std::to_string(compileInfo->totalCoreNum).c_str(),
                                                      "Failed to get aiv core num."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        compileInfo->ubSize == 0,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "ubSize",
                                              std::to_string(compileInfo->ubSize).c_str(), "Failed to get ub size."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(CTCLossV3)
    .Tiling(Tiling4CTCLossV3ForAscendC)
    .TilingParse<CTCLossV3ForCompileInfo>(TilingPrepare4CTCLossV3ForAscendC)
    .TilingInputsDataDependency({2, 3});

} // namespace optiling
