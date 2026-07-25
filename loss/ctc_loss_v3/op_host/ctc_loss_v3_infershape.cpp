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
 * \file ctc_loss_v3_infershape.cpp
 * \brief CTCLossV3 shape and dtype inference.
 */

#include "error_util.h"
#include "log/log.h"
#include "op_api/op_util.h"
#include "register/op_impl_registry.h"
#include <string>
#include "util/shape_util.h"

using namespace ge;

namespace {
constexpr int64_t LOG_ALPHA_LEN = 3;
constexpr int64_t STEP_INFO_IDX = 1;
constexpr int64_t LABEL_INFO_IDX = 2;
constexpr int64_t LABEL_COE = 2;
constexpr int64_t NUM_ALIGN = 8;
constexpr int64_t NEG_LOG_LIKELIHOOD_IDX = 0;
constexpr int64_t LOG_ALPHA_IDX = 1;
constexpr int64_t LOG_PROBS_IDX = 0;
constexpr int64_t INPUT_TARGETS_IDX = 1;
constexpr int64_t INPUT_LENGTHS_IDX = 2;
constexpr int64_t TARGET_LENGTHS_IDX = 3;
constexpr int64_t EXPECTED_LOG_PROBS_DIM_NUM = 3;
constexpr int64_t EXPECTED_TARGETS_DIM_NUM_1D = 1;
constexpr int64_t EXPECTED_TARGETS_DIM_NUM_2D = 2;
} // namespace

namespace ops {
template <typename T>
static ge::graphStatus GetMaxValueAndSumFromTensor(const T* value, const int64_t batchSize, int64_t& maxLength,
                                                   int64_t& targetLengthsSum)
{
    for (int64_t i = 0; i < batchSize; i++) {
        T currentValue = value[i];
        maxLength = maxLength > currentValue ? maxLength : currentValue;
        targetLengthsSum += currentValue;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetMaxTargetLengths(const gert::Tensor* targetLengthsTensor, const int64_t batchSize,
                                           int64_t& maxLength, int64_t& targetLengthsSum)
{
    if (targetLengthsTensor->GetDataType() == ge::DT_INT32) {
        return GetMaxValueAndSumFromTensor<int32_t>(targetLengthsTensor->GetData<int32_t>(), batchSize, maxLength,
                                                    targetLengthsSum);
    }
    return GetMaxValueAndSumFromTensor<int64_t>(targetLengthsTensor->GetData<int64_t>(), batchSize, maxLength,
                                                targetLengthsSum);
}

static ge::graphStatus CheckTensorAndBlankValid(const gert::InferShapeContext* context,
                                                const gert::Shape* logProbsShape)
{
    int64_t logProbsDimNum = logProbsShape->GetDimNum();
    if (logProbsDimNum != EXPECTED_LOG_PROBS_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "log_probs",
                                                 std::to_string(logProbsDimNum).c_str(), "dim num should be 3");
        return ge::GRAPH_FAILED;
    }

    int64_t symbolSet = logProbsShape->GetDim(2);
    OP_CHECK_IF(symbolSet == 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid",
                                                      "The value of symbolSet cannot be 0."),
                return ge::GRAPH_FAILED);

    auto targetsShape = context->GetInputShape(INPUT_TARGETS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetsShape);
    int64_t targetsDimNum = targetsShape->GetDimNum();
    if ((targetsDimNum != EXPECTED_TARGETS_DIM_NUM_1D) && (targetsDimNum != EXPECTED_TARGETS_DIM_NUM_2D)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context->GetNodeName(), "targets",
                                                 std::to_string(targetsDimNum).c_str(), "dim num should be 1 or 2");
        return ge::GRAPH_FAILED;
    }

    auto attrs = context->GetAttrs();
    const int64_t* blank = attrs->GetAttrPointer<int64_t>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, blank);
    if (*blank < 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid",
                                              "blank must be greater and equal than 0.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckTarget(const gert::InferShapeContext* context, int64_t targetLengthsSum)
{
    auto targetsShape = context->GetInputShape(INPUT_TARGETS_IDX);
    if ((targetsShape->GetDimNum() == 1) && (targetsShape->GetShapeSize() != targetLengthsSum) &&
        (targetsShape->GetShapeSize() >= 0)) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context->GetNodeName(), "targets",
                                                  std::to_string(targetsShape->GetShapeSize()).c_str(),
                                                  "1D targets size should equal the sum of target_lengths");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShape4CTCLossV3(gert::InferShapeContext* context)
{
    auto logProbsShape = context->GetInputShape(LOG_PROBS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, logProbsShape);
    auto negLossShape = context->GetOutputShape(NEG_LOG_LIKELIHOOD_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, negLossShape);
    auto logAlphaShape = context->GetOutputShape(LOG_ALPHA_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, logAlphaShape);

    if (Ops::Base::IsUnknownRank(*logProbsShape)) {
        Ops::Base::SetUnknownRank(*negLossShape);
        Ops::Base::SetUnknownRank(*logAlphaShape);
        return ge::GRAPH_SUCCESS;
    }

    if (CheckTensorAndBlankValid(context, logProbsShape) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    int64_t timeStep = logProbsShape->GetDim(0);
    int64_t batchSize = logProbsShape->GetDim(1);
    negLossShape->SetDimNum(1);
    negLossShape->SetDim(0, batchSize);

    logAlphaShape->SetDimNum(LOG_ALPHA_LEN);
    auto targetLengthsTensor = context->GetInputTensor(TARGET_LENGTHS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetLengthsTensor);
    if (!Ops::Nn::IsConstTensor(targetLengthsTensor)) {
        logAlphaShape->SetDim(0, -1);
        logAlphaShape->SetDim(STEP_INFO_IDX, -1);
        logAlphaShape->SetDim(LABEL_INFO_IDX, -1);
        return ge::GRAPH_SUCCESS;
    }

    logAlphaShape->SetDim(0, batchSize);
    logAlphaShape->SetDim(STEP_INFO_IDX, timeStep);
    int64_t labelLen = -1;
    int64_t targetLengthsSum = 0;
    if (GetMaxTargetLengths(targetLengthsTensor, batchSize, labelLen, targetLengthsSum) != ge::GRAPH_SUCCESS) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "parameter", "invalid",
                                              "GetMaxTargetLengths failed.");
        return ge::GRAPH_FAILED;
    }
    if (CheckTarget(context, targetLengthsSum) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    int64_t alphaTailSizeAlign = (labelLen * LABEL_COE + 1 + NUM_ALIGN - 1) / NUM_ALIGN * NUM_ALIGN;
    logAlphaShape->SetDim(LABEL_INFO_IDX, labelLen < 0 ? -1 : alphaTailSizeAlign);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4CTCLossV3(gert::InferDataTypeContext* context)
{
    auto inputDtype = context->GetInputDataType(LOG_PROBS_IDX);
    context->SetOutputDataType(NEG_LOG_LIKELIHOOD_IDX, inputDtype);
    context->SetOutputDataType(LOG_ALPHA_IDX, inputDtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CTCLossV3)
    .InferShape(InferShape4CTCLossV3)
    .InferDataType(InferDataType4CTCLossV3)
    .InputsDataDependency({INPUT_LENGTHS_IDX, TARGET_LENGTHS_IDX});
} // namespace ops
