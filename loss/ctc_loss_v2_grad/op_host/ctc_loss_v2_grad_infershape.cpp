/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file ctc_loss_v2_grad_infershape.cpp
 * \brief
 */

#include "log/log.h"
#include "error_util.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include "op_api/op_util.h"

namespace {
constexpr int64_t INPUT_GRAD_IDX = 0;
constexpr int64_t INPUT_LOG_PROBS_IDX = 1;
constexpr int64_t INPUT_TARGETS_IDX = 2;
constexpr int64_t INPUT_INPUT_LENGTHS_IDX = 3;
constexpr int64_t INPUT_TARGET_LENGTHS_IDX = 4;
constexpr int64_t INPUT_NEG_LOG_LIKELIHOOD_IDX = 5;
constexpr int64_t INPUT_LOG_ALPHA_IDX = 6;
constexpr int64_t EXPECTED_LOG_PROBS_DIM_NUM = 3;
constexpr int64_t EXPECTED_LOG_ALPHA_DIM_NUM = 3;
} // namespace

using namespace ge;
namespace ops {
template <typename T>
static ge::graphStatus GetMaxValueAndSumFromTensor(
    const T* value, const int64_t batch_size, int64_t& max_length, int64_t& target_lengths_sum)
{
    for (int64_t i = 0; i < batch_size; i++) {
        T current_value = value[i];
        max_length = max_length > current_value ? max_length : current_value;
        target_lengths_sum = target_lengths_sum + current_value;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetMaxTargetLengths(
    const gert::Tensor* target_lengths_tensor, const int64_t batch_size, int64_t& max_length, int64_t& target_lengths_sum)
{
    auto status = ge::GRAPH_SUCCESS;
    if (target_lengths_tensor->GetDataType() == ge::DT_INT32) {
        const int32_t* value = target_lengths_tensor->GetData<int32_t>();
        status = GetMaxValueAndSumFromTensor<int32_t>(value, batch_size, max_length, target_lengths_sum);
    } else {
        const int64_t* value = target_lengths_tensor->GetData<int64_t>();
        status = GetMaxValueAndSumFromTensor<int64_t>(value, batch_size, max_length, target_lengths_sum);
    }
    return status;
}

static ge::graphStatus CTCLossV2GradInferShapeFunc(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "CTCLossV2GradInferShape run.");
    auto const log_probs_shape = context->GetInputShape(INPUT_LOG_PROBS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, log_probs_shape);
    auto grad_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, grad_shape);

    if (Ops::Base::IsUnknownRank(*log_probs_shape)) {
        OP_LOGD(context->GetNodeName(), "log_probs shape is UnknownRank, set grad shape to -2");
        Ops::Base::SetUnknownRank(*grad_shape);
        return ge::GRAPH_SUCCESS;
    }

    int64_t log_probs_dim_num = log_probs_shape->GetDimNum();
    if (log_probs_dim_num != EXPECTED_LOG_PROBS_DIM_NUM) {
        OP_LOGE(context->GetNodeName(), "the dim num of log_probs should be 3, but got %ld.", log_probs_dim_num);
        return ge::GRAPH_FAILED;
    }

    int64_t time_step = log_probs_shape->GetDim(0);
    int64_t batch_size = log_probs_shape->GetDim(1);
    int64_t num_classes = log_probs_shape->GetDim(2);

    auto target_lengths_tensor = context->GetInputTensor(INPUT_TARGET_LENGTHS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, target_lengths_tensor);

    if (Ops::Nn::IsConstTensor(target_lengths_tensor)) {
        OP_LOGD(context->GetNodeName(), "target_lengths is ConstTensor, calculate grad shape with static values.");
        int64_t max_target_length = -1;
        int64_t target_lengths_sum = 0;
        if (GetMaxTargetLengths(target_lengths_tensor, batch_size, max_target_length, target_lengths_sum) != ge::GRAPH_SUCCESS) {
            OP_LOGE(context->GetNodeName(), "GetMaxTargetLengths failed.");
            return ge::GRAPH_FAILED;
        }
        
        grad_shape->SetDimNum(EXPECTED_LOG_PROBS_DIM_NUM);
        grad_shape->SetDim(0, time_step);
        grad_shape->SetDim(1, batch_size);
        grad_shape->SetDim(2, num_classes);
    } else {
        OP_LOGD(context->GetNodeName(), "target_lengths is not ConstTensor, set grad shape to dynamic.");
        grad_shape->SetDimNum(EXPECTED_LOG_PROBS_DIM_NUM);
        grad_shape->SetDim(0, time_step);
        grad_shape->SetDim(1, batch_size);
        grad_shape->SetDim(2, num_classes);
    }

    OP_LOGD(context->GetNodeName(), "grad_shape: %s", Shape2String(*grad_shape).c_str());
    return ge::GRAPH_SUCCESS;
}

static graphStatus CTCLossV2GradInferDtypeFunc(gert::InferDataTypeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do CTCLossV2GradInferDtype rt2.0");

    auto grad_dtype = context->GetInputDataType(INPUT_GRAD_IDX);

    context->SetOutputDataType(0, grad_dtype);
    OP_LOGD(context->GetNodeName(), "Datatype of grad is:%s", Ops::Base::ToString(grad_dtype).c_str());
    OP_LOGD(context->GetNodeName(), "End to do CTCLossV2GradInferDtype");

    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(CTCLossV2Grad)
    .InferShape(CTCLossV2GradInferShapeFunc)
    .InferDataType(CTCLossV2GradInferDtypeFunc)
    .InputsDataDependency({INPUT_INPUT_LENGTHS_IDX, INPUT_TARGET_LENGTHS_IDX});
} // namespace ops
