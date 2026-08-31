/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_online_max_sum_infershape.cpp
 * \brief InferShape and InferDataType for FusedLinearOnlineMaxSum
 */
#include <string>

#include "common/op_host/matmul_common_infershape.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "runtime/infer_datatype_context.h"

namespace {
constexpr uint32_t INPUT_INDEX = 0;
constexpr uint32_t WEIGHT_INDEX = 1;
constexpr uint32_t TARGET_INDEX = 2;

constexpr uint32_t LOGITS_MAX_LOCAL_INDEX = 0;
constexpr uint32_t SUM_EXP_LOGITS_LOCAL_INDEX = 1;
constexpr uint32_t PREDICTED_LOGITS_LOCAL_INDEX = 2;
constexpr uint32_t TARGET_MASK_INDEX = 3;
constexpr uint32_t MASKED_TARGET_INDEX = 4;
constexpr uint32_t VOCAB_PARALLEL_LOGITS_OUT_INDEX = 5;

constexpr int64_t UNKNOWN_DIM = -1;
constexpr int64_t UNKNOWN_DIM_NUM = -2;
constexpr int64_t BITMASK_PACK_FACTOR = 8;
constexpr size_t EXPECTED_INPUT_DIM_NUM = 2;
constexpr size_t EXPECTED_TARGET_DIM_NUM = 1;
constexpr const char* OP_NAME = "FusedLinearOnlineMaxSum";

const char* GetValidOpNameForInferShape(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return OP_NAME;
    }
    const char* nodeName = context->GetNodeName();
    if (nodeName != nullptr && nodeName[0] != '\0') {
        return nodeName;
    }
    return OP_NAME;
}

const char* GetValidOpNameForInferDataType(gert::InferDataTypeContext* context)
{
    if (context == nullptr) {
        return OP_NAME;
    }
    const char* nodeName = context->GetNodeName();
    if (nodeName != nullptr && nodeName[0] != '\0') {
        return nodeName;
    }
    return OP_NAME;
}

static ge::graphStatus InferShapeForFusedLinearOnlineMaxSum(gert::InferShapeContext* context)
{
    OP_LOGI(context, "Begin to do InferShapeForFusedLinearOnlineMaxSum");

    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const char* opName = GetValidOpNameForInferShape(context);

    auto shape_input = context->GetInputShape(INPUT_INDEX);
    auto shape_weight = context->GetInputShape(WEIGHT_INDEX);
    auto shape_target = context->GetInputShape(TARGET_INDEX);

    OP_CHECK_NULL_WITH_CONTEXT(context, shape_input);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape_weight);
    OP_CHECK_NULL_WITH_CONTEXT(context, shape_target);

    bool any_unknown_rank = Ops::NN::CheckIsUnknownDimNum(*shape_input) ||
                             Ops::NN::CheckIsUnknownDimNum(*shape_weight) ||
                             Ops::NN::CheckIsUnknownDimNum(*shape_target);

    auto out_shape_logits_max = context->GetOutputShape(LOGITS_MAX_LOCAL_INDEX);
    auto out_shape_sum_exp = context->GetOutputShape(SUM_EXP_LOGITS_LOCAL_INDEX);
    auto out_shape_predicted = context->GetOutputShape(PREDICTED_LOGITS_LOCAL_INDEX);
    auto out_shape_target_mask = context->GetOutputShape(TARGET_MASK_INDEX);
    auto out_shape_masked_target = context->GetOutputShape(MASKED_TARGET_INDEX);
    auto out_shape_vocab_logits = context->GetOutputShape(VOCAB_PARALLEL_LOGITS_OUT_INDEX);

    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape_logits_max);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape_sum_exp);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape_predicted);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape_target_mask);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape_masked_target);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape_vocab_logits);

    if (any_unknown_rank) {
        out_shape_logits_max->SetDimNum(1);
        out_shape_logits_max->SetDim(0, UNKNOWN_DIM_NUM);
        out_shape_sum_exp->SetDimNum(1);
        out_shape_sum_exp->SetDim(0, UNKNOWN_DIM_NUM);
        out_shape_predicted->SetDimNum(1);
        out_shape_predicted->SetDim(0, UNKNOWN_DIM_NUM);
        out_shape_target_mask->SetDimNum(1);
        out_shape_target_mask->SetDim(0, UNKNOWN_DIM_NUM);
        out_shape_masked_target->SetDimNum(1);
        out_shape_masked_target->SetDim(0, UNKNOWN_DIM_NUM);
        out_shape_vocab_logits->SetDimNum(1);
        out_shape_vocab_logits->SetDim(0, UNKNOWN_DIM_NUM);
        OP_LOGD(opName, "Unknown Rank: all outputs=[-2]");
        return ge::GRAPH_SUCCESS;
    }

    auto dim_input = shape_input->GetDimNum();
    auto dim_weight = shape_weight->GetDimNum();
    auto dim_target = shape_target->GetDimNum();

    if (dim_input != EXPECTED_INPUT_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName, "input", Ops::NN::FormatString("%zuD", dim_input).c_str(),
            "the shape dims of input must be 2D");
        return ge::GRAPH_FAILED;
    }

    if (dim_weight != EXPECTED_INPUT_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName, "weight", Ops::NN::FormatString("%zuD", dim_weight).c_str(),
            "the shape dims of weight must be 2D");
        return ge::GRAPH_FAILED;
    }

    if (dim_target != EXPECTED_TARGET_DIM_NUM) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName, "target", Ops::NN::FormatString("%zuD", dim_target).c_str(),
            "the shape dims of target must be 1D");
        return ge::GRAPH_FAILED;
    }

    OP_LOGD(opName, "input_shape: %s, weight_shape: %s, target_shape: %s",
            Ops::Base::ToString(*shape_input).c_str(), Ops::Base::ToString(*shape_weight).c_str(),
            Ops::Base::ToString(*shape_target).c_str());

    // input: (M, K), weight: (N, K), matmul computes input @ weight.T -> (M, N)
    int64_t M = shape_input->GetDim(0);
    int64_t K = shape_input->GetDim(1);
    int64_t N = shape_weight->GetDim(0);
    int64_t K_weight = shape_weight->GetDim(1);
    int64_t M_target = shape_target->GetDim(0);

    if (K != UNKNOWN_DIM && K_weight != UNKNOWN_DIM && K != K_weight) {
        OP_LOGE(opName, "K dimension mismatch: input.K=%ld, weight.K=%ld", K, K_weight);
        return ge::GRAPH_FAILED;
    }

    if (M != UNKNOWN_DIM && M_target != UNKNOWN_DIM && M != M_target) {
        OP_LOGE(opName, "M dimension mismatch: input.M=%ld, target.M=%ld", M, M_target);
        return ge::GRAPH_FAILED;
    }

    // logits_max_local: (M,)
    out_shape_logits_max->SetDimNum(1);
    out_shape_logits_max->SetDim(0, M);

    // sum_exp_logits_local: (M,)
    out_shape_sum_exp->SetDimNum(1);
    out_shape_sum_exp->SetDim(0, M);

    // predicted_logits_local: (M,)
    out_shape_predicted->SetDimNum(1);
    out_shape_predicted->SetDim(0, M);

    // target_mask: (ceil(M / 8),), M 个 target 的 bitmask，每 8 个 pack 成 1 byte
    int64_t mask_dim = UNKNOWN_DIM;
    if (M != UNKNOWN_DIM && M != UNKNOWN_DIM_NUM) {
        mask_dim = (M + BITMASK_PACK_FACTOR - 1) / BITMASK_PACK_FACTOR;
    }
    out_shape_target_mask->SetDimNum(1);
    out_shape_target_mask->SetDim(0, mask_dim);

    // masked_target: (M,)
    out_shape_masked_target->SetDimNum(1);
    out_shape_masked_target->SetDim(0, M);

    // vocab_parallel_logits_out: (M, N)
    out_shape_vocab_logits->SetDimNum(2);
    out_shape_vocab_logits->SetDim(0, M);
    out_shape_vocab_logits->SetDim(1, N);

    OP_LOGD(opName, "output shapes: logits_max_local=[%ld], sum_exp_logits_local=[%ld], "
                    "predicted_logits_local=[%ld], target_mask=[%ld], masked_target=[%ld], "
                    "vocab_parallel_logits_out=[%ld, %ld]",
            M, M, M, mask_dim, M, M, N);

    OP_LOGI(context, "End InferShapeForFusedLinearOnlineMaxSum");
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForFusedLinearOnlineMaxSum(gert::InferDataTypeContext* context)
{
    OP_LOGD(context, "Begin to do InferDataTypeForFusedLinearOnlineMaxSum");

    OP_CHECK_NULL_WITH_CONTEXT(context, context);
    const char* opName = GetValidOpNameForInferDataType(context);

    // logits_max_local, sum_exp_logits_local, predicted_logits_local: float32
    context->SetOutputDataType(LOGITS_MAX_LOCAL_INDEX, ge::DT_FLOAT);
    context->SetOutputDataType(SUM_EXP_LOGITS_LOCAL_INDEX, ge::DT_FLOAT);
    context->SetOutputDataType(PREDICTED_LOGITS_LOCAL_INDEX, ge::DT_FLOAT);

    // target_mask: uint8
    context->SetOutputDataType(TARGET_MASK_INDEX, ge::DT_UINT8);

    // masked_target: same dtype as target (index 2)
    ge::DataType target_dtype = context->GetInputDataType(TARGET_INDEX);
    if (target_dtype == ge::DT_UNDEFINED) {
        OP_LOGE(opName, "Failed to get target dtype for masked_target");
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(MASKED_TARGET_INDEX, target_dtype);

    // vocab_parallel_logits_out: same dtype as input (index 0)
    ge::DataType input_dtype = context->GetInputDataType(INPUT_INDEX);
    if (input_dtype == ge::DT_UNDEFINED) {
        OP_LOGE(opName, "Failed to get input dtype for vocab_parallel_logits_out");
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(VOCAB_PARALLEL_LOGITS_OUT_INDEX, input_dtype);

    OP_LOGD(context, "End InferDataTypeForFusedLinearOnlineMaxSum");
    return ge::GRAPH_SUCCESS;
}
} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(FusedLinearOnlineMaxSum)
    .InferShape(InferShapeForFusedLinearOnlineMaxSum)
    .InferDataType(InferDataTypeForFusedLinearOnlineMaxSum);
}
