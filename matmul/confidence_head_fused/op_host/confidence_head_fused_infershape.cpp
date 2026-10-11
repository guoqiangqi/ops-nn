/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "register/op_impl_registry.h"
#include "error_util.h"

namespace ops {
namespace {
constexpr size_t HIDDEN_INDEX = 0;
constexpr size_t WEIGHT_INDEX = 1;
constexpr size_t MARKOV_INDEX = 2;
constexpr size_t TEMPERATURE_INDEX = 3;
constexpr size_t BIAS_INDEX = 4;
constexpr int64_t UNKNOWN_RANK = -2;

bool IsUnknownRank(const gert::Shape& shape) { return shape.GetDimNum() == 1 && shape.GetDim(0) == UNKNOWN_RANK; }

ge::graphStatus InferShapeForConfidenceHeadFused(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("ConfidenceHeadFused", "context is null."), return ge::GRAPH_FAILED);
    auto hidden = context->GetInputShape(HIDDEN_INDEX);
    auto weight = context->GetInputShape(WEIGHT_INDEX);
    auto out = context->GetOutputShape(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context, hidden);
    OPS_CHECK_NULL_WITH_CONTEXT(context, weight);
    OPS_CHECK_NULL_WITH_CONTEXT(context, out);
    if (IsUnknownRank(*hidden)) {
        out->SetDimNum(1);
        out->SetDim(0, UNKNOWN_RANK);
        return ge::GRAPH_SUCCESS;
    }
    size_t rank = hidden->GetDimNum();
    OP_CHECK_IF((rank != 2 && rank != 3) || (!IsUnknownRank(*weight) && weight->GetDimNum() != 1),
                OP_LOGE(context->GetNodeName(), "Expected hidden[N,K1] or hidden[B,N,K1] and weight[K1+K2]."),
                return ge::GRAPH_FAILED);
    int64_t kMarkov = 0;
    auto markov = context->GetOptionalInputShape(MARKOV_INDEX);
    if (markov != nullptr) {
        if (IsUnknownRank(*markov)) {
            kMarkov = -1;
        } else {
            OP_CHECK_IF(markov->GetDimNum() != rank,
                        OP_LOGE(context->GetNodeName(), "hidden and markov_emb ranks must match."),
                        return ge::GRAPH_FAILED);
            for (size_t i = 0; i + 1 < rank; ++i) {
                OP_CHECK_IF(hidden->GetDim(i) >= 0 && markov->GetDim(i) >= 0 && hidden->GetDim(i) != markov->GetDim(i),
                            OP_LOGE(context->GetNodeName(), "hidden and markov_emb leading dimensions differ."),
                            return ge::GRAPH_FAILED);
            }
            kMarkov = markov->GetDim(rank - 1);
        }
    }
    if (!IsUnknownRank(*weight) && hidden->GetDim(rank - 1) >= 0 && kMarkov >= 0 && weight->GetDim(0) >= 0) {
        // Compare by subtraction to avoid overflow when inferring invalid large shapes.
        OP_CHECK_IF(weight->GetDim(0) < kMarkov || weight->GetDim(0) - kMarkov != hidden->GetDim(rank - 1),
                    OP_LOGE(context->GetNodeName(), "weight length must equal K1+K2."), return ge::GRAPH_FAILED);
    }
    auto temperature = context->GetOptionalInputShape(TEMPERATURE_INDEX);
    if (temperature != nullptr && !IsUnknownRank(*temperature)) {
        OP_CHECK_IF(temperature->GetDimNum() != 1 || (temperature->GetDim(0) >= 0 && temperature->GetDim(0) != 1),
                    OP_LOGE(context->GetNodeName(), "temperature must have shape [1]."), return ge::GRAPH_FAILED);
    }
    auto bias = context->GetOptionalInputShape(BIAS_INDEX);
    if (bias != nullptr && !IsUnknownRank(*bias)) {
        OP_CHECK_IF(bias->GetDimNum() != 1, OP_LOGE(context->GetNodeName(), "bias must be one-dimensional."),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            bias->GetDim(0) >= 0 && hidden->GetDim(rank - 2) >= 0 && bias->GetDim(0) != hidden->GetDim(rank - 2),
            OP_LOGE(context->GetNodeName(), "bias length must equal N."), return ge::GRAPH_FAILED);
    }
    out->SetDimNum(rank - 1);
    for (size_t i = 0; i + 1 < rank; ++i) {
        out->SetDim(i, hidden->GetDim(i));
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataTypeForConfidenceHeadFused(gert::InferDataTypeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE("ConfidenceHeadFused", "context is null."), return ge::GRAPH_FAILED);
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(ConfidenceHeadFused)
    .InferShape(InferShapeForConfidenceHeadFused)
    .InferDataType(InferDataTypeForConfidenceHeadFused);
} // namespace ops
