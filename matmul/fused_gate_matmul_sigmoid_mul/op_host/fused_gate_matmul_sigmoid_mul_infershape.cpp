/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fused_gate_matmul_sigmoid_mul_shape.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"
#include "log/log.h"

namespace ops {
namespace {
constexpr const char* OP_NAME = "FusedGateMatmulSigmoidMul";

ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* x = context->GetInputShape(0);
    const auto* weight = context->GetInputShape(1);
    const auto* attention = context->GetInputShape(2);
    auto* y = context->GetOutputShape(0);
    if (x == nullptr || weight == nullptr || attention == nullptr || y == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const bool xKnown = !Ops::Base::IsUnknownRank(*x);
    const bool weightKnown = !Ops::Base::IsUnknownRank(*weight);
    const bool attentionKnown = !Ops::Base::IsUnknownRank(*attention);
    if ((xKnown && x->GetDimNum() != 2) || (weightKnown && weight->GetDimNum() != 2) ||
        (attentionKnown && attention->GetDimNum() != 3)) {
        OP_LOGE(OP_NAME, "Expected x [M,K], weight [N,K], and attention [M,N,D].");
        return ge::GRAPH_FAILED;
    }

    using FGM::CanMatch;
    const int64_t m = xKnown ? x->GetDim(0) : -1;
    const int64_t n = weightKnown ? weight->GetDim(0) : -1;
    const int64_t k = xKnown ? x->GetDim(1) : -1;
    const int64_t weightK = weightKnown ? weight->GetDim(1) : -1;
    const int64_t attentionM = attentionKnown ? attention->GetDim(0) : -1;
    const int64_t attentionN = attentionKnown ? attention->GetDim(1) : -1;
    const int64_t d = attentionKnown ? attention->GetDim(2) : -1;
    if (!CanMatch(m, attentionM) || !CanMatch(n, attentionN) || !CanMatch(k, weightK)) {
        OP_LOGE(OP_NAME, "Input dimensions M, N, and K must match.");
        return ge::GRAPH_FAILED;
    }
    y->SetDimNum(3);
    y->SetDim(0, m == -1 ? attentionM : m);
    y->SetDim(1, n == -1 ? attentionN : n);
    y->SetDim(2, d);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, ge::DT_BF16);
    return ge::GRAPH_SUCCESS;
}
} // namespace

IMPL_OP_INFERSHAPE(FusedGateMatmulSigmoidMul).InferShape(InferShape).InferDataType(InferDataType);
} // namespace ops
