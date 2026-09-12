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
 * \file cla_gate_backward_infershape.cpp
 * \brief ClaGateBackward InferShape: 三路 TND 输入 shape 完全一致，gate logits 为 [T, N]；
 *        两路分支梯度复刻 TND shape，两路 logits 梯度复刻 [T, N] shape。
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

using namespace ge;

namespace ops {
namespace {
constexpr size_t IN_GRAD_MERGED_IDX = 0;
constexpr size_t IN_GLOBAL_ATTN_IDX = 1;
constexpr size_t IN_LOCAL_ATTN_IDX = 2;
constexpr size_t IN_GLOBAL_LOGITS_IDX = 3;
constexpr size_t IN_LOCAL_LOGITS_IDX = 4;
constexpr size_t OUT_GRAD_GLOBAL_ATTN_OUT_IDX = 0;
constexpr size_t OUT_GRAD_LOCAL_ATTN_OUT_IDX = 1;
constexpr size_t OUT_GRAD_GLOBAL_GATE_LOGITS_OUT_IDX = 2;
constexpr size_t OUT_GRAD_LOCAL_GATE_LOGITS_OUT_IDX = 3;
} // namespace

static ge::graphStatus InferShapeClaGateBackward(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeClaGateBackward");

    const gert::Shape* gradShape = context->GetInputShape(IN_GRAD_MERGED_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradShape);
    const gert::Shape* globalAttnShape = context->GetInputShape(IN_GLOBAL_ATTN_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, globalAttnShape);
    const gert::Shape* localAttnShape = context->GetInputShape(IN_LOCAL_ATTN_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, localAttnShape);
    const gert::Shape* globalLogitsShape = context->GetInputShape(IN_GLOBAL_LOGITS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, globalLogitsShape);
    const gert::Shape* localLogitsShape = context->GetInputShape(IN_LOCAL_LOGITS_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, localLogitsShape);

    // 动态 shape（-1/-2）不校验具体维度，直接透传到输出
    if (!Ops::Base::IsUnknownRank(*gradShape) && !Ops::Base::IsUnknownRank(*globalAttnShape) &&
        !Ops::Base::IsUnknownRank(*localAttnShape)) {
        OP_CHECK_IF(*gradShape != *globalAttnShape || *gradShape != *localAttnShape,
                    OP_LOGE(context->GetNodeName(),
                            "grad_merged, global_attn and local_attn must have the same shape, but got %s, %s, %s.",
                            Ops::Base::ToString(*gradShape).c_str(), Ops::Base::ToString(*globalAttnShape).c_str(),
                            Ops::Base::ToString(*localAttnShape).c_str()),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(globalAttnShape->GetDimNum() < 2,
                    OP_LOGE(context->GetNodeName(),
                            "attention outputs must be at least 2D [T, N, D], but global_attn rank is %zu.",
                            globalAttnShape->GetDimNum()),
                    return ge::GRAPH_FAILED);
    }
    if (!Ops::Base::IsUnknownRank(*globalLogitsShape) && !Ops::Base::IsUnknownRank(*localLogitsShape)) {
        OP_CHECK_IF(*globalLogitsShape != *localLogitsShape,
                    OP_LOGE(context->GetNodeName(),
                            "global_gate_logits and local_gate_logits must have the same shape [T, N], but got %s, %s.",
                            Ops::Base::ToString(*globalLogitsShape).c_str(),
                            Ops::Base::ToString(*localLogitsShape).c_str()),
                    return ge::GRAPH_FAILED);
    }

    gert::Shape* gradGlobalAttnOutShape = context->GetOutputShape(OUT_GRAD_GLOBAL_ATTN_OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradGlobalAttnOutShape);
    gert::Shape* gradLocalAttnOutShape = context->GetOutputShape(OUT_GRAD_LOCAL_ATTN_OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradLocalAttnOutShape);
    gert::Shape* gradGlobalGateLogitsOutShape = context->GetOutputShape(OUT_GRAD_GLOBAL_GATE_LOGITS_OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradGlobalGateLogitsOutShape);
    gert::Shape* gradLocalGateLogitsOutShape = context->GetOutputShape(OUT_GRAD_LOCAL_GATE_LOGITS_OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradLocalGateLogitsOutShape);

    *gradGlobalAttnOutShape = *gradShape;
    *gradLocalAttnOutShape = *gradShape;
    *gradGlobalGateLogitsOutShape = *globalLogitsShape;
    *gradLocalGateLogitsOutShape = *globalLogitsShape;

    OP_LOGD(context->GetNodeName(), "End to do InferShapeClaGateBackward");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ClaGateBackward).InferShape(InferShapeClaGateBackward);
} // namespace ops
