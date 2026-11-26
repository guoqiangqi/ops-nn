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
 * \file softmax_grad_infershape.cpp
 * \brief
 */

#include "infershape_broadcast_util.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include <string>

using namespace ge;
namespace ops {
static constexpr size_t MAX_DIM_NUM = 8;

static ge::graphStatus InferShape4SoftmaxGrad(gert::InferShapeContext* context)
{
    OP_LOGI("Begin InferShape4SoftmaxGrad");
    // Public contract: rank must be <= 8.
    const gert::Shape* softmaxShape = context->GetInputShape(0);
    OP_CHECK_IF(
        softmaxShape != nullptr && softmaxShape->GetDimNum() > MAX_DIM_NUM,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            ((context) != nullptr && (context)->GetNodeName() != nullptr ? (context)->GetNodeName() : "softmax_grad"),
            "softmax", (std::to_string(softmaxShape->GetDimNum()) + "D").c_str(),
            "the dim num of softmax must be less than or equal to 8"),
        return ge::GRAPH_FAILED);
    const gert::Shape* gradSoftmaxShape = context->GetInputShape(1);
    OP_CHECK_IF(
        gradSoftmaxShape != nullptr && gradSoftmaxShape->GetDimNum() > MAX_DIM_NUM,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            ((context) != nullptr && (context)->GetNodeName() != nullptr ? (context)->GetNodeName() : "softmax_grad"),
            "grad_softmax", (std::to_string(gradSoftmaxShape->GetDimNum()) + "D").c_str(),
            "the dim num of grad_softmax must be less than or equal to 8"),
        return ge::GRAPH_FAILED);
    return Ops::Base::InferShape4Broadcast(context);
}

IMPL_OP_INFERSHAPE(SoftmaxGrad).InferShape(InferShape4SoftmaxGrad);
} // namespace ops
