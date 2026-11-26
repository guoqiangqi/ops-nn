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
 * \file confusion_softmax_grad_infershape.cpp
 * \brief
 */

#include "infershape_broadcast_util.h"
#include "register/op_impl_registry.h"
#include "log/log.h"
#include <string>

using namespace ge;
namespace ops {
static constexpr size_t MAX_DIM_NUM = 8;

static ge::graphStatus InferShape4ConfusionSoftmaxGrad(gert::InferShapeContext* context)
{
    OP_LOGI("Begin InferShape4ConfusionSoftmaxGrad");
    // Public contract: rank must be <= 8.
    const gert::Shape* gradShape = context->GetInputShape(0);
    OP_CHECK_IF(gradShape != nullptr && gradShape->GetDimNum() > MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    ((context) != nullptr && (context)->GetNodeName() != nullptr ? (context)->GetNodeName() :
                                                                                   "confusion_softmax_grad"),
                    "grad", (std::to_string(gradShape->GetDimNum()) + "D").c_str(),
                    "the dim num of grad must be less than or equal to 8"),
                return ge::GRAPH_FAILED);
    const gert::Shape* xShape = context->GetInputShape(1);
    OP_CHECK_IF(xShape != nullptr && xShape->GetDimNum() > MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    ((context) != nullptr && (context)->GetNodeName() != nullptr ? (context)->GetNodeName() :
                                                                                   "confusion_softmax_grad"),
                    "x", (std::to_string(xShape->GetDimNum()) + "D").c_str(),
                    "the dim num of x must be less than or equal to 8"),
                return ge::GRAPH_FAILED);
    return Ops::Base::InferShape4Broadcast(context);
}

IMPL_OP_INFERSHAPE(ConfusionSoftmaxGrad).InferShape(InferShape4ConfusionSoftmaxGrad);
} // namespace ops
