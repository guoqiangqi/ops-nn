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
 * \file soft_margin_loss_grad_infershape.cpp
 * \brief
 */
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "infershape_broadcast_util.h"

using namespace ge;
using namespace Ops::Base;

namespace ops {
constexpr size_t INPUT_NUM = 3;

static ge::graphStatus InferShapeSoftMarginLossGrad(gert::InferShapeContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "context is nullptr"), return ge::GRAPH_FAILED);
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeSoftMarginLossGrad");

    OP_CHECK_IF(InferShape4Broadcast(context, INPUT_NUM) != GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "InferShape4Broadcast failed"), return ge::GRAPH_FAILED);

    OP_LOGD(context->GetNodeName(), "End to do InferShapeSoftMarginLossGrad");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SoftMarginLossGrad).InferShape(InferShapeSoftMarginLossGrad);
} // namespace ops
