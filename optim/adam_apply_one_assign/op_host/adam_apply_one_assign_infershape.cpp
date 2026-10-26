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
 * \file adam_apply_one_assign_infershape.cpp
 * \brief
 */
#include <vector>
#include "infershape_broadcast_util.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShapeForAdam(gert::InferShapeContext* context)
{
    OP_LOGI(context->GetNodeName(), "ADAM_RTS2_ASSIGN_SHAPE_R1 begin");
    std::vector<const gert::Shape*> inputs(10);
    for (size_t i = 0; i < inputs.size(); ++i) {
        inputs[i] = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, inputs[i]);
    }
    // Validate the common broadcast and inplace states before touching outputs:
    // an output Shape can refer to metadata that the caller also uses as input.
    gert::Shape broadcastShape;
    OP_CHECK_IF(!Ops::Base::BroadcastShape(inputs, &broadcastShape),
                OP_LOGE(context->GetNodeName(), "AdamApplyOneAssign inputs cannot broadcast"),
                return ge::GRAPH_FAILED);
    for (size_t state = 1; state <= 3; ++state) {
        OP_CHECK_IF(*inputs[state] != broadcastShape,
                    OP_LOGE(context->GetNodeName(), "AdamApplyOneAssign state[%zu] shape must match broadcast", state),
                    return ge::GRAPH_FAILED);
    }
    gert::Shape* outputs[3];
    for (size_t i = 0; i < 3; ++i) {
        outputs[i] = context->GetOutputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, outputs[i]);
    }
    for (size_t i = 0; i < 3; ++i) {
        *outputs[i] = broadcastShape;
        OP_LOGI(context->GetNodeName(), "ADAM_RTS2_ASSIGN_SHAPE_R1 output[%zu] shape: %s.", i,
                Ops::Base::ToString(*outputs[i]).c_str());
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForAdam(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(1));
    context->SetOutputDataType(1, context->GetInputDataType(2));
    context->SetOutputDataType(2, context->GetInputDataType(3));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdamApplyOneAssign).InferShape(InferShapeForAdam).InferDataType(InferDataTypeForAdam);
} // namespace ops
