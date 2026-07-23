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
 * \file apply_adam_with_amsgrad_infershape.cpp
 * \brief ApplyAdamWithAmsgrad shape inference
 *
 * Inputs:  var(0), m(1), v(2), vhat(3), beta1_power(4), beta2_power(5),
 *          lr(6), beta1(7), beta2(8), epsilon(9), grad(10)
 * Outputs: var(0) -- single output, takes shape of input var(0).
 *          m/v/vhat are updated in place on their input memory (no output ports).
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ApplyAdamWithAmsgrad(gert::InferShapeContext* context)
{
    // Input(0) = var; single output shape == var shape
    const gert::Shape* inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *inputShape;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4ApplyAdamWithAmsgrad(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyAdamWithAmsgrad)
    .InferShape(InferShape4ApplyAdamWithAmsgrad)
    .InferDataType(InferDataType4ApplyAdamWithAmsgrad);

} // namespace ops
