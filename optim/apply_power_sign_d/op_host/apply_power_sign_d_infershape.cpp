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
 * \file apply_power_sign_infershape.cpp
 * \brief ApplyPowerSign shape inference implementation
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ApplyPowerSignD(gert::InferShapeContext* context)
{
    const gert::Shape* varShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varShape);

    const gert::Shape* mShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mShape);

    gert::Shape* varOutShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, varOutShape);

    gert::Shape* mOutShape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, mOutShape);

    *varOutShape = *varShape;
    *mOutShape = *mShape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyPowerSignD).InferShape(InferShape4ApplyPowerSignD);

} // namespace ops
