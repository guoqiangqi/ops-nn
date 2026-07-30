/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * ApplyAdamV2 shape inference
 * Output shapes: var_out.shape = var.shape, m_out.shape = m.shape, v_out.shape = v.shape
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ApplyAdamV2(gert::InferShapeContext* context)
{
    // var_out.shape = var.shape (input 0)
    const gert::Shape* var_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, var_shape);

    // m_out.shape = m.shape (input 1)
    const gert::Shape* m_shape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, m_shape);

    // v_out.shape = v.shape (input 2)
    const gert::Shape* v_shape = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, v_shape);

    // Set output shapes
    gert::Shape* var_out_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, var_out_shape);
    *var_out_shape = *var_shape;

    gert::Shape* m_out_shape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, m_out_shape);
    *m_out_shape = *m_shape;

    gert::Shape* v_out_shape = context->GetOutputShape(2);
    OP_CHECK_NULL_WITH_CONTEXT(context, v_out_shape);
    *v_out_shape = *v_shape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyAdamV2).InferShape(InferShape4ApplyAdamV2);

} // namespace ops
