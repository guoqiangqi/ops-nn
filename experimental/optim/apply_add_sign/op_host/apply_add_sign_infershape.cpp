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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file apply_add_sign_infershape.cpp
 * \brief ApplyAddSign shape inference implementation
 *
 * Inputs: var(0), m(1), lr(2), sign_decay(3), alpha(4), beta(5), grad(6)
 * For inplace operation: output shapes = input var shape.
 * Both var_out and m_out have the same shape as var.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ApplyAddSign(gert::InferShapeContext* context)
{
    // Input 0 is var
    const gert::Shape* varShape = context->GetInputShape(0);
    if (varShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // Output 0: var_out (same shape as var)
    gert::Shape* varOutShape = context->GetOutputShape(0);
    if (varOutShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *varOutShape = *varShape;

    // Output 1: m_out (same shape as var)
    gert::Shape* mOutShape = context->GetOutputShape(1);
    if (mOutShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *mOutShape = *varShape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ApplyAddSign).InferShape(InferShape4ApplyAddSign);

} // namespace ops
