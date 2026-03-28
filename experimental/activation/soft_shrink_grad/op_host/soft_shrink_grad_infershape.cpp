/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2025-2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Chen Zhanxi <@yourealize>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4SoftShrinkGrad(gert::InferShapeContext* context)
{
    OP_LOGI(context, "SoftShrinkGrad InferShape start");
    
    const gert::Shape* input_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape, OP_LOGI(context, "Get input shape failed"); return ge::GRAPH_FAILED);
    OP_LOGI(context, "Get input shape success, shape size: %ld", input_shape->GetShapeSize());
    
    gert::Shape* output_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, output_shape, OP_LOGI(context, "Get output shape failed"); return ge::GRAPH_FAILED);
    OP_LOGI(context, "Get output shape success");
    
    *output_shape = *input_shape;
    OP_LOGI(context, "Set output shape success, output shape size: %ld", output_shape->GetShapeSize());
    
    OP_LOGI(context, "SoftShrinkGrad InferShape success");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SoftShrinkGrad).InferShape(InferShape4SoftShrinkGrad);

} // namespace ops
