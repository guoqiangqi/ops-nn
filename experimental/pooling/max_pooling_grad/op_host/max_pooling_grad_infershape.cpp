/**
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 *
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 *
 * Authors (accounts):
 * - Zhou Jianhua <@LePenseur>
 * - Su Tonghua <@sutonghua>
 *
 * This program is free software: you can redistribute it and/or modify it.
 * Licensed under the CANN Open Software License Agreement Version 2.0 (the "License").
 * You may not use this file except in compliance with the License.
 * See the LICENSE file at the root of the repository for the full text of the License.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTIES OF ANY KIND, EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file max_pooling_grad_infershape.cpp
 * \brief
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4MaxPoolingGrad(gert::InferShapeContext* context)
{
    // dy / x / y / dx 形状相同 (非重叠窗口场景)
    const gert::Shape* dyShape = context->GetInputShape(0);
    if (dyShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* dxShape = context->GetOutputShape(0);
    if (dxShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *dxShape = *dyShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MaxPoolingGrad)
    .InferShape(InferShape4MaxPoolingGrad)
    .InferOutDataTypeSameWithFirstInput();

}  // namespace ops
