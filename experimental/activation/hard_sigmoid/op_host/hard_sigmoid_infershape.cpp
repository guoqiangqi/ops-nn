/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

 /**
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 

/*!
 * \file hard_sigmoid_infershape.cpp
 * \brief HardSigmoid 算子 infershape 实现
 */
#include "register/op_def_registry.h"

namespace ops {

static ge::graphStatus InferShapeAndTypeHardSigmoid(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);
    gert::Shape* y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;

    const auto* x_desc = context->GetInputDesc(0);
    auto* y_desc = context->GetOutputDesc(0);
    y_desc->SetDataType(x_desc->GetDataType());
    y_desc->SetFormat(x_desc->GetFormat());
    y_desc->SetShape(*y_shape);

    return ge::GRAPH_SUCCESS;
}

IMPL_INFERSHAPE_FUNC(HardSigmoid, InferShapeAndTypeHardSigmoid);

} // namespace ops
