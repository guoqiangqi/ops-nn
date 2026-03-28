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
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 

#include "register/op_def_registry.h"

namespace ops {

static ge::graphStatus InferShapeAndTypeSoftMarginLossGrad(gert::InferShapeContext* context)
{
    const gert::Shape* predict_shape = context->GetInputShape(1);
    gert::Shape* grad_input_shape = context->GetOutputShape(0);
    *grad_input_shape = *predict_shape;

    const auto* predict_desc = context->GetInputDesc(1);
    auto* grad_input_desc = context->GetOutputDesc(0);
    grad_input_desc->SetDataType(predict_desc->GetDataType());
    grad_input_desc->SetFormat(predict_desc->GetFormat());
    grad_input_desc->SetShape(*grad_input_shape);

    return ge::GRAPH_SUCCESS;
}

IMPL_INFERSHAPE_FUNC(SoftMarginLossGrad, InferShapeAndTypeSoftMarginLossGrad);

} // namespace ops
