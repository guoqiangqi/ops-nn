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
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeConfusionMulGrad(gert::InferShapeContext* context)
{
    const gert::Shape* input0Shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, input0Shape);

    gert::Shape* output0Shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, output0Shape);
    *output0Shape = *input0Shape;

    gert::Shape* output1Shape = context->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, output1Shape);
    output1Shape->SetDimNum(1);
    output1Shape->SetDim(0, 1);

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeConfusionMulGrad(gert::InferDataTypeContext* context)
{
    const auto inputDataType = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDataType);
    context->SetOutputDataType(1, inputDataType);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConfusionMulGrad)
    .InferShape(InferShapeConfusionMulGrad)
    .InferDataType(InferDataTypeConfusionMulGrad);
} // namespace ops
