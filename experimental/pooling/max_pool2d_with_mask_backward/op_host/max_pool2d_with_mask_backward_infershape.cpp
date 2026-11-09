/**
 * Copyright (c) 2026 linfengxu.
 * Licensed under CANN Open Software License Agreement Version 2.0.
 * See LICENSE in the repository root for terms and disclaimers.
 */
#include "register/op_impl_registry.h"
namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const auto* shape = context->GetInputShape(1);
    auto* out = context->GetOutputShape(0);
    if (!shape || !out) return ge::GRAPH_FAILED;
    *out = *shape;
    return ge::GRAPH_SUCCESS;
}
static ge::graphStatus InferType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(MaxPool2dWithMaskBackward).InferShape(InferShape).InferDataType(InferType);
}
