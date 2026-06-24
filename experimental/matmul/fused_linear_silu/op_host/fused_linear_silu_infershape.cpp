/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 */

#include "register/op_impl_registry.h"

namespace {

ge::graphStatus InferShapeForFusedLinearSilu(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(0);
    const gert::Shape *weightShape = context->GetInputShape(1);
    gert::Shape *yShape = context->GetOutputShape(0);
    if (xShape == nullptr || weightShape == nullptr || yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    if (xShape->GetDimNum() != 2 || weightShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }

    yShape->SetDimNum(2);
    yShape->SetDim(0, xShape->GetDim(0));
    yShape->SetDim(1, weightShape->GetDim(0));
    return ge::GRAPH_SUCCESS;
}

} // namespace

IMPL_OP_INFERSHAPE(FusedLinearSilu).InferShape(InferShapeForFusedLinearSilu);
