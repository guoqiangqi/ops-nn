/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Shape and dtype inference for MuonBmmScaleAdd.
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"

namespace ops {

static ge::graphStatus InferShape4MuonBmmScaleAdd(gert::InferShapeContext* context)
{
    const gert::Shape* x1 = context->GetInputShape(0);
    const gert::Shape* x2 = context->GetInputShape(1);
    const gert::Shape* bias = context->GetInputShape(2);
    gert::Shape* y = context->GetOutputShape(0);
    if (x1 == nullptr || x2 == nullptr || bias == nullptr || y == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (x1->GetDimNum() != 3 || x2->GetDimNum() != 3 || bias->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    if (x1->GetDim(0) <= 0 || x1->GetDim(1) <= 0 || x1->GetDim(2) <= 0 || x2->GetDim(0) <= 0 || x2->GetDim(1) <= 0 ||
        x2->GetDim(2) <= 0 || bias->GetDim(0) <= 0 || bias->GetDim(1) <= 0 || bias->GetDim(2) <= 0) {
        return ge::GRAPH_FAILED;
    }
    if (x1->GetDim(0) != x2->GetDim(0) || x1->GetDim(2) != x2->GetDim(1) || bias->GetDim(0) != x1->GetDim(0) ||
        bias->GetDim(1) != x1->GetDim(1) || bias->GetDim(2) != x2->GetDim(2)) {
        return ge::GRAPH_FAILED;
    }
    *y = *bias;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4MuonBmmScaleAdd(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MuonBmmScaleAdd).InferShape(InferShape4MuonBmmScaleAdd).InferDataType(InferDataType4MuonBmmScaleAdd);

} // namespace ops
