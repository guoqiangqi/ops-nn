/*
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * Shape and dtype inference for MuonBmmScaleAdd.
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"

namespace ops {

static ge::graphStatus InferShapeForMuonBmmScaleAdd(gert::InferShapeContext* context)
{
    const gert::Shape* x1 = context->GetInputShape(0);
    const gert::Shape* x2 = context->GetInputShape(1);
    const gert::Shape* bias = context->GetInputShape(2);
    gert::Shape* y = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x1);
    OP_CHECK_NULL_WITH_CONTEXT(context, x2);
    OP_CHECK_NULL_WITH_CONTEXT(context, bias);
    OP_CHECK_NULL_WITH_CONTEXT(context, y);
    OP_CHECK_IF(x1->GetDimNum() != 3 || x2->GetDimNum() != 3 || bias->GetDimNum() != 3,
                OP_LOGE(context->GetNodeName(), "The dimensions of x1, x2 and bias must all be 3D."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1->GetDim(0) <= 0 || x1->GetDim(1) <= 0 || x1->GetDim(2) <= 0 || x2->GetDim(0) <= 0 ||
                    x2->GetDim(1) <= 0 || x2->GetDim(2) <= 0 || bias->GetDim(0) <= 0 || bias->GetDim(1) <= 0 ||
                    bias->GetDim(2) <= 0,
                OP_LOGE(context->GetNodeName(), "All x1, x2 and bias dimensions must be positive."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1->GetDim(0) != x2->GetDim(0),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "x1, x2",
                    (Ops::Base::ToString(*x1) + ", " + Ops::Base::ToString(*x2)).c_str(),
                    "The batch dimensions of x1 and x2 must be equal"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(x1->GetDim(2) != x2->GetDim(1),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "x1, x2",
                    (Ops::Base::ToString(*x1) + ", " + Ops::Base::ToString(*x2)).c_str(),
                    "The K dimension of x1 must equal the K dimension of x2"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(bias->GetDim(0) != x1->GetDim(0) || bias->GetDim(1) != x1->GetDim(1) ||
                    bias->GetDim(2) != x2->GetDim(2),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context->GetNodeName(), "x1, x2, bias",
                    (Ops::Base::ToString(*x1) + ", " + Ops::Base::ToString(*x2) + ", " +
                     Ops::Base::ToString(*bias))
                        .c_str(),
                    "The shape of bias must be [batch, m, n]"),
                return ge::GRAPH_FAILED);
    *y = *bias;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForMuonBmmScaleAdd(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MuonBmmScaleAdd)
    .InferShape(InferShapeForMuonBmmScaleAdd)
    .InferDataType(InferDataTypeForMuonBmmScaleAdd);

} // namespace ops
