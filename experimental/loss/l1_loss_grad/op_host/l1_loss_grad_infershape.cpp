#include "register/op_impl_registry.h"

namespace ops {
static ge::graphStatus InferShape(gert::InferShapeContext* context)
{
    const gert::Shape* predictShape = context->GetInputShape(1); // predict is index 1
    gert::Shape* yShape = context->GetOutputShape(0);
    *yShape = *predictShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(L1LossGrad).InferShape(InferShape);
}