//
// Created by s00937318 on 2026/1/26.
//

#include "log/log.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShape4Data(gert::InferShapeContext* context)
{
    const auto x_shape = context->GetInputShape(0);
    auto y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(Data).InferShape(InferShape4Data).InferOutDataTypeSameWithFirstInput();
}//namespace ops