//
// Created by s00937318 on 2026/1/26.
//
#include "runtime_util.h"
#include "graph/types.h"
#include "graph/utils/type_utils.h"

using namespace ge;
namespace ops {
static ge::graphStatus InferShapeForData(gert::InferShapeContext* & context)
{
    const auto x_shape = context.GetInputShape(0);
    auto y_shape = context.GetOutputShape(0);
    *y_shape = *x_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(Data)
    .InferShape(InferShapeForData);
}//namespace ops