#include "register/op_def_registry.h"
#include "graph/operator.h"
namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(EyeDecoupledAttention).InferShape(InferShape);
} // namespace ge
