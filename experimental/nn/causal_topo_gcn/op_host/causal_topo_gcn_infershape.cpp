#include "register/op_def_registry.h"
#include "graph/operator.h"
namespace ge {
static graphStatus InferShape(gert::InferShapeContext *context) {
    // 【TODO: 需要你修改】默认输出 Shape 与输入 x 相同，若有变动请修改逻辑
    const gert::Shape *x_shape = context->GetInputShape(0);
    gert::Shape *y_shape = context->GetOutputShape(0);
    *y_shape = *x_shape;
    return GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(CausalTopoGCN).InferShape(InferShape);
} // namespace ge
