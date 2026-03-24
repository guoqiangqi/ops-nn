/**
 * \file foreach_div_scalar_infershape.cpp
 * \brief ForeachDivScalar shape inference
 *
 * For TensorList: each output tensor y_i has the same shape as input tensor x_i.
 * With DYNAMIC_INPUT/DYNAMIC_OUTPUT, the framework handles per-tensor shape propagation.
 * Input order: x (IR 0), scalar (IR 1). InferShape uses x at index 0.
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ForeachDivScalar(gert::InferShapeContext* context)
{
    // x is IR index 0 (DYNAMIC)
    const gert::Shape* input_shape = context->GetInputShape(0);
    if (input_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* output_shape = context->GetOutputShape(0);
    if (output_shape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *output_shape = *input_shape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ForeachDivScalar).InferShape(InferShape4ForeachDivScalar);

} // namespace ops
