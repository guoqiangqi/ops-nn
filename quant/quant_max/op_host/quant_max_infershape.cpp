/**
 * @file quant_max_infershape.cpp
 * @brief QuantMax shape inference
 *
 * Output y: same shape as input x
 * Output amax: shape [1]
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4QuantMax(gert::InferShapeContext* context)
{
    // Output y shape = input x shape
    const gert::Shape* inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* outputYShape = context->GetOutputShape(0);
    if (outputYShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputYShape = *inputShape;

    // Output amax shape = [1]
    gert::Shape* outputAmaxShape = context->GetOutputShape(1);
    if (outputAmaxShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    outputAmaxShape->SetDimNum(1);
    outputAmaxShape->SetDim(0, 1);

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(QuantMax).InferShape(InferShape4QuantMax);

} // namespace ops
