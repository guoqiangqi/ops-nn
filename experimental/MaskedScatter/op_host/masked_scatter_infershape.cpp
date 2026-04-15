/**
 * MaskedScatter InferShape implementation
 * CANN 8.5.0 standalone build
 *
 * Output shape = input x shape (in-place scatter on mask positions)
 */
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus InferShapeMaskedScatter(gert::InferShapeContext* context)
{
    // Input 0: x — base tensor
    // Input 1: mask — boolean tensor (same shape as x)
    // Input 2: updates — values to scatter (flat array, mask.TrueCount elements)
    // Output 0: y — same shape as x

    if (context->GetInputNum() < 3 || context->GetOutputNum() < 1) {
        return ge::GRAPH_FAILED;
    }

    // Output y has the same shape as input x
    const ge::TensorDesc* xDesc = context->GetInputDesc(0);
    if (xDesc == nullptr) {
        return ge::GRAPH_FAILED;
    }

    ge::TensorDesc yDesc = *xDesc;
    context->SetOutputDesc(yDesc, 0);

    return ge::GRAPH_SUCCESS;
}

}  // namespace ops

IMPL_OP_INFERSHAPE(MaskedScatter)
    .InferShape(ops::InferShapeMaskedScatter);
