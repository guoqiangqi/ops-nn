/**
 * MaskedScatter InferShape implementation
 * ops-nn framework compatible (CANN 8.5.0)
 *
 * Output shape = input x shape (masked scatter in-place)
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeMaskedScatter(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeMaskedScatter");

    // y has the same shape as x (input at index 0)
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    *yShape = *xShape;
    OP_LOGD(context->GetNodeName(), "End to do InferShapeMaskedScatter");
    return GRAPH_SUCCESS;
}

} // namespace ops

IMPL_OP_INFERSHAPE(MaskedScatter).InferShape(ops::InferShapeMaskedScatter);
