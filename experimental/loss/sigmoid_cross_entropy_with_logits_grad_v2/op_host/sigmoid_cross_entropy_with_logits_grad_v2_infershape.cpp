#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapeSigmoidCrossEntropyWithLogitsGradV2(gert::InferShapeContext* context)
{
    OP_LOGD(context->GetNodeName(), "Begin to do InferShapeSigmoidCrossEntropyWithLogitsGradV2");
    const gert::Shape* x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    gert::Shape* out_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);

    *out_shape = *x_shape;
    OP_LOGD(context->GetNodeName(), "End to do InferShapeSigmoidCrossEntropyWithLogitsGradV2");
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SigmoidCrossEntropyWithLogitsGradV2).InferShape(InferShapeSigmoidCrossEntropyWithLogitsGradV2);

} // namespace ops