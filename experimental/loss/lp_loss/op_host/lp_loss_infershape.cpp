#include "log/log.h"
#include "register/op_impl_registry.h"

namespace ops {

static ge::graphStatus LpLossInferShape(gert::InferShapeContext* context)
{
    const gert::Shape* xShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);

    gert::Shape* yShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, yShape);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);

    const char* reduction = attrs->GetAttrPointer<char>(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, reduction);

    if (strcmp(reduction, "none") == 0) {
        *yShape = *xShape;
    } else {
        yShape->SetDimNum(0);
    }

    return ge::GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(LpLoss).InferShape(LpLossInferShape);
} // namespace ops