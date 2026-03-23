/**
 * \file scatter_elements_with_sorted_infershape.cpp
 * \brief ScatterElementsWithSorted shape inference
 *
 * Output shape = data shape (same shape and dtype)
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShape4ScatterElementsWithSorted(gert::InferShapeContext* context)
{
    // Output shape = data shape (input 0)
    const gert::Shape* dataShape = context->GetInputShape(0);
    if (dataShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    *outputShape = *dataShape;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ScatterElementsWithSorted).InferShape(InferShape4ScatterElementsWithSorted);

} // namespace ops
