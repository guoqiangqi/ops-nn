/*!
 * \file softshrink_grad_infershape.cpp
 * \brief SoftshrinkGrad shape / dtype 推导。element-wise：输出 shape 与 dtype 均与
 *        gradients 一致。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static constexpr size_t INPUT_GRAD_IDX = 0;
static constexpr size_t OUTPUT_Y_IDX = 0;

static ge::graphStatus InferShapeSoftshrinkGrad(gert::InferShapeContext* context)
{
    const gert::Shape* gradShape = context->GetInputShape(INPUT_GRAD_IDX);
    if (gradShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outputShape = context->GetOutputShape(OUTPUT_Y_IDX);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *gradShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeSoftshrinkGrad(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(OUTPUT_Y_IDX, context->GetInputDataType(INPUT_GRAD_IDX));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(SoftShrinkGrad).InferShape(InferShapeSoftshrinkGrad).InferDataType(InferDataTypeSoftshrinkGrad);

} // namespace ops
