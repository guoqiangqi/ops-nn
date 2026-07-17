/**
 * FusedMulApplyKerasMomentum InferShape / InferDataType
 * 输出 var/accum 与输入 var/accum/x1 同 shape 同 dtype（in-place）。
 *   out_var.shape   = var.shape (= x1.shape)
 *   out_accum.shape = accum.shape
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;

namespace ops {

static constexpr int IN_VAR = 0;
static constexpr int IN_ACCUM = 1;
static constexpr int OUT_VAR = 0;
static constexpr int OUT_ACCUM = 1;

static ge::graphStatus InferShapeFmakm(gert::InferShapeContext* context)
{
    const gert::Shape* varShape   = context->GetInputShape(IN_VAR);
    const gert::Shape* accumShape = context->GetInputShape(IN_ACCUM);
    gert::Shape* outVar   = context->GetOutputShape(OUT_VAR);
    gert::Shape* outAccum = context->GetOutputShape(OUT_ACCUM);
    if (varShape == nullptr || accumShape == nullptr || outVar == nullptr || outAccum == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outVar   = *varShape;
    *outAccum = *accumShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeFmakm(gert::InferDataTypeContext* context)
{
    ge::DataType varDt = context->GetInputDataType(IN_VAR);
    context->SetOutputDataType(OUT_VAR, varDt);
    context->SetOutputDataType(OUT_ACCUM, context->GetInputDataType(IN_ACCUM));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(FusedMulApplyKerasMomentum)
    .InferShape(InferShapeFmakm)
    .InferDataType(InferDataTypeFmakm);

} // namespace ops
