/*!
 * \file block_lstm_infershape.cpp
 * \brief InferShape for BlockLstm.
 */
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"

namespace ge {

static ge::graphStatus InferShape4BlockLstm(gert::InferShapeContext* context)
{
    const gert::Shape* x = context->GetInputShape(1);
    const gert::Shape* csPrev = context->GetInputShape(2);
    if (x == nullptr || csPrev == nullptr || x->GetDimNum() != 3 || csPrev->GetDimNum() != 2) {
        return GRAPH_FAILED;
    }
    for (size_t k = 0; k < 7; ++k) {
        gert::Shape* out = context->GetOutputShape(k);
        if (out == nullptr) {
            return GRAPH_FAILED;
        }
        out->SetDimNum(3);
        out->SetDim(0, x->GetDim(0));
        out->SetDim(1, x->GetDim(1));
        out->SetDim(2, csPrev->GetDim(1));
    }
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4BlockLstm(gert::InferDataTypeContext* context)
{
    const auto dt = context->GetInputDataType(1);
    for (size_t k = 0; k < 7; ++k) {
        context->SetOutputDataType(k, dt);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(BlockLstm).InferShape(InferShape4BlockLstm).InferDataType(InferDataType4BlockLstm);

}   // namespace ge
