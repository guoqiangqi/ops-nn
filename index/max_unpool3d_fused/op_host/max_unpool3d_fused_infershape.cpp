/*!
 * \file max_unpool3d_fused_infershape.cpp
 * \brief infer out shape = [rows, outLen]
 */
#include "register/op_impl_registry.h"
#include "log/log.h"

using namespace ge;
namespace ops {
static constexpr size_t IN_SELF = 0;
static constexpr size_t OUT_IDX = 0;
static constexpr size_t ATTR_OUTLEN = 0;

static ge::graphStatus InferShapeMaxUnpool3dFused(gert::InferShapeContext* context)
{
    const gert::Shape* selfShape = context->GetInputShape(IN_SELF);
    OP_CHECK_NULL_WITH_CONTEXT(context, selfShape);
    gert::Shape* outShape = context->GetOutputShape(OUT_IDX);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShape);
    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* outLen = attrs->GetAttrPointer<int64_t>(ATTR_OUTLEN);
    OP_CHECK_NULL_WITH_CONTEXT(context, outLen);

    int64_t rows = selfShape->GetDim(0);
    outShape->SetDimNum(2);
    outShape->SetDim(0, rows);
    outShape->SetDim(1, *outLen);
    return GRAPH_SUCCESS;
}
IMPL_OP_INFERSHAPE(MaxUnpool3dFused).InferShape(InferShapeMaxUnpool3dFused);
} // namespace ops
