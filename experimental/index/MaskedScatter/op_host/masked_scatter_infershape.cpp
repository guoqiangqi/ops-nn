/**
 * MaskedScatter 算子 InferShape 实现
 *
 * 输出 y 的 shape 和 dtype 与输入 x 完全一致
 */

#include "register/op_def_registry.h"

namespace ops {

static ge::graphStatus InferShapeForMaskedScatter(gert::InferShapeContext* context)
{
    // 获取输入 x 的 shape
    const gert::Shape* xShape = context->GetInputShape(0);
    if (xShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    // 输出 y 的 shape 与 x 完全一致
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *yShape = *xShape;

    return ge::GRAPH_SUCCESS;
}

IMPL_OP(MaskedScatter).InferShape(InferShapeForMaskedScatter);

} // namespace ops
