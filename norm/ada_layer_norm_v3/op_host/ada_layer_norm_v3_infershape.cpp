/* ada_layer_norm_v3_infershape.cpp — InferShape + InferDataType（Phase 6 developer）
 *
 * 复合算子 ada_layer_norm_v3（AdaLayerNormV3）｜ class=broadcast+reduce（reduce-first）｜ arch35。
 *
 * ⚠ 资源域硬约束 framework_infershape（K1 · HIGH · 唯一定稿）：
 *   主输出 **shape-preserving**，out 仅 1 个：out.shape = x.shape = [B,S,H]
 *   （norm 族 identity 主输出，逐轴保留、不折叠回填、不消减归约轴）。
 *   mean/var/rstd 仅 [B,S,1] 中间统计量，全程驻 UB 不外漏为算子输出（本算子 InferShape 仅推 1 个 output：out）。
 *   **不得**对 H 轴套 keepdim 折叠成 [B,S,1] 或消减 rank。与 dag_order=reduce-first 一致
 *   （归约只产不外漏的中间量，最终广播回 [B,S,H] 落主输出）。
 *
 * InferDataType：out.dtype = x.dtype（dtype 一致性约束，REQUIREMENTS §dtype；不一致由框架 161002 拦）。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

// InferShape：out.shape = x.shape（K1 shape-preserving，逐轴等于输入，rank 2~8 保形）。
static ge::graphStatus InferShape4AdaLayerNormV3(gert::InferShapeContext* context)
{
    // 输入 0 = x（主输入，唯一决定 out 形态）。
    const gert::Shape* x_shape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);

    gert::Shape* out_shape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, out_shape);

    // out.shape = x.shape（shape-preserving；不折叠 H 轴、不消减 rank）。
    *out_shape = *x_shape;

    return ge::GRAPH_SUCCESS;
}

// InferDataType：out.dtype = x.dtype。
static ge::graphStatus InferDataType4AdaLayerNormV3(gert::InferDataTypeContext* context)
{
    const ge::DataType x_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, x_dtype);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdaLayerNormV3)
    .InferShape(InferShape4AdaLayerNormV3)
    .InferDataType(InferDataType4AdaLayerNormV3);

} // namespace ops
