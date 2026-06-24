/* gemma_rms_norm_v2 形状/数据类型推导（Phase 6，framework_infershape K1 · HIGH · 逐输出形态）。
 *
 * 复合算子 class=broadcast+reduce。逐输出独立按各自语义推 shape（K1 HIGH 混合形态）：
 *   - 主输出 y  : shape-preserving 保形 —— y.shape = x.shape（identity，broadcast 视角，禁套 keepdim 消减）。
 *   - 辅助 rstd : 消减型 —— rstd.shape = x_shape[:m]，m = x.dims() − gamma.dims()（rank=D−G，norm 维消失）。
 *   - 两输出 shape 方向与 dag_order=reduce-first 一致：reduce 先产 rstd（消减）、broadcast 后产 y（保形）。
 *   - 空 Tensor（EMPTY_A/EMPTY_R）仅 InferShape 处理：y/rstd 空 shape 透传（norm 维消减后透传）。
 *
 * InferDataType（rstd 恒 fp32）：x/gamma/y dtype 同源随输入；rstd 输出 dtype 恒 DT_FLOAT，与 x dtype 无关。
 *
 * 输入序：0=x, 1=gamma；输出序：0=y, 1=rstd（与 OpDef Input/Output 一致）。
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

// ── InferShape：逐输出形态（y 保形 / rstd 消减），K1 HIGH ──
static ge::graphStatus InferShape4GemmaRmsNormV2(gert::InferShapeContext* context)
{
    const gert::Shape* x_shape = context->GetInputShape(0);      // x
    OP_CHECK_NULL_WITH_CONTEXT(context, x_shape);
    const gert::Shape* gamma_shape = context->GetInputShape(1);  // gamma
    OP_CHECK_NULL_WITH_CONTEXT(context, gamma_shape);

    gert::Shape* y_shape = context->GetOutputShape(0);     // y
    OP_CHECK_NULL_WITH_CONTEXT(context, y_shape);
    gert::Shape* rstd_shape = context->GetOutputShape(1);  // rstd
    OP_CHECK_NULL_WITH_CONTEXT(context, rstd_shape);

    const size_t xDim = x_shape->GetDimNum();
    const size_t gammaDim = gamma_shape->GetDimNum();

    // ── y：shape-preserving 保形（identity，broadcast 视角）。空 shape 自然随 x 透传。──
    *y_shape = *x_shape;

    // ── rstd：消减型 —— rstd.shape = x_shape[:m]，m = x.dims() − gamma.dims()（norm 维消失）。──
    // m = D − G；ASSUMPTION-1 保证 m ≥ 1（gamma 维严格小于 x 维）；防御性夹取避免下溢。
    size_t m = (gammaDim <= xDim) ? (xDim - gammaDim) : 0U;
    rstd_shape->SetDimNum(m);
    for (size_t i = 0; i < m; ++i) {
        rstd_shape->SetDim(i, x_shape->GetDim(i));   // 仅取前缀维 [0,m)；norm 维 [m,D) 消减不外漏
    }

    return ge::GRAPH_SUCCESS;
}

// ── InferDataType：x/gamma/y 同源随输入；rstd 恒 fp32（硬写，禁随 x 浮动）──
static ge::graphStatus InferDataType4GemmaRmsNormV2(gert::InferDataTypeContext* context)
{
    const ge::DataType xDtype = context->GetInputDataType(0);   // x dtype（fp16/bf16/fp32）
    context->SetOutputDataType(0, xDtype);                      // y = x dtype（同源）
    context->SetOutputDataType(1, ge::DT_FLOAT);                // rstd 恒 fp32（消减统计量）
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GemmaRmsNormV2)
    .InferShape(InferShape4GemmaRmsNormV2)
    .InferDataType(InferDataType4GemmaRmsNormV2);

} // namespace ops
