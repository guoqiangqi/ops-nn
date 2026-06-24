/* deep_norm_grad_v2 形状/类型推导（Phase 6 developer 填实）。
 *
 * 混合输出模型（资源域硬约束 framework_infershape K1·HIGH · 逐输出各自判定）：
 *   ① dx  = x.shape    （保形主输出，不折叠 / 不套 keepdim 消减）
 *   ② dgx = x.shape    （保形）
 *   ③ dbeta  = gamma.shape （消减输出：非 norm 维 P 归约掉，保 gamma 形 = x 后几维）
 *   ④ dgamma = gamma.shape （消减）
 *   不为 dvar/dmean 声明 GM 输出（中间量驻 UB，非算子输出）。
 *   与 dag_order broadcast-first 一致：保形输出来自第三段广播回算、消减输出来自第二段 REDUCE-B。
 *
 * dtype（InferDataType）：
 *   dx/dgx 同 x（= Input(1)，与 dy 同档）；dbeta/dgamma 恒 fp32（与 OpDef 一致）。
 *
 * 输入序：0=dy 1=x 2=gx 3=gamma 4=mean 5=rstd；输出序：0=dx 1=dgx 2=dbeta 3=dgamma。
 */
#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/infer_datatype_context.h"
#include "op_common/log/log.h"

using namespace ge;

namespace ops {

// 输入/输出下标（与 OpDef 顺序锁定）。
static constexpr size_t kInDy    = 0;
static constexpr size_t kInX     = 1;
static constexpr size_t kInGamma = 3;
static constexpr size_t kOutDx     = 0;
static constexpr size_t kOutDgx    = 1;
static constexpr size_t kOutDbeta  = 2;
static constexpr size_t kOutDgamma = 3;

static ge::graphStatus InferShape4DeepNormGradV2(gert::InferShapeContext* context)
{
    // 保形主输出：dx / dgx = x.shape。
    const gert::Shape* xShape = context->GetInputShape(kInX);
    OP_CHECK_NULL_WITH_CONTEXT(context, xShape);
    gert::Shape* dxShape = context->GetOutputShape(kOutDx);
    OP_CHECK_NULL_WITH_CONTEXT(context, dxShape);
    gert::Shape* dgxShape = context->GetOutputShape(kOutDgx);
    OP_CHECK_NULL_WITH_CONTEXT(context, dgxShape);
    *dxShape  = *xShape;
    *dgxShape = *xShape;

    // 消减输出：dbeta / dgamma = gamma.shape（非 norm 维归约掉，保 gamma 形）。
    const gert::Shape* gammaShape = context->GetInputShape(kInGamma);
    OP_CHECK_NULL_WITH_CONTEXT(context, gammaShape);
    gert::Shape* dbetaShape = context->GetOutputShape(kOutDbeta);
    OP_CHECK_NULL_WITH_CONTEXT(context, dbetaShape);
    gert::Shape* dgammaShape = context->GetOutputShape(kOutDgamma);
    OP_CHECK_NULL_WITH_CONTEXT(context, dgammaShape);
    *dbetaShape  = *gammaShape;
    *dgammaShape = *gammaShape;

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataType4DeepNormGradV2(gert::InferDataTypeContext* context)
{
    // dx/dgx 同 x（取 Input(1) dtype，与主路 dy 同档）。
    ge::DataType xDtype = context->GetInputDataType(kInX);
    context->SetOutputDataType(kOutDx,  xDtype);
    context->SetOutputDataType(kOutDgx, xDtype);
    // dbeta/dgamma 恒 fp32（与 OpDef 输出 dtype 一致）。
    context->SetOutputDataType(kOutDbeta,  ge::DT_FLOAT);
    context->SetOutputDataType(kOutDgamma, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(DeepNormGradV2)
    .InferShape(InferShape4DeepNormGradV2)
    .InferDataType(InferDataType4DeepNormGradV2);

} // namespace ops
