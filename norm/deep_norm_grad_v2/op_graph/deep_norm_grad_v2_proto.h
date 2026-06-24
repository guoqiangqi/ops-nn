/* deep_norm_grad_v2 IR 原型（Phase 6 developer 填实）。REG_OP 算子名须 == DeepNormGradV2。
 *
 * 6 输入 / 4 输出 / 1 属性，名字与 OpDef 锁定一致：
 *   INPUT  dy, x, gx, gamma（主路 {fp32,fp16,bf16}）、mean, rstd（恒 fp32）
 *   OUTPUT dx, dgx（{fp32,fp16,bf16}）、dbeta, dgamma（恒 fp32）
 *   ATTR   alpha（Float，REQUIRED）
 */
#ifndef OPS_OP_PROTO_DeepNormGradV2_H_
#define OPS_OP_PROTO_DeepNormGradV2_H_
#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief DeepNorm 反向（融合 broadcast + reduce 复合）。
 * @par Inputs:
 *  @li dy:    grad，shape = x.shape，dtype ∈ {float32, float16, bfloat16}。
 *  @li x:     正向输入，shape = (P..., M...)，dtype 同 dy。
 *  @li gx:    正向输入，shape = x.shape，dtype 同 dy。
 *  @li gamma: shape = x 后几维 (M...)，dtype 同 dy，沿非 norm 维广播。
 *  @li mean:  shape = x 前几维 (P...)，dtype = float32，沿 norm 维广播。
 *  @li rstd:  shape = x 前几维 (P...)，dtype = float32，沿 norm 维广播。
 * @par Outputs:
 *  @li dx:     = alpha*dgx，shape = x.shape，dtype 同 x。
 *  @li dgx:    shape = x.shape，dtype 同 x。
 *  @li dbeta:  = sum_P(dy)，shape = gamma.shape，dtype = float32。
 *  @li dgamma: = sum_P(dy*rstd*tmptwo)，shape = gamma.shape，dtype = float32。
 * @par Attributes:
 *  alpha: Float，DeepNorm 残差缩放系数。
 */
REG_OP(DeepNormGradV2)
    .INPUT(dy, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(gx, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(gamma, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(mean, TensorType({DT_FLOAT}))
    .INPUT(rstd, TensorType({DT_FLOAT}))
    .OUTPUT(dx, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(dgx, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(dbeta, TensorType({DT_FLOAT}))
    .OUTPUT(dgamma, TensorType({DT_FLOAT}))
    .REQUIRED_ATTR(alpha, Float)
    .OP_END_FACTORY_REG(DeepNormGradV2)

} // namespace ge
#endif // OPS_OP_PROTO_DeepNormGradV2_H_
