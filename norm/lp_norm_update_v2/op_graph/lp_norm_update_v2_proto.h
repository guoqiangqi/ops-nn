/*!
 * \file lp_norm_update_v2_proto.h
 * \brief LpNormUpdateV2 GE IR 算子注册
 *
 * 1 输入 (x: FP16/FP32/BF16), 2 属性 (p, epsilon), 1 输出 (y: 同 x dtype)
 */
#ifndef OPS_OP_PROTO_INC_LpNormUpdateV2_H_
#define OPS_OP_PROTO_INC_LpNormUpdateV2_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 *@brief Lp norm update stage: y = max(f_p(x), epsilon_eff)
 *       where f_p depends on p (identity/sqrt/pow)
 *@par Inputs:
 * One input, including:
 * @li x: A ND Tensor. Must be one of: float16, float, bfloat16.
 *
 *@par Outputs:
 * y: A ND Tensor. Same dtype and shape as x.
 *
 *@par Attributes:
 * @li p: Float, default 2.0. Norm order.
 * @li epsilon: Float, default 1e-12. Numerical stability constant.
 */
REG_OP(LpNormUpdateV2)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(p, Float, 2.0)
    .ATTR(epsilon, Float, 1e-12)
    .OP_END_FACTORY_REG(LpNormUpdateV2)

} // namespace ge

#endif // OPS_OP_PROTO_INC_LpNormUpdateV2_H_
