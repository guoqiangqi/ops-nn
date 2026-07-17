/**
 * FusedMulApplyKerasMomentum GE IR 原型（图模式主生产路径）
 * 复用现有 REG_OP(FusedMulApplyKerasMomentum)（nn_training_ops.h）声明。
 * 6 输入 / 2 输出（in-place）/ use_locking / use_nesterov 属性。
 */
#ifndef OPS_FUSED_MUL_APPLY_KERAS_MOMENTUM_PROTO_H_
#define OPS_FUSED_MUL_APPLY_KERAS_MOMENTUM_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Keras-style Momentum SGD fused with a gradient Mul.
 *   grad      = x1 * x2
 *   accum'    = accum * momentum - grad * lr
 *   var'      = var + accum'                              (standard)
 *             = var + accum' * momentum - grad * lr       (Nesterov)
 * var / accum are updated in place.
 *
 * @li var: state weight tensor (float16/float32).
 * @li accum: momentum accumulator, same shape/dtype as var.
 * @li lr: learning rate scalar ([1]).
 * @li x1: gradient tensor, same shape/dtype as var.
 * @li momentum: momentum scalar ([1]).
 * @li x2: gradient scaling scalar ([1]).
 */
REG_OP(FusedMulApplyKerasMomentum)
    .INPUT(var, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(accum, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(lr, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(x1, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(momentum, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(x2, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(var, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(accum, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(use_locking, Bool, false)
    .ATTR(use_nesterov, Bool, false)
    .OP_END_FACTORY_REG(FusedMulApplyKerasMomentum)
}  // namespace ge

#endif  // OPS_FUSED_MUL_APPLY_KERAS_MOMENTUM_PROTO_H_
