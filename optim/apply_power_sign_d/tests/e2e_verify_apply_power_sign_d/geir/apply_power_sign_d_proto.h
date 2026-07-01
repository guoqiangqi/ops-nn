/**
 * @file apply_power_sign_d_proto.h
 * @brief GE IR operator prototype - ApplyPowerSignD
 *
 * Matches built-in REG_OP(ApplyPowerSignD) in nn_training_ops.h:768.
 * 7 inputs, 2 inplace outputs (var, m), 1 attr (use_locking).
 */

#ifndef OPS_OP_PROTO_INC_APPLY_POWER_SIGN_D_H_
#define OPS_OP_PROTO_INC_APPLY_POWER_SIGN_D_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

REG_OP(ApplyPowerSignD)
    .INPUT(var, TensorType::NumberType())
    .INPUT(m, TensorType::NumberType())
    .INPUT(lr, TensorType::NumberType())
    .INPUT(logbase, TensorType::NumberType())
    .INPUT(sign_decay, TensorType::NumberType())
    .INPUT(beta, TensorType::NumberType())
    .INPUT(grad, TensorType::NumberType())
    .OUTPUT(var, TensorType::NumberType())
    .OUTPUT(m, TensorType::NumberType())
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(ApplyPowerSignD)

} // namespace ge

#endif // OPS_OP_PROTO_INC_APPLY_POWER_SIGN_D_H_
