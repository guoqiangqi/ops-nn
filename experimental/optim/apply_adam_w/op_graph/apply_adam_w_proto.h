/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_adam_w_proto.h
 * \brief REG_OP declaration for ApplyAdamW
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_APPLY_ADAM_W_H_
#define OPS_BUILT_IN_OP_PROTO_INC_APPLY_ADAM_W_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Updates "var", "m", "v" according to the AdamW scheme.
 *
 *   gt = -grad (if maximize) else grad
 *   m_out  = m * beta1 + (1 - beta1) * gt
 *   v_out  = v * beta2 + (1 - beta2) * gt * gt
 *   var_t  = var * (1 - lr * weight_decay)
 *   if amsgrad:
 *     v_eff = max(max_grad_norm, v_out)
 *   else:
 *     v_eff = v_out
 *   denom  = sqrt(v_eff / (1 - beta2_power * beta2)) + epsilon
 *   var_out = var_t - (lr / (1 - beta1_power * beta1)) * (m_out / denom)
 *
 * @par Inputs:
 * @li var:          A mutable tensor. Supports float16, bfloat16, float32.
 * @li m:            First moment vector. Same type as "var".
 * @li v:            Second moment vector. Same type as "var". Shape=[1].
 * @li beta1_power:  beta1 ** step. Same type as "var". Shape=[1].
 * @li beta2_power:  beta2 ** step. Same type as "var". Shape=[1].
 * @li lr:           Learning rate scalar. Same type as "var". Shape=[1].
 * @li weight_decay: Weight decay scalar. Same type as "var". Shape=[1].
 * @li beta1:        Momentum coefficient. Same type as "var". Shape=[1].
 * @li beta2:        Velocity coefficient. Same type as "var". Shape=[1].
 * @li epsilon:      Small constant for numerical stability. Same type as "var". Shape=[1].
 * @li grad:         Gradient tensor. Same type as "var".
 * @li max_grad_norm: (Optional) Used when amsgrad=True. Same shape and type as "var".
 *
 * @par Attributes:
 * @li amsgrad:  Optional bool (default False). Whether to use AMSGrad variant.
 * @li maximize: Optional bool (default False). Whether to maximize the objective.
 *
 * @par Outputs:
 * @li var: Updated var tensor. Same type as input "var".
 * @li m:   Updated first moment tensor. Same type as input "var".
 * @li v:   Updated second moment tensor. Same type as input "var".
 *
 * @par Third-party framework compatibility
 * Compatible with PyTorch optimizer torch.optim.AdamW.
 */
REG_OP(ApplyAdamW)
    .INPUT(var,          TensorType::NumberType())
    .INPUT(m,            TensorType::NumberType())
    .INPUT(v,            TensorType::NumberType())
    .INPUT(beta1_power,  TensorType::NumberType())
    .INPUT(beta2_power,  TensorType::NumberType())
    .INPUT(lr,           TensorType::NumberType())
    .INPUT(weight_decay, TensorType::NumberType())
    .INPUT(beta1,        TensorType::NumberType())
    .INPUT(beta2,        TensorType::NumberType())
    .INPUT(epsilon,      TensorType::NumberType())
    .INPUT(grad,         TensorType::NumberType())
    .OPTIONAL_INPUT(max_grad_norm, TensorType::NumberType())
    .OUTPUT(var,         TensorType::NumberType())
    .OUTPUT(m,           TensorType::NumberType())
    .OUTPUT(v,           TensorType::NumberType())
    .ATTR(amsgrad,  Bool, false)
    .ATTR(maximize, Bool, false)
    .OP_END_FACTORY_REG(ApplyAdamW)

} // namespace ge

#endif // OPS_BUILT_IN_OP_PROTO_INC_APPLY_ADAM_W_H_
