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
 * \file apply_adam_proto.h
 * \brief ApplyAdam operator prototype definition
 */

#ifndef OPS_NN_OPTIM_APPLY_ADAM_PROTO_H
#define OPS_NN_OPTIM_APPLY_ADAM_PROTO_H

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
/**
*@brief Updates "var" according to the Adam algorithm.
*  lr = learning_rate * (sqrt(1 - beta2_power)) / (1 - beta1_power)
*  m = m + (1 - beta1) * (grad - m)
*  v = v + (1 - beta2) * (grad * grad - v)
*  if use_nesterov == True:
*      var = var - lr * (m * beta1 + (1 - beta1) * grad) / (epsilon + sqrt(v))
*  else:
*      var = var - lr * m / (epsilon + sqrt(v))
*
*@par Inputs:
*@li var: A mutable tensor of ND. Must be one of the following types: float16, bfloat16, float32.
*    Specifying parameters to be updated.
*    Should be from a Variable().
*@li m: A mutable tensor of ND. Must be of the same shape and dtype as "var".
*    Specifying the first moment estimate (mean of gradients).
*    Should be from a Variable().
*@li v: A mutable tensor of ND. Must be of the same shape and dtype as "var".
*    Specifying the second moment estimate (variance of gradients).
*    Should be from a Variable().
*@li beta1_power: A scalar. Must be of the same type as "var".
*    beta1^t, the power of beta1.
*@li beta2_power: A scalar. Must be of the same type as "var".
*    beta2^t, the power of beta2.
*@li lr: A scalar. Must be of the same type as "var". Specifying the learning rate.
*@li beta1: A scalar. Must be of the same type as "var". Specifying the exponential decay rate for the 1st moment estimates.
*@li beta2: A scalar. Must be of the same type as "var". Specifying the exponential decay rate for the 2nd moment estimates.
*@li epsilon: A scalar. Must be of the same type as "var". A small constant for numerical stability.
*@li grad: A tensor of ND. Must be of the same shape and type as "var". Specifying the gradient.
*
*@par Attributes:
*@li use_locking: An optional bool. Defaults to "False".
*    If "True", updating of the "var", "m", and "v" tensors will be protected
*    by a lock; otherwise the behavior is undefined, but may exhibit less contention.
*@li use_nesterov: An optional bool. Defaults to "False".
*    If "True", uses the Nesterov update.
*
*@par Outputs:
* var: A mutable tensor. Has the same shape, dtype and format as input "var".
*
*@par Constraints:
*@li The input tensors (var, m, v, grad) must have the same shape and dtype.
*@li The scalar inputs (beta1_power, beta2_power, lr, beta1, beta2, epsilon) must have shape 1 or be scalar.
*@li All inputs and outputs must have the same dtype, supporting float16, bfloat16, float32.
*
*@par Third-party framework compatibility
*Compatible with the TensorFlow operator ApplyAdam.
*
*/
REG_OP(ApplyAdam)
    .INPUT(var, TensorType::NumberType())
    .INPUT(m, TensorType::NumberType())
    .INPUT(v, TensorType::NumberType())
    .INPUT(beta1_power, TensorType::NumberType())
    .INPUT(beta2_power, TensorType::NumberType())
    .INPUT(lr, TensorType::NumberType())
    .INPUT(beta1, TensorType::NumberType())
    .INPUT(beta2, TensorType::NumberType())
    .INPUT(epsilon, TensorType::NumberType())
    .INPUT(grad, TensorType::NumberType())
    .OUTPUT(var, TensorType::NumberType())
    .ATTR(use_locking, Bool, false)
    .ATTR(use_nesterov, Bool, false)
    .OP_END_FACTORY_REG(ApplyAdam)

} // namespace ge

#endif // OPS_NN_OPTIM_APPLY_ADAM_PROTO_H