/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef GE_OP_APPLY_ADAM_V2_PROTO_H
#define GE_OP_APPLY_ADAM_V2_PROTO_H

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {
/**
 *@brief Updates "var" according to the AdamV2 algorithm with gradient clipping and weight decay.
 *@code{.c}
 *  // Gradient clipping (adam mode only)
 *  if (max_grad_norm > 0 && global_grad_norm > 1):
 *      g' = grad / global_grad_norm
 *  else:
 *      g' = grad
 *
 *  // First and second moment updates
 *  m_t = beta1 * m + (1 - beta1) * g'
 *  v_t = beta2 * v + (1 - beta2) * g' * g'
 *
 *  // Variable update (adam mode)
 *  if (weight_decay > 0):
 *      var = var - lr * (m_t / (sqrt(v_t) + epsilon) + weight_decay * var)
 *  else:
 *      var = var - lr * m_t / (sqrt(v_t) + epsilon)
 *
 *  // Variable update (mbart_adam mode)
 *  // No gradient clipping: g' = grad
 *  // Uses step_size instead of lr, weight_decay is scaled by lr
 *  if (weight_decay > 0):
 *      var = var - (m_t / (sqrt(v_t) + epsilon)) * step_size - weight_decay * lr * var
 *  else:
 *      var = var - (m_t / (sqrt(v_t) + epsilon)) * step_size
 *@endcode
 *
 *@attention Constraints:
 *  *The input tensors (var, m, v, grad) must have the same shape.*
 *  *Scalar inputs (lr, beta1, beta2, epsilon, max_grad_norm, global_grad_norm, weight_decay) must be (1,) or scalar.*
 *  *Tensor inputs support FLOAT16, BFLOAT16, FLOAT32.*
 *  *Scalar inputs must be FLOAT32.*
 *
 *@par Inputs:
 *@li var: A mutable Tensor. Must be of dtype float16, bfloat16 or float32.
 *    Should be from a Variable().
 *@li m: A mutable Tensor of the same type and shape as "var".
 *    Should be from a Variable().
 *@li v: A mutable Tensor of the same type and shape as "var".
 *    Should be from a Variable().
 *@li lr: A scalar of dtype DT_FLOAT32. Specifying the learning rate.
 *@li beta1: A scalar of dtype DT_FLOAT32. Specifying beta1 (e.g. 0.9).
 *@li beta2: A scalar of dtype DT_FLOAT32. Specifying beta2 (e.g. 0.999).
 *@li epsilon: A scalar of dtype DT_FLOAT32. Specifying epsilon (e.g. 1e-8).
 *@li grad: A Tensor of the same type and shape as "var", for the gradient.
 *@li max_grad_norm: A scalar of dtype DT_FLOAT32. Gradient clipping threshold.
 *@li global_grad_norm: A scalar of dtype DT_FLOAT32. Global gradient norm.
 *@li weight_decay: A scalar of dtype DT_FLOAT32. Weight decay coefficient.
 *@li step_size: An optional scalar of dtype DT_FLOAT32. Step size for mbart_adam mode.
 *
 *@par Attributes:
 *@li adam_mode: An optional string. Defaults to "adam".
 *    If "mbart_adam", uses step_size instead of lr for the update and applies weight_decay as weight_decay*lr*var.
 *
 *@par Outputs:
 *@li var: A mutable tensor. Has the same shape and type as input "var".
 *
 *@par Third-party framework compatibility
 *Compatible with the BERT/MBART ApplyAdamV2 operator.
 */
REG_OP(ApplyAdamV2)
    .INPUT(var, TensorType::NumberType())
    .INPUT(m, TensorType::NumberType())
    .INPUT(v, TensorType::NumberType())
    .INPUT(lr, TensorType::NumberType())
    .INPUT(beta1, TensorType::NumberType())
    .INPUT(beta2, TensorType::NumberType())
    .INPUT(epsilon, TensorType::NumberType())
    .INPUT(grad, TensorType::NumberType())
    .INPUT(max_grad_norm, TensorType::NumberType())
    .INPUT(global_grad_norm, TensorType::NumberType())
    .INPUT(weight_decay, TensorType::NumberType())
    .OPTIONAL_INPUT(step_size, TensorType::NumberType())
    .OUTPUT(var, TensorType::NumberType())
    .ATTR(adam_mode, String, "adam")
    .OP_END_FACTORY_REG(ApplyAdamV2)
} // namespace ge

#endif // GE_OP_APPLY_ADAM_V2_PROTO_H
