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
 *@brief Updates "var" according to the Adam algorithm V2.
 *  lr_effective = lr * sqrt(1 - beta2^t) / (1 - beta1^t)
 *  m_t = m + (1 - beta1) * (grad - m)
 *  v_t = v + (1 - beta2) * (grad^2 - v)
 *  var_new = var - lr_effective * m_t / (epsilon + sqrt(v_t))
 *
 *  Gradient clipping (when max_grad_norm and global_grad_norm are provided):
 *  clip_coeff = min(1, max_grad_norm / (global_grad_norm + epsilon))
 *  grad = grad * clip_coeff
 *
 *  Weight decay (when weight_decay is provided):
 *  grad = grad + weight_decay * var
 *
 *@attention Constraints:
 *  *The input tensors var, m, v, grad must have the same shape.*
 *  *Scalar inputs (beta1, beta2, lr, epsilon, etc.) must be scalar or shape (1,).*
 *
 *@par Inputs:
 *@li var: A mutable Tensor of type float16, float32, or bfloat16.
 *     Should be from a Variable().
 *@li m: A mutable Tensor of the same type as "var".
 *     Should be from a Variable(). First moment estimate.
 *@li v: A mutable Tensor of the same type as "var".
 *     Should be from a Variable(). Second moment estimate.
 *@li beta1: A scalar of type DT_FLOAT32. Exponential decay rate for the first moment estimates.
 *@li beta2: A scalar of type DT_FLOAT32. Exponential decay rate for the second moment estimates.
 *@li lr: A scalar of type DT_FLOAT32. Learning rate.
 *@li epsilon: A scalar of type DT_FLOAT32. Small constant for numerical stability.
 *@li grad: A Tensor of the same type as "var", for the gradient.
 *@li max_grad_norm: An optional scalar of type DT_FLOAT32. Maximum gradient norm for clipping.
 *@li global_grad_norm: An optional scalar of type DT_FLOAT32. Global gradient norm for clipping.
 *@li weight_decay: An optional scalar of type DT_FLOAT32. Weight decay coefficient.
 *@li step_size: An optional scalar of type DT_FLOAT32. Step size for mbart_adam mode.
 *
 *@par Attributes:
 *@li adam_mode: An optional string. Defaults to "".
 *     If "mbart_adam", uses mbart_adam mode with step_size input.
 *
 *@par Outputs:
 *@li var: A mutable tensor. Has the same type as input "var". Updated variable.
 *@li m: A mutable tensor. Has the same type as input "m". Updated first moment.
 *@li v: A mutable tensor. Has the same type as input "v". Updated second moment.
 *
 *@par Third-party framework compatibility
 *Compatible with the TensorFlow operator ApplyAdamV2.
 */
REG_OP(ApplyAdamV2)
    .INPUT(var, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(m, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(v, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(beta1, TensorType(DT_FLOAT))
    .INPUT(beta2, TensorType(DT_FLOAT))
    .INPUT(lr, TensorType(DT_FLOAT))
    .INPUT(epsilon, TensorType(DT_FLOAT))
    .INPUT(grad, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(max_grad_norm, TensorType(DT_FLOAT))
    .OPTIONAL_INPUT(global_grad_norm, TensorType(DT_FLOAT))
    .OPTIONAL_INPUT(weight_decay, TensorType(DT_FLOAT))
    .OPTIONAL_INPUT(step_size, TensorType(DT_FLOAT))
    .OUTPUT(var, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(m, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(v, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(adam_mode, String, "")
    .OP_END_FACTORY_REG(ApplyAdamV2)
} // namespace ge

#endif // GE_OP_APPLY_ADAM_V2_PROTO_H
