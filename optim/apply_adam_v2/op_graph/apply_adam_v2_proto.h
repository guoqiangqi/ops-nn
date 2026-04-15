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
 *@brief Updates "var" according to the Adam V2 algorithm.
 *  Supports gradient clipping, weight decay, and mbart_adam mode.
 *
 *  [gradient clipping if max_grad_norm and global_grad_norm provided]
 *  [weight decay if weight_decay provided: grad = grad + weight_decay * var]
 *  m = m + (1 - beta1) * (grad - m)
 *  v = v + (1 - beta2) * (grad * grad - v)
 *  if adam_mode == "mbart_adam":
 *      var = var - step_size * m / (epsilon + sqrt(v))
 *  else:
 *      var = var - lr * m / (epsilon + sqrt(v))
 *
 *@attention Constraints:
 *  *The input tensors var, m, v, grad must have the same shape and dtype.*
 *  *Scalar parameters (beta1, beta2, lr, epsilon) must be float32.*
 *
 *@par Inputs:
 *@li var: A mutable Tensor of type BFLOAT16, FLOAT16 or FLOAT. Should be from a Variable().
 *@li m: A mutable Tensor of the same type as "var". Should be from a Variable().
 *@li v: A mutable Tensor of the same type as "var". Should be from a Variable().
 *@li beta1: A scalar of type DT_FLOAT32.
 *@li beta2: A scalar of type DT_FLOAT32.
 *@li lr: learning_rate. A scalar of type DT_FLOAT32.
 *@li epsilon: A scalar of type DT_FLOAT32.
 *@li grad: A Tensor of the same type as "var", for the gradient.
 *@li max_grad_norm: An optional scalar of type DT_FLOAT32 for max gradient norm (gradient clipping).
 *@li global_grad_norm: An optional scalar of type DT_FLOAT32 for global gradient norm (gradient clipping).
 *@li weight_decay: An optional scalar of type DT_FLOAT32 for weight decay coefficient.
 *@li step_size: An optional scalar of type DT_FLOAT32 for step size (mbart_adam mode).
 *
 *@par Attributes:
 *@li adam_mode: An optional string. Defaults to "".
 *     If "mbart_adam", uses step_size instead of lr_effective for var update.
 *
 *@par Outputs:
 *@li var: A mutable tensor. Has the same type as input "var".
 *@li m: A mutable tensor. Has the same type as input "m".
 *@li v: A mutable tensor. Has the same type as input "v".
 */
REG_OP(ApplyAdamV2)
    .INPUT(var, TensorType::NumberType())
    .INPUT(m, TensorType::NumberType())
    .INPUT(v, TensorType::NumberType())
    .INPUT(beta1, TensorType({DT_FLOAT}))
    .INPUT(beta2, TensorType({DT_FLOAT}))
    .INPUT(lr, TensorType({DT_FLOAT}))
    .INPUT(epsilon, TensorType({DT_FLOAT}))
    .INPUT(grad, TensorType::NumberType())
    .OPTIONAL_INPUT(max_grad_norm, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(global_grad_norm, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(weight_decay, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(step_size, TensorType({DT_FLOAT}))
    .OUTPUT(var, TensorType::NumberType())
    .OUTPUT(m, TensorType::NumberType())
    .OUTPUT(v, TensorType::NumberType())
    .ATTR(adam_mode, String, "")
    .OP_END_FACTORY_REG(ApplyAdamV2)
} // namespace ge

#endif // GE_OP_APPLY_ADAM_V2_PROTO_H
