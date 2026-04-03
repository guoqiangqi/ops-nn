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
 *@brief Updates "var" according to the Adam algorithm with gradient clipping and weight decay.
 *  Used for BERT/MBART training scenarios.
 *
 *  computing process (default mode):
 *@code{.c}
 *  if max_grad_norm > 0 and global_grad_norm > 1:
 *      grad = grad / global_grad_norm
 *  m = m * beta1 + grad * (1 - beta1)
 *  v = v * beta2 + grad * grad * (1 - beta2)
 *  update = m / (sqrt(v) + epsilon)
 *  if weight_decay > 0:
 *      update = update + weight_decay * var
 *  var = var - lr * update
 *@endcode
 *
 *@par Inputs:
 *@li var: A mutable Tensor. Support float16/bfloat16/float32.
 *@li m: A mutable Tensor. Datatype and shape are same as var.
 *@li v: A mutable Tensor. Datatype and shape are same as var.
 *@li lr: A scalar of type DT_FLOAT32.
 *@li beta1: A scalar of type DT_FLOAT32.
 *@li beta2: A scalar of type DT_FLOAT32.
 *@li epsilon: A scalar of type DT_FLOAT32.
 *@li grad: A Tensor. Datatype and shape are same as var.
 *@li max_grad_norm: A scalar of type DT_FLOAT32.
 *@li global_grad_norm: A scalar of type DT_FLOAT32.
 *@li weight_decay: A scalar of type DT_FLOAT32.
 *
 *@par Attributes:
 *@li use_locking: An optional bool. Defaults to "False".
 *
 *@par Outputs:
 *@li var: A mutable tensor. Has the same type as input "var".
 *
 *@par Third-party framework compatibility
 *Compatible with the BERT ApplyAdamV2 operator.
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
    .OUTPUT(var, TensorType::NumberType())
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(ApplyAdamV2)
} // namespace ge

#endif // GE_OP_APPLY_ADAM_V2_PROTO_H
