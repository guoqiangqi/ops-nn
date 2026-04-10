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
 *  default/adam_null/adam_optional:
 *      if max_grad_norm > 0 and global_grad_norm > 1:
 *          combined_grad = grad / global_grad_norm
 *      else:
 *          combined_grad = grad
 *      m = m * beta1 + combined_grad * (1 - beta1)
 *      v = v * beta2 + combined_grad * combined_grad * (1 - beta2)
 *      update = m / (sqrt(v) + epsilon)
 *      if weight_decay > 0:
 *          update += weight_decay * var
 *      update_with_lr = lr * update
 *      var -= update_with_lr
 *  mbart_adam:
 *      m = m * beta1 + grad * (1 - beta1)
 *      v = v * beta2 + grad * grad * (1 - beta2)
 *      update = m / (sqrt(v) + epsilon)
 *      update_with_st = update * step_size
 *      if weight_decay > 0:
 *          update_with_st += weight_decay * lr * var
 *      var -= update_with_st
 *
 *@par Inputs:
 *@li var: A mutable Tensor. Support bfloat16/float16/float32.
 *@li m: A mutable Tensor. Same type and shape as "var".
 *@li v: A mutable Tensor. Same type and shape as "var".
 *@li lr: A scalar Tensor of type DT_FLOAT32.
 *@li beta1: A scalar Tensor of type DT_FLOAT32.
 *@li beta2: A scalar Tensor of type DT_FLOAT32.
 *@li epsilon: A scalar Tensor of type DT_FLOAT32.
 *@li grad: A Tensor of the same type and shape as "var".
 *@li max_grad_norm: A scalar Tensor of type DT_FLOAT32.
 *@li global_grad_norm: A scalar Tensor of type DT_FLOAT32.
 *@li weight_decay: A scalar Tensor of type DT_FLOAT32.
 *@li step_size: An optional scalar Tensor of type DT_FLOAT32 (for mbart_adam).
 *
 *@par Attributes:
 *@li adam_mode: An optional string. Defaults to "adam_null".
 *     Supported values: "adam_null", "adam_optional", "mbart_adam".
 *
 *@par Outputs:
 *@li var: A mutable tensor. Same type and shape as input "var".
 *@li m: A mutable tensor. Same type and shape as input "m".
 *@li v: A mutable tensor. Same type and shape as input "v".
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
    .OUTPUT(m, TensorType::NumberType())
    .OUTPUT(v, TensorType::NumberType())
    .ATTR(adam_mode, String, "adam_null")
    .OP_END_FACTORY_REG(ApplyAdamV2)
} // namespace ge

#endif // GE_OP_APPLY_ADAM_V2_PROTO_H
