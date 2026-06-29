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
 * \file apply_adagrad_v2d_proto.h
 * \brief ApplyAdagradV2d GEIR 算子注册（REG_OP）
 *
 * GEIR 通路定义（与 def.cpp OpDef 保持一致）：
 * - 输入：var, accum, grad, lr, epsilon（5 输入，lr/epsilon 为标量 Tensor）
 * - 输出：out_var, out_accum
 * - 属性：update_slots(Bool)
 *
 * dtype 声明对齐 CANNDEV 官方 nn_training_ops.h（ApplyAdagradV2）：
 * - 数值输入/输出用 TensorType::NumberType()（图编译期宽泛放行）
 * 实际支持的 dtype 由 def.cpp OpDef 限定（var/accum/grad=FP32/FP16/BF16，lr/epsilon=FP32）。
 */

#ifndef OPS_OP_PROTO_INC_APPLY_ADAGRAD_V2D_H_
#define OPS_OP_PROTO_INC_APPLY_ADAGRAD_V2D_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Updates "var" according to the adagradv2 scheme . \n

*@par Inputs:
*Five inputs, including:
* @li var: A mutable Tensor. Must be one of the following types:
*     TensorType::NumberType(). Should be from a Variable().
* @li accum: A mutable Tensor. Has the same type as "var". Should be from a
*     Variable().
* @li grad: A Tensor of the same type as "var", for the gradient.
* @li lr: A scalar Tensor of the same type as "var". Learning rate.
* @li epsilon: A scalar Tensor of the same type as "var".
*     Numerical stability parameter.

*@par Attributes:
*@li update_slots: An optional bool. Defaults to "True".
*     If "True", accum will be updated; otherwise not.
*@li use_locking: An optional bool. Defaults to "False".
*     If "True", updating of the "var" and "accum" tensors will be
*     protected by a lock; otherwise the behavior is undefined,
*     but may exhibit less contention . \n

*@par Outputs:
* @li out_var: Updated variable. Same type and shape as input var.
* @li out_accum: Updated accumulator. Same type and shape as input accum.

*@par Third-party framework compatibility
*Compatible with the TensorFlow operator ApplyAdagradV2.
*/
REG_OP(ApplyAdagradV2d)
    .INPUT(var, TensorType::NumberType())
    .INPUT(accum, TensorType::NumberType())
    .INPUT(grad, TensorType::NumberType())
    .INPUT(lr, TensorType::NumberType())
    .INPUT(epsilon, TensorType::NumberType())
    .OUTPUT(out_var, TensorType::NumberType())
    .OUTPUT(out_accum, TensorType::NumberType())
    .ATTR(update_slots, Bool, true)
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(ApplyAdagradV2d)

} // namespace ge

#endif // OPS_OP_PROTO_INC_APPLY_ADAGRAD_V2D_H_
