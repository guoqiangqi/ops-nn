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
 * \file apply_adam_with_amsgrad_proto.h
 * \brief ApplyAdamWithAmsgrad GE IR REG_OP 定义（对齐 canndev nn_training_ops.h / ops_proto_legacy.h）
 *
 * 输入输出契约（TensorFlow ref 风格优化器）：
 * - 输入 11 个：var/m/v/vhat（state）+ beta1_power/beta2_power/lr/beta1/beta2/epsilon（标量 (1,)）+ grad
 * - 输出 1 个：var（m/v/vhat 通过 inplace 语义随输入 GM 地址更新，无显式输出端口）
 * - 属性 1 个（use_locking，语义占位，默认 false，不参与计算）
 */
#ifndef OPS_OP_PROTO_INC_APPLY_ADAM_WITH_AMSGRAD_H_
#define OPS_OP_PROTO_INC_APPLY_ADAM_WITH_AMSGRAD_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 *@brief Updates '*var' according to the Adam algorithm with AMSGrad.
 *   lr_t := {learning_rate} * sqrt{1 - beta_2^t} / (1 - beta_1^t)
 *   m_t := beta_1 * m_{t-1} + (1 - beta_1) * g
 *   v_t := beta_2 * v_{t-1} + (1 - beta_2) * g * g
 *   vhat_t := max{vhat_{t-1}, v_t}
 *   variable := variable - lr_t * m_t / (sqrt{vhat_t} + epsilon)
 *
 *@par Inputs:
 *Eleven inputs, including:
 *@li var: A mutable tensor. Should be from a Variable().
 *@li m: A mutable tensor. Has the same type as "var". Should be from a Variable().
 *@li v: A mutable tensor. Has the same type as "var". Should be from a Variable().
 *@li vhat: A mutable tensor. Has the same type as "var". Should be from a Variable().
 *@li beta1_power: A scalar tensor. Has the same type as "var".
 *@li beta2_power: A scalar tensor. Has the same type as "var".
 *@li lr: A scalar tensor for the learning rate. Has the same type as "var".
 *@li beta1: A scalar tensor. Has the same type as "var".
 *@li beta2: A scalar tensor. Has the same type as "var".
 *@li epsilon: A scalar tensor. Has the same type as "var".
 *@li grad: A tensor for the gradient. Has the same type as "var".
 *
 *@par Attribute:
 *one attribute, including:
 *@li use_locking: An optional bool. Defaults to "False".
 *    If "True", updating of the "var" tensor is protected by a lock;
 *    otherwise the behavior is undefined, but may exhibit less contention.
 *
 *@par Outputs:
 *one output, including:
 *@li var: A mutable tensor. Has the same type as input "var".
 *    m/v/vhat are updated in place on their input memory.
 *
 *@attention Constraints:
 * The input tensors var/m/v/vhat/grad must have the same shape.
 *
 *@par Third-party framework compatibility
 * Compatible with the TensorFlow operator ApplyAdamWithAmsgrad.
 */
REG_OP(ApplyAdamWithAmsgrad)
    .INPUT(var, TensorType::NumberType())
    .INPUT(m, TensorType::NumberType())
    .INPUT(v, TensorType::NumberType())
    .INPUT(vhat, TensorType::NumberType())
    .INPUT(beta1_power, TensorType::NumberType())
    .INPUT(beta2_power, TensorType::NumberType())
    .INPUT(lr, TensorType::NumberType())
    .INPUT(beta1, TensorType::NumberType())
    .INPUT(beta2, TensorType::NumberType())
    .INPUT(epsilon, TensorType::NumberType())
    .INPUT(grad, TensorType::NumberType())
    .OUTPUT(var, TensorType::NumberType())
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(ApplyAdamWithAmsgrad)

} // namespace ge

#endif // OPS_OP_PROTO_INC_APPLY_ADAM_WITH_AMSGRAD_H_
