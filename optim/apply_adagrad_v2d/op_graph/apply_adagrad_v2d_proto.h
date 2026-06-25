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
 * \brief ApplyAdagradV2D GEIR 算子注册（REG_OP）
 *
 * CACHE-SAFE DESIGN: lr/epsilon 为标量 Tensor 输入（非属性），
 * kernel 从 GM_ADDR 运行时读取，避免 TilingData 缓存碰撞。
 *
 * GEIR 通路定义（与 def.cpp OpDef 保持一致）：
 * - 输入：var, accum, grad, lr, epsilon（5 输入，lr/epsilon 为标量 Tensor）
 * - 输出：out_var, out_accum
 * - 属性：update_slots(Bool)
 */

#ifndef OPS_OP_PROTO_INC_APPLY_ADAGRAD_V2D_H_
#define OPS_OP_PROTO_INC_APPLY_ADAGRAD_V2D_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Adagrad V2 optimizer single-step parameter update.
 * @par Inputs:
 * Five inputs, including:
 *  @li var: A Tensor. Must be one of: float32, float16, bfloat16.
 *  @li accum: A Tensor. Same type and shape as var.
 *  @li grad: A Tensor. Same type and shape as var.
 *  @li lr: A scalar Tensor (float). Learning rate.
 *  @li epsilon: A scalar Tensor (float). Numerical stability parameter.
 *
 * @par Outputs:
 * Two outputs, including:
 *  @li out_var: Updated variable. Same type and shape as input var.
 *  @li out_accum: Updated accumulator. Same type and shape as input accum.
 *
 * @par Attributes:
 *  @li update_slots: Bool. Whether to update accum. Default: true.
 *
 * @par Third-party framework compatibility:
 * Compatible with TensorFlow ApplyAdagradV2.
 */
REG_OP(ApplyAdagradV2D)
    .INPUT(var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(accum, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(grad, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(lr, TensorType({DT_FLOAT}))
    .INPUT(epsilon, TensorType({DT_FLOAT}))
    .OUTPUT(out_var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(out_accum, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(update_slots, Bool, true)
    .OP_END_FACTORY_REG(ApplyAdagradV2D)

} // namespace ge

#endif // OPS_OP_PROTO_INC_APPLY_ADAGRAD_V2D_H_
