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
 * GEIR 通路定义（与 def.cpp OpDef 保持一致）：
 * - 输入：var, accum, grad（3 输入，lr 为属性）
 * - 输出：out_var, out_accum
 * - 属性：lr(Float), epsilon(Float), update_slots(Bool)
 *
 * 注意：lr 在 aclnn 通路为 aclScalar*（属性），GEIR 通路同为属性，
 * 确保 GEIR 与 OpDef 接口完全一致，避免输入/属性索引错位。
 */

#ifndef OPS_OP_PROTO_INC_APPLY_ADAGRAD_V2D_H_
#define OPS_OP_PROTO_INC_APPLY_ADAGRAD_V2D_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Adagrad V2 optimizer single-step parameter update.
 * @par Inputs:
 * Three inputs, including:
 *  @li var: A Tensor. Must be one of: float32, float16, bfloat16.
 *  @li accum: A Tensor. Same type and shape as var.
 *  @li grad: A Tensor. Same type and shape as var.
 *
 * @par Outputs:
 * Two outputs, including:
 *  @li out_var: Updated variable. Same type and shape as input var.
 *  @li out_accum: Updated accumulator. Same type and shape as input accum.
 *
 * @par Attributes:
 *  @li lr: Float. Learning rate. Default: 0.01.
 *  @li epsilon: Float. Numerical stability parameter. Default: 1e-10.
 *  @li update_slots: Bool. Whether to update accum. Default: true.
 *
 * @par Third-party framework compatibility:
 * Compatible with TensorFlow ApplyAdagradV2.
 */
REG_OP(ApplyAdagradV2D)
    .INPUT(var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(accum, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(grad, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(out_var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(out_accum, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(lr, Float, 0.01)
    .ATTR(epsilon, Float, 1.0e-10)
    .ATTR(update_slots, Bool, true)
    .OP_END_FACTORY_REG(ApplyAdagradV2D)

} // namespace ge

#endif // OPS_OP_PROTO_INC_APPLY_ADAGRAD_V2D_H_
