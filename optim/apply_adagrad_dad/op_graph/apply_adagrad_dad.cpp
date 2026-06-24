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
 * \file apply_adagrad_da.cpp
 * \brief GE IR operator registration for ApplyAdagradDA
 *
 * Registered name: ApplyAdagradDA (aligned with TensorFlow tf.compat.v1.raw_ops.ApplyAdagradDA)
 * 8 inputs, 3 outputs, 1 attribute (use_locking)
 */

#ifndef OPS_OP_PROTO_INC_APPLY_ADAGRAD_DA_H_
#define OPS_OP_PROTO_INC_APPLY_ADAGRAD_DA_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief Adagrad Dual Averaging optimizer parameter update.
 * @par Inputs:
 * Eight inputs:
 *  @li var: Tensor. Must be one of: float16, bfloat16, float32.
 *  @li gradient_accumulator: Tensor. Same dtype as var.
 *  @li gradient_squared_accumulator: Tensor. Same dtype as var.
 *  @li grad: Tensor. Same dtype as var.
 *  @li lr: Scalar tensor. Same dtype as var.
 *  @li l1: Scalar tensor. Same dtype as var.
 *  @li l2: Scalar tensor. Same dtype as var.
 *  @li global_step: Scalar tensor. Must be int32 or int64.
 *
 * @par Outputs:
 * Three outputs:
 *  @li var: Tensor. Same dtype as input var.
 *  @li gradient_accumulator: Tensor. Same dtype as input var.
 *  @li gradient_squared_accumulator: Tensor. Same dtype as input var.
 *
 * @par Attributes:
 *  @li use_locking: Bool (default false). Ignored on NPU.
 *
 * @par Third-party framework compatibility:
 * Compatible with TensorFlow ApplyAdagradDA.
 */
REG_OP(ApplyAdagradDA)
    .INPUT(var, TensorType({DT_FLOAT16, DT_BFLOAT16, DT_FLOAT}))
    .INPUT(gradient_accumulator, TensorType({DT_FLOAT16, DT_BFLOAT16, DT_FLOAT}))
    .INPUT(gradient_squared_accumulator, TensorType({DT_FLOAT16, DT_BFLOAT16, DT_FLOAT}))
    .INPUT(grad, TensorType({DT_FLOAT16, DT_BFLOAT16, DT_FLOAT}))
    .INPUT(lr, TensorType({DT_FLOAT16, DT_BFLOAT16, DT_FLOAT}))
    .INPUT(l1, TensorType({DT_FLOAT16, DT_BFLOAT16, DT_FLOAT}))
    .INPUT(l2, TensorType({DT_FLOAT16, DT_BFLOAT16, DT_FLOAT}))
    .INPUT(global_step, TensorType({DT_INT32, DT_INT64}))
    .OUTPUT(var, TensorType({DT_FLOAT16, DT_BFLOAT16, DT_FLOAT}))
    .OUTPUT(gradient_accumulator, TensorType({DT_FLOAT16, DT_BFLOAT16, DT_FLOAT}))
    .OUTPUT(gradient_squared_accumulator, TensorType({DT_FLOAT16, DT_BFLOAT16, DT_FLOAT}))
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(ApplyAdagradDA)

} // namespace ge

#endif // OPS_OP_PROTO_INC_APPLY_ADAGRAD_DA_H_
