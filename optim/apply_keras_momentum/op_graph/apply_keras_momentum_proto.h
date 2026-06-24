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
 * \file apply_keras_momentum_proto.h
 * \brief ApplyKerasMomentum GE IR 原型注册
 */
#ifndef OPS_NN_OPTIM_APPLY_KERAS_MOMENTUM_PROTO_H
#define OPS_NN_OPTIM_APPLY_KERAS_MOMENTUM_PROTO_H

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
/**
 *@brief Updates "var" according to the Keras momentum scheme. \n
 *  computing process:
 *@code{.c}
 *  accum = momentum * accum - lr * grad
 *  if use_nesterov {
 *      var += momentum * accum - lr * grad
 *  } else {
 *      var += accum
 *  }
 *@endcode
 *
 *@par Inputs:
 *@li var: A mutable tensor of ND. Must be of dtype float16, float32 or bfloat16.
 *@li accum: A mutable tensor of ND. Must be of the same shape and dtype as "var".
 *@li grad: A tensor of ND. Must be of the same shape and type as "var".
 *@li lr: A scalar. Must be of dtype float32. Specifying the learning rate.
 *@li momentum: A scalar. Must be of dtype float32. Specifying the momentum.
 *@li use_nesterov: A scalar. Must be of dtype float32 (0.0 or 1.0).
 *
 *@par Outputs:
 *@li var_out: A mutable tensor. Has the same shape, dtype as input "var".
 *@li accum_out: A mutable tensor. Has the same shape, dtype as input "accum".
 *
 *@par Third-party framework compatibility
 *Compatible with the TensorFlow operator ResourceApplyKerasMomentum.
 */

REG_OP(ApplyKerasMomentum)
    .INPUT(var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(accum, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(grad, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(lr, TensorType({DT_FLOAT}))
    .INPUT(momentum, TensorType({DT_FLOAT}))
    .INPUT(use_nesterov, TensorType({DT_FLOAT}))
    .OUTPUT(var_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(accum_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OP_END_FACTORY_REG(ApplyKerasMomentum)
} // namespace ge

#endif // OPS_NN_OPTIM_APPLY_KERAS_MOMENTUM_PROTO_H
