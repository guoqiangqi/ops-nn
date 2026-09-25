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
 * \file scatter_add_bwd_proto.h
 * \brief
 */

#ifndef OPS_OP_PROTO_INC_SCATTER_ADD_BWD_H_
#define OPS_OP_PROTO_INC_SCATTER_ADD_BWD_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
* @brief Computes the backward gradients of the ScatterAdd operator. \n
* For each source row i, it gathers the target row indices[i] from y_grad and
* computes the gradients of x and the per-row scale factor s. \n

* @par Inputs:
* Four inputs, including:
* @li y_grad: The upstream gradient tensor, a 2-D Tensor of shape (D, H). \n
* Must be one of the following types: float16, bfloat16.
* @li x: The source tensor of the forward pass, a 2-D Tensor of shape (N, H). \n
* Must be one of the following types: float16, bfloat16.
* @li s: The per-row scale factor of the forward pass, a 1-D Tensor of shape (N,). \n
* Must be one of the following types: float16, bfloat16.
* @li indices: The target row indices, a 1-D Tensor of shape (N,) of type int32.

* @par Outputs:
* @li x_grad: Gradient of x, a 2-D Tensor of shape (N, H). Has the same type as x.
* @li s_grad: Gradient of s, a 1-D Tensor of shape (N,). Has the same type as s.

* @attention Constraints:
* @li y_grad, x, s, x_grad and s_grad must have the same data type.
* @li y_grad, x and x_grad must share the same hidden dimension H.
* @li x, s, indices, x_grad and s_grad must share the same source row count N.
* @li Only Atlas A2 Training Series Product/Atlas A2 Inference Series Product and
* Atlas A3 Training Series Product/Atlas A3 Inference Series Product support ScatterAddBwd. \n
*/
REG_OP(ScatterAddBwd)
    .INPUT(y_grad, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(s, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(indices, TensorType({DT_INT32}))
    .OUTPUT(x_grad, TensorType({DT_FLOAT16, DT_BF16}))
    .OUTPUT(s_grad, TensorType({DT_FLOAT16, DT_BF16}))
    .OP_END_FACTORY_REG(ScatterAddBwd) // namespace ge
} // namespace ge
#endif // OPS_OP_PROTO_INC_SCATTER_ADD_BWD_H_
