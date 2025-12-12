/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_grad_proto.h
 * \brief
 */
#ifndef __LOG_SOFTMAX_GRAD_PROTO_H__
#define __LOG_SOFTMAX_GRAD_PROTO_H__

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {
/**
 * @brief Compute the gradient of LogSoftmax operation
 *
 * @par Inputs:
 * * input_dy: A tensor of type float16, float32, bfloat16.
 * * input_x: A tensor of type float16, float32, bfloat16.
 *
 * @par Attributes:
 * @li axis: An optional ListInt. Specifies the dimension along which the
 *         LogSoftmax is computed. Defaults to "[-1]" (the last dimension).
 *
 * @par Outputs:
 * * output_z: Has the same type as input tensors.
 *
 * @par Third-party framework compatibility
 * Compatible with the PyTorch operator LogSoftmax.backward
 */
REG_OP(LogSoftmaxGrad)
    .INPUT(input_dy, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(input_x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(output_z, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(axis, ListInt, {-1})
    .OP_END_FACTORY_REG(LogSoftmaxGrad);

}  // namespace ge

#endif  // __LOG_SOFTMAX_GRAD_PROTO_H__
