/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_bias_leaky_relu_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_FUSED_BIAS_LEAKY_RELU_H_
#define OPS_OP_PROTO_INC_FUSED_BIAS_LEAKY_RELU_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 *@brief Fused operation: bias addition + leaky ReLU activation + scale multiplication.
 *       Formula: temp = x + bias; y = (temp >= 0) ? temp * scale : temp * negative_slope * scale
 *@par Inputs:
 *Two inputs, including:
 * @li x: A ND Tensor. Must be one of the following types: float32, float16.
 * @li bias: A ND Tensor. Must be one of the following types: float32, float16. Shape must match x.

 *@par Attributes:
 *Two attributes:
 * @li scale: A float32 scalar. Scaling factor applied to all elements after activation.
 * @li negative_slope: A float32 scalar. Leaky ReLU negative slope coefficient.

 *@par Outputs:
 *y: A ND Tensor. Must be one of the following types: float32, float16. Same shape and dtype as input x.
 *@par Third-party framework compatibility
 *This is a custom fused operator, no direct counterpart in standard frameworks.
 */
REG_OP(FusedBiasLeakyRelu)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16}))
    .INPUT(bias, TensorType({DT_FLOAT, DT_FLOAT16}))
    .ATTR(scale, Float)
    .ATTR(negative_slope, Float)
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OP_END_FACTORY_REG(FusedBiasLeakyRelu)

} // namespace ge

#endif // OPS_OP_PROTO_INC_FUSED_BIAS_LEAKY_RELU_H_