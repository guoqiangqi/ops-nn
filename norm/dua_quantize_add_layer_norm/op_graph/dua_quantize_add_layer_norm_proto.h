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
 * \file dua_quantize_add_layer_norm_proto.h
 * \brief
 */
#ifndef OPS_NORM_DUA_QUANTIZE_ADD_LAYER_NORM_PROTO_H_
#define OPS_NORM_DUA_QUANTIZE_ADD_LAYER_NORM_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Fused operator of Add, LayerNorm and dual-path Quantize. \n
* x = x1 + x2 + bias; the result is normalized along the last dimension, then
* quantized by two independent (scales, zero_points) pairs to produce y1 and y2.
* When axis is -65535 the scales are multiplied, otherwise divided.

* @par Inputs
* @li x1: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li x2: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li gamma: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li beta: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li bias: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li scales1: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li scales2: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li zero_points1: An optional Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li zero_points2: An optional Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].

* @par Attributes
* @li dtype: A required attribute, the type is int. No default value.
* @li axis: An optional attribute, the type is int. Defaults to -1.
* @li epsilon: An optional attribute, the type is float. Defaults to 1e-5.
* @li additional_output: An optional attribute, the type is bool. Defaults to false.

* @par Outputs
* @li y1: A Tensor. Support dtype: [int8], support format: [ND]. The first quantized output.
* @li y2: A Tensor. Support dtype: [int8], support format: [ND]. The second quantized output.
* @li x: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
*/
REG_OP(DuaQuantizeAddLayerNorm)
    .INPUT(x1, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(x2, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(gamma, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(beta, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(bias, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(scales1, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .INPUT(scales2, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OPTIONAL_INPUT(zero_points1, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OPTIONAL_INPUT(zero_points2, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(y1, TensorType({DT_INT8}))
    .OUTPUT(y2, TensorType({DT_INT8}))
    .OUTPUT(x, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .REQUIRED_ATTR(dtype, Int)
    .ATTR(axis, Int, -1)
    .ATTR(epsilon, Float, 1e-5f)
    .ATTR(additional_output, Bool, false)
    .OP_END_FACTORY_REG(DuaQuantizeAddLayerNorm)
} // namespace ge
#endif // OPS_NORM_DUA_QUANTIZE_ADD_LAYER_NORM_PROTO_H_
