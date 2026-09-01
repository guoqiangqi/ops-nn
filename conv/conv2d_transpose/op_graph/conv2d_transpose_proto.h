/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS FILE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef CONV2D_TRANSPOSE_PROTO_H
#define CONV2D_TRANSPOSE_PROTO_H

#include "graph/operator_reg.h"
namespace ge {

/**
* @brief Computes the gradients of convolution2d with respect to the input.
* @par Inputs:
* @li input_size: A required 1D tensor of type int32 or int64. Output's shape.
* @li x: A required 4D tensor of type float16, int8, float32 or bfloat16.
* @li filter: A required 4D tensor of type float16, int8, float32 or bfloat16.
* @li bias: An optional 1D tensor of type float16, int32 or float32.
* @li offset_w: An optional 1D tensor of type int8.
* @par Attributes:
* @li strides: Required. A list of 4 integers.
* @li pads: Required. A list of 4 integers.
* @li dilations: Optional. A list of 4 integers. Defaults to [1, 1, 1, 1].
* @li groups: Optional. An integer. Defaults to 1.
* @li data_format: Optional. A string. Defaults to "NHWC".
* @li output_padding: Optional. A list of 4 integers. Defaults to [0, 0, 0, 0].
* @li offset_x: Optional. An integer. Defaults to 0.
* @par Outputs:
* @li y: A required 4D tensor of type float16, int32, float32 or bfloat16.
*/
#ifndef OPS_PROTO_DEF_CONV2DTRANSPOSE
#define OPS_PROTO_DEF_CONV2DTRANSPOSE
REG_OP(Conv2DTranspose)
    .INPUT(input_size, TensorType({DT_INT32, DT_INT64}))
    .INPUT(x, TensorType({DT_FLOAT16, DT_INT8, DT_FLOAT, DT_BF16}))
    .INPUT(filter, TensorType({DT_FLOAT16, DT_INT8, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT16, DT_INT32, DT_FLOAT}))
    .OPTIONAL_INPUT(offset_w, TensorType({DT_INT8}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_INT32, DT_FLOAT, DT_BF16}))
    .REQUIRED_ATTR(strides, ListInt)
    .REQUIRED_ATTR(pads, ListInt)
    .ATTR(dilations, ListInt, {1, 1, 1, 1})
    .ATTR(groups, Int, 1)
    .ATTR(data_format, String, "NHWC")
    .ATTR(output_padding, ListInt, {0, 0, 0, 0})
    .ATTR(offset_x, Int, 0)
    .OP_END_FACTORY_REG(Conv2DTranspose)
#endif

} // namespace ge
#endif // CONV2D_TRANSPOSE_PROTO_H
