/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file resize_d_proto.h
 * \brief ResizeD operator definition, which is the anchor op of ResizeDFusionPass.
 */
#ifndef OPS_NN_IMAGE_RESIZE_D_PROTO_H_
#define OPS_NN_IMAGE_RESIZE_D_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Resize the input tensor with linear or cubic interpolation. \n

* @par Inputs:
* Inputs include:
* @li x: The input tensor of shape [N, C, 1, W] when data_format is NCHW, or
* [H, W, N, C] when data_format is HWNC. Must be one of the following types:
* float16, float32, bfloat16.
* The output spatial size is given by attr sizes, which is unknown at compile
* time when the size input is dynamic. \n

* @par Attributes:
* @li sizes: A required list int, the target spatial size.
* One element for linear mode, two elements for cubic mode.
* @li scales: An optional list float, the scale array along spatial dimension.
* @li roi: An optional list int, region of interest.
* @li coordinate_transformation_mode: An optional string, defaults to "half_pixel".
* @li cubic_coeff_a: An optional float, defaults to -0.75.
* @li exclude_outside: An optional int, defaults to 0.
* @li extrapolation_value: An optional float, defaults to 0.0.
* @li mode: An optional string, defaults to "nearest". Two interpolation modes:
* linear and cubic.
* @li nearest_mode: An optional string, defaults to "round_prefer_floor".
* @li data_format: An optional string, defaults to "NCHW". \n

* @par Outputs:
* y: The resized tensor, has the same type as input "x". \n
*/

REG_OP(ResizeD)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .REQUIRED_ATTR(sizes, ListInt)
    .ATTR(scales, ListFloat, {})
    .ATTR(roi, ListInt, {})
    .ATTR(coordinate_transformation_mode, String, "half_pixel")
    .ATTR(cubic_coeff_a, Float, -0.75)
    .ATTR(exclude_outside, Int, 0)
    .ATTR(extrapolation_value, Float, 0.0)
    .ATTR(mode, String, "nearest")
    .ATTR(nearest_mode, String, "round_prefer_floor")
    .ATTR(data_format, String, "NCHW")
    .OP_END_FACTORY_REG(ResizeD)

} // namespace ge

#endif // OPS_NN_IMAGE_RESIZE_D_PROTO_H_
