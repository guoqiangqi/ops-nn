/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file resize_proto.h
 * \brief Resize operator definition, which is the anchor op of ResizeFusionPass.
 */
#ifndef OPS_NN_IMAGE_RESIZE_PROTO_H_
#define OPS_NN_IMAGE_RESIZE_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Resize the input tensor with nearest/linear/cubic interpolation. \n

* @par Inputs:
* Inputs include:
* @li x: The input tensor of shape [N, C, H, W] or [N, C, D, H, W].
* Must be one of the following types: int8, uint8, int16, uint16, int32,
* int64, float16, float32, double.
* @li roi: An optional 1-D tensor, only takes effect when
* coordinate_transformation_mode is "tf_crop_and_resize".
* @li scales: An optional 1-D float tensor, the scale array along each dimension.
* @li sizes: An optional 1-D int64 or int32 tensor, the size of the output tensor.
* One of scales and sizes must be provided. \n

* @par Attributes:
* @li coordinate_transformation_mode: An optional string, defaults to "half_pixel".
* How to transform the coordinate in the resized tensor to the coordinate in the
* original tensor. Other optional: pytorch_half_pixel, align_corners, asymmetric,
* tf_half_pixel_for_nn, tf_crop_and_resize.
* @li cubic_coeff_a: An optional float, defaults to -0.75, only used in cubic interpolation.
* @li exclude_outside: An optional int, defaults to 0.
* @li extrapolation_value: An optional float, defaults to 0.0.
* @li mode: An optional string, defaults to "nearest". Three interpolation modes:
* nearest (default), linear and cubic.
* @li nearest_mode: An optional string, defaults to "round_prefer_floor". \n

* @par Outputs:
* y: The resized tensor, has the same type as input "x". \n

* @par Third-party framework compatibility
* Compatible with the ONNX Resize operator.
*/

REG_OP(Resize)
    .INPUT(x, TensorType({DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_INT64, DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .OPTIONAL_INPUT(roi, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .OPTIONAL_INPUT(scales, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(sizes, TensorType({DT_INT64, DT_INT32}))
    .OUTPUT(y,
            TensorType({DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_INT64, DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .ATTR(coordinate_transformation_mode, String, "half_pixel")
    .ATTR(cubic_coeff_a, Float, -0.75)
    .ATTR(exclude_outside, Int, 0)
    .ATTR(extrapolation_value, Float, 0.0)
    .ATTR(mode, String, "nearest")
    .ATTR(nearest_mode, String, "round_prefer_floor")
    .OP_END_FACTORY_REG(Resize)

} // namespace ge

#endif // OPS_NN_IMAGE_RESIZE_PROTO_H_
