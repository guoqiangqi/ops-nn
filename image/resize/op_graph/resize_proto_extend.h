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
 * \file resize_proto_extend.h
 * \brief Target op definitions of ResizeFusionPass.
 */
#ifndef OPS_NN_IMAGE_RESIZE_PROTO_EXTEND_H_
#define OPS_NN_IMAGE_RESIZE_PROTO_EXTEND_H_

#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Resize images to size using nearest neighbor interpolation. \n

* @par Inputs:
* Inputs include:
* @li x: A 4-D tensor. Represents the original image. Must set the format,
* supported format list ["NCHW", "NHWC"]. Must be one of the following types:
* int8, uint8, int16, uint16, int32, int64, float16, float32, double, bfloat16.
* @li size: A 1-D int32 tensor of 2 elements: new_height, new_width.
* Indicates the size of the target image. Must be the type int32. \n

* @par Attributes:
* @li align_corners: An optional bool. If set to True, the corner pixels of the
* input and output images are aligned, preserving the value of the corner pixels.
* Defaults to false.
* @li half_pixel_centers: An optional bool. If set to True, the interpolation
* algorithm considers the center point of the pixel to estimate the pixel value
* more accurately. Defaults to false.
* @li scales: An optional listfloat. Multiplier for spatial size. Defaults to {0.0f, 0.0f}. \n

* @par Outputs:
* y: A 4-D tensor. Indicates the target image. Has the same type and format as
* input "x". The N, C dimension must be the same as x. \n

* @par Third-party framework compatibility
* Compatible with tensorflow ResizeNearestNeighbor operator.
*/
REG_OP(ResizeNearestNeighborV2)
    .INPUT(x, TensorType({DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_INT64, DT_FLOAT16, DT_FLOAT, DT_DOUBLE,
                          DT_BF16}))
    .INPUT(size, TensorType({DT_INT32}))
    .OUTPUT(y, TensorType({DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_INT64, DT_FLOAT16, DT_FLOAT, DT_DOUBLE,
                           DT_BF16}))
    .ATTR(align_corners, Bool, false)
    .ATTR(half_pixel_centers, Bool, false)
    .ATTR(scales, ListFloat, {0.0f, 0.0f})
    .OP_END_FACTORY_REG(ResizeNearestNeighborV2)

    /**
    * @brief Resize images to size using bilinear interpolation. \n

    * @par Inputs:
    * Inputs include:
    * @li x: A 4-D tensor. Represents the original image. Must be one of the
    * following types: int8, uint8, int16, uint16, int32, int64, float16, float32,
    * double, bfloat16.
    * @li size: A 1-D int32 tensor of 2 elements: new_height, new_width. \n

    * @par Attributes:
    * @li align_corners: An optional bool. Defaults to false.
    * @li half_pixel_centers: An optional bool. Defaults to false.
    * @li dtype: An optional type. Output dtype, defaults to DT_FLOAT.
    * @li scales: An optional listfloat. Defaults to {0.0f, 0.0f}. \n

    * @par Outputs:
    * y: The resized tensor. Must be one of the following types: uint8, float32,
    * float16, bfloat16. \n

    * @par Third-party framework compatibility
    * Compatible with tensorflow ResizeBilinearV2 operator.
    */
    REG_OP(ResizeBilinearV2)
    .INPUT(x, TensorType({DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_INT32, DT_INT64, DT_FLOAT16, DT_FLOAT, DT_DOUBLE,
                          DT_BF16}))
    .INPUT(size, TensorType({DT_INT32}))
    .OUTPUT(y, TensorType({DT_UINT8, DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(align_corners, Bool, false)
    .ATTR(half_pixel_centers, Bool, false)
    .ATTR(dtype, Type, DT_FLOAT)
    .ATTR(scales, ListFloat, {0.0f, 0.0f})
    .OP_END_FACTORY_REG(ResizeBilinearV2)

    /**
    * @brief Resize images to size using trilinear interpolation. \n

    * @par Inputs:
    * Inputs include:
    * @li x: A 5-D tensor. Must be one of the following types: float16, float32, double.
    * @li size: A 1-D int32 tensor of 3 elements: new_depth, new_height, new_width. \n

    * @par Attributes:
    * @li align_corners: An optional bool. Defaults to false.
    * @li half_pixel_centers: An optional bool. Defaults to false. \n

    * @par Outputs:
    * y: The resized tensor. Has the same type as input "x". \n
    */
    REG_OP(ResizeTrilinear)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .INPUT(size, TensorType({DT_INT32}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_DOUBLE}))
    .ATTR(align_corners, Bool, false)
    .ATTR(half_pixel_centers, Bool, false)
    .OP_END_FACTORY_REG(ResizeTrilinear)

} // namespace ge

#endif // OPS_NN_IMAGE_RESIZE_PROTO_EXTEND_H_
