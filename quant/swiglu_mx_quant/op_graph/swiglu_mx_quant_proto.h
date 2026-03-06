/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swiglu_mx_quant_proto.h
 * \brief SwiGLU activation function combined with dynamic block-wise MX quantization
 */

#ifndef QUANT_SWIGLU_MX_QUANT_PROTO_H_
#define QUANT_SWIGLU_MX_QUANT_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Performs SwiGLU activation followed by dynamic MX quantization on input tensor.
* This fused operator first computes SwiGLU activation by splitting input along activate_dim,
* then applies block-wise quantization along the specified axis.
*
* @par Inputs:
* @li x: An input tensor. Must be one of the following types: float16, bfloat16.
* The size of the dimension specified by activate_dim must be divisible by 2.
* Supports 1-7 dimensional tensors.
* @li group: An optional tensor for reserved parameter. Must be one of the following types: int32, int64.
* This parameter is reserved for future use and is not currently used in computation.

* @par Attributes:
* @li activate_dim: An optional int. Dimension along which to split input for SwiGLU.
* Must be -1 or -2 (last or second-to-last dimension). Defaults to -1.
* @li axis: An optional int. Axis along which to perform block-wise quantization.
* Must be -1 or -2. Defaults to -1.
* @li round_mode: An optional string. Rounding mode for quantization.
* Supports "rint", "floor", "round". Defaults to "rint".
* @li dst_type: An optional int. Target quantization data type.
* 0=FP4_E2M1, 1=FP4_E1M2, 2=FP8_E4M3FN, 3=FP8_E5M2. Defaults to 0 (FP4_E2M1).
* @li blockSize: An optional int. Block size for quantization. Must be 32. Defaults to 32.
* @li scale_alg: An optional int. Algorithm for computing scale factors.
* 0=OCP/cuBLAS (uses max and second max), 1=Max Only. Defaults to 0.

* @par Outputs:
* @li y: Quantized output tensor after SwiGLU activation.
* Shape is same as input except activate_dim dimension is halved.
* Data type is one of: float4_e2m1, float4_e1m2, float8_e4m3fn, float8_e5m2.
* @li scale: Scale factors for each quantization block. Data type is float8_e8m0.
* Shape calculation: \n
* - Let act_shape be the shape after SwiGLU (input shape with activate_dim halved) \n
* - axis_idx = axis if axis >= 0 else axis + rank(act_shape) \n
* - scale.shape = act_shape \n
* - scale.shape[axis_idx] = ceil(act_shape[axis_idx] / blockSize) \n
* - scale.shape[-1] = (scale.shape[-1] + 1) // 2  (packed storage) \n
* - scale.shape = scale.shape + [2]  (last dimension expanded to 2 for real/imaginary parts)

* @par Constraints:
* @li Input dimension specified by activate_dim must be divisible by 2.
* @li blockSize must be 32.
* @li activate_dim and axis must be -1 or -2.
* @li When dst_type is FP4 (0 or 1), the last dimension must be divisible by 2.
* @li When dst_type is FP8_E4M3FN or FP8_E5M2, round_mode supports "rint", "floor", "round".
* @li When dst_type is FP4_E2M1 or FP4_E1M2, round_mode supports "rint", "floor".

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe, ONNX, TensorFlow, or PyTorch.
*/
REG_OP(SwigluMxQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(group, TensorType({DT_INT32, DT_INT64}))
    .OUTPUT(y, TensorType({DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(scale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(activate_dim, Int, -1)
    .ATTR(axis, Int, -1)
    .ATTR(round_mode, String, "rint")
    .ATTR(dst_type, Int, 0)
    .ATTR(blockSize, Int, 32)
    .ATTR(scale_alg, Int, 0)
    .OP_END_FACTORY_REG(SwigluMxQuant)

} // namespace ge

#endif // QUANT_SWIGLU_MX_QUANT_PROTO_H_
