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
 * \file swiglu_mx_quant_proto.h
 * \brief SwigluMxQuant operator IR prototype definition.
 */

#ifndef QUANT_SWIGLU_MX_QUANT_PROTO_H_
#define QUANT_SWIGLU_MX_QUANT_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Performs SwiGLU activation followed by dynamic MX quantization on input tensor.
* Splits the input along activate_dim into gate and up halves, computes SiLU(gate) * up,
* then quantizes the result along the specified axis using block-wise MX scaling factors.
* Supports various 4-bit and 8-bit floating point output formats.

* @par Inputs:
* @li x: An input tensor of type float16 or bfloat16.
* The shape supports at least 1 dimension, and at most 7 dimensions.
* The activate_dim dimension must be even (for SwiGLU split).
* @li group_index: An optional 1D integer tensor. When provided, rows are grouped
* for independent MX scale computation. Interpretation controlled by group_mode attr.

* @par Attributes:
* @li activate_left: An optional bool. When true, swaps gate/up roles in mode 0.
* Defaults to false.
* @li activate_dim: An optional int. Dimension for SwiGLU split. Must be -1 or -2.
* Defaults to -1 (last dimension).
* @li swiglu_mode: An optional int. 0 = left-right split, 1 = even-odd split.
* Defaults to 0.
* @li clamp_limit: An optional float. Clamp bound for mode 1. Defaults to 7.0.
* @li glu_alpha: An optional float. Alpha for mode 1 sigmoid. Defaults to 1.702.
* @li glu_bias: An optional float. Bias for mode 1 linear part. Defaults to 1.0.
* @li group_mode: An optional int. 0 = count mode, 1 = cumsum mode. Defaults to 0.
* @li axis: An optional int. Axis for MX quantization. Must be -1 or -2. Defaults to -1.
* @li dst_type: An optional int. Output dtype enum. Support FLOAT4_E2M1(40),
* FLOAT4_E1M2(41), FLOAT8_E4M3FN(36) or FLOAT8_E5M2(35). Defaults to 40.
* @li round_mode: An optional string. Rounding mode: "rint", "floor", "round".
* Defaults to "rint".
* @li scale_alg: An optional int. Scale algorithm: 0 = OCP, 1 = cuBLAS. Defaults to 0.
* When scale_alg=1, only FP8 output types (E4M3FN, E5M2) are supported.
* @li max_dtype_value: An optional float. Reserved for scale_alg=2. Defaults to 0.0.

* @par Outputs:
* @li y: Quantized output tensor. Shape is same as input x but with activate_dim
* halved (SwiGLU reduces that dimension by 2).
* @li mxscale: An output tensor of type FLOAT8_E8M0. Shape computation: \n
* - act_shape = input shape with activate_dim halved.
* - axis_idx = axis (normalized to positive).
* - mxscale.shape[axis_idx] = ceil(act_shape[axis_idx] / 32).
* - mxscale.shape[-1] = (mxscale.shape[-1] + 1) / 2.
* - Append dimension [2] at the end.

* @attention Constraints:
* @li The activate_dim dimension of input x must be divisible by 2.
* @li When scale_alg=1 (cuBLAS), dst_type must be FLOAT8_E4M3FN or FLOAT8_E5M2.
* @li Block size is fixed at 32 (not configurable).

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe, ONNX, TensorFlow, or PyTorch.
*/
REG_OP(SwigluMxQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(group_index, TensorType({DT_INT32, DT_INT64}))
    .OUTPUT(y, TensorType({DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(mxscale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(activate_left, Bool, false)
    .ATTR(activate_dim, Int, -1)
    .ATTR(swiglu_mode, Int, 0)
    .ATTR(clamp_limit, Float, 7.0)
    .ATTR(glu_alpha, Float, 1.702)
    .ATTR(glu_bias, Float, 1.0)
    .ATTR(group_mode, Int, 0)
    .ATTR(axis, Int, -1)
    .ATTR(dst_type, Int, 40)
    .ATTR(round_mode, String, "rint")
    .ATTR(scale_alg, Int, 0)
    .ATTR(max_dtype_value, Float, 0.0)
    .OP_END_FACTORY_REG(SwigluMxQuant)

} // namespace ge

#endif // QUANT_SWIGLU_MX_QUANT_PROTO_H_
