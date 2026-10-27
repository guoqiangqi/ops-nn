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
 * \file quant_matmul_situ_quant_proto.h
 * \brief
 */
#ifndef OPS_QUANT_MATMUL_SITU_QUANT_PROTO_H_
#define OPS_QUANT_MATMUL_SITU_QUANT_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief The fusion operator of QuantBatchMatmul, Situ activation and mxQuant.
*
* @par Inputs:
*  @li x1: A matrix tensor, type float8_e4m3fn, float8_e5m2 or float4_e2m1, ND format.
*            - In ND format, the shape ranges from 2D to 6D. When transpose_x2 is false,
*             the shape is (batch,k,n), where batch is optional.
*  @li x2: A matrix tensor, type float8_e4m3fn, float8_e5m2 or float4_e2m1,
*            ND or weight-NZ (FRACTAL_NZ) format.
*            - In ND format, the shape ranges from 2D to 6D. When transpose_x2 is false,
*             the shape is (batch,k,n), where batch is optional.
*            - The fused weight layout is [k, 2n]: the left half [0, n) is the gate projection and
*              the right half [n, 2n) is the up projection; the two halves are at a constant
*              distance of n in the GM tensor, which the kernel stitches into one full-width band.
*  @li bias: An optional matrix tensor. Must be float32, supports ND format.
*            The shape is 1D (t,) or 3D (batch, 1, n), with t equal to n, where n is the same as that of x2.
*  @li x1_scale: An optional matrix tensor. The type supports float8_e8m0, supports ND format.
*                      - When the data type is float8_e8m0, the shape is 3D. When the shape of x1 is (m, k), scale is (m,
* z, 2), when the shape of x1 is (k, m), scale is (z, m, 2), where z = ceil(k / 64) and k is the reduce axis of x1.
*  @li x2_scale: An optional matrix tensor, quantization parameter, type float8_e8m0, ND format.
*             - When the data type is float8_e8m0, the shape is 3D. When the shape of x2 is (n, k), scale is (n, z, 2),
*              when the shape of x2 is (k, n), scale is (z, n, 2), where z = ceil(k / 64) and k is the reduce axis of x2.
*
* @par Attributes:
* @li transpose_x1: A bool. If true, changes the shape of "x1" from [m, k] to [k, m] before multiplication.
* Default: false. Only supports false now.
* @li transpose_x2: A bool. If true, changes the shape of "x2" from [k, n] to [n, k] before multiplication.
* Default: false. Only supports false now.
* @li group_size: An optional Int. Indicating the ratio between scale and x1/x2 in group dequantization.
* The group_size is composed of the group_size_m, group_size_n, and group_size_k, total occupying 48 bits.
* 0-15 bits of group_size indicate group_size_k, 16-31 bits indicate group_size_n, 32-47 bits indicate group_size_m.
* In mx quantification, the supported final [group_size_m, group_size_n, group_size_k] combination is [1, 1, 32].
* @li situ_type: An optional String. The Situ activation variant to use. Only "situ" (SiTU) is implemented,
* and any other value is rejected by the tiling. Default: "situ".
* @li activate_left: An optional Bool. Which half of the fused weight is the activation(gate) input.
* Default: true, i.e. the left half is gate and the right half is up.
* @li beta: An optional Float. The scale factor of the Situ gate activation, default is 1.0.
* Should be non-zero.
* @li linear_beta: An optional Float. The scale factor of the linear tanh on the up path. When <= 0, the up
* path is left unchanged. Default: 0.0.
* The Situ activation is computed as: situ_a = beta * tanh(gate / beta) * sigmoid(gate);
* when linear_beta > 0, up = linear_beta * tanh(up / linear_beta); y = situ_a * up.
* @li y_dtype: A Int. Declare the output dtype.
* @li quant_mode: An optional string. Declare the quant mode. Support mx. Defaults to "mx".
* @li round_mode: An optional string. Defaults to "rint".
* @li scale_alg: An optional int. The algorithm for the scale in quantization. Default to 0.
* Support MxFP8(OCP Microscaling Formats (Mx) Specification, count 0).
* @li dst_type_max: An optional Float. Max_dtype takes the maximum value of the quant_data_type, or the provided
* value. Defaults to 0.
*
* @par Outputs:
*  @li y: A matrix tensor. The data type is float8_e5m2, float8_e4m3fn or float4_e2m1. The format supports ND.
*  @li
* y_scale: An output tensor of type FLOAT8_E8M0. Shape needs to meet the following conditions: \n
* - rank(mxscale) = rank(x) + 1.
* - axis_change = -1.
* - blocksize is 32.
* - mxscale.shape[axis_change] = (ceil(x.shape[axis] / blocksize) + 2 - 1) / 2.
* - mxscale.shape[rank(x)] = 2.
* - Other dimensions match input x.
*
* @attention Constraints:
* @li This operator is a development build: the aclnn API validates required inputs (null checks, dtypes,
* shapes and formats) before launch. The tiling only computes the core split and the UB layout, and then
* launches the kernel; baseN / tail alignment problems are reported as warnings rather than hard errors.
* @li Only the fp8 and fp4 paths are implemented: x1 in {float8_e4m3fn, float8_e5m2, float4_e2m1},
* x2 in {float8_e4m3fn, float8_e5m2, float4_e2m1}, y in {float8_e4m3fn, float8_e5m2, float4_e2m1},
* both scales in float8_e8m0.
 * @li x2 supports both ND and weight-NZ (FRACTAL_NZ) formats: the format choice is passed down through
 *      the tiling key B_FORMAT and branched inside the kernel (nz_layout_ptn / nd_ext_layout_ptn).
* @li The Situ activation consumes the fused [gate | up] pair produced by the single full-width MMAD,
* so the inner axis of x2 (2n) and the inner axis of y (n) must be even.
* @li In mx quantification, when x1 type and x2 type are both float4_e2m1 and x1_scale/x2_scale types
* are float8_e8m0 (MXFP4 scenario):
*      - x1 and x2 inner axis (the last dimension of view shape, independent of transpose_x1/transpose_x2)
* must be even.
*      - k must be greater than 2.
*      - y's N dimension must be even.
*      - supported final [group_size_m, group_size_n, group_size_k] is [1, 1, 32].
*      - scale_alg only supports 0 and 2. When scale_alg is 2, dst_type_max supports 0.0 and 6.0-12.0.
*      - round_mode supports "rint", "floor", "round".
*      - When x2 is NZ format, x1 does not support transpose, i.e. transpose_x1 cannot be true.
* @li Situ-specific: x2 is the fused weight with shape [k, 2n] and the logical N of the output y is half
* of the inner dimension of x2 (n = x2_inner / 2). In the fp4 scenario the inner dimension of x2 must
* therefore be a multiple of 4 (2n with an even n).
* @li The following are the supported data type combinations by platform.
*
* - Ascend 950PR&950DT products:
*\n
| x1          | x2          | bias         | x1_scale  | x2_scale  | y           | y_scale   |
| ----------- | ----------- | ------------ | --------- | --------- | ----------- | --------- |
| float8_e4m3 | float8_e4m3 | null/float32 | float8_e8m0 | float8_e8m0 | float8_e4m3 | float8_e8m0 |
| float8_e4m3 | float8_e4m3 | null/float32 | float8_e8m0 | float8_e8m0 | float8_e5m2 | float8_e8m0 |
| float8_e4m3 | float8_e5m2 | null/float32 | float8_e8m0 | float8_e8m0 | float8_e4m3 | float8_e8m0 |
| float8_e5m2 | float8_e4m3 | null/float32 | float8_e8m0 | float8_e8m0 | float8_e4m3 | float8_e8m0 |
| float8_e5m2 | float8_e4m3 | null/float32 | float8_e8m0 | float8_e8m0 | float8_e5m2 | float8_e8m0 |
| float8_e5m2 | float8_e5m2 | null/float32 | float8_e8m0 | float8_e8m0 | float8_e5m2 | float8_e8m0 |
| float4_e2m1 | float4_e2m1 | null/float32 | float8_e8m0 | float8_e8m0 | float4_e2m1 | float8_e8m0 |
*\n
*/
REG_OP(QuantMatmulSituQuant)
    .INPUT(x1, TensorType({DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1}))
    .INPUT(x2, TensorType({DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT32}))
    .OPTIONAL_INPUT(x1_scale, TensorType({DT_FLOAT8_E8M0}))
    .OPTIONAL_INPUT(x2_scale, TensorType({DT_FLOAT8_E8M0}))
    .OUTPUT(y, TensorType({DT_FLOAT8_E5M2, DT_FLOAT8_E4M3FN, DT_FLOAT4_E2M1}))
    .OUTPUT(y_scale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(transpose_x1, Bool, false)
    .ATTR(transpose_x2, Bool, false)
    .ATTR(group_size, Int, 0)
    .ATTR(situ_type, String, "situ")
    .ATTR(activate_left, Bool, true)
    .ATTR(beta, Float, 1.0)
    .ATTR(linear_beta, Float, 0.0)
    .ATTR(y_dtype, Int, DT_FLOAT8_E4M3FN)
    .ATTR(quant_mode, String, "mx")
    .ATTR(round_mode, String, "rint")
    .ATTR(scale_alg, Int, 0)
    .ATTR(dst_type_max, Float, 0.0)
    .OP_END_FACTORY_REG(QuantMatmulSituQuant)
} // namespace ge
