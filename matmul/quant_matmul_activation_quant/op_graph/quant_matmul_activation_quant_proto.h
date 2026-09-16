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
 * \file quant_matmul_activation_quant_proto.h
 * \brief Graph interface for MX matmul, GELU/SwiGLU and MX quantization.
 */
#ifndef OPS_QUANT_MATMUL_ACTIVATION_QUANT_PROTO_H_
#define OPS_QUANT_MATMUL_ACTIVATION_QUANT_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Fuses MX matmul, GELU/SwiGLU and dynamic MX quantization.
 *
 * @note This is the GE graph contract. Shapes below are logical/original input
 * shapes; transpose_x1/transpose_x2 are explicit graph attributes, and the
 * packed WeightNZ storage shape is described separately from the logical view.
 *
 * @par Inputs:
 * @li x1: Required ND tensor, rank 2-6. With transpose_x1=false its view shape
 *     is (..., M, K); with transpose_x1=true it is (..., K, M).
 * @li x2: Required tensor of rank 2-6 in the graph view. With transpose_x2=false
 *     its logical shape is (..., K, N); with transpose_x2=true it is (..., N, K).
 *     x2 is ND or FRACTAL_NZ (WeightNZ); FLOAT8_E5M2 x2 is ND-only. For NZ,
 *     the packed storage descriptor is separate from this logical view and has
 *     rank 4-8. For FLOAT8_E4M3FN, its last four dimensions are
 *     (..., n1, k1, 16, 32) when transpose_x2=false and
 *     (..., k1, n1, 16, 32) when transpose_x2=true. For FLOAT4_E2M1, the
 *     corresponding layouts are (..., n1, k1, 16, 64) and
 *     (..., k1, n1, 16, 64). Thus the non-transposed layout uses
 *     k1=ceil(K/16), n1=ceil(N/32) for FP8 and n1=ceil(N/64) for FP4;
 *     the transposed layout uses k1=ceil(K/32) (FP8) or ceil(K/64) (FP4),
 *     and n1=ceil(N/16).
 * @li bias: Optional FLOAT32 ND tensor, shape (N,) or (B, 1, N) when the
 *     broadcast output rank is 3. N is the pre-activation width; SwiGLU uses
 *     this full width before splitting it.
 * @li x1_scale: Schema-optional FLOAT8_E8M0 ND tensor (required by the MX
 *     execution path). Shape (..., M, ceil(K/64), 2) for transpose_x1=false,
 *     or (..., ceil(K/64), M, 2) for transpose_x1=true.
 * @li x2_scale: Schema-optional FLOAT8_E8M0 ND tensor (required by the MX
 *     execution path). Shape (..., ceil(K/64), N, 2) for transpose_x2=false,
 *     or (..., N, ceil(K/64), 2) for transpose_x2=true.
 *     Scale batch prefixes follow their corresponding input view.
 *
 * @par Attributes:
 * @li transpose_x1/transpose_x2: Explicit graph shape orientation flags;
 *     default false.
 * @li group_size: Packed as group_size_k | (group_size_n << 16) |
 *     (group_size_m << 32). 0 means [1, 1, 32]; the supported explicit value
 *     for MX is 4295032864 ([1, 1, 32]).
 * @li activation_type: "gelu_tanh" (default), "gelu_erf" or "swiglu".
 * @li y_dtype: Output data type. Supported execution combinations require it
 *     to match x1 (including SwiGLU).
 * @li quant_mode: "mx" only (default).
 * @li round_mode: "rint" for FP8; "rint", "floor" or "round" for FP4.
 * @li scale_alg: 0 or 1 for FP8; 0 or 2 for FP4 (default 0).
 * @li dst_type_max: Used only by scale_alg=2; valid values are 0 or [6, 12].
 *
 * @par Outputs:
 * @li y: ND quantized result, logical shape (..., M, N) for GELU and
 *     (..., M, N/2) for SwiGLU. FP4 packing is represented by its storage
 *     dtype/format rather than by changing this graph view shape.
 * @li y_scale: ND FLOAT8_E8M0 tensor with shape (..., M, ceil(H/64), 2),
 *     where H is the last dimension of y. The final dimension stores two
 *     32-element MX groups; empty tensors are unsupported.
 *
 * @par Constraints:
 * @li K must match and batch prefixes broadcast after right alignment. x1,
 *     scales, bias and outputs are ND; x2 may be ND or FRACTAL_NZ. Logical
 *     input ranks are 2-6; NZ storage rank is 4-8.
 * @li Supported MX dtype combinations (SwiGLU uses the FP8 rows):
 *     | x1              | x2              | x1_scale     | x2_scale     | bias           | y               | y_scale     |
 *     |-----------------|-----------------|--------------|--------------|----------------|-----------------|-------------|
 *     | FLOAT8_E4M3FN   | FLOAT8_E4M3FN   | FLOAT8_E8M0  | FLOAT8_E8M0  | null/FLOAT32   | FLOAT8_E4M3FN   | FLOAT8_E8M0 |
 *     | FLOAT8_E5M2     | FLOAT8_E4M3FN   | FLOAT8_E8M0  | FLOAT8_E8M0  | null/FLOAT32   | FLOAT8_E5M2     | FLOAT8_E8M0 |
 *     | FLOAT8_E5M2     | FLOAT8_E5M2     | FLOAT8_E8M0  | FLOAT8_E8M0  | null/FLOAT32   | FLOAT8_E5M2     | FLOAT8_E8M0 |
 *     | FLOAT8_E4M3FN   | FLOAT8_E5M2     | FLOAT8_E8M0  | FLOAT8_E8M0  | null/FLOAT32   | FLOAT8_E4M3FN   | FLOAT8_E8M0 |
 *     | FLOAT4_E2M1     | FLOAT4_E2M1     | FLOAT8_E8M0  | FLOAT8_E8M0  | null/FLOAT32   | FLOAT4_E2M1     | FLOAT8_E8M0 |
 *     FLOAT8_E5M2 x2 does not use WeightNZ; SwiGLU is FP8-only and allows ND
 *     x2 or E4M3FN WeightNZ x2.
 * @li SwiGLU requires transpose_x1=false, positive pre-activation N divisible
 *     by 64, round_mode="rint", and scale_alg 0 or 1. Bias is added before
 *     the [gate | linear] split, then SiLU(gate) * linear is quantized.
 * @li MXFP4 is GELU-only. It requires K>2, an even x1 reduction/inner axis
 *     and an even x2 reduction/inner axis after applying the transpose flags,
 *     plus an even output N for FP4 packing. For WeightNZ it also requires
 *     transpose_x1=false. It supports scale_alg 0/2 and the FP4 rounding
 *     modes above.
 *
 * @see docs/aclnnQuantMatmulActivationQuant.md
 * @see docs/aclnnQuantMatmulActivationQuantWeightNz.md
 */
REG_OP(QuantMatmulActivationQuant)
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
    .ATTR(activation_type, String, "gelu_tanh")
    .ATTR(y_dtype, Int, DT_FLOAT8_E4M3FN)
    .ATTR(quant_mode, String, "mx")
    .ATTR(round_mode, String, "rint")
    .ATTR(scale_alg, Int, 0)
    .ATTR(dst_type_max, Float, 0.0)
    .OP_END_FACTORY_REG(QuantMatmulActivationQuant)
} // namespace ge

#endif // OPS_QUANT_MATMUL_ACTIVATION_QUANT_PROTO_H_
