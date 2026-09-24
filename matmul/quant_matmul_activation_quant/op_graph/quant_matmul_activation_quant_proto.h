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
 * @brief Fusion of QuantBatchMatmul, GELU/SwiGLU activation and dynamic MX quantization.
 *
 * @par Inputs:
 * @li x1: Required left matrix. The supported data types are FLOAT8_E4M3FN, FLOAT8_E5M2 and FLOAT4_E2M1.
 *     x1 is an ND tensor with rank 2 to 6. When transpose_x1 is false, its logical shape is
 *     (..., M, K); when transpose_x1 is true, its logical shape is (..., K, M). The leading batch
 *     dimensions are optional and are right-aligned for broadcasting.
 * @li x2: Required right matrix. The supported data types are FLOAT8_E4M3FN, FLOAT8_E5M2 and FLOAT4_E2M1.
 *     For ND format, x2 has rank 2 to 6 and its logical shape is (..., K, N) when transpose_x2 is
 *     false or (..., N, K) when transpose_x2 is true. FLOAT8_E5M2 x2 supports ND format only.
 *     FLOAT8_E4M3FN and FLOAT4_E2M1 x2 can also use FRACTAL_NZ (WeightNZ) format with rank 4 to 8:
 *     (batch, k1, n1, n0, k0) when transpose_x2 is true (k0 = 32, n0 = 16), or
 *     (batch, n1, k1, k0, n0) when transpose_x2 is false (k0 = 16, n0 = 32). For WeightNZ,
 *     ceil(K / k0) = k1 and ceil(N / n0) = n1.
 * @li bias: Optional FLOAT32 ND tensor. Its shape is [N], or [B, 1, N] when the output rank is 3.
 *     N is the pre-activation matrix width. In the SwiGLU case bias is applied before the split and
 *     therefore has width N, not N/2.
 * @li x1_scale: Optional FLOAT8_E8M0 ND tensor in the graph schema. It is required for MX execution.
 *     Its shape is (..., M, ceil(K / 64), 2) when transpose_x1 is false and
 *     (..., ceil(K / 64), M, 2) when transpose_x1 is true. The batch prefix must match x1.
 * @li x2_scale: Optional FLOAT8_E8M0 ND tensor in the graph schema. It is required for MX execution.
 *     Its shape is (..., ceil(K / 64), N, 2) when transpose_x2 is false and
 *     (..., N, ceil(K / 64), 2) when transpose_x2 is true. The batch prefix must match x2.
 *
 * @par Attributes:
 * @li transpose_x1: Bool indicating whether the last two axes of x1 are transposed. Default: false.
 * @li transpose_x2: Bool indicating whether the last two axes of x2 are transposed. Default: false.
 * @li group_size: MX dequantization group size packed as
 *     group_size = group_size_k | (group_size_n << 16) | (group_size_m << 32). The low 48 bits
 *     are effective. 0 (default) is inferred as [group_size_m, group_size_n, group_size_k] = [1, 1, 32];
 *     the only explicit value is 4295032864, which encodes [1, 1, 32].
 * @li activation_type: Activation function. Supported values are "gelu_tanh" (default), "gelu_erf"
 *     and "swiglu".
 * @li y_dtype: Output data type. It must match x1 for both GELU and SwiGLU.
 * @li quant_mode: Quantization mode. Only "mx" is supported; default: "mx".
 * @li round_mode: Conversion rounding mode. FP8 supports only "rint"; FP4 supports "rint", "floor"
 *     and "round". Default: "rint".
 * @li scale_alg: Output MX scale algorithm: 0 (OCP), 1 (cuBLAS/BLAS) or 2 (dynamic data-type range).
 *     FP8 supports 0 and 1; FP4 supports 0 and 2. Default: 0.
 * @li dst_type_max: Maximum value used by scale_alg = 2. It is ignored for scale_alg 0/1. For
 *     scale_alg = 2, valid values are 0.0 or a value in [6.0, 12.0]. Default: 0.0.
 *
 * @par Outputs:
 * @li y: Quantized matrix-multiplication and activation result. It is an ND tensor with the same
 *     data type as x1. Its shape is (..., M, N) for GELU and (..., M, N / 2) for SwiGLU.
 * @li y_scale: FLOAT8_E8M0 ND tensor. If H is the last dimension of y, its shape is
 *     (..., M, ceil(H / 64), 2). Each 64-element storage group contains two 32-element MX
 *     quantization groups; its rank is rank(y) + 1, all other dimensions follow y, and a final
 *     incomplete group is padded according to the MX format.
 *     Empty tensors are not supported.
 *
 * @par Computation:
 * @li MX matmul computes
 *     matmulOut[m,n] = sum_j((sum_k(x1Slice * x2Slice)) *
 *     (x1Scale[m / gsM,j] * x2Scale[j,n / gsN])) + bias[n], where gsM, gsN and gsK are
 *     group_size_m, group_size_n and group_size_k, j ranges over ceil(K / gsK), and the final
 *     K slice may be shorter than gsK.
 * @li "gelu_tanh" computes
 *     0.5 * matmulOut * (1 + tanh(sqrt(2 / pi) * (matmulOut + 0.044715 * matmulOut^3))).
 *     "gelu_erf" computes 0.5 * matmulOut * (1 + erf(matmulOut / sqrt(2))).
 * @li "swiglu" requires a positive pre-activation N divisible by 64. After bias is added to the
 *     complete FP32 matmul result, it splits the last axis as [gate | linear] and computes
 *     SiLU(gate) * linear. The result is rounded to BF16 with round-to-nearest-even before MX
 *     quantization, and the output width is N / 2.
 * @li For scale_alg = 0, each 32-element group uses an OCP shared exponent. For scale_alg = 1,
 *     FP8 only, the group scale is based on the target FP8 maximum finite value and the E8M0
 *     exponent is rounded up. For scale_alg = 2, FP4 only, the dynamic data-type-range algorithm
 *     uses dst_type_max when it is nonzero. The OCP maximum-exponent constants are 8 for
 *     FLOAT8_E4M3FN, 15 for FLOAT8_E5M2 and 2 for FLOAT4_E2M1.
 *
 * @attention Constraints:
 * @li The operator is supported on Ascend 950PR/Ascend 950DT (DAV_3510). Concrete execution
 *     dimensions are positive; x1 and ND x2 ranks are 2 to 6, WeightNZ x2 rank is 4 to 8;
 *     K dimensions must match, and batch dimensions are right-aligned and broadcastable.
 * @li x1, x1_scale, x2_scale, bias, y and y_scale use ND format. x2 may use ND or FRACTAL_NZ;
 *     when x2 is ND, x1 must also be ND. Non-contiguous tensors are supported only for a
 *     last-two-axis transpose view. For WeightNZ, the logical K and N dimensions cannot be 1.
 * @li The input/output data type combinations supported on Ascend 950 are:
 *     | x1            | x2            | x1_scale   | x2_scale   | bias         | y             | y_scale       |
 *     | FLOAT8_E4M3FN | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E4M3FN | FLOAT8_E8M0   |
 *     | FLOAT8_E5M2   | FLOAT8_E4M3FN | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E5M2   | FLOAT8_E8M0   |
 *     | FLOAT8_E5M2   | FLOAT8_E5M2   | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E5M2   | FLOAT8_E8M0   |
 *     | FLOAT8_E4M3FN | FLOAT8_E5M2   | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT8_E4M3FN | FLOAT8_E8M0   |
 *     | FLOAT4_E2M1   | FLOAT4_E2M1   | FLOAT8_E8M0 | FLOAT8_E8M0 | null/FLOAT32 | FLOAT4_E2M1   | FLOAT8_E8M0   |
 * @li x2 FLOAT8_E5M2 is ND-only. SwiGLU supports only the FP8 combinations, requires ND x1,
 *     ND scales/outputs/bias, and permits ND x2 or E4M3FN FRACTAL_NZ x2. SwiGLU requires
 *     transpose_x1 = false, round_mode = "rint", scale_alg = 0 or 1, and N > 0 divisible by 64.
 * @li MXFP4 (x1, x2 and y are FLOAT4_E2M1) requires K > 2, even inner axes for packed values,
 *     and an even N dimension of y. It supports scale_alg = 0 or 2; scale_alg = 2 requires
 *     dst_type_max = 0.0 or [6.0, 12.0], and round_mode may be "rint", "floor" or "round".
 *     For MXFP4 WeightNZ, transpose_x1 must be false.
 * @li The MX scale tensors must have the exact shapes described above and a final dimension of 2.
 *     The output y_scale follows the same two-32-element-group storage rule.
 *
 * @par Ascend 950 AI Processor:
 * @li This operator is currently enabled only for Ascend 950PR and Ascend 950DT. The hardware
 *     supports ND matrices and WeightNZ (FRACTAL_NZ) weights; all scale, bias and output tensors
 *     remain ND.
 * @li For ND matrices, the representative MX shape combinations are:
 *     | transpose_x1 | transpose_x2 | x1 shape       | x2 shape       | x1_scale shape              | x2_scale shape |
 *     | false        | false        | (..., M, K)    | (..., K, N)    | (..., M, ceil(K/64), 2)     | (..., ceil(K/64),
 * N, 2)     | | false        | true         | (..., M, K)    | (..., N, K)    | (..., M, ceil(K/64), 2)     | (..., N,
 * ceil(K/64), 2)     | | true         | false        | (..., K, M)    | (..., K, N)    | (..., ceil(K/64), M, 2)     |
 * (..., ceil(K/64), N, 2)     | | true         | true         | (..., K, M)    | (..., N, K)    | (..., ceil(K/64), M,
 * 2)     | (..., N, ceil(K/64), 2)     | In all rows, the output is (..., M, H), where H = N for GELU and H = N/2 for
 * SwiGLU, and group_size is [1, 1, 32] (or 0, which is inferred to that value).
 * @li For WeightNZ x2, use the layouts described in the x2 input above. The x2 scale remains
 *     an ND tensor in logical (K, N) or (N, K) order. x2 FLOAT8_E5M2 does not support WeightNZ.
 * @li The supported MX type pairs are FP8/FP8 (including E4M3FN and E5M2 combinations listed
 *     above) and FP4/FP4. SwiGLU is FP8-only; scale_alg and round_mode restrictions are as stated
 *     above.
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
