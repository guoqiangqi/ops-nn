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
 * @brief Fused MX quantized batch matmul, GELU/SwiGLU and dynamic MX quantization.
 *
 * @par Inputs:
 * x1/x2 are rank-2 through rank-6 matrices with broadcastable batch prefixes.
 * Both inputs are FP8 (E4M3FN/E5M2), or both are FLOAT4_E2M1 for GELU.
 * x1 uses ND. x2 supports ND or the existing WeightNZ combinations; WeightNZ x2 is E4M3FN for SwiGLU.
 * The two E8M0 scale inputs are required in MX mode, with matching input batch prefixes.
 * Each pair of K-axis scales is stored as a final dimension of 2 (ceil(K/64) pairs).
 * Optional bias is FP32 [N], or [B,1,N] when the broadcast output has rank 3.
 * It is added to the full pre-activation matrix before any SwiGLU split.
 *
 * @par Attributes:
 * activation_type: gelu_tanh (default), gelu_erf, or swiglu.
 * transpose_x1/transpose_x2 interpret the final two input axes; default false.
 * SwiGLU requires transpose_x1=false; transpose_x2 may be true or false for both ND and WeightNZ x2.
 * group_size: 0 (default) or packed [1,1,32], encoded as 4295032864.
 * quant_mode: mx. FP8 requires round_mode=rint and scale_alg=0 (OCP) or 1 (BLAS).
 * GELU FLOAT4_E2M1 supports rint/floor/round and scale_alg=0 or 2; for algorithm 2,
 * dst_type_max is 0 (default) or a value in [6,12].
 * SwiGLU y_dtype selects the FP8 output format independently of x1/x2; GELU requires the x1 dtype.
 *
 * @par Outputs:
 * GELU: y is [...,M,N]; SwiGLU: y is [...,M,N/2], requiring positive even N.
 * SwiGLU computes SiLU(C[..., :N/2]) * C[..., N/2:] in FP32, rounds the activation result to BF16 with
 * round-to-nearest-even, and then performs MX quantization.
 * y_scale is E8M0 [...,M,ceil(outputN/64),2], where outputN is the width of y.
 * Both outputs are ND. Empty tensors are unsupported.
 *
 * @attention SwiGLU supports only MXFP8 on Ascend950 / DAV_3510.
 * It does not support MXFP4, transpose_x1=true, or scale_alg=2.
 * See docs/aclnnQuantMatmulActivationQuant.md and docs/aclnnQuantMatmulActivationQuantWeightNz.md for the
 * SwiGLU input/output contract.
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
