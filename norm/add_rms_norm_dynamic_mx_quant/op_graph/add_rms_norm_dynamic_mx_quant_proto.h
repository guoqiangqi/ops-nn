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
 * \file add_rms_norm_dynamic_mx_quant_proto.h
 * \brief
 */

#ifndef NORM_ADD_RMS_NORM_DYNAMIC_MX_QUANT_PROTO_H_
#define NORM_ADD_RMS_NORM_DYNAMIC_MX_QUANT_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Performs Add + RMS Normalization followed by dynamic MX quantization.
* Computes x = x1 + x2, applies RMS normalization with gamma/beta, then quantizes
* the normalized result using block-wise MX scaling factors along the last axis.

* @par Inputs:
* @li x1: First input tensor of type float16 or bfloat16. Shape supports 1-8 dimensions.
* @li x2: Second input tensor with same shape and dtype as x1.
* @li gamma: Weight tensor for RMS normalization. Supports float16, bfloat16, or float32.
* @li beta: Optional bias tensor for normalization. Same dtype as gamma.

* @par Attributes:
* @li epsilon: An optional float for numerical stability in RMS norm. Defaults to 1e-6.
* @li scale_alg: An optional int. The algorithm for the scale in quantization. Defaults to 0.
* @li round_mode: An optional string. Defaults to "rint".
* @li dst_type: An optional int. Declare the output y dtype. Support FLOAT4_E2M1, FLOAT4_E1M2,
* FLOAT8_E4M3FN or FLOAT8_E5M2. Defaults to FLOAT4_E2M1 (40).

* @par Outputs:
* @li y: Quantized output tensor. Same shape as x1.
* @li x: The sum x1 + x2 output tensor. Same shape and dtype as x1.
* @li mxscale: An output tensor of type FLOAT8_E8M0. Block-wise scaling factors.
* @li rstd: Output tensor of type FLOAT32. Root-mean-square reciprocal per row.

* @attention Constraints:
* @li x1 and x2 must have the same shape and dtype.
* @li gamma shape must match the last dimensions of x1.
* @li When dst_type is DT_FLOAT8_E5M2 or DT_FLOAT8_E4M3FN, round_mode only supports "rint".
* @li Only supported on Ascend 950 series.

* @par Third-party framework compatibility
* It is a custom operator. It has no corresponding operator in Caffe, ONNX, TensorFlow, or PyTorch.
*/
REG_OP(AddRmsNormDynamicMxQuant)
    .INPUT(x1, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(x2, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(gamma, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OPTIONAL_INPUT(beta, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT4_E2M1, DT_FLOAT4_E1M2, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OUTPUT(mxscale, TensorType({DT_FLOAT8_E8M0}))
    .OUTPUT(rstd, TensorType({DT_FLOAT}))
    .ATTR(epsilon, Float, 1e-6)
    .ATTR(scale_alg, Int, 0)
    .ATTR(round_mode, String, "rint")
    .ATTR(dst_type, Int, 40)
    .ATTR(output_rstd, Bool, false)
    .OP_END_FACTORY_REG(AddRmsNormDynamicMxQuant)

} // namespace ge

#endif // NORM_ADD_RMS_NORM_DYNAMIC_MX_QUANT_PROTO_H_
