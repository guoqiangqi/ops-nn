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
 * \file grouped_situ_mx_quant_proto.h
 * \brief GroupedSituMxQuant operator prototype (GE graph IR).
 *
 * Fusion of sparse SiTU gated activation (expert_tokens decides the valid rows)
 * and MXFP8 (e4m3fn, group_size=32) tail-axis dynamic quantization.
 */

#ifndef GROUPED_SITU_MX_QUANT_PROTO_H_
#define GROUPED_SITU_MX_QUANT_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
 * @brief Fused sparse SiTU activation and MXFP8 tail-axis quantization.
 *
 * @par Inputs:
 * @li x: An input tensor of type float16 or bfloat16. The last dimension
 * (2*EPR) holds the gate/up halves concatenated (gate = first half, up = second
 * half) and must be even.
 * @li expert_tokens: An int64 tensor listing the token count of each expert;
 * the sum clamped to the row count of x decides the number of valid rows.
 *
 * @par Attributes:
 * @li beta: An optional float. SiTU gate-branch beta parameter. Must be greater
 * than 0. Defaults to 1.0.
 * @li alpha: An optional float. SiTU up-branch alpha parameter. Must be greater
 * than 0. Defaults to 1.0.
 * @li high_precision: An optional bool. When false (default), the activation
 * result is round-tripped through the input dtype (round-to-input), matching
 * the npu_situ_and_mul_sparse chain bit-exactly; when true, fp32 precision is
 * kept until the final quantization cast.
 *
 * @par Outputs:
 * @li y: Quantized activation of type float8_e4m3fn, shape = x.shape with the
 * last dimension halved.
 * @li mxscale: Per-group e8m0 scale of type float8_e8m0, interleaved layout
 * shape = x.shape[:-1] + [ceil(ceil(EPR/32)/2), 2].
 *
 * @par Constraints:
 * @li x last dimension must be even.
 * @li beta and alpha must be greater than 0.
 *
 * @par Third-party framework compatibility
 * It is a custom operator. It has no corresponding operator in Caffe, ONNX,
 * TensorFlow, or PyTorch.
 */
REG_OP(GroupedSituMxQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(expert_tokens, TensorType({DT_INT64}))
    .OUTPUT(y, TensorType({DT_FLOAT8_E4M3FN}))
    .OUTPUT(mxscale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(beta, Float, 1.0f)
    .ATTR(alpha, Float, 1.0f)
    .ATTR(high_precision, Bool, false)
    .OP_END_FACTORY_REG(GroupedSituMxQuant)

} // namespace ge

#endif // GROUPED_SITU_MX_QUANT_PROTO_H_
