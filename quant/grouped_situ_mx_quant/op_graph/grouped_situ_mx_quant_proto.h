/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file grouped_situ_mx_quant_proto.h
 * \brief GroupedSituMxQuant operator prototype (GE graph mode IR registration),
 *        ported from cann-recipes-infer GroupedSituMxQuant.
 */

#ifndef GROUPED_SITU_MX_QUANT_PROTO_H_
#define GROUPED_SITU_MX_QUANT_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
 * @brief Sparse SiTU gated activation fused with MXFP8 (e4m3fn, group_size=32)
 * tail-axis dynamic quantization for grouped (MoE) rows.
 *
 * The op is bit-identical to the two small ops chained:
 * npu_situ_and_mul_sparse -> npu_dynamic_mx_quant(dst=e4m3fn).
 *
 * @par Inputs:
 * @li x: An input tensor of type float16 or bfloat16. The last dimension holds the
 * concatenated gate/up halves (2*EPR) and must be positive and even (EPR in [128, 3072]).
 * @li weight: An optional float32 tensor of per-token scalar scales, length N
 * (= totalRows, global row index). Present: act = T(fp32(act) * w[row]) is
 * applied between activation and quantization. Absent: no scaling.
 * @li expert_tokens: An optional int64 tensor. Present: each element is the token
 * (row) count of the corresponding expert; the kernel sums them to get the number of
 * valid rows, and rows beyond sum(expert_tokens) are padding that stay untouched.
 * Absent: whole-tensor mode - ALL rows are processed (validRows = totalRows).
 *
 * @par Attributes:
 * @li beta: An optional float. SiTU gate-branch beta parameter. Must be greater than 0.
 * Defaults to 1.0.
 * @li alpha: An optional float. SiTU up-branch parameter (up = alpha * tanh(up/alpha)).
 * Must be greater than 0. Defaults to 1.0.
 * @li high_precision: An optional bool. Activation round-trip switch: when false the
 * activation branches are rounded to the input dtype before multiplying; when true the
 * fp32 intermediates are kept. Defaults to false.
 *
 * @par Outputs:
 * @li y: Quantized output, dtype float8_e4m3fn. Shape is x.shape[:-1] + [EPR].
 * @li mxscale: MX scale factors, dtype float8_e8m0. Shape is x.shape[:-1] +
 * [ceil(ceil(EPR/32)/2), 2].
 *
 * @par Constraints:
 * @li x last dimension must be positive and even; EPR = x.shape[-1] / 2.
 * @li EPR must not exceed 3072 (whole-row chunk cap).
 * @li beta and alpha must be greater than 0.
 * @li Empty tensors are not supported.
 *
 * @par Third-party framework compatibility
 * It is a custom operator. It has no corresponding operator in Caffe, ONNX, TensorFlow, or PyTorch.
 */
REG_OP(GroupedSituMxQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(expert_tokens, TensorType({DT_INT64}))
    .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT8_E4M3FN}))
    .OUTPUT(mxscale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(beta, Float, 1.0f)
    .ATTR(alpha, Float, 1.0f)
    .ATTR(high_precision, Bool, false)
    .ATTR(activate_left, Bool, false)
    .OP_END_FACTORY_REG(GroupedSituMxQuant)

} // namespace ge

#endif // GROUPED_SITU_MX_QUANT_PROTO_H_
