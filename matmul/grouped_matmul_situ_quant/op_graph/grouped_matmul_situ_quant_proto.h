/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file grouped_matmul_situ_quant_proto.h
 * \brief GE graph prototype of GroupedMatmulSituQuant (documentation-focused; the runtime
 *        registration lives in op_host/grouped_matmul_situ_quant_def.cpp).
 */
#ifndef OPS_PROTO_GROUPED_MATMUL_SITU_QUANT_H
#define OPS_PROTO_GROUPED_MATMUL_SITU_QUANT_H

#include "graph/operator_reg.h"

namespace ge {
/*
 * Fused MoE W4A8 grouped matmul + Situ activation + per-row dynamic INT8 quantization.
 *
 * Inputs:
 *   x             (totalM, K) INT8 ND - MoE-concatenated activations.
 *   weight        (E, K, N) INT4/INT8 FRACTAL_NZ - INT4 payload is the legacy
 *                 C0=64 KN-NZ int4 layout (torch int32 5D (E, ceil(N/64), ceil(K/16), 16, 8)
 *                 carrier reinterpreted as INT4, no byte movement). INT8 payload is the
 *                 pre-expanded C0=32 NZ layout and bypasses per-call preprocessing.
 *   deq_scale     (E, 1, N) UINT64 ND - fp32 scale in the low 32 bits, KGroupCount = 1.
 *   per_token_scale (totalM,) FLOAT ND.
 *   group_list    (E,) INT64 ND - length type when group_list_type=1.
 * Outputs:
 *   y             (totalM, N/2) INT8 ND.
 *   y_scale       (totalM,) FLOAT ND - absmax / 127 per row.
 * Attributes:
 *   beta (Float, 4.0), linear_beta (Float, 25.0), activate_left (Bool, true),
 *   group_list_type (Int, 1).
 *
 * Computation:
 *   gmmOut[m, n] = bf16( half(sum_k x[m,k]*w8[e,k,n] * deqScaleF32[e,n]) * perTokenScale[m] )
 *   gate = gmmOut[:, :N/2], up = gmmOut[:, N/2:]   (activate_left = true)
 *   yF32 = beta * tanh(gate / beta) * sigmoid(gate) * linearBeta * tanh(up / linearBeta)
 *   yScale[m] = max_n |yF32[m, n]| / 127 (1.0 when the row is all zero)
 *   y = rint(yF32 / yScale)  (three-hop cast: F32->I32 RINT -> F16 ROUND -> I8 TRUNC)
 * There is no bias input: on the INT4->INT8 unpack route the bias is folded into the
 * upstream MSD weightAssistMatrix.
 */
REG_OP(GroupedMatmulSituQuant)
    .INPUT(x, TensorType({DT_INT8, DT_FLOAT8_E4M3FN}))
    .INPUT(weight, TensorType({DT_INT4, DT_INT8, DT_FLOAT4_E2M1}))
    .INPUT(deq_scale, TensorType({DT_UINT64, DT_FLOAT8_E8M0}))
    .INPUT(per_token_scale, TensorType({DT_FLOAT, DT_FLOAT8_E8M0}))
    .INPUT(group_list, TensorType({DT_INT64}))
    .OUTPUT(y, TensorType({DT_INT8}))
    .OUTPUT(y_scale, TensorType({DT_FLOAT}))
    .ATTR(beta, Float, 4.0)
    .ATTR(linear_beta, Float, 25.0)
    .ATTR(activate_left, Bool, true)
    .ATTR(group_list_type, Int, 1)
    .OP_END_FACTORY_REG(GroupedMatmulSituQuant)
} // namespace ge

#endif // OPS_PROTO_GROUPED_MATMUL_SITU_QUANT_H
