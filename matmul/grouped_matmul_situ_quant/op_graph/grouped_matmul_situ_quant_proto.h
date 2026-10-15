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
 * Fused MoE MXFP8 x MXFP4 grouped matmul + SituMxQuant.
 *
 * Inputs:
 *   x             (totalM, K) FLOAT8_E4M3FN ND.
 *   weight        (E, K, N) FLOAT4_E2M1 FRACTAL_NZ.
 *   deq_scale     (E,N,K/64,2) FLOAT8_E8M0 NCHW (scaleB).
 *   per_token_scale (totalM,K/64,2) FLOAT8_E8M0 ND (scaleA).
 *   group_list    (E,) INT64 ND - length type when group_list_type=1.
 * Outputs:
 *   y             (totalM, N/2) FLOAT8_E4M3FN ND.
 *   y_scale       (totalM, ceil((N/2)/64), 2) FLOAT8_E8M0 ND.
 * Attributes:
 *   beta (Float, 4.0), linear_beta (Float, 25.0), activate_left (Bool, true),
 *   group_list_type (Int, 1).
 *
 * Computation:
 *   gmmOut = bf16(MXGMM(x, weight, scaleA, scaleB))
 *   gate = gmmOut[:, :N/2], up = gmmOut[:, N/2:]   (activate_left = true)
 *   upLimited = linearBeta > 0 ? linearBeta * tanh(up / linearBeta) : up
 *   yF32 = beta * tanh(gate / beta) * sigmoid(gate) * upLimited
 *   sharedExp[m,g] = floor(log2(max_{32 values}|yF32|)) - emax(E4M3)
 *   yScale = 2^sharedExp (E8M0); y = cast_E4M3_RINT(yF32 / yScale)
 * There is no bias input.
 */
REG_OP(GroupedMatmulSituQuant)
    .INPUT(x, TensorType({DT_FLOAT8_E4M3FN}))
    .INPUT(weight, TensorType({DT_FLOAT4_E2M1}))
    .INPUT(deq_scale, TensorType({DT_FLOAT8_E8M0}))
    .INPUT(per_token_scale, TensorType({DT_FLOAT8_E8M0}))
    .INPUT(group_list, TensorType({DT_INT64}))
    .OUTPUT(y, TensorType({DT_FLOAT8_E4M3FN}))
    .OUTPUT(y_scale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(beta, Float, 4.0)
    .ATTR(linear_beta, Float, 25.0)
    .ATTR(activate_left, Bool, true)
    .ATTR(group_list_type, Int, 1)
    .OP_END_FACTORY_REG(GroupedMatmulSituQuant)
} // namespace ge

#endif // OPS_PROTO_GROUPED_MATMUL_SITU_QUANT_H
