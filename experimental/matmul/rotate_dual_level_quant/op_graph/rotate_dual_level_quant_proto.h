/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_ROTATE_DUAL_LEVEL_QUANT_PROTO_H
#define OPS_ROTATE_DUAL_LEVEL_QUANT_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Ascend950 rotation, optional 32-element clamp, then 512/32 dual-level quantization.
 * x/rot: matching FP16/BF16 ND tensors. Ordinary shapes: x[...,N], rot[K,K]/[N/K,K,K].
 * Grouped shapes: x[M,N], group_list[E], rot[E,K,K]/[E,N/K,K,K], 1 <= E <= 1024.
 * K is 32/64/128/256 and divides N. group_list_type 0=cumsum, 1=counts.
 * alpha is optional BF16 [1], active only in (0,1). axis is the last dimension; trans=false.
 * level0_scale=amax512(z)/destination_max, where z is the rotated and optionally clamped result.
 * destination_max is 6/448/57344 for FP4_E2M1/FP8_E4M3FN/FP8_E5M2, respectively.
 * level1 applies existing MX quantization to normalized data, every 32 elements.
 * Reconstruction: z ~= level0_scale * level1_scale * y, broadcasting both scales along N.
 * Outputs: y has x's shape; FP32 level0_scale[...,ceil(N/512)];
 * E8M0 level1_scale[...,ceil(N/64),2]. Grouped uncovered rows of all outputs are preserved.
 * scale_alg: FP4 0/2, FP8 0/1. dst_type_max: [6,12] only for scale_alg=2, otherwise zero.
 * FP8 round_mode must be rint; FP4 supports rint/round/floor.
 * level0_block_size defaults to and only supports 512; level1_block_size defaults to and only supports 32.
 * Nonempty execution uses the Ascend950 Tensor dual-level kernel implementation.
 */
REG_OP(RotateDualLevelQuant)
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(rot, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(alpha, TensorType({DT_BF16}))
    .OPTIONAL_INPUT(group_list, TensorType({DT_INT64}))
    .OUTPUT(y, TensorType({DT_FLOAT4_E2M1, DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(level0_scale, TensorType({DT_FLOAT}))
    .OUTPUT(level1_scale, TensorType({DT_FLOAT8_E8M0}))
    .ATTR(y_dtype, Int, DT_FLOAT4_E2M1)
    .ATTR(axis, Int, -1)
    .ATTR(round_mode, String, "rint")
    .ATTR(scale_alg, Int, 0)
    .ATTR(dst_type_max, Float, 0.0)
    .ATTR(trans, Bool, false)
    .ATTR(group_list_type, Int, 0)
    .ATTR(level0_block_size, Int, 512)
    .ATTR(level1_block_size, Int, 32)
    .OP_END_FACTORY_REG(RotateDualLevelQuant)
} // namespace ge
#endif // OPS_ROTATE_DUAL_LEVEL_QUANT_PROTO_H
