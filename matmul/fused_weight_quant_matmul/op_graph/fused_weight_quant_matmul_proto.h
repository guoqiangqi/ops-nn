/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef FUSED_WEIGHT_QUANT_MATMUL_PROTO_H
#define FUSED_WEIGHT_QUANT_MATMUL_PROTO_H
#include "graph/operator_reg.h"
namespace ge {
// NZ INT4 uses the explicit FRACTAL_NZ_C0_16 descriptor for 16x16 storage.
// FP32 per-group dequantization, FP16 Cube operands, shared auxiliary parameters.
// quant_offset is a reserved input and must be absent; UINT64 quant_scale packs scale+offset.
// Only x and weight broadcast across batch. 0 < antiquant_group_size < K.
REG_OP(FusedWeightQuantMatmul)
    .INPUT(x, TensorType({DT_FLOAT16}))
    .INPUT(weight, TensorType({DT_INT4}))
    .INPUT(antiquant_scale, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(antiquant_offset, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(quant_scale, TensorType({DT_UINT64}))
    .OPTIONAL_INPUT(quant_offset, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_INT8}))
    .ATTR(transpose_x, Bool, false)
    .ATTR(transpose_weight, Bool, false)
    .ATTR(antiquant_group_size, Int, 0)
    .ATTR(dtype, Int, -1)
    .ATTR(fused_op_type, String, "")
    .OP_END_FACTORY_REG(FusedWeightQuantMatmul)
} // namespace ge
#endif
