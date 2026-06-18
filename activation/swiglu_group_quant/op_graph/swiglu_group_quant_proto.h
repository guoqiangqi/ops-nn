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
 * \file swiglu_group_quant_proto.h
 * \brief Operator prototype definition for SwiGLU Group Dynamic Quant
 */
#ifndef OPS_BUILT_IN_OP_PROTO_INC_SWIGLU_GROUP_QUANT_PROTO_H_
#define OPS_BUILT_IN_OP_PROTO_INC_SWIGLU_GROUP_QUANT_PROTO_H_

#include "graph/operator_reg.h"

namespace ge{
    /**
    * @brief Fused SwiGLU activation with group dynamic quantization.

    * @par Inputs:
    * Three inputs, including:
    * @li x: A tensor of shape [tokens, 2H] or [B, S, 2H]. Type is bfloat16, float16, float32.
    * @li topk_weight: An optional tensor of shape [tokens, 1]. Type matches x.
    * @li group_index: An optional tensor of shape [num_groups]. Type is int64.

    * @par Outputs:
    * Two outputs, including:
    * @li yOut: A tensor of shape [tokens, H]. Type is uint8 (hifloat8 storage) or int8.
    * @li scaleOut: A tensor of shape [1] or [num_groups]. Type is float32.

    * @par Attributes:
    * Four attributes, including:
    * @li clamp_value: A float. The clamp threshold, default is 0.0 (no clamp).
    * @li dst_type_max_finite: A float. The max finite value of the target quantization type.
    * @li eps: A float. Epsilon to prevent scale from being zero, default is 1e-8.
    * @li round_mode: A string. The rounding mode for hif8 cast: "round" or "hybrid", default is "hybrid".

    * @attention Constraints:
    * The last dimension of x must be even (2H). The last dimension of yOut is H = 2H/2.
    */
    REG_OP(SwigluGroupQuant)
        .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
        .OPTIONAL_INPUT(topk_weight, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
        .OPTIONAL_INPUT(group_index, TensorType({DT_INT64}))
        .OUTPUT(yOut, TensorType({DT_HIFLOAT8}))
        .OUTPUT(scaleOut, TensorType({DT_FLOAT}))
        .ATTR(clamp_value, Float, 0.0)
        .ATTR(dst_type_max_finite, Float, 448.0)
        .ATTR(eps, Float, 1e-8)
        .ATTR(round_mode, String, "hybrid")
        .OP_END_FACTORY_REG(SwigluGroupQuant)
}
#endif  // OPS_BUILT_IN_OP_PROTO_INC_SWIGLU_GROUP_QUANT_PROTO_H_