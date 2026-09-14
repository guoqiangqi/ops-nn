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
 * \file swiglu_group_quant_grad_with_dual_axis_proto.h
 * \brief Fused clipped SwiGLU backward and dual-axis MX quantization operator prototype
 */
#ifndef OPS_ACTIVATION_SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS_PROTO_H_
#define OPS_ACTIVATION_SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Fused clipped SwiGLU backward and dual-axis MX quantization operator.

* @par Inputs:
* @li grad_y: Gradient input tensor. Type is float16 or bfloat16, format is ND.
* @li x: Forward input tensor. Type is float16 or bfloat16, format is ND.
* @li weight: Optional tensor. topk weight tensor. Type is float32, has format ND.
* @li y_origin: Optional forward activation tensor. Its type and shape match grad_y..
* @li group_index: Optional tensor. Cumulative group endpoints for MX quantization. Type is int64, has format ND.

* @par Attributes:
* @li clamp_limit: Optional float. Clamp value for gradient mask, default is -1.0 (no clamp).
*     If set to a positive value, clamps SwiGLU inputs before activation. Must be -1.0 or > 0.

* @par Outputs:
* @li y1, mxscale1, y2, mxscale2: Dual-axis quantized gradients and scales.
* @li grad_weight: Weight gradient when weight and y_origin are provided.
*/
REG_OP(SwigluGroupQuantGradWithDualAxis)
    .INPUT(grad_y, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(x, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(y_origin, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(group_index, TensorType({DT_INT64}))
    .OUTPUT(y1, TensorType({DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(mxscale1, TensorType({DT_FLOAT8_E8M0}))
    .OUTPUT(y2, TensorType({DT_FLOAT8_E4M3FN, DT_FLOAT8_E5M2}))
    .OUTPUT(mxscale2, TensorType({DT_FLOAT8_E8M0}))
    .OUTPUT(grad_weight, TensorType({DT_FLOAT}))
    .ATTR(clamp_limit, Float, -1.0f)
    .ATTR(dim, Int, -1)
    .ATTR(alpha, Float, 1.702f)
    .ATTR(bias, Float, 1.0f)
    .ATTR(interleaved, Bool, false)
    .ATTR(quant_mode, Int, 1)
    .ATTR(dst_type, Int, 36)
    .ATTR(block_size, Int, 32)
    .OP_END_FACTORY_REG(SwigluGroupQuantGradWithDualAxis)
} // namespace ge

#endif // OPS_ACTIVATION_SWIGLU_GROUP_QUANT_GRAD_WITH_DUAL_AXIS_PROTO_H_