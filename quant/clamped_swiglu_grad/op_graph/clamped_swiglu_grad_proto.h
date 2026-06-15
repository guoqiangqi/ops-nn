/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file clamped_swiglu_grad_proto.h
 * \brief ClampedSwigluGrad operator proto definition — per DESIGN.md §2 & spec.yaml
 *
 * IR definition:
 *   Required inputs:  grad_output (T,H), x (T,2H)
 *   Optional inputs:  weight (T,1) FP32, y_origin (T,H), group_index (G,) INT64
 *   Required output:  grad_x (T,2H)
 *   Optional output:  grad_weight (T,1) FP32
 *   Attribute:        clamp_limit (Float, default=0 → no clamp)
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_CLAMPED_SWIGLU_GRAD_PROTO_H_
#define OPS_BUILT_IN_OP_PROTO_INC_CLAMPED_SWIGLU_GRAD_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Compute the ClampedSwigluGrad — gradient of ClampedSwiglu activation.

* @par Inputs:
* five inputs, including:
* @li grad_output: A required Tensor of shape (T, H). Must be one of: bfloat16, float16, float32.
* @li x: A required Tensor of shape (T, 2H). Must be one of: bfloat16, float16, float32.
* @li weight: An optional Tensor of shape (T, 1) with dtype float32. MoE top-k routing weight.
* @li y_origin: An optional Tensor of shape (T, H) with same dtype as grad_output. Forward output y.
* @li group_index: An optional Tensor of shape (G,) with dtype int64. Token/batch count per group.

* @par Outputs:
* two outputs, including:
* @li grad_x: A required Tensor of shape (T, 2H) with same dtype as grad_output. Gradient of x.
* @li grad_weight: An optional Tensor of shape (T, 1) with dtype float32. Gradient of weight.

* @par Attributes:
* one attribute:
* @li clamp_limit: An optional Float. Clipping threshold c; default 0 means no clamp (c=+∞).
*/
REG_OP(ClampedSwigluGrad)
    .INPUT(grad_output, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(weight, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(y_origin, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_INPUT(group_index, TensorType({DT_INT64}))
    .OUTPUT(grad_x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OPTIONAL_OUTPUT(grad_weight, TensorType({DT_FLOAT}))
    .ATTR(clamp_limit, Float, 0)
    .OP_END_FACTORY_REG(ClampedSwigluGrad)
} // namespace ge
#endif // OPS_BUILT_IN_OP_PROTO_INC_CLAMPED_SWIGLU_GRAD_PROTO_H_