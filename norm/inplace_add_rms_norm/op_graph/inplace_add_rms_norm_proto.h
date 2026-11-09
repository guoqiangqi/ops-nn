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
 * \file inplace_add_rms_norm_proto.h
 * \brief
 */
#ifndef OPS_BUILT_IN_OP_PROTO_INC_INPLACE_ADD_RMS_NORM_OPS_H_
#define OPS_BUILT_IN_OP_PROTO_INC_INPLACE_ADD_RMS_NORM_OPS_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief InplaceAddRmsNorm operator interface implementation. \n
*  calculating: x1, x2, gamma \n
*  x2 = x1 + x2 \n
*  rstd = np.rsqrt(np.mean(np.power(x,2), reduce_axis, keepdims=True) + epsilon) \n
*  x1 = gamma * (x2 * rstd)

* @par Inputs
* Three inputs, including:
* @li x1: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li x2: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li gamma: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].

* @par Attributes:
* epsilon: An optional attribute, the type is float. Defaults to 1e-6. Must be greater than or equal to 0;
* negative values fail the Host tiling check and return GRAPH_FAILED.

* @par Outputs
* Three outputs, including:
* @li x1: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND].
* @li rstd: A Tensor. Support dtype: [float32], support format: [ND]. The shape has the same rank as x1; the
* dimensions to be normalized are set to 1 and the other dimensions stay the same as x1.
* @li x2: A Tensor. Support dtype: [float32, float16, bfloat16], support format: [ND]. The shape is the same as x1.

* @par Constraints and rejection stage:
* - The rank of x1 and x2 must be greater than or equal to the rank of gamma. The ACLNN API requires a rank of 1-8
*   for non-null pointer tensors.
* - The shape of x2 must be the same as the shape of x1. The shape of gamma must be the same as the trailing
*   dimensions (the dimensions to be normalized) of x1.
* - The size of each dimension of every tensor must not be greater than INT32_MAX (2147483647).
* - Empty tensors are not supported.
* - x1, x2, gamma and the x1/x2 outputs must have the same data type; the rstd output is always float32.
* - Inputs support non-contiguous tensors (AutoContiguous is declared and the framework makes them contiguous);
*   outputs do not support non-contiguous tensors.
* - Rejection stage: dtype tuple violations are checked by the graph OpDef, the rank/shape relations above are
*   checked by InferShape and the Host tiling function, and epsilon is checked by the Host tiling function. All
*   rejections return GRAPH_FAILED and emit the corresponding OP_LOGE diagnostic text.
*/
REG_OP(InplaceAddRmsNorm)
    .INPUT(x1, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(x2, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(gamma, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(x1, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(rstd, TensorType({DT_FLOAT, DT_FLOAT, DT_FLOAT}))
    .OUTPUT(x2, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(epsilon, Float, 1e-6f)
    .OP_END_FACTORY_REG(InplaceAddRmsNorm)
} // namespace ge
#endif // OPS_BUILT_IN_OP_PROTO_INC_INPLACE_ADD_RMS_NORM_OPS_H_
