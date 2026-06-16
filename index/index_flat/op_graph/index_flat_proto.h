/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_INDEX_FLAT_OPS_H_
#define OPS_BUILT_IN_OP_PROTO_INC_INDEX_FLAT_OPS_H_

#include "graph/operator_reg.h"
namespace ge {
/**
* @brief Flat the indices.

* @par Inputs:
* Two inputs, including:
* @li var: A ND Tensor. Must be one of the following types: int64, int32, float32, float16, bfloat16, int8, uint8, int16.
* @li indices: A ND Tensor of int32 or int64 with shape.

* @par Attributes:
* @li dim: An optional int. Defaults to 0.

* @par Outputs:
* index: The 1D output tensor. Has the same type and format as input "indices".
*/
REG_OP(IndexFlat)
    .INPUT(var, TensorType({ge::DT_FLOAT, ge::DT_FLOAT16, ge::DT_BF16, ge::DT_INT16, ge::DT_INT32, ge::DT_INT64, ge::DT_INT8, ge::DT_UINT8}))
    .INPUT(indices, TensorType({ge::DT_INT32, ge::DT_INT64}))
    .OUTPUT(index, TensorType({ge::DT_INT32, ge::DT_INT64}))
    .ATTR(dim, int, 0)
    .OP_END_FACTORY_REG(IndexFlat)
} // namespace ge
#endif