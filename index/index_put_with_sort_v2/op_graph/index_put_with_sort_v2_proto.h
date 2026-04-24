/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_EXPERIMENT_OPS_H_
#define OPS_BUILT_IN_OP_PROTO_INC_EXPERIMENT_OPS_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief According to the index number of indexes, replace the value
* corresponding to self with the values.

* @par Inputs:
* Four inputs, including:
* @li self: A ND Tensor. Must be one of the following types: int64, int32, float32, float16, bfloat16, int8, uint8, bool.
* @li linear_index: A ND Tensor of int64/int32. A Tensor of the linear indices.
* @li pos_idx: A ND Tensor of int32. A Tensor of the position indices.
* @li values: A Tensor of the same type as "self".

* @par Attributes:
* @li indexed_sizes: A list of int64. Sizes for each one of the indexed data.
* @li accumulate: Whether accumulation is supported. Type is: bool, value is true or false, defaults to false.

* @par Outputs:
* Self: A ND Tensor. Must be one of the following types: int64, int32, float32, float16, bfloat16, int8, uint8, bool.

* @par Third-party framework compatibility
* Compatible with the Pytorch operator index_put.

* @par Restrictions:
* Warning:THIS FUNCTION IS EXPERIMENTAL. Please do not use.
*/
REG_OP(IndexPutWithSortV2)
    .INPUT(self, TensorType({DT_INT64, DT_INT32, DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, DT_UINT8, DT_BOOL}))
    .INPUT(linear_index, TensorType({DT_INT64, DT_INT32}))
    .INPUT(pos_idx, TensorType({DT_INT32}))
    .INPUT(values, TensorType({DT_INT64, DT_INT32, DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, DT_UINT8, DT_BOOL}))
    .OUTPUT(self, TensorType({DT_INT64, DT_INT32, DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, DT_UINT8, DT_BOOL}))
    .REQUIRED_ATTR(indexed_sizes, ListInt)
    .ATTR(accumulate, Bool, false)
    .OP_END_FACTORY_REG(IndexPutWithSortV2)
} // namespace ge
#endif