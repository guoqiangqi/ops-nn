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
 * \file median_proto.h
 * \brief Median 算子原型定义
 */
#ifndef OPS_OP_PROTO_INC_MEDIAN_H_
#define OPS_OP_PROTO_INC_MEDIAN_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Computes the median of the input tensor along the reduce axis.
*@par Inputs:
*One input:
* @li x: A Tensor. Must be one of the following types: float16, float32, int32,
*        bfloat16, int64, int16, uint8, int8.
*@par Attributes:
* @li dim: An int. The dimension to reduce.
* @li keepdim: A bool. Whether to keep the reduced dimension.
*@par Outputs:
*Two outputs:
* @li values: Median values. Has the same type as "x".
* @li indices: Indices of the median values along "dim". Type int32.
*@par Third-party framework compatibility
*Compatible with the PyTorch operator median.
*/
REG_OP(Median)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_INT32, DT_BF16, DT_INT64, DT_INT16, DT_UINT8, DT_INT8}))
    .OUTPUT(values, TensorType({DT_FLOAT16, DT_FLOAT, DT_INT32, DT_BF16, DT_INT64, DT_INT16, DT_UINT8, DT_INT8}))
    .OUTPUT(indices, TensorType({DT_INT32}))
    .REQUIRED_ATTR(dim, Int)
    .REQUIRED_ATTR(keepdim, Bool)
    .OP_END_FACTORY_REG(Median)

} // namespace ge

#endif // OPS_OP_PROTO_INC_MEDIAN_H_
