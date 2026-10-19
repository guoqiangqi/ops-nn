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
 * \file linear_index_v2_proto.h
 * \brief
 */
#ifndef OPS_NN_INDEX_LINEAR_INDEX_V2_PROTO_H_
#define OPS_NN_INDEX_LINEAR_INDEX_V2_PROTO_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Computes linear index for each element of the tensors in "indices_list". \n
 *
 * @par Inputs:
 * Three inputs, including:
 * @li indices_list: A list of ND Tensors. Must be one of the following types: int32, int64.
 * Each tensor contains the raw indices to be converted, and all tensors must have the same shape. \n
 * @li stride: An ND Tensor of type int32. The stride applied to each tensor in "indices_list",
 * with one element per tensor in "indices_list". \n
 * @li value_size: An ND Tensor of type int32. The value range size used to map indices,
 * with one element per tensor in "indices_list". \n
 *
 * @par Outputs:
 * index: An ND Tensor. Must be one of the following types: int32, int64.
 * Has the same shape as each tensor in "indices_list". \n
 *
 * @par Third-party framework compatibility
 * Compatible with the Tensorflow operator LinearIndex.
 */
REG_OP(LinearIndexV2)
    .DYNAMIC_INPUT(indices_list, TensorType({DT_INT32, DT_INT64}))
    .INPUT(stride, TensorType({DT_INT32}))
    .INPUT(value_size, TensorType({DT_INT32}))
    .OUTPUT(index, TensorType({DT_INT32, DT_INT64}))
    .OP_END_FACTORY_REG(LinearIndexV2)
} // namespace ge

#endif // OPS_NN_INDEX_LINEAR_INDEX_V2_PROTO_H_
