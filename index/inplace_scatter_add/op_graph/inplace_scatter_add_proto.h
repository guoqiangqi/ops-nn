/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_scatter_add_proto.h
 * \brief
 */
#ifndef INPLACE_SCATTER_ADD_PROTO_H_
#define INPLACE_SCATTER_ADD_PROTO_H_
#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Add updates to the first dimension of var according to indices.
* The output var is bound to the storage of input var (in-place).

* @par Inputs:
* Three inputs, including:
* @li var: A Tensor. Must be one of the following types: float32, int32.
* @li indices: A Tensor of int32 or int64. The indices of the first dimension of
* "var". The indices are expected to be 0- or 1-dimensional, and the index values are
* expected to fall within [0, var.shape[0]). The value range is not validated: negative
* indices are silently skipped by the kernel-side guard, and out-of-bounds indices
* result in undefined behavior.
* @li updates: A Tensor of the same type as "var".

* @par Outputs:
* var: A Tensor. Same shape and type as input "var".

* @par Third-party framework compatibility
* Compatible with the Pytorch operator index_add_.
*/
REG_OP(InplaceScatterAdd)
    .INPUT(var, TensorType({DT_FLOAT, DT_INT32}))
    .INPUT(indices, TensorType({DT_INT32, DT_INT64}))
    .INPUT(updates, TensorType({DT_FLOAT, DT_INT32}))
    .OUTPUT(var, TensorType({DT_FLOAT, DT_INT32}))
    .OP_END_FACTORY_REG(InplaceScatterAdd)

} // namespace ge
#endif // INPLACE_SCATTER_ADD_PROTO_H_
