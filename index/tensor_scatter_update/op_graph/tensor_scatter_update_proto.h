/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file tensor_scatter_update_proto.h
 * \brief
 */
#ifndef OPS_NN_INDEX_TENSOR_SCATTER_UPDATE_PROTO_H_
#define OPS_NN_INDEX_TENSOR_SCATTER_UPDATE_PROTO_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Uses "updates" to update values in "x" at the positions indicated by
 * "indices". \n
 *
 * @par Inputs:
 * Three inputs, including:
 * @li x: A Tensor. Must be one of the following types: basic type, bool,
 * string.
 * @li indices: An integer Tensor.
 * @li updates: A Tensor. Must have the same type as "x".
 *
 * @par Outputs:
 * @li y: A Tensor. Has the same type and shape as "x".
 *
 * @par Third-party framework compatibility
 * Compatible with the TensorFlow operator TensorScatterUpdate.
 *
 * @par Restrictions:
 * Warning: THIS FUNCTION IS EXPERIMENTAL. Please do not use.
 */
REG_OP(TensorScatterUpdate)
    .INPUT(x, TensorType({BasicType(), DT_BOOL, DT_STRING}))
    .INPUT(indices, TensorType::IndexNumberType())
    .INPUT(updates, TensorType({BasicType(), DT_BOOL, DT_STRING}))
    .OUTPUT(y, TensorType({BasicType(), DT_BOOL, DT_STRING}))
    .OP_END_FACTORY_REG(TensorScatterUpdate)
} // namespace ge

#endif // OPS_NN_INDEX_TENSOR_SCATTER_UPDATE_PROTO_H_
