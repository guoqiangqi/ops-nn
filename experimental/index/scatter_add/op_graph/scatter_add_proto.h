/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_OP_PROTO_INC_SCATTERADD_H_
#define OPS_OP_PROTO_INC_SCATTERADD_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 *@brief Performs additive scattering operations on the input tensor.
 *@par Inputs:
 *Three inputs, including:
 * @li var: A Tensor. Must be one of the following types: float32, float16, int32.
 * @li indices: A Tensor. Must be one of the following types: int32.
 * @li updates: A Tensor. Must be one of the following types: float32, float16, int32.
 *@par Outputs:
 *var_out: A Tensor. Has the same type and shape as "var".
 *@par Data conversion:
 *The dtype of "var" and "updates" must be consistent. "indices" dtype is fixed as int32.
 *@par Operation:
 *The ScatterAdd operation is: var[indices[i]] += updates[i]
 */
REG_OP(ScatterAdd)
    .INPUT(var, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32}))
    .INPUT(indices, TensorType({DT_INT32}))
    .INPUT(updates, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32}))
    .OUTPUT(var_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32}))
    .OP_END_FACTORY_REG(ScatterAdd)

} // namespace ge

#endif
