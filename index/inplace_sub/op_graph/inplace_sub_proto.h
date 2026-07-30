/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_INPLACE_SUB_H_
#define OPS_BUILT_IN_OP_PROTO_INC_INPLACE_SUB_H_

#include "graph/operator.h"
#include "graph/operator_reg.h"

namespace ge {

/**
* @brief Subtracts "v" into specified rows of "x".
* Computes y = x; y[i, :] -= v; return y.
*
* @par Inputs:
* @li x: An ND tensor. Support 1D ~ 8D. Must be one of the following types:
* float16, float32, int32, int8, uint8, bfloat16.
* @li indices: A 1D tensor. Must be int32.
* @li v: An ND tensor. Must have the same type as x. Shape must match indices.shape + x.shape[1:].
*
* @par Outputs:
* @li y: An ND tensor. Has the same type, shape and format as x.
*
* @attention Constraints:
* The content of y is undefined if there are duplicate indices.
*
* @par Third-party framework compatibility
* Compatible with the TensorFlow operator InplaceSub.
*/
#define INPLACE_SUB_SUPPORT_TYPES                                  \
    {                                                              \
        DT_FLOAT16, DT_FLOAT, DT_INT32, DT_INT8, DT_UINT8, DT_BF16 \
    }
REG_OP(InplaceSub)
    .INPUT(x, TensorType(INPLACE_SUB_SUPPORT_TYPES))
    .INPUT(indices, TensorType({DT_INT32}))
    .INPUT(v, TensorType(INPLACE_SUB_SUPPORT_TYPES))
    .OUTPUT(y, TensorType(INPLACE_SUB_SUPPORT_TYPES))
    .OP_END_FACTORY_REG(InplaceSub)

} // namespace ge

#endif // OPS_BUILT_IN_OP_PROTO_INC_INPLACE_SUB_H_
