/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file foreach_addcmul_scalar_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_FOREACH_ADDCMUL_SCALAR_H_
#define OPS_OP_PROTO_INC_FOREACH_ADDCMUL_SCALAR_H_

#include "graph/operator_reg.h"
namespace ge {
/**
 * @brief Apply AddcMul operation for each tensor in tensor list with a scalar in manner
 * of element-wise
 * @par Inputs:
 * Three inputs:
 * @li x1: A tensor list containing multiple tensors, the length cannot exceed 50,
 *         the dtype can be BFloat16, Float16, Int32 or Float32, and the format support ND.
 * @li x2: Second tensor list containing multiple tensors, must has the same length, dtype and format as input "x1".
 * @li x3: Third tensor list containing multiple tensors, must has the same length, dtype and format as input "x1".
 * @li scalar: A scalar in form of tensor with only one element,
 *        the dtype can be Float16, Int32 or Float32, and the format supports ND.
 * @par Outputs:
 * @li y: A tensor list which store the tensors whose value are AddcMul with the scalar,
 *        has the same length, dtype and format as input "x1".
 */
REG_OP(ForeachAddcmulScalar)
    .DYNAMIC_INPUT(x1, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16}))
    .DYNAMIC_INPUT(x2, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16}))
    .DYNAMIC_INPUT(x3, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16}))
    .INPUT(scalar, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32}))
    .DYNAMIC_OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16}))
    .OP_END_FACTORY_REG(ForeachAddcmulScalar)
} // namespace ge
#endif // OPS_OP_PROTO_INC_FOREACH_ADDCMUL_SCALAR_H_
