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
 * \file foreach_add_scalar_list_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_FOREACH_ADD_SCALAR_LIST_H_
#define OPS_OP_PROTO_INC_FOREACH_ADD_SCALAR_LIST_H_

#include "graph/operator_reg.h"
namespace ge {
/**
 * @brief Apply add operation for each tensor in tensor list with a list of scalar in manner
 * of element-wise the number of tensors in tensor list shall be equal to the number of scalars
 * in scalar list
 * @par Inputs:
 * Two inputs:
 * @li x: A tensor list containing multiple tensors
 * @li scalars: A scalar list in form of tensor with only multiple elements
 * @par Outputs:
 * @li y: A tensor list which store the tensors whose value are add by the scalars in scalar list
 */
REG_OP(ForeachAddScalarList)
    .DYNAMIC_INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16}))
    .INPUT(scalars, TensorType({DT_FLOAT, DT_INT64}))
    .DYNAMIC_OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16}))
    .OP_END_FACTORY_REG(ForeachAddScalarList)
} // namespace ge
#endif // OPS_OP_PROTO_INC_FOREACH_ADD_SCALAR_LIST_H_
