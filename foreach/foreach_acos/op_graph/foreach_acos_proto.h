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
 * \file foreach_acos_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_FOREACH_ACOS_H_
#define OPS_OP_PROTO_INC_FOREACH_ACOS_H_

#include "graph/operator_reg.h"
namespace ge {
/**
 * @brief Apply arc cos operation for each tensor in a tensor list in manner of element-wise
 * @par Inputs:
 * One inputs:
 * @li x: A tensor list containing multiple tensors
 * @par Outputs:
 * @li y: A tensor list which store the tensors whose value are the arc cos value of the x
 */
REG_OP(ForeachAcos)
    .DYNAMIC_INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .DYNAMIC_OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OP_END_FACTORY_REG(ForeachAcos)
} // namespace ge
#endif // OPS_OP_PROTO_INC_FOREACH_ACOS_H_
