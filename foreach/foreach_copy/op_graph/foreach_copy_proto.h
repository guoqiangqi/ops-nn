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
 * \file foreach_copy_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_FOREACH_COPY_H_
#define OPS_OP_PROTO_INC_FOREACH_COPY_H_

#include "graph/operator_reg.h"
namespace ge {
/**
 * @brief Apply copy operation for each tensor in a tensor list in manner of element-wise
 * @par Inputs:
 * One inputs:
 * x: A tensor list containing multiple tensors. The data type can only be
 * float16, float, bfloat16, int8, int16, int32, uint8, uint16, uint32, int64, float64, bool.
 * The format support ND. Shape support 1D ~ 8D.
 * @par Outputs:
 * y: A tensor list which store the tensors whose value are the copy value of the x.
 * The data type can only be float16, float, bfloat16, int8, int16, int32, uint8, uint16, uint32, int64, float64, bool.
 * The format support ND. Shape support 1D ~ 8D. Has the same dtype adn shape as input "x".
 */
REG_OP(ForeachCopy)
    .DYNAMIC_INPUT(
        x, TensorType(
               {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16, DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64,
                DT_DOUBLE, DT_BOOL}))
    .DYNAMIC_OUTPUT(
        y, TensorType(
               {DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16, DT_INT8, DT_UINT8, DT_INT16, DT_UINT16, DT_UINT32, DT_INT64,
                DT_DOUBLE, DT_BOOL}))
    .OP_END_FACTORY_REG(ForeachCopy)
} // namespace ge
#endif // OPS_OP_PROTO_INC_FOREACH_COPY_H_
