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
 * \file condition_calc_proto.h
 * \brief
 */
#ifndef CONDITION_CALC_PROTO_H_
#define CONDITION_CALC_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief  Calculate condition value by input tensor which will be used for if input or case input. \n

 * @par Inputs:
 * x: the data or shape of input.  all types are available. It's a dynamic input.

 * @par Outputs:
 * cond: condition value calculated by cond fuction.
            It will be cond input of if or branch_index input of case. \n

 * @par Attributes:
 * @li cond_func: A string. real condition function registered to calculate condition value.
 * @li x_dependency: List of int. It should be the same number of inputs: 0(shape) 1(data). \n

 * @par Third-party framework compatibility
 */
REG_OP(ConditionCalc)
    .DYNAMIC_INPUT(x, TensorType::ALL())
    .OUTPUT(cond, TensorType({DT_INT32}))
    .REQUIRED_ATTR(cond_func, String)
    .REQUIRED_ATTR(x_dependency, ListInt)
    .OP_END_FACTORY_REG(ConditionCalc)
} // namespace ge
#endif // CONDITION_CALC_PROTO_H_