/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lamb_apply_weight_assign_proto.h
 * \brief
 */
#ifndef OP_PROTO_LAMB_APPLY_WEIGHT_ASSIGN_PROTO_H_
#define OP_PROTO_LAMB_APPLY_WEIGHT_ASSIGN_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
*@brief LAMB optimizer final parameter-update operator (5-in / 1-out).
* Pairs with LambApplyOptimizerAssign: computes the trust ratio from
* w_norm / g_norm (with w_norm > 0 / g_norm > 0 guards), scales update by lr,
* and subtracts it from input_param to produce out_param.

* @par Inputs:
* Five inputs (float16/float):
* @li input0: scalar tensor (1,), the weight L2 norm (w_norm).
* @li input1: scalar tensor (1,), the gradient L2 norm (g_norm).
* @li input2: scalar tensor (1,), the learning rate (inputlr).
* @li input3: main tensor, the update direction from LambApplyOptimizerAssign.
* @li input_param: main tensor, the current parameter.

* @par Outputs:
* @li input_param: new parameter = input_param - ratio * update * inputlr (same name as the
*     input_param input, in-place semantics).
*/
REG_OP(LambApplyWeightAssign)
    .INPUT(input0, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(input1, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(input2, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(input3, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(input_param, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(input_param, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OP_END_FACTORY_REG(LambApplyWeightAssign)

} // namespace ge
#endif // OP_PROTO_LAMB_APPLY_WEIGHT_ASSIGN_PROTO_H_
