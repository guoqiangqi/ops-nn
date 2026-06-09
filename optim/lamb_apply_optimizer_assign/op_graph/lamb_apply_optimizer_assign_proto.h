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
 * \file lamb_apply_optimizer_assign_proto.h
 * \brief
 */
#ifndef OP_PROTO_LAMB_APPLY_OPTIMIZER_ASSIGN_PROTO_H_
#define OP_PROTO_LAMB_APPLY_OPTIMIZER_ASSIGN_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
*@brief LAMB optimizer fused state-update operator (12-in / 3-out).

* @par Inputs:
* Twelve inputs (float16/float):
* @li grad: main tensor, the gradient.
* @li inputv: main tensor, the second-order moment of the previous step.
* @li inputm: main tensor, the first-order moment of the previous step.
* @li input3: main tensor, the current parameter (used by the weight_decay branch).
* @li mul0_x: scalar tensor (1,), first-order moment decay rate (beta_1).
* @li mul1_x: scalar tensor (1,), 1 - beta_1.
* @li mul2_x: scalar tensor (1,), second-order moment decay rate (beta_2).
* @li mul3_x: scalar tensor (1,), 1 - beta_2.
* @li add2_y: scalar tensor (1,), denominator guard (epsilon).
* @li steps: scalar tensor (1,), current step count.
* @li do_use_weight: scalar tensor (1,), 0/1 switch enabling weight_decay.
* @li weight_decay_rate: scalar tensor (1,), weight decay rate.

* @par Outputs:
* Three outputs (float16/float):
* @li output0: LAMB update direction (consumed by LambApplyWeightAssign).
* @li inputv: updated second-order moment (= next_v).
* @li inputm: updated first-order moment (= next_m).
*/
REG_OP(LambApplyOptimizerAssign)
    .INPUT(grad, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(inputv, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(inputm, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(input3, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(mul0_x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(mul1_x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(mul2_x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(mul3_x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(add2_y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(steps, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(do_use_weight, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(weight_decay_rate, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(output0, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(inputv, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(inputm, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OP_END_FACTORY_REG(LambApplyOptimizerAssign)

} // namespace ge
#endif // OP_PROTO_LAMB_APPLY_OPTIMIZER_ASSIGN_PROTO_H_
