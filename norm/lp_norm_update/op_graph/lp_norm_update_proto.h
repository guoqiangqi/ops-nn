/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms of the
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lp_norm_update_proto.h
 * \brief LpNormUpdate 算子 IR 定义（REG_OP）
 *
 * 计算公式：y = max(x^(1/p), eps_eff)
 * eps 语义：root 后夹紧 — 先开 p 次根号，再 max(., eps)
 */

#ifndef OPS_OP_PROTO_INC_LPNORMUPDATE_H_
#define OPS_OP_PROTO_INC_LPNORMUPDATE_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 *@brief Lp norm update step: compute y = max(x^(1/p), eps_eff) elementwise.
 *@par Inputs:
 * x: A ND Tensor of type FLOAT16 or FLOAT.
 *@par Attributes:
 * @li p: Float, default 2.0. Norm order.
 * @li epsilon: Float, default 1e-12. Numerical stability constant.
 *@par Outputs:
 * y: A ND Tensor of same type and shape as x.
 */
REG_OP(LpNormUpdate)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(p, Float, 2.0f)
    .ATTR(epsilon, Float, 1.0e-12f)
    .OP_END_FACTORY_REG(LpNormUpdate)

} // namespace ge

#endif // OPS_OP_PROTO_INC_LPNORMUPDATE_H_
