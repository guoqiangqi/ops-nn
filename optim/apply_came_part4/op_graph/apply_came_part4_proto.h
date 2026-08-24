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
 * \file apply_came_part4_proto.h
 * \brief ApplyCamePart4 图模式算子原型定义
 */
#ifndef OPS_OP_PROTO_INC_APPLY_CAME_PART4_H_
#define OPS_OP_PROTO_INC_APPLY_CAME_PART4_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief CAME optimizer part 4: update row/col factors and apply the parameter update.
 *
 *   sum_r     = sum(r)                                  (in-kernel when optional input absent)
 *   r_out     = beta3 * r + (1 - beta3) / M * sum_u_r
 *   c_out     = beta3 * c + (1 - beta3) / N * sum_u_c
 *   denom     = beta3 * sum_r / N + (1 - beta3) * sum_u_rc / (M * N)
 *   param_out = (1 - lr * weight_decay) * param - lr * m / sqrt(r_out * c_out / denom)
 *
 * @par Inputs:
 *   @li param:        A Tensor of type float / float16 / bfloat16, shape (n, m).
 *   @li m:            A Tensor with the same shape/dtype as "param". First moment.
 *   @li r:            A Tensor of type float / float16 / bfloat16, shape (n). Row factor.
 *   @li c:            A Tensor of type float / float16 / bfloat16, shape (m). Column factor.
 *   @li weight_decay: A scalar Tensor of type float, shape (1).
 *   @li lr:           A scalar Tensor of type float, shape (1).
 *   @li beta3:        A scalar Tensor of type float, shape (1).
 *   @li sum_r:        An optional scalar Tensor of type float, shape (1). Precomputed sum(r).
 *   @li sum_u_r:      A Tensor of type float, shape (n).
 *   @li sum_u_c:      A Tensor of type float, shape (m).
 *   @li sum_u_rc:     A scalar Tensor of type float, shape (1).
 *   @li global_shape: An optional Tensor of type int64, shape (2). Global (N, M) for
 *                     distributed training; defaults to the local (n, m).
 *
 * @par Outputs:
 *   @li param: Updated param, same shape/dtype as input param.
 *   @li r:     Updated row factor, same shape/dtype as input r.
 *   @li c:     Updated column factor, same shape/dtype as input c.
 */
#ifndef OPS_PROTO_DEF_APPLYCAMEPART4
#define OPS_PROTO_DEF_APPLYCAMEPART4
REG_OP(ApplyCamePart4)
    .INPUT(param, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(m, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(r, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(c, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(weight_decay, TensorType({DT_FLOAT}))
    .INPUT(lr, TensorType({DT_FLOAT}))
    .INPUT(beta3, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(sum_r, TensorType({DT_FLOAT}))
    .INPUT(sum_u_r, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(sum_u_c, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(sum_u_rc, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(global_shape, TensorType({DT_INT64}))
    .OUTPUT(param, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(r, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(c, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OP_END_FACTORY_REG(ApplyCamePart4)
#endif

} // namespace ge

#endif // OPS_OP_PROTO_INC_APPLY_CAME_PART4_H_
