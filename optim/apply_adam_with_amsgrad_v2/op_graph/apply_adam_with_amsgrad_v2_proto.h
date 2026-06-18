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
 * \file apply_adam_with_amsgrad_v2_proto.h
 * \brief ApplyAdamWithAmsgradV2 GE IR REG_OP 定义
 *
 * 与 spec.yaml / DESIGN.md §2.1 对齐：
 * - 输入 11 个：var/m/v/vhat（state）+ beta1_power/beta2_power/lr/beta1/beta2/epsilon（标量）+ grad
 * - 输出 4 个：var_out/m_out/v_out/vhat_out（与 var/m/v/vhat inplace）
 * - 属性 0 个（spec.attributes 为空；use_locking 固定 false，不参与计算）
 */
#ifndef OPS_OP_PROTO_INC_APPLY_ADAM_WITH_AMSGRAD_V2_H_
#define OPS_OP_PROTO_INC_APPLY_ADAM_WITH_AMSGRAD_V2_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 *@brief Adam AMSGrad variant single-step in-place update of var/m/v/vhat.
 *
 *@par Inputs:
 * Eleven inputs, including:
 * @li var:  state tensor; updated in-place via var_out. dtype: float / float16 / bfloat16.
 * @li m:    first moment estimate; updated in-place via m_out. dtype: same as var.
 * @li v:    second moment estimate; updated in-place via v_out. dtype: same as var.
 * @li vhat: second moment historical max; updated in-place via vhat_out. dtype: same as var.
 * @li beta1_power: scalar tensor with shape (1,).
 * @li beta2_power: scalar tensor with shape (1,).
 * @li lr:          scalar tensor with shape (1,).
 * @li beta1:       scalar tensor with shape (1,).
 * @li beta2:       scalar tensor with shape (1,).
 * @li epsilon:     scalar tensor with shape (1,).
 * @li grad:        gradient; same shape as var.
 *
 *@par Outputs:
 * @li var_out:  updated parameter; inplace with var.
 * @li m_out:    updated first moment; inplace with m.
 * @li v_out:    updated second moment; inplace with v.
 * @li vhat_out: updated historical max; inplace with vhat.
 */
REG_OP(ApplyAdamWithAmsgradV2)
    .INPUT(var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(m, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(v, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(vhat, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(beta1_power, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(beta2_power, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(lr, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(beta1, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(beta2, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(epsilon, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(grad, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(var_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(m_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(v_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(vhat_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OP_END_FACTORY_REG(ApplyAdamWithAmsgradV2)

} // namespace ge

#endif // OPS_OP_PROTO_INC_APPLY_ADAM_WITH_AMSGRAD_V2_H_
