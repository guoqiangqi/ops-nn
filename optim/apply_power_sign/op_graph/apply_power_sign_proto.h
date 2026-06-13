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
 * \file apply_power_sign_proto.h
 * \brief ApplyPowerSign GE IR graph registration
 *
 * Registers the operator prototype for GE graph mode.
 * TF plugin mapping: ApplyPowerSign / ResourceApplyPowerSign
 */

#ifndef OPS_OP_PROTO_INC_APPLY_POWER_SIGN_H_
#define OPS_OP_PROTO_INC_APPLY_POWER_SIGN_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 *@brief PowerSign optimizer parameter update operator.
 *Updates var and first moment m using sign-decoupled adaptive learning rate.
 *@par Inputs:
 *Seven inputs, including:
 * @li var: A Tensor. Must be one of: float16, bfloat16, float32. Model parameters.
 * @li m: A Tensor. Same type and shape as var. First moment estimate.
 * @li grad: A Tensor. Same type and shape as var. Gradient tensor.
 * @li lr: A Scalar Tensor. Same type. Learning rate.
 * @li logbase: A Scalar Tensor. Same type. Log base.
 * @li sign_decay: A Scalar Tensor. Same type. Sign decay factor.
 * @li beta: A Scalar Tensor. Same type. First moment decay rate.
 *
 *@par Outputs:
 * @li var_out: A Tensor. Same type and shape as var. Updated model parameters.
 * @li m_out: A Tensor. Same type and shape as m. Updated first moment estimate.
 *
 *@par Attributes:
 * @li use_locking: Bool, default false. Whether to use locking.
 *
 *@par Third-party framework compatibility:
 *Compatible with TensorFlow operator ApplyPowerSign / ResourceApplyPowerSign.
 */
REG_OP(ApplyPowerSign)
    .INPUT(var, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(m, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(grad, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(lr, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(logbase, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(sign_decay, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(beta, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(var_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(m_out, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(ApplyPowerSign)

} // namespace ge

#endif // OPS_OP_PROTO_INC_APPLY_POWER_SIGN_H_
