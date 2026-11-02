/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file apply_ftrl_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_IS_APPLY_FTRL_H_
#define OPS_OP_PROTO_INC_IS_APPLY_FTRL_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
/**
 *@brief Updates "var" according to the Ftrl-proximal scheme.
 *@code{.c}
 * accum_new = accum + grad * grad
 * linear += grad - (accum_new^(-lr_power) - accum^(-lr_power)) * var / lr
 * quadratic = accum_new^(-lr_power) / lr + 2 * l2
 * var = (sign(linear) * l1 - linear) / quadratic if |linear| > l1 else 0.0
 * accum = accum_new
 *@endcode
 *
 *@par Inputs:
 * @li var: A tensor of ND. Must be of dtype float16, float32 or bfloat16.
 *     Specifying parameters to be updated.
 *     Should be from a Variable().
 * @li accum: A tensor of ND. Must be of the same shape and dtype as "var".
 *     Specifying gradient accumulation. Each element must be >= 0.
 *     Should be from a Variable().
 * @li linear: A tensor of ND. Must be of the same shape and dtype as "var".
 *     Specifying correction item.
 *     Should be from a Variable().
 * @li grad: A tensor of ND. Must be of the same shape and dtype as "var", specifying gradient.
 * @li lr: A scalar (a 0-D tensor or a 1-element tensor) of the same dtype as "var",
 *     specifying the scaling factor. Must not be 0.
 * @li l1: A scalar (a 0-D tensor or a 1-element tensor) of the same dtype as "var",
 *     specifying L1 regulariation. Must be >= 0.
 * @li l2: A scalar (a 0-D tensor or a 1-element tensor) of the same dtype as "var",
 *     specifying L2 regulariation. Must be >= 0.
 * @li lr_power: A scalar (a 0-D tensor or a 1-element tensor) of the same dtype as "var",
 *     for the scaling factor. Must keep accum^(-lr_power) computable (<= 0 recommended).
 *
 *@par Attributes:
 *use_locking: An optional bool. Defaults to "False". Only support "False".
 *     This attribute takes no effect in the current Ascend implementation;
 *     it is kept only as a compatibility declaration of the graph-mode interface.
 *
 *@par Outputs:
 *var: A mutable Tensor. Must be of the same shape and dtype as input "var".
 *     "var" is a Ref output: the updated value is written back to the input
 *     "var" memory in place; "accum" and "linear" are likewise updated in place
 *     in their own input memory.
 *
 *@par Constraints:
 * @li Supported dtypes: float16, float32 and bfloat16. The REG_OP inputs are
 *     declared with the generic TensorType::NumberType(); the dtypes actually
 *     in effect are narrowed by the operator definition (op_host/apply_ftrl_def.cpp)
 *     and host-side validation to float16/float32/bfloat16, consistent with README.
 * @li Tensor rank (ND format): 0 to 8. Inputs with rank > 8 are rejected.
 * @li Dynamic shape: dimension value -1 marks an unknown dimension; dimension
 *     value -2 marks an unknown rank. Both are accepted by the dynamic-shape
 *     and dynamic-rank capabilities declared in the operator definition.
 * @li Data format: only ND is supported. Inputs with non-ND logical formats are
 *     outside the support domain and their behavior is not guaranteed.
 * @li Error codes: the operator reports and rejects on invalid input, including
 *     EZ0004 (missing/empty input), EZ0009 (invalid scalar shape),
 *     EZ0010 (accum/linear/grad shape mismatch with "var"), EZ0019 (dtype
 *     outside the supported domain), EZ0021 (dtype mismatch with "var"),
 *     EZ1008 (tiling failure) and EZ1014 (infer-shape failure). Error codes
 *     not listed here are undefined.
 *
 *@par Supported products:
 *Ascend 950PR&950DT series, Atlas A3 series, Atlas A2 series, Atlas inference
 *series and Atlas training series (SoC: ascend950 / ascend960dt / ascend350),
 *consistent with the product support table in README.
 *
 *@par Third-party framework compatibility
 *Compatible with the TensorFlow operator ApplyFtrl.
 */
REG_OP(ApplyFtrl)
    .INPUT(var, TensorType::NumberType())
    .INPUT(accum, TensorType::NumberType())
    .INPUT(linear, TensorType::NumberType())
    .INPUT(grad, TensorType::NumberType())
    .INPUT(lr, TensorType::NumberType())
    .INPUT(l1, TensorType::NumberType())
    .INPUT(l2, TensorType::NumberType())
    .INPUT(lr_power, TensorType::NumberType())
    .OUTPUT(var, TensorType::NumberType())
    .ATTR(use_locking, Bool, false)
    .OP_END_FACTORY_REG(ApplyFtrl)

} // namespace ge

#endif // OPS_OP_PROTO_INC_IS_APPLY_FTRL_H_
