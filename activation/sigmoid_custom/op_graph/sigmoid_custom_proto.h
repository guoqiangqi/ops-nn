/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SIGMOID_CUSTOM_PROTO_H_
#define SIGMOID_CUSTOM_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Applies Sigmoid element-wise: y = 1 / (1 + exp(-x))
 * @par Inputs:
 *   x: A ND Tensor of type FLOAT, FLOAT16, BF16, INT8, or UINT8.
 * @par Outputs:
 *   y: A ND Tensor with same type and shape as x.
 * @par Third-party framework compatibility
 *   Compatible with the PyTorch Sigmoid operator.
 */
REG_OP(SigmoidCustom)
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, DT_UINT8}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16, DT_INT8, DT_UINT8}))
    .OP_END_FACTORY_REG(SigmoidCustom)
} // namespace ge
#endif // SIGMOID_CUSTOM_PROTO_H_
