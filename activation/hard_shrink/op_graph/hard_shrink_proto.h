/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/*!
 * \file hard_shrink_proto.h
 * \brief HardShrink 算子原型注册
 */
#ifndef HARD_SHRINK_PROTO_H_
#define HARD_SHRINK_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief Calculate the hard shrinkage function.
*
* The HardShrink function is defined as:
*   HardShrink(x) = x, if x > lambd
*                 = x, if x < -lambd
*                 = 0, otherwise
* NaN inputs are passed through unchanged (consistent with PyTorch CUDA).
*
* @par Inputs:
* One input, including:
* self: A Tensor. Must be one of the following types: float16, float32, bfloat16.
*       The shape is arbitrary. The format is ND.
*
* @par Attributes:
* lambd: An optional float. The threshold for shrinkage. Defaults to 0.5.
*
* @par Outputs:
* out: A Tensor with the same dtype, shape and format as input self.
*
* @par Third-party framework compatibility
* Compatible with the PyTorch operator torch.nn.Hardshrink.
*/
REG_OP(HardShrink)
    .INPUT(self, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(out, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .ATTR(lambd, Float, 0.5f)
    .OP_END_FACTORY_REG(HardShrink)
} // namespace ge
#endif // HARD_SHRINK_PROTO_H_
