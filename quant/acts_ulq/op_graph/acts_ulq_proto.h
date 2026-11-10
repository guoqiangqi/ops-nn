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
 * \file acts_ulq_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_AddEXAMPLE_H_
#define OPS_OP_PROTO_INC_AddEXAMPLE_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Returns x1 + x2.
*@par Inputs:
*Two inputs, including:
* @li x1: A NCHW or NHWC Tensor. Must be one of the following types: float32.
* @li x2: A NCHW or NHWC Tensor. Must be one of the following types: float32. \n

*@par Outputs:
*y: A NCHW or NHWC Tensor. Must be one of the following types: float32.
*@par Third-party framework compatibility
*Compatible with the TensorFlow operator Add.
*/
REG_OP(ActsUlq)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))         // 输入特征图，支持空 Tensor
    .INPUT(clamp_min, TensorType({DT_FLOAT16, DT_FLOAT})) // 量化下界标量（size=1，dtype 与 x 一致）
    .INPUT(clamp_max, TensorType({DT_FLOAT16, DT_FLOAT})) // 量化上界标量（size=1，dtype 与 x 一致）
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))        // 量化输出，shape 同 x
    .OUTPUT(clamp_min_mask, TensorType({DT_BOOL, DT_FLOAT16, DT_FLOAT})) // 下界掩码（BOOL/浮点双形态，闭边界）
    .OUTPUT(clamp_max_mask, TensorType({DT_BOOL, DT_FLOAT16, DT_FLOAT})) // 上界掩码（BOOL/浮点双形态，闭边界）
    .OUTPUT(x_clamped_loss, TensorType({DT_FLOAT16, DT_FLOAT}))          // 量化损失
    .ATTR(fixed_min, Bool, false)                                        // 固定下界为 0，缺省 false
    .ATTR(num_bits, Int, 8)                                              // 量化位宽，当前仅支持 8
    .OP_END_FACTORY_REG(ActsUlq)

} // namespace ge

#endif // OPS_OP_PROTO_INC_AddEXAMPLE_H_
