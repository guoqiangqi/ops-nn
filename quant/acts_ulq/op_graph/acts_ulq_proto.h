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
 * \brief ActsUlq 算子原型注册（ULQ 量化，arch35 / DAV_3510）
 */
#ifndef OPS_OP_PROTO_INC_ACTS_ULQ_H_
#define OPS_OP_PROTO_INC_ACTS_ULQ_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief ULQ 量化：x 以 clamp_min/clamp_max 标量边界截断后按 255 级量化，
 * 输出量化值/上下界掩码/量化损失四路。
 * @par Inputs:
 * 三个输入，包括：
 * @li x: ND Tensor，fp16/fp32，支持空 Tensor。
 * @li clamp_min / clamp_max: 标量 Tensor（size=1），dtype 与 x 一致。 \n
 * @par Outputs:
 * 四路输出，shape 同 x：
 * @li y: 量化输出，dtype 同 x。
 * @li clamp_min_mask / clamp_max_mask: 闭边界掩码，DT_BOOL 或与 x 同 dtype（双形态，两 mask 同形态）。
 * @li x_clamped_loss: 量化损失，dtype 同 x。
 * @par Attributes:
 * @li fixed_min: Bool，固定下界为 0，缺省 false。
 * @li num_bits: Int，量化位宽，当前仅支持 8。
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

#endif // OPS_OP_PROTO_INC_ACTS_ULQ_H_
