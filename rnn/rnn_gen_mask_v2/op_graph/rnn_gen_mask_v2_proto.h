/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rnn_gen_mask_v2_proto.h
 * \brief RnnGenMaskV2算子proto定义
 */

#ifndef RNN_GEN_MASK_V2_PROTO_H
#define RNN_GEN_MASK_V2_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief 根据每个batch的实际序列长度生成0/1掩码：
* seq_mask[t, b, :] = (t < seq_length[b]) ? 1 : 0

* @par Inputs:
* @li seq_length: 1维INT32张量，shape为[B]，记录每个batch的实际序列长度。
* @li x: 3维张量，shape为[T, B, I]，仅用于推导T/B维度与输出数据类型，不参与数值计算。

* @par Outputs:
* @li seq_mask: 3维张量，shape为[T, B, H]，H由属性hidden_size指定，
* 有效时间步处为1，无效时间步处为0，类型与x一致。

* @par Attributes:
* @li hidden_size: INT类型，输出最后一维H的大小。

* @par Constraints:
* @li seq_length中元素满足 0 <= seq_length[b] <= T
*/
REG_OP(RnnGenMaskV2)
    .INPUT(seq_length, TensorType::IndexNumType())
    .INPUT(x, TensorType::FloatingDataType())
    .OUTPUT(seq_mask, TensorType::FloatingDataType())
    .REQUIRED_ATTR(hidden_size, Int)
    .OP_END_FACTORY_REG(RnnGenMaskV2)
} // namespace ge
#endif // RNN_GEN_MASK_V2_PROTO_H
