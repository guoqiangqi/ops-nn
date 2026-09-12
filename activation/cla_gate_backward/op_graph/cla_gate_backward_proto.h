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
 * \file cla_gate_backward_proto.h
 * \brief ClaGateBackward graph IR definition.
 */

#ifndef OPS_OP_PROTO_INC_CLA_GATE_BACKWARD_H_
#define OPS_OP_PROTO_INC_CLA_GATE_BACKWARD_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {
/**
 * @brief CLA gate merge 的融合反向：由上游高精度梯度与前向中间量一次算出
 *        两路 Attention 分支梯度与两路 gate logits 梯度。
 *
 * 计算公式：
 * @li s_g = sigmoid(global_gate_logits), s_l = sigmoid(local_gate_logits)
 * @li grad_global_attn_out = grad_merged * s_g,  grad_local_attn_out = grad_merged * s_l
 * @li grad_global_gate_logits_out = reduce_sum(grad_merged * global_attn, axis=head_dim)
 *                            * s_g * (1 - s_g)
 * @li grad_local_gate_logits_out = reduce_sum(grad_merged * local_attn, axis=head_dim)
 *                            * s_l * (1 - s_l)
 * 其中 reduce_sum 只沿 head_dim D 归约，不跨 token 或 head。
 *
 * @par Inputs:
 * @li grad_merged: 输出投影反传到 gate merge 的梯度，shape [T, N, D]。
 * @li global_attn: 前向 Global/CLA 分支 Attention 输出，shape [T, N, D]。
 * @li local_attn: 前向 Local/SWA 分支 Attention 输出，shape [T, N, D]。
 * @li global_gate_logits: 前向 Global gate logits（Sigmoid 前值），shape [T, N]。
 * @li local_gate_logits: 前向 Local gate logits（Sigmoid 前值），shape [T, N]。
 *
 * @par Outputs:
 * @li grad_global_attn_out: Global 分支 Attention 输出梯度，shape [T, N, D]。
 * @li grad_local_attn_out: Local 分支 Attention 输出梯度，shape [T, N, D]。
 * @li grad_global_gate_logits_out: Global gate logits 梯度，shape [T, N]。
 * @li grad_local_gate_logits_out: Local gate logits 梯度，shape [T, N]。
 *
 * @par Attributes:
 * @li input_attn_layout: 输入 tensor 排布格式字符串，可选，默认 "TND"（ND 存储）。
 *
 * @par Restrictions:
 * @li 本接口不做梯度量化，各输出 dtype 与对应输入一致。
 */
#ifndef OPS_PROTO_DEF_CLAGATEBACKWARD
#define OPS_PROTO_DEF_CLAGATEBACKWARD
REG_OP(ClaGateBackward)
    .INPUT(grad_merged, TensorType({DT_BF16, DT_FLOAT16}))
    .INPUT(global_attn, TensorType({DT_BF16, DT_FLOAT16}))
    .INPUT(local_attn, TensorType({DT_BF16, DT_FLOAT16}))
    .INPUT(global_gate_logits, TensorType({DT_BF16, DT_FLOAT16}))
    .INPUT(local_gate_logits, TensorType({DT_BF16, DT_FLOAT16}))
    .OUTPUT(grad_global_attn_out, TensorType({DT_BF16, DT_FLOAT16}))
    .OUTPUT(grad_local_attn_out, TensorType({DT_BF16, DT_FLOAT16}))
    .OUTPUT(grad_global_gate_logits_out, TensorType({DT_BF16, DT_FLOAT16}))
    .OUTPUT(grad_local_gate_logits_out, TensorType({DT_BF16, DT_FLOAT16}))
    .ATTR(input_attn_layout, String, "TND")
    .OP_END_FACTORY_REG(ClaGateBackward)
#endif
} // namespace ge

#endif // OPS_OP_PROTO_INC_CLA_GATE_BACKWARD_H_
