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
 * \file dynamic_gru_v2_hidden_v2_proto.h
 * \brief DynamicGRUV2HiddenV2 operator prototype definition (Hidden half of DynamicGRUV2).
 */

#ifndef DYNAMIC_GRU_V2_HIDDEN_V2_PROTO_H
#define DYNAMIC_GRU_V2_HIDDEN_V2_PROTO_H

#include "graph/operator_reg.h"

namespace ge {

/**
 * @brief Computes the "hidden" half of a DynamicGRUV2 step: given pre-computed
 * input gates x_weight_input = x * W_ih + b_ih for every time step, this op
 * iterates over time and only computes the hidden (recurrent) contribution
 * W_hn * h_{t-1} + b_hn, the three gates and the new hidden state.
 *
 * With gate_order = "zrh" (default), the three thirds of the last dimension are
 * [z, r, n] (update, reset, new):
 *   zg = sigmoid(xw_z + W_hn_z h + b_z),
 *   rg = sigmoid(xw_r + W_hn_r h + b_r),
 *   hn = W_hn_n h + b_n,
 *   ng = tanh(xw_n + rg * hn),
 *   ht = ng + zg * (h - ng).
 *
 * @par Inputs:
 * five inputs, including:
 * @li x_weight_input: A required 3D Tensor of shape (T, B, 3H), the pre-computed
 * input gates. Must be float32. The format must be ND.
 * @li weight_hidden: A required 2D Tensor of shape (H, 3H), the hidden weight
 * (transposed to K x N layout). Must be one of the following types: float32,
 * float16. The format must be ND.
 * @li bias_hidden: An optional 1D Tensor of shape (3H,). Same type as "y". ND.
 * @li seq_length: An optional 1D Tensor of shape (B,) with int32 batch lengths,
 * or a mask Tensor with the same shape as "y" of float16. ND.
 * @li init_h: An optional 3D Tensor of shape (1, B, H) (or (B, H)). Same type as
 * "y". ND.
 *
 * @par Outputs:
 * six outputs, all of shape (T, B, H):
 * @li y: hidden state of every time step. Same type as "output_h".
 * @li output_h: hidden state of every time step (identical to y).
 * @li update: update gate zg of every time step (training).
 * @li reset: reset gate rg of every time step (training).
 * @li new: candidate ng of every time step (training).
 * @li hidden_new: W_hn_n h + b_n of every time step (training).
 */
REG_OP(DynamicGruV2HiddenV2)
    .INPUT(x_weight_input, TensorType({DT_FLOAT, DT_FLOAT}))
    .INPUT(weight_hidden, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OPTIONAL_INPUT(bias_hidden, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OPTIONAL_INPUT(seq_length, TensorType({DT_INT32, DT_FLOAT16}))
    .OPTIONAL_INPUT(init_h, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(output_h, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(update, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(reset, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(new, TensorType({DT_FLOAT, DT_FLOAT16}))
    .OUTPUT(hidden_new, TensorType({DT_FLOAT, DT_FLOAT16}))
    .ATTR(direction, String, "UNIDIRECTIONAL")
    .ATTR(cell_depth, Int, 1)
    .ATTR(keep_prob, Float, 1.0)
    .ATTR(cell_clip, Float, -1.0)
    .ATTR(num_proj, Int, 0)
    .ATTR(time_major, Bool, true)
    .ATTR(activation, String, "tanh")
    .ATTR(gate_order, String, "zrh")
    .ATTR(reset_after, Bool, true)
    .ATTR(is_training, Bool, true)
    .OP_END_FACTORY_REG(DynamicGruV2HiddenV2)

} // namespace ge
#endif
