/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_PROTO_H_
#define FUSED_MULTI_CONV2D_PROTO_H_
#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"
namespace ge {

REG_OP(FusedMultiConv2d)
    .INPUT(x, TensorType({DT_FLOAT16, DT_INT8}))
    .DYNAMIC_INPUT(filters, TensorType({DT_FLOAT16, DT_INT8}))
    .DYNAMIC_INPUT(bias, TensorType({DT_FLOAT16, DT_INT32}))
    .DYNAMIC_INPUT(scale, TensorType({DT_UINT64}))
    .DYNAMIC_INPUT(relu_weight, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_INT8}))
    .REQUIRED_ATTR(bias_mask, ListBool)
    .ATTR(dtype, Int, -1)
    // strides: [H1,W1,H2,W2]。
    .ATTR(strides, ListInt, {1, 1, 1, 1})
    // pads: [上1,下1,左1,右1,上2,下2,左2,右2]。
    .ATTR(pads, ListInt, {0, 0, 0, 0, 0, 0, 0, 0})
    .ATTR(dilations, ListInt, {1, 1, 1, 1, 1, 1, 1, 1})
    .ATTR(groups, ListInt, {1, 1})

    // data_format: 0=NCHW, 1=NHWC。
    .ATTR(data_format, ListInt, {0, 0})
    .ATTR(offset_x, ListInt, {0, 0})

    // round_mode: 0=rint, 1=round。
    .ATTR(round_mode, ListInt, {0, 0})

    // pad_mode: 0=SPECIFIC, 1=SAME, 2=VALID, 3=SAME_UPPER, 4=SAME_LOWER, 5=NOTSET。
    .ATTR(pad_mode, ListInt, {0, 0})
    .ATTR(enable_hf32, ListBool, {false, false})
    .ATTR(enable_relu, ListInt, {1, 1})
    .OP_END_FACTORY_REG(FusedMultiConv2d);
}
#endif
