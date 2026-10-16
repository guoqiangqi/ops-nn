/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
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
// Keep types, defaults and order aligned with op_host/fused_multi_conv2d_def.cpp.
REG_OP(FusedMultiConv2d)
    .INPUT(x, TensorType({DT_FLOAT16, DT_INT8}))
    .DYNAMIC_INPUT(filters, TensorType({DT_FLOAT16, DT_INT8}))
    .DYNAMIC_INPUT(bias, TensorType({DT_FLOAT16, DT_INT32}))
    .DYNAMIC_INPUT(scale, TensorType({DT_UINT64}))
    .DYNAMIC_INPUT(relu_weight, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_INT8}))
    .REQUIRED_ATTR(bias_mask, ListBool)
    .ATTR(dtype, Int, -1)
    .ATTR(strides, ListInt, {1, 1, 1, 1})
    .ATTR(pads, ListInt, {0, 0, 0, 0, 0, 0, 0, 0})
    .ATTR(dilations, ListInt, {1, 1, 1, 1, 1, 1, 1, 1})
    .ATTR(groups, ListInt, {1, 1})
    // data_format: 0=NCHW, 1=NHWC.
    .ATTR(data_format, ListInt, {0, 0})
    .ATTR(offset_x, ListInt, {0, 0})
    // round_mode: 0=rint, 1=round.
    .ATTR(round_mode, ListInt, {0, 0})
    // pad_mode: 0=SPECIFIC, 1=SAME, 2=VALID, 3=SAME_UPPER, 4=SAME_LOWER, 5=NOTSET.
    .ATTR(pad_mode, ListInt, {0, 0})
    .ATTR(enable_hf32, ListBool, {false, false})
    .ATTR(enable_relu, ListInt, {1, 1})
    .OP_END_FACTORY_REG(FusedMultiConv2d);
} // namespace ge
#endif // FUSED_MULTI_CONV2D_PROTO_H_
