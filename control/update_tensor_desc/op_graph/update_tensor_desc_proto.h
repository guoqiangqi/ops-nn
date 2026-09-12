/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file update_tensor_desc_proto.h
 * \brief UpdateTensorDesc 图模式 IR 注册（REG_OP）。
 *   x 为占位输入（kernel 不读取其数据），y dtype 恒 DT_INT64（InferShape 行为），
 *   必填 attr shape 为输出 TensorDesc 的目标 shape。
 */

#ifndef UPDATE_TENSOR_DESC_PROTO_H
#define UPDATE_TENSOR_DESC_PROTO_H

#include "graph/operator_reg.h"

namespace ge {

REG_OP(UpdateTensorDesc)
    .INPUT(x, TensorType({DT_BOOL, DT_FLOAT16, DT_FLOAT, DT_DOUBLE, DT_INT8, DT_INT16,
                          DT_INT32, DT_INT64, DT_UINT8, DT_UINT16, DT_UINT32, DT_UINT64}))
    .OUTPUT(y, TensorType({DT_INT64}))
    .REQUIRED_ATTR(shape, ListInt)
    .OP_END_FACTORY_REG(UpdateTensorDesc)
}

#endif // UPDATE_TENSOR_DESC_PROTO_H
