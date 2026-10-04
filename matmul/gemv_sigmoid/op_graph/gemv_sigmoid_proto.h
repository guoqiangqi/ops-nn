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
 * \file gemv_sigmoid_proto.h
 * \brief
 */

#ifndef OPS_GEMV_SIGMOID_PROTO_H_
#define OPS_GEMV_SIGMOID_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
// x: [N, K], weight: [K], out: [N]. Accumulation and sigmoid use float32.
REG_OP(GemvSigmoid)
    .INPUT(x, TensorType({DT_BF16}))
    .INPUT(weight, TensorType({DT_BF16}))
    .OUTPUT(out, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(GemvSigmoid)
} // namespace ge

#endif // OPS_GEMV_SIGMOID_PROTO_H_
