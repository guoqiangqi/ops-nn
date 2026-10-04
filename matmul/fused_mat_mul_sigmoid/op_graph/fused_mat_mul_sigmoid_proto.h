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
 * \file fused_mat_mul_sigmoid_proto.h
 * \brief
 */

#ifndef OPS_MATMUL_FUSED_MAT_MUL_SIGMOID_PROTO_H_
#define OPS_MATMUL_FUSED_MAT_MUL_SIGMOID_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
// y = sigmoid(op(x1) @ op(x2) + bias), with optional bias [N] or [1, N].
REG_OP(FusedMatMulSigmoid)
    .INPUT(x1, TensorType({DT_FLOAT16, DT_BF16}))
    .INPUT(x2, TensorType({DT_FLOAT16, DT_BF16}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_BF16}))
    .ATTR(transpose_x1, Bool, false)
    .ATTR(transpose_x2, Bool, false)
    .OP_END_FACTORY_REG(FusedMatMulSigmoid)
} // namespace ge

#endif // OPS_MATMUL_FUSED_MAT_MUL_SIGMOID_PROTO_H_
