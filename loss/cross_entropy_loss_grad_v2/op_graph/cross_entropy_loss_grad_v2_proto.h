/**
 * Copyright (c) 2026 CANN Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef CROSS_ENTROPY_LOSS_GRAD_V2_PROTO_H
#define CROSS_ENTROPY_LOSS_GRAD_V2_PROTO_H
#include "graph/operator_reg.h"
namespace ge {
REG_OP(CrossEntropyLossGradV2)
    .INPUT(input, TensorType({DT_BF16, DT_FLOAT, DT_FLOAT16}))
    .INPUT(target, TensorType({DT_INT32, DT_INT64}))
    .INPUT(grad_loss, TensorType({DT_FLOAT}))
    .INPUT(lse, TensorType({DT_FLOAT}))
    .OUTPUT(x_grad, TensorType({DT_BF16, DT_FLOAT, DT_FLOAT16}))
    .ATTR(ignore_index, Int, -100)
    .OP_END_FACTORY_REG(CrossEntropyLossGradV2)
} // namespace ge
#endif
