/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Applies a per-head sigmoid gate to attention.
 * @par Inputs:
 * @li x: BF16 ND tensor [M, K].
 * @li weight: BF16 ND tensor [N, K]. The projection uses its transpose.
 * @li attention: BF16 ND tensor [M, N, D].
 * @par Outputs:
 * @li y: BF16 ND tensor [M, N, D]. The FP32 sigmoid is rounded to BF16 before multiplication.
 */
REG_OP(FusedGateMatmulSigmoidMul)
    .INPUT(x, TensorType({DT_BF16}))
    .INPUT(weight, TensorType({DT_BF16}))
    .INPUT(attention, TensorType({DT_BF16}))
    .OUTPUT(y, TensorType({DT_BF16}))
    .OP_END_FACTORY_REG(FusedGateMatmulSigmoidMul);
} // namespace ge
