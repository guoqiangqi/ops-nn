/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fused_gate_matmul_sigmoid_mul.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FusedGateMatmulSigmoidMul);

aclnnStatus FusedGateMatmulSigmoidMul(const aclTensor* x, const aclTensor* weight, const aclTensor* attention,
                                      const aclTensor* y, aclOpExecutor* executor)
{
    L0_DFX(FusedGateMatmulSigmoidMul, x, weight, attention);
    return ADD_TO_LAUNCHER_LIST_AICORE(FusedGateMatmulSigmoidMul, OP_INPUT(x, weight, attention), OP_OUTPUT(y));
}
} // namespace l0op
