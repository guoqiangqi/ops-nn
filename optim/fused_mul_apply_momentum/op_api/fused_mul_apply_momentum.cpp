/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "fused_mul_apply_momentum.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
using namespace op;
namespace l0op {
OP_TYPE_REGISTER(FusedMulApplyMomentum);
std::tuple<const aclTensor*, const aclTensor*> FusedMulApplyMomentum(const aclTensor* var, const aclTensor* accum,
                                                                     const aclTensor* lr, const aclTensor* x1,
                                                                     const aclTensor* momentum, const aclTensor* x2,
                                                                     bool useNesterov, bool useLocking,
                                                                     aclOpExecutor* executor)
{
    L0_DFX(FusedMulApplyMomentum, var, accum, lr, x1, momentum, x2, useNesterov, useLocking);
    auto varOut = executor->AllocTensor(var->GetViewShape(), var->GetDataType());
    auto accumOut = executor->AllocTensor(accum->GetViewShape(), accum->GetDataType());
    if (varOut == nullptr || accumOut == nullptr) {
        return {nullptr, nullptr};
    }
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(FusedMulApplyMomentum, OP_INPUT(var, accum, lr, x1, momentum, x2),
                                           OP_OUTPUT(varOut, accumOut), OP_ATTR(useNesterov, useLocking));
    if (ret != ACLNN_SUCCESS) {
        return {nullptr, nullptr};
    }
    return {varOut, accumOut};
}
} // namespace l0op
