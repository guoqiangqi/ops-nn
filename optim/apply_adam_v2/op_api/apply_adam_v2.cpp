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
 * \file apply_adam_v2.cpp
 * \brief
 */
#include "apply_adam_v2.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ApplyAdamV2);

void ApplyAdamV2(
    const aclTensor* var, const aclTensor* m, const aclTensor* v,
    const aclTensor* lr, const aclTensor* beta1, const aclTensor* beta2,
    const aclTensor* epsilon, const aclTensor* grad,
    const aclTensor* maxGradNorm, const aclTensor* globalGradNorm,
    const aclTensor* weightDecay, const aclTensor* stepSize,
    const char* adamMode, aclOpExecutor* executor)
{
    L0_DFX(ApplyAdamV2, var, m, v, lr, beta1, beta2, epsilon, grad,
           maxGradNorm, globalGradNorm, weightDecay, stepSize, adamMode);
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(ApplyAdamV2,
                                                  OP_INPUT(var, m, v, lr, beta1, beta2, epsilon, grad,
                                                           maxGradNorm, globalGradNorm, weightDecay, stepSize),
                                                  OP_OUTPUT(var, m, v),
                                                  OP_ATTR(adamMode));
    if (retAicore != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ApplyAdamV2 ADD_TO_LAUNCHER_LIST_AICORE failed.");
    }
}

} // namespace l0op
