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
 * \file fused_sgd.cpp
 * \brief
 */
#include "fused_sgd.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
#include "opdev/format_utils.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(FusedSgd);

std::tuple<const aclTensorList*, const aclTensorList*, const aclTensorList*> FusedSgd(
    const aclTensorList* params,
    const aclTensorList* grads,
    const aclTensorList* momentumBufferList,
    const aclTensor* gradScale,
    const aclTensor* foundInf,
    float weightDecay,
    float momentum,
    float lr,
    float dampening,
    bool nesterov,
    bool maximize,
    bool isFirstStep,
    aclOpExecutor *executor)
{
    L0_DFX(FusedSgd, params, grads, momentumBufferList, gradScale, foundInf,
           weightDecay, momentum, lr, dampening, nesterov, maximize, isFirstStep);
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(FusedSgd,
        OP_INPUT(params, grads, momentumBufferList, gradScale, foundInf),
        OP_OUTPUT(params, grads, momentumBufferList),
        OP_ATTR(weightDecay, momentum, lr, dampening, nesterov, maximize, isFirstStep));
    if (retAicore != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "FusedSgd ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return std::tuple<const aclTensorList*, const aclTensorList*, const aclTensorList*>(nullptr, nullptr, nullptr);
    }
    return std::tuple<const aclTensorList*, const aclTensorList*, const aclTensorList*>(
        params, grads, momentumBufferList);
}

}  // namespace l0op
