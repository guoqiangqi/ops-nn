/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */
/**
 * @file apply_adam_with_amsgrad_v2.cpp
 * @brief ACLNN L0 API implementation for ApplyAdamWithAmsgradV2
 *
 * The Kernel receives 5 input + 4 output Tensor (inplace via L2 ViewCopy)
 * plus 6 scalar Attrs (beta1Power, beta2Power, lr, beta1, beta2, epsilon).
 */

#include "apply_adam_with_amsgrad_v2.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ApplyAdamWithAmsgradV2);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT
};

static bool IsAiCoreSupport(const aclTensor* var)
{
    return CheckType(var->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

static const aclTensor* ApplyAdamWithAmsgradV2AiCore(
    const aclTensor* var,
    const aclTensor* m,
    const aclTensor* v,
    const aclTensor* vhat,
    const aclTensor* grad,
    const aclTensor* varOut,
    const aclTensor* mOut,
    const aclTensor* vOut,
    const aclTensor* vhatOut,
    float beta1Power, float beta2Power, float lr,
    float beta1, float beta2, float epsilon,
    aclOpExecutor* executor)
{
    L0_DFX(ApplyAdamWithAmsgradV2AiCore, var, m, v, vhat, grad, varOut, mOut, vOut, vhatOut);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ApplyAdamWithAmsgradV2,
        OP_INPUT(var, m, v, vhat, grad),
        OP_OUTPUT(varOut, mOut, vOut, vhatOut),
        OP_ATTR(beta1Power, beta2Power, lr, beta1, beta2, epsilon));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ApplyAdamWithAmsgradV2AiCore failed."),
        return nullptr);
    return varOut;
}

ApplyAdamWithAmsgradV2Outputs ApplyAdamWithAmsgradV2(
    const aclTensor* var, const aclTensor* m, const aclTensor* v,
    const aclTensor* vhat, const aclTensor* grad,
    float beta1Power, float beta2Power, float lr,
    float beta1, float beta2, float epsilon,
    aclOpExecutor* executor)
{
    ApplyAdamWithAmsgradV2Outputs emptyResult = {nullptr, nullptr, nullptr, nullptr};

    if (!IsAiCoreSupport(var)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "ApplyAdamWithAmsgradV2 not supported: dtype=%d.",
                static_cast<int>(var->GetDataType()));
        return emptyResult;
    }

    auto varShape = var->GetViewShape();

    const aclTensor* varOut = executor->AllocTensor(varShape, var->GetDataType());
    const aclTensor* mOut = executor->AllocTensor(varShape, var->GetDataType());
    const aclTensor* vOut = executor->AllocTensor(varShape, var->GetDataType());
    const aclTensor* vhatOut = executor->AllocTensor(varShape, var->GetDataType());

    const aclTensor* result = ApplyAdamWithAmsgradV2AiCore(
        var, m, v, vhat, grad,
        varOut, mOut, vOut, vhatOut,
        beta1Power, beta2Power, lr, beta1, beta2, epsilon, executor);
    if (result == nullptr) {
        return emptyResult;
    }

    return {varOut, mOut, vOut, vhatOut};
}

} // namespace l0op
