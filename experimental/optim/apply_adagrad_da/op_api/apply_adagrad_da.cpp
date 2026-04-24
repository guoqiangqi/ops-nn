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
 * @file apply_adagrad_da.cpp
 * @brief ACLNN L0 API 实现 - ApplyAdagradDA
 */

#include "apply_adagrad_da.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ApplyAdagradDA);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT,
    DataType::DT_FLOAT16,
    DataType::DT_BF16
};

static bool IsAiCoreSupport(const aclTensor* var)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(npuArch == NpuArch::DAV_3510,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "ApplyAdagradDA only supports Ascend950 (DAV_3510), current npuArch=%d",
            static_cast<int>(npuArch)),
        return false);
    OP_CHECK(CheckType(var->GetDataType(), AICORE_DTYPE_SUPPORT_LIST),
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "ApplyAdagradDA dtype=%d not supported. Only FLOAT/FLOAT16/BF16 supported.",
            static_cast<int>(var->GetDataType())),
        return false);
    return true;
}

aclnnStatus ApplyAdagradDA(
    const aclTensor* var,
    const aclTensor* ga,
    const aclTensor* gsa,
    const aclTensor* grad,
    float   lrVal,
    float   l1Val,
    float   l2Val,
    int64_t globalStepVal,
    const aclTensor* varOut,
    const aclTensor* gaOut,
    const aclTensor* gsaOut,
    aclOpExecutor* executor)
{
    L0_DFX(ApplyAdagradDA, var, ga, gsa, grad, lrVal, l1Val, l2Val, globalStepVal,
           varOut, gaOut, gsaOut);

    OP_CHECK(IsAiCoreSupport(var),
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "IsAiCoreSupport check failed"),
        return ACLNN_ERR_PARAM_INVALID);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ApplyAdagradDA,
        OP_INPUT(var, ga, gsa, grad),
        OP_OUTPUT(varOut, gaOut, gsaOut),
        OP_ATTR(lrVal, l1Val, l2Val, globalStepVal));
    OP_CHECK(ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ApplyAdagradDA AiCore launch failed"),
        return ret);

    return ACLNN_SUCCESS;
}

}  // namespace l0op
