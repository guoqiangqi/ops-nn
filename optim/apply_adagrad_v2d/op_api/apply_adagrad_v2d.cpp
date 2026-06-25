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
 * @file apply_adagrad_v2d.cpp
 * @brief ACLNN L0 API 实现 - ApplyAdagradV2d
 *
 * CACHE-SAFE: lr/epsilon 为标量 Tensor 输入（aclTensor*），kernel 从 GM_ADDR 读取。
 * L0 API 职责：平台检查、Kernel 调度
 */

#include "apply_adagrad_v2d.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ApplyAdagradV2d);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
};

static bool IsAiCoreSupport(const aclTensor* var)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(npuArch == NpuArch::DAV_3510,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "ApplyAdagradV2d not supported on this platform: npuArch=%d.",
                     static_cast<int>(npuArch)),
             return false);
    OP_CHECK(CheckType(var->GetDataType(), AICORE_DTYPE_SUPPORT_LIST),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "ApplyAdagradV2d not supported: dtype=%d. Supported: FLOAT, FLOAT16, BF16.",
                     static_cast<int>(var->GetDataType())),
             return false);
    return true;
}

static bool ApplyAdagradV2dAiCore(
    const aclTensor* var, const aclTensor* accum, const aclTensor* grad,
    const aclTensor* lr, const aclTensor* epsilon, bool updateSlots,
    aclTensor* outVar, aclTensor* outAccum,
    aclOpExecutor* executor)
{
    L0_DFX(ApplyAdagradV2dAiCore, var, accum, grad, lr, epsilon, outVar, outAccum);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ApplyAdagradV2d,
        OP_INPUT(var, accum, grad, lr, epsilon),
        OP_OUTPUT(outVar, outAccum),
        OP_ATTR(updateSlots));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ApplyAdagradV2dAiCore failed."),
        return false);
    return true;
}

bool ApplyAdagradV2d(
    const aclTensor* var, const aclTensor* accum, const aclTensor* grad,
    const aclTensor* lr, const aclTensor* epsilon, bool updateSlots,
    aclTensor* outVar, aclTensor* outAccum,
    aclOpExecutor* executor)
{
    OP_CHECK(IsAiCoreSupport(var),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "IsAiCoreSupport check failed."),
             return false);

    return ApplyAdagradV2dAiCore(var, accum, grad, lr, epsilon, updateSlots,
                                  outVar, outAccum, executor);
}

} // namespace l0op
