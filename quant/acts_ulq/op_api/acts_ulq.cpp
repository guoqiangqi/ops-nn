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

#include "acts_ulq.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ActsUlq);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT
};

static bool IsAiCoreSupport(const aclTensor* data)
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(npuArch == NpuArch::DAV_3510,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "ActsUlq not supported on this platform: npuArch=%d.",
                     static_cast<int>(npuArch)),
             return false);
    OP_CHECK(CheckType(data->GetDataType(), AICORE_DTYPE_SUPPORT_LIST),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "ActsUlq not supported: dtype=%d. Supported: FLOAT16, FLOAT.",
                     static_cast<int>(data->GetDataType())),
             return false);
    return true;
}

static bool ActsUlqAiCore(const aclTensor* data, const aclTensor* clampMin, const aclTensor* clampMax,
                            bool fixedMin, int64_t numBits,
                            const aclTensor* output, const aclTensor* clampMinMask,
                            const aclTensor* clampMaxMask, const aclTensor* xClampedLoss,
                            aclOpExecutor* executor)
{
    L0_DFX(ActsUlqAiCore, data, clampMin, clampMax, output, clampMinMask, clampMaxMask, xClampedLoss);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ActsUlq,
        OP_INPUT(data, clampMin, clampMax),
        OP_OUTPUT(output, clampMinMask, clampMaxMask, xClampedLoss),
        OP_ATTR(fixedMin, numBits));
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "ActsUlqAiCore failed."),
        return false);
    return true;
}

bool ActsUlq(const aclTensor* data, const aclTensor* clampMin, const aclTensor* clampMax,
             bool fixedMin, int64_t numBits,
             const aclTensor* output, const aclTensor* clampMinMask,
             const aclTensor* clampMaxMask, const aclTensor* xClampedLoss,
             aclOpExecutor* executor)
{
    OP_CHECK(IsAiCoreSupport(data),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "IsAiCoreSupport check failed."),
             return false);

    return ActsUlqAiCore(data, clampMin, clampMax, fixedMin, numBits,
                          output, clampMinMask, clampMaxMask, xClampedLoss, executor);
}

} // namespace l0op
