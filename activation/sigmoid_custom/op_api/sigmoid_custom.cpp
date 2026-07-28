/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "sigmoid_custom.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/aclnn_util.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(SigmoidCustom);

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

inline static bool IsAiCoreSupport(const aclTensor* self)
{
    return CheckType(self->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
}

inline static const aclTensor* SigmoidCustomAiCore(const aclTensor* self, aclTensor* sigmoidOut,
                                                     aclOpExecutor* executor)
{
    L0_DFX(SigmoidCustomAiCore, self, sigmoidOut);
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(SigmoidCustom, OP_INPUT(self), OP_OUTPUT(sigmoidOut));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(retAicore != ACLNN_SUCCESS, return nullptr,
                                         "SigmoidCustom ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return sigmoidOut;
}

inline static const aclTensor* SigmoidCustomAiCpu(const aclTensor* self, aclTensor* sigmoidOut,
                                                    aclOpExecutor* executor)
{
    L0_DFX(SigmoidCustomAiCpu, self, sigmoidOut);

    static internal::AicpuTaskSpace space("SigmoidCustom");
    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(SigmoidCustom, OP_ATTR_NAMES(), OP_INPUT(self), OP_OUTPUT(sigmoidOut));
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);

    return sigmoidOut;
}

const aclTensor* SigmoidCustom(const aclTensor* self, aclOpExecutor* executor)
{
    auto sigmoidOut = executor->AllocTensor(self->GetViewShape(), self->GetDataType(), op::Format::FORMAT_ND);

    if (IsAiCoreSupport(self)) {
        return SigmoidCustomAiCore(self, sigmoidOut, executor);
    } else {
        return SigmoidCustomAiCpu(self, sigmoidOut, executor);
    }
}

} // namespace l0op
