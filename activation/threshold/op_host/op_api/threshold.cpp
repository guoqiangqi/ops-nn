/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file threshold.cpp
 * \brief
 */
#include "opdev/op_executor.h"
#include "opdev/shape_utils.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "activation/common/op_api/threshold.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(Threshold);

const aclTensor* Threshold(const aclTensor* self, float threshold, aclOpExecutor* executor)
{
    L0_DFX(Threshold, self, threshold);

    auto out = executor->AllocTensor(self->GetStorageShape(), self->GetDataType(), self->GetStorageFormat());
    CHECK_RET(out != nullptr, nullptr);

    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(Threshold, OP_INPUT(self), OP_OUTPUT(out), OP_ATTR(threshold));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(
        retAicore != ACLNN_SUCCESS, return nullptr, "Threshold ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return out;
}
} // namespace l0op
