/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hard_swish_v2.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(HardSwishV2);

const aclTensor* HardSwishV2(const aclTensor* self, aclOpExecutor* executor)
{
    L0_DFX(HardSwishV2, self);
    auto output = executor->AllocTensor(self->GetStorageShape(), self->GetDataType(), self->GetStorageFormat());
    CHECK_RET(output != nullptr, nullptr);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(HardSwishV2, OP_INPUT(self), OP_OUTPUT(output));
    OP_CHECK(ret == ACLNN_SUCCESS,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "HardSwishV2AiCore ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return output;
}

} // namespace l0op
