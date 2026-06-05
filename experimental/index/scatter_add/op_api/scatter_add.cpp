/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "scatter_add.h"

#include "op_api/aclnn_util.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(ScatterAdd);

const aclTensor *ScatterAdd(const aclTensor *varRef, const aclTensor *indices, const aclTensor *updates,
                            bool useLocking, aclOpExecutor *executor)
{
    L0_DFX(ScatterAdd, varRef, indices, updates, useLocking);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        ScatterAdd, OP_INPUT(varRef, indices, updates), OP_OUTPUT(varRef), OP_ATTR(useLocking));
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);
    return varRef;
}

}  // namespace l0op
