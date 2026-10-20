/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "foreach_sub_scalar_inplace_l0op.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(ForeachSubScalarInplace);

aclnnStatus ForeachSubScalarInplace(const aclTensorList* x, const aclTensor* scalar, const aclTensorList* xRef,
                                    aclOpExecutor* executor)
{
    L0_DFX(ForeachSubScalarInplace, x, scalar);
    // Inplace: the kernel reads x and writes xRef; both refer to the same contiguous buffers here.
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ForeachSubScalarInplace, OP_INPUT(x, scalar), OP_OUTPUT(xRef));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ret, "Failed to add ForeachSubScalarInplace to the launcher list.");
    }
    return ret;
}
} // namespace l0op
