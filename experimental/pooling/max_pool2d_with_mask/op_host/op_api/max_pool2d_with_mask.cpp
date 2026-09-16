/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "max_pool2d_with_mask.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(MaxPool2dWithMask);

const aclTensor* MaxPool2dWithMask(const aclTensor* self, const aclIntArray* kernelSize, const aclIntArray* stride,
                                   const aclIntArray* padding, const aclIntArray* dilation, bool ceilMode,
                                   aclTensor* out, aclTensor* indices, aclOpExecutor* executor)
{
    L0_DFX(MaxPool2dWithMask, self, out, indices);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(MaxPool2dWithMask, OP_INPUT(self), OP_OUTPUT(out, indices),
                                           OP_ATTR(kernelSize, stride, padding, dilation, ceilMode));
    OP_CHECK(ret == ACL_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxPool2dWithMask ADD_TO_LAUNCHER_LIST_AICORE failed."), return nullptr);
    return out;
}

} // namespace l0op
