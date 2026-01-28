/**
 * This program is free software, you can redistribute it and/or modify it.
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED, INCLUDING
 * BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_unpool2_d.cpp
 * \brief
 */
#include "max_unpool2_d.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(MaxUnpool2D);

static const aclTensor* MaxUnpool2DAiCore(const aclTensor* data, const aclTensor* indices, const aclTensor* updates, int64_t axis,
                                            const std::string& reduction, aclOpExecutor* executor)
{
    L0_DFX(MaxUnpool2DAiCore, data, indices, updates, axis, reduction);
    auto selfOut = const_cast<aclTensor*>(data);
    auto retAicore = ADD_TO_LAUNCHER_LIST_AICORE(MaxUnpool2D, OP_INPUT(data, indices, updates), OP_OUTPUT(selfOut), OP_ATTR(axis, reduction));
    OP_CHECK(
        retAicore == ACLNN_SUCCESS, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "MaxUnpool2D ADD_TO_LAUNCHER_LIST_AICORE failed."),
        return nullptr);
    return selfOut;
}

const aclTensor* MaxUnpool2D(const aclTensor* data, const aclTensor* indices, const aclTensor* updates, int64_t axis,
                                const std::string& reduction, aclOpExecutor* executor)
{
    L0_DFX(MaxUnpool2D, data, indices, updates, axis, reduction);
    return MaxUnpool2DAiCore(data, indices, updates, axis, reduction, executor);
}

} // namespace l0op