/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file l2_normalize.cpp
 * @brief ACLNN L0 API 实现 - L2Normalize
 *
 * L0 API 职责：Kernel 调度（输出 tensor 由 L2 API 指定：连续时直接用用户 out，
 * 非连续时由 L2 API 先分配连续临时 tensor，计算后 ViewCopy 回写）。
 */

#include "l2_normalize.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(L2Normalize);

static const aclTensor* L2NormalizeAiCore(const aclTensor* x, const aclIntArray* axis, float eps, aclTensor* out,
                                          aclOpExecutor* executor)
{
    L0_DFX(L2NormalizeAiCore, x, axis, eps, out);

    // 属性按 IR 定义顺序传入：attr0 axis(ListInt) / attr1 eps(Float)
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(L2Normalize, OP_INPUT(x), OP_OUTPUT(out), OP_ATTR(axis, eps));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE(ret, "L2NormalizeAiCore ADD_TO_LAUNCHER_LIST_AICORE failed, ret=%d.", static_cast<int>(ret)),
             return nullptr);
    return out;
}

const aclTensor* L2Normalize(const aclTensor* x, const aclIntArray* axis, float eps, aclTensor* out,
                             aclOpExecutor* executor)
{
    return L2NormalizeAiCore(x, axis, eps, out, executor);
}

} // namespace l0op
