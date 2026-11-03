/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "squared_relu.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(SquaredRelu);

const aclTensor* SquaredRelu(const aclTensor* input, aclOpExecutor* executor)
{
    L0_DFX(SquaredRelu, input);
    // kernel按input的shape计算，输出为与input同shape的连续tensor，
    // 非连续out由L1的ViewCopy按逻辑视图回写
    auto squaredReluOut = executor->AllocTensor(input->GetViewShape(), input->GetDataType(), op::Format::FORMAT_ND);
    OP_CHECK(squaredReluOut != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "SquaredRelu alloc output tensor failed."),
             return nullptr);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(SquaredRelu, OP_INPUT(input), OP_OUTPUT(squaredReluOut));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return nullptr,
                                         "SquaredRelu ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return squaredReluOut;
}
} // namespace l0op
