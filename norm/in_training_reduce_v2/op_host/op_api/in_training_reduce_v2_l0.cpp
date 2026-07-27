/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "in_training_reduce_v2_l0.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(InTrainingReduceV2);

// 输出 sum / squareSum 恒 fp32、format 恒 ND（与 op-def 输出注册一致，kernel 选型只按 x format 走），
// shape=outShape（[N,C,1,1] / [N,C,1,1,1]）。
// 与 batch_norm_v3 的 BNTrainingReduce launcher 同构，但输出 shape 直接为 outShape、无需 squeeze/unsqueeze。
// 注意：输出 format 必须与用户侧 sum/squareSum（ND）一致，否则 L2 的 ViewCopy(NCHW->ND) 会报 161002。
const std::array<aclTensor*, 2> InTrainingReduceV2(const aclTensor* x, const op::Shape& outShape,
                                                   aclOpExecutor* executor)
{
    L0_DFX(InTrainingReduceV2, x);

    auto sum = executor->AllocTensor(outShape, DataType::DT_FLOAT, op::Format::FORMAT_ND);
    auto squareSum = executor->AllocTensor(outShape, DataType::DT_FLOAT, op::Format::FORMAT_ND);
    if (sum == nullptr || squareSum == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "InTrainingReduceV2 AllocTensor for sum/squareSum failed.");
        return {nullptr, nullptr};
    }

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(InTrainingReduceV2, OP_INPUT(x), OP_OUTPUT(sum, squareSum));
    if (ret != ACL_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "InTrainingReduceV2 ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return {nullptr, nullptr};
    }
    return {sum, squareSum};
}
} // namespace l0op
