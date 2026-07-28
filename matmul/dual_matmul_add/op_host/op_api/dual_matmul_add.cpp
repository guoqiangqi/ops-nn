/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "dual_matmul_add.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "aclnn_kernels/common/op_error_check.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(DualMatmulAdd);

const aclTensor* DualMatmulAdd(const aclTensor* x, const aclTensor* wHigh, const aclTensor* wLow,
                               float wLowScale, int32_t yDtype, aclOpExecutor* executor)
{
    L0_DFX(DualMatmulAdd, x, wHigh, wLow, wLowScale, yDtype);

    const auto& xShape = x->GetViewShape();
    const auto& wHighShape = wHigh->GetViewShape();
    op::Shape outShape({xShape[0], wHighShape[1]});

    static constexpr int32_t Y_DTYPE_FP32 = 0;
    auto outDtype = (yDtype == Y_DTYPE_FP32) ? op::DataType::DT_FLOAT : op::DataType::DT_BF16;
    auto out = executor->AllocTensor(outShape, outDtype);
    OP_CHECK_NULL(out, return nullptr);

    bool transposeX = false;
    bool transposeW = false;
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(DualMatmulAdd, OP_INPUT(x, wHigh, wLow), OP_OUTPUT(out),
                                           OP_ATTR(wLowScale, transposeX, transposeW, yDtype));
    OP_CHECK_ADD_TO_LAUNCHER_LIST_AICORE(ret != ACLNN_SUCCESS, return nullptr,
                                         "DualMatmulAdd ADD_TO_LAUNCHER_LIST_AICORE failed.");
    return out;
}

} // namespace l0op
