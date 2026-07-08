/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_dual_matmul_add.h"
#include "aclnn_kernels/aclnn_common.h"
#include "op_tensor/op_tensor_base.h"

aclnnStatus aclnnDualMatmulAddGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* wHigh,
    const aclTensor* wLow,
    double scale,
    bool transposeX,
    bool transposeW,
    int64_t yDtype,
    const aclTensor* result,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    CHECK_PARAM(workspaceSize != nullptr, "workspaceSize is nullptr");
    CHECK_PARAM(executor != nullptr, "executor is nullptr");

    CHECK_PARAM(x != nullptr, "x is nullptr");
    CHECK_PARAM(wHigh != nullptr, "w_high is nullptr");
    CHECK_PARAM(wLow != nullptr, "w_low is nullptr");
    CHECK_PARAM(result != nullptr, "result is nullptr");

    CHECK_PARAM(yDtype == 0 || yDtype == 1, "y_dtype must be 0 (fp32) or 1 (bf16)");

    CHECK_ACLNN_DATA_TYPE(x, ge::DT_BF16);
    CHECK_ACLNN_DATA_TYPE(wHigh, ge::DT_BF16);
    CHECK_ACLNN_DATA_TYPE(wLow, ge::DT_BF16);
    if (yDtype == 1) {
        CHECK_ACLNN_DATA_TYPE(result, ge::DT_BF16);
    } else {
        CHECK_ACLNN_DATA_TYPE(result, ge::DT_FLOAT);
    }

    auto xShape = x->GetViewShape();
    auto wHighShape = wHigh->GetViewShape();
    auto wLowShape = wLow->GetViewShape();
    auto resultShape = result->GetViewShape();

    CHECK_PARAM(xShape.GetDimNum() == 2, "x must be 2D");
    CHECK_PARAM(wHighShape.GetDimNum() == 2, "w_high must be 2D");
    CHECK_PARAM(wLowShape.GetDimNum() == 2, "w_low must be 2D");
    CHECK_PARAM(resultShape.GetDimNum() == 2, "result must be 2D");

    int64_t M = transposeX ? xShape.GetDim(1) : xShape.GetDim(0);
    int64_t K = transposeX ? xShape.GetDim(0) : xShape.GetDim(1);
    int64_t wHighK = transposeW ? wHighShape.GetDim(1) : wHighShape.GetDim(0);
    int64_t N = transposeW ? wHighShape.GetDim(0) : wHighShape.GetDim(1);
    int64_t wLowK = transposeW ? wLowShape.GetDim(1) : wLowShape.GetDim(0);
    int64_t wLowN = transposeW ? wLowShape.GetDim(0) : wLowShape.GetDim(1);
    int64_t resultM = resultShape.GetDim(0);
    int64_t resultN = resultShape.GetDim(1);

    CHECK_PARAM(K == wHighK, "x K dim must match w_high K dim");
    CHECK_PARAM(K == wLowK, "x K dim must match w_low K dim");
    CHECK_PARAM(N == wLowN, "w_high N dim must match w_low N dim");
    CHECK_PARAM(M == resultM, "result M dim must match x M dim");
    CHECK_PARAM(N == resultN, "result N dim must match w_high N dim");

    CREATE_EXECUTOR();
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDualMatmulAdd(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    RUN_EXECUTOR();
    return ACLNN_SUCCESS;
}
