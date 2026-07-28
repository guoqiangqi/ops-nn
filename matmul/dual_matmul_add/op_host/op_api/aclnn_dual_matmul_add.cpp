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
#include "dual_matmul_add.h"
#include "aclnn_kernels/contiguous.h"
#include <cmath>
#include <climits>
#include <cstring>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "log/log.h"

using namespace op;

namespace {
const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_BF16};
static constexpr size_t DIM_LEN = 2;
static constexpr int8_t Y_DTYPE_FP32 = 0;

bool CheckNotNull(const aclTensor* x, const aclTensor* wHigh, const aclTensor* wLow, const aclTensor* y)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(wHigh, return false);
    OP_CHECK_NULL(wLow, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* wHigh, const aclTensor* wLow, const aclTensor* y)
{
    auto fmtX = ge::GetPrimaryFormat(x->GetStorageFormat());
    auto fmtWHigh = ge::GetPrimaryFormat(wHigh->GetStorageFormat());
    auto fmtWLow = ge::GetPrimaryFormat(wLow->GetStorageFormat());
    auto fmtY = ge::GetPrimaryFormat(y->GetStorageFormat());
    if (fmtX != ge::FORMAT_ND || fmtWHigh != ge::FORMAT_ND || fmtWLow != ge::FORMAT_ND || fmtY != ge::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "DualMatmulAdd only supports ND format, got x=%d, w_high=%d, w_low=%d, y=%d",
                static_cast<int32_t>(fmtX), static_cast<int32_t>(fmtWHigh), static_cast<int32_t>(fmtWLow),
                static_cast<int32_t>(fmtY));
        return false;
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* wHigh, const aclTensor* wLow, const aclTensor* y,
                            int8_t yDtype)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(wHigh, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(wLow, DTYPE_SUPPORT_LIST, return false);

    OP_CHECK_DTYPE_NOT_MATCH(wHigh, x->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(wLow, x->GetDataType(), return false);

    if (yDtype != Y_DTYPE_FP32) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y_dtype only supports 0 (FP32), got %d", yDtype);
        return false;
    }

    OP_CHECK_DTYPE_NOT_SUPPORT(y, {op::DataType::DT_FLOAT}, return false);
    return true;
}

static bool CheckScaleValid(float wLowScale)
{
    if (std::isnan(wLowScale)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "w_low_scale is NaN");
        return false;
    }
    if (std::isinf(wLowScale)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "w_low_scale is Inf");
        return false;
    }
    constexpr float EXPECTED_SCALE = 0.00390625f;
    constexpr float SCALE_EPSILON = 1e-7f;
    if (std::fabs(wLowScale - EXPECTED_SCALE) > SCALE_EPSILON) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "w_low_scale only supports 1/256 (0.00390625), got %f", wLowScale);
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* wHigh, const aclTensor* wLow, const aclTensor* y)
{
    OP_CHECK_MAX_DIM(x, DIM_LEN, return false);
    OP_CHECK_MIN_DIM(x, DIM_LEN, return false);
    OP_CHECK_MAX_DIM(wHigh, DIM_LEN, return false);
    OP_CHECK_MIN_DIM(wHigh, DIM_LEN, return false);
    OP_CHECK_MAX_DIM(wLow, DIM_LEN, return false);
    OP_CHECK_MIN_DIM(wLow, DIM_LEN, return false);
    OP_CHECK_MAX_DIM(y, DIM_LEN, return false);
    OP_CHECK_MIN_DIM(y, DIM_LEN, return false);

    const auto& xShape = x->GetViewShape();
    const auto& wHighShape = wHigh->GetViewShape();
    const auto& wLowShape = wLow->GetViewShape();
    const auto& yShape = y->GetViewShape();

    int64_t m = xShape[0];
    int64_t k = xShape[1];
    int64_t wHighK = wHighShape[0];
    int64_t n = wHighShape[1];
    int64_t wLowK = wLowShape[0];
    int64_t wLowN = wLowShape[1];

    if (m == 0 || m > static_cast<int64_t>(INT32_MAX) || n == 0 || n > static_cast<int64_t>(INT32_MAX) || k == 0 ||
        k > static_cast<int64_t>(INT32_MAX)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "m, k, n must be within the range (0, INT32_MAX], got m=%ld, k=%ld, n=%ld", m,
                k, n);
        return false;
    }

    if (k != wHighK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x K(%ld) must match w_high K(%ld)", k, wHighK);
        return false;
    }
    if (k != wLowK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x K(%ld) must match w_low K(%ld)", k, wLowK);
        return false;
    }
    if (n != wLowN) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "w_high N(%ld) must match w_low N(%ld)", n, wLowN);
        return false;
    }

    if (yShape[0] != m || yShape[1] != n) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y shape must be [%ld, %ld], but got [%ld, %ld]", m, n, yShape[0], yShape[1]);
        return false;
    }

    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* wHigh, const aclTensor* wLow, const aclTensor* y,
                               float wLowScale, int8_t yDtype)
{
    CHECK_RET(CheckNotNull(x, wHigh, wLow, y), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, wHigh, wLow, y, yDtype), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, wHigh, wLow, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckScaleValid(wLowScale), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, wHigh, wLow, y), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnDualMatmulAddGetWorkspaceSize(const aclTensor* x, const aclTensor* wHigh, const aclTensor* wLow,
                                               const aclTensor* y, float wLowScale, int8_t yDtype,
                                               uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnDualMatmulAdd, DFX_IN(x, wHigh, wLow, y, wLowScale, yDtype), DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, wHigh, wLow, y, wLowScale, yDtype);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto result = l0op::DualMatmulAdd(x, wHigh, wLow, y, wLowScale, static_cast<int32_t>(yDtype),
                                      uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(result, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDualMatmulAdd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnDualMatmulAdd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
