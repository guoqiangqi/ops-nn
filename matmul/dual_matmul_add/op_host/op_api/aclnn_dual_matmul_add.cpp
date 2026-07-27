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
#include <cmath>
#include <climits>
#include <cstring>

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "log/log.h"

using namespace op;

namespace {
const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_BF16};
static constexpr size_t DIM_LEN = 2;
static constexpr int64_t Y_DTYPE_FP32 = 0;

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
                            int64_t yDtype)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(wHigh, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(wLow, DTYPE_SUPPORT_LIST, return false);

    OP_CHECK_DTYPE_NOT_MATCH(wHigh, x->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(wLow, x->GetDataType(), return false);

    if (yDtype != Y_DTYPE_FP32) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y_dtype only supports 0 (FP32), got %ld", yDtype);
        return false;
    }

    OP_CHECK_DTYPE_NOT_SUPPORT(y, {op::DataType::DT_FLOAT}, return false);
    return true;
}

static bool CheckScaleValid(float scale)
{
    if (std::isnan(scale)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "w_low_scale is NaN");
        return false;
    }
    if (std::isinf(scale)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "w_low_scale is Inf");
        return false;
    }
    constexpr float EXPECTED_SCALE = 0.00390625f;
    constexpr float SCALE_EPSILON = 1e-7f;
    if (std::fabs(scale - EXPECTED_SCALE) > SCALE_EPSILON) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "w_low_scale only supports 1/256 (0.00390625), got %f", scale);
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* wHigh, const aclTensor* wLow, const aclTensor* y,
                       bool transposeX, bool transposeW)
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

    int64_t M = transposeX ? xShape[1] : xShape[0];
    int64_t K = transposeX ? xShape[0] : xShape[1];
    int64_t wHighK = transposeW ? wHighShape[1] : wHighShape[0];
    int64_t N = transposeW ? wHighShape[0] : wHighShape[1];
    int64_t wLowK = transposeW ? wLowShape[1] : wLowShape[0];
    int64_t wLowN = transposeW ? wLowShape[0] : wLowShape[1];

    if (M == 0 || M > static_cast<int64_t>(INT32_MAX) || N == 0 || N > static_cast<int64_t>(INT32_MAX) || K == 0 ||
        K > static_cast<int64_t>(INT32_MAX)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "m, k, n must be within the range (0, INT32_MAX], got m=%ld, k=%ld, n=%ld", M,
                K, N);
        return false;
    }

    if (K != wHighK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x K(%ld) must match w_high K(%ld)", K, wHighK);
        return false;
    }
    if (K != wLowK) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x K(%ld) must match w_low K(%ld)", K, wLowK);
        return false;
    }
    if (N != wLowN) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "w_high N(%ld) must match w_low N(%ld)", N, wLowN);
        return false;
    }

    if (yShape[0] != M || yShape[1] != N) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y shape must be [%ld, %ld], but got [%ld, %ld]", M, N, yShape[0], yShape[1]);
        return false;
    }

    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* wHigh, const aclTensor* wLow, const aclTensor* y,
                               float wLowScale, int64_t yDtype, bool transposeX, bool transposeW)
{
    CHECK_RET(CheckNotNull(x, wHigh, wLow, y), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, wHigh, wLow, y, yDtype), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, wHigh, wLow, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckScaleValid(wLowScale), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, wHigh, wLow, y, transposeX, transposeW), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

} // namespace

aclnnStatus aclnnDualMatmulAddGetWorkspaceSize(const aclTensor* x, const aclTensor* w_high, const aclTensor* w_low,
                                               const aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnDualMatmulAdd, DFX_IN(x, w_high, w_low, y), DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    float wLowScale = 0.00390625f;
    int64_t yDtype = 0;
    bool transposeX = false;
    bool transposeW = false;

    auto attrCtx = uniqueExecutor->GetAttrContext();
    if (attrCtx != nullptr) {
        wLowScale = attrCtx->GetAttr<float>("w_low_scale", wLowScale);
        yDtype = attrCtx->GetAttr<int64_t>("y_dtype", yDtype);
        transposeX = attrCtx->GetAttr<bool>("transpose_x", transposeX);
        transposeW = attrCtx->GetAttr<bool>("transpose_w", transposeW);
    }

    auto ret = CheckParams(x, w_high, w_low, y, wLowScale, yDtype, transposeX, transposeW);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    *workspaceSize = 0;
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDualMatmulAdd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnDualMatmulAdd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
