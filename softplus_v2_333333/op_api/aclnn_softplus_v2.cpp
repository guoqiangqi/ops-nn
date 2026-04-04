/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * @file aclnn_softplus_v2.cpp
 * @brief ACLNN L2 API implementation for SoftplusV2
 *
 * Two-phase interface:
 * 1. aclnnSoftplusV2GetWorkspaceSize - parameter check, create executor
 * 2. aclnnSoftplusV2 - execute computation
 */

#include "aclnn_softplus_v2.h"
#include "softplus_v2.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

#define ACLNN_MAX_SHAPE_RANK 8

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
};

static bool CheckNotNull(const aclTensor* x, const aclScalar* beta, const aclScalar* threshold, const aclTensor* y)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(beta, return false);
    OP_CHECK_NULL(threshold, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* y)
{
    // x and y must have same dtype
    OP_CHECK_DTYPE_NOT_MATCH(y, x->GetDataType(), return false);

    if (!CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Dtype not supported: dtype=%d. Supported: FLOAT, FLOAT16, BF16.",
                static_cast<int>(x->GetDataType()));
        return false;
    }
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* y)
{
    auto formatX = x->GetStorageFormat();
    auto formatY = y->GetStorageFormat();

    if (IsPrivateFormat(formatX) || IsPrivateFormat(formatY)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Private format not supported: x=%d, y=%d",
                static_cast<int>(formatX), static_cast<int>(formatY));
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* y)
{
    OP_CHECK_MAX_DIM(x, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(y, ACLNN_MAX_SHAPE_RANK, return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclScalar* beta, const aclScalar* threshold, const aclTensor* y)
{
    if (!CheckNotNull(x, beta, threshold, y)) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!CheckDtypeValid(x, y)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed: x_dtype=%d, y_dtype=%d",
                static_cast<int>(x->GetDataType()), static_cast<int>(y->GetDataType()));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckFormat(x, y)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckFormat failed");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckShape(x, y)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckShape failed");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnSoftplusV2GetWorkspaceSize(
    const aclTensor* x,
    const aclScalar* beta,
    const aclScalar* threshold,
    const aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnSoftplusV2, DFX_IN(x), DFX_OUT(y));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, beta, threshold, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* opResult = l0op::SoftplusV2(xContiguous, beta->ToFloat(),
                                                   threshold->ToFloat(), uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(opResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnSoftplusV2(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSoftplusV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
