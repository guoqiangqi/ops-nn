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
 * @file aclnn_fake_quant_with_min_max_vars.cpp
 * @brief ACLNN L2 API implementation for FakeQuantWithMinMaxVars
 *
 * Standard two-phase ACLNN API:
 * 1. GetWorkspaceSize: param checks, contiguous handling, workspace sizing
 * 2. aclnnFakeQuantWithMinMaxVars: execute computation
 */

#include "aclnn_fake_quant_with_min_max_vars.h"
#include "fake_quant_with_min_max_vars.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

#define ACLNN_MAX_SHAPE_RANK 8

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT
};

static bool IsDtypeSupported(DataType dtype)
{
    return CheckType(dtype, AICORE_DTYPE_SUPPORT_LIST);
}

static bool HasEmptyTensor(const aclTensor* x, const aclTensor* min, const aclTensor* max)
{
    return x->IsEmpty() || min->IsEmpty() || max->IsEmpty();
}

static bool CheckNotNull(const aclTensor* x, const aclTensor* min, const aclTensor* max, const aclTensor* y)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(min, return false);
    OP_CHECK_NULL(max, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* min, const aclTensor* max, const aclTensor* y)
{
    OP_CHECK_DTYPE_NOT_MATCH(x, min->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(x, max->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(y, x->GetDataType(), return false);

    OP_CHECK(IsDtypeSupported(x->GetDataType()),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Dtype not supported: dtype=%d. Supported: FLOAT.",
                     static_cast<int>(x->GetDataType())),
             return false);
    return true;
}

static bool CheckMinMaxShape(const aclTensor* min, const aclTensor* max)
{
    auto minShape = min->GetViewShape();
    auto maxShape = max->GetViewShape();

    // min and max must be shape=[1]
    if (minShape.GetDimNum() != 1 || minShape.GetShapeSize() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "min shape must be [1], got dim=%zu size=%ld",
                minShape.GetDimNum(), minShape.GetShapeSize());
        return false;
    }
    if (maxShape.GetDimNum() != 1 || maxShape.GetShapeSize() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "max shape must be [1], got dim=%zu size=%ld",
                maxShape.GetDimNum(), maxShape.GetShapeSize());
        return false;
    }
    return true;
}

static bool CheckNumBits(int64_t num_bits)
{
    if (num_bits < 2 || num_bits > 16) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "num_bits must be in [2, 16], got %ld", num_bits);
        return false;
    }
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* min, const aclTensor* max, const aclTensor* y)
{
    auto fmtX = x->GetStorageFormat();
    auto fmtMin = min->GetStorageFormat();
    auto fmtMax = max->GetStorageFormat();
    auto fmtY = y->GetStorageFormat();

    OP_CHECK(!(IsPrivateFormat(fmtX) || IsPrivateFormat(fmtMin) ||
               IsPrivateFormat(fmtMax) || IsPrivateFormat(fmtY)),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Private format not supported: x=%d min=%d max=%d y=%d",
                     static_cast<int>(fmtX), static_cast<int>(fmtMin),
                     static_cast<int>(fmtMax), static_cast<int>(fmtY)),
             return false);
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* y)
{
    OP_CHECK_MAX_DIM(x, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(y, ACLNN_MAX_SHAPE_RANK, return false);
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* x, const aclTensor* min, const aclTensor* max,
    int64_t num_bits, const aclTensor* y)
{
    CHECK_COND(CheckNotNull(x, min, max, y), ACLNN_ERR_PARAM_NULLPTR,
               "CheckNotNull failed: x/min/max/y must not be null");
    CHECK_COND(CheckDtypeValid(x, min, max, y), ACLNN_ERR_PARAM_INVALID,
               "CheckDtypeValid failed: all inputs/output must be float32");
    CHECK_COND(CheckMinMaxShape(min, max), ACLNN_ERR_PARAM_INVALID,
               "CheckMinMaxShape failed: min/max must be shape=[1]");
    CHECK_COND(CheckNumBits(num_bits), ACLNN_ERR_PARAM_INVALID,
               "CheckNumBits failed: num_bits=%ld out of range [2,16]", num_bits);
    CHECK_COND(CheckFormat(x, min, max, y), ACLNN_ERR_PARAM_INVALID,
               "CheckFormat failed: private format not supported");
    CHECK_COND(CheckShape(x, y), ACLNN_ERR_PARAM_INVALID,
               "CheckShape failed: x/y rank must be <= 8");
    return ACLNN_SUCCESS;
}

/**
 * @brief Phase 1: compute workspace size and create executor
 */
extern "C" aclnnStatus aclnnFakeQuantWithMinMaxVarsGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* min,
    const aclTensor* max,
    int64_t num_bits,
    bool narrow_range,
    const aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFakeQuantWithMinMaxVars, DFX_IN(x, min, max), DFX_OUT(y));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, min, max, num_bits, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (HasEmptyTensor(x, min, max)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto minContiguous = l0op::Contiguous(min, uniqueExecutor.get());
    CHECK_RET(minContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto maxContiguous = l0op::Contiguous(max, uniqueExecutor.get());
    CHECK_RET(maxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* opResult = l0op::FakeQuantWithMinMaxVars(
        xContiguous, minContiguous, maxContiguous, num_bits, narrow_range, y, uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(opResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

/**
 * @brief Phase 2: execute computation
 */
extern "C" aclnnStatus aclnnFakeQuantWithMinMaxVars(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFakeQuantWithMinMaxVars);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}