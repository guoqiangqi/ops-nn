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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include "aclnn_acts_ulq.h"
#include "acts_ulq.h"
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
    DataType::DT_FLOAT16, DataType::DT_FLOAT
};

static bool IsDtypeSupported(DataType dtype)
{
    return CheckType(dtype, AICORE_DTYPE_SUPPORT_LIST);
}

static bool HasEmptyTensor(const aclTensor* data, const aclTensor* clampMin, const aclTensor* clampMax)
{
    return data->IsEmpty() || clampMin->IsEmpty() || clampMax->IsEmpty();
}

static bool CheckNotNull(const aclTensor* data, const aclTensor* clampMin, const aclTensor* clampMax,
                          const aclTensor* output, const aclTensor* clampMinMask,
                          const aclTensor* clampMaxMask, const aclTensor* xClampedLoss)
{
    OP_CHECK_NULL(data, return false);
    OP_CHECK_NULL(clampMin, return false);
    OP_CHECK_NULL(clampMax, return false);
    OP_CHECK_NULL(output, return false);
    OP_CHECK_NULL(clampMinMask, return false);
    OP_CHECK_NULL(clampMaxMask, return false);
    OP_CHECK_NULL(xClampedLoss, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* data, const aclTensor* clampMin, const aclTensor* clampMax)
{
    OP_CHECK_DTYPE_NOT_MATCH(clampMin, data->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(clampMax, data->GetDataType(), return false);

    OP_CHECK(IsDtypeSupported(data->GetDataType()),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Dtype not supported: dtype=%d. Supported: FLOAT16, FLOAT.",
                     static_cast<int>(data->GetDataType())),
             return false);
    return true;
}

static bool CheckShape(const aclTensor* data, const aclTensor* clampMin, const aclTensor* clampMax,
                        const aclTensor* output, const aclTensor* clampMinMask,
                        const aclTensor* clampMaxMask, const aclTensor* xClampedLoss)
{
    OP_CHECK_MAX_DIM(data, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(clampMin, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(clampMax, ACLNN_MAX_SHAPE_RANK, return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* data, const aclTensor* clampMin, const aclTensor* clampMax,
                                const aclTensor* output, const aclTensor* clampMinMask,
                                const aclTensor* clampMaxMask, const aclTensor* xClampedLoss)
{
    CHECK_COND(CheckNotNull(data, clampMin, clampMax, output, clampMinMask, clampMaxMask, xClampedLoss),
               ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
    CHECK_COND(CheckDtypeValid(data, clampMin, clampMax), ACLNN_ERR_PARAM_INVALID,
               "CheckDtypeValid failed");
    CHECK_COND(CheckShape(data, clampMin, clampMax, output, clampMinMask, clampMaxMask, xClampedLoss),
               ACLNN_ERR_PARAM_INVALID, "CheckShape failed");
    return ACLNN_SUCCESS;
}

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnActsUlqGetWorkspaceSize(
    const aclTensor* data,
    const aclTensor* clampMin,
    const aclTensor* clampMax,
    bool fixedMin,
    int64_t numBits,
    const aclTensor* output,
    const aclTensor* clampMinMask,
    const aclTensor* clampMaxMask,
    const aclTensor* xClampedLoss,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnActsUlq, DFX_IN(data, clampMin, clampMax),
                   DFX_OUT(output, clampMinMask, clampMaxMask, xClampedLoss));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(data, clampMin, clampMax, output, clampMinMask, clampMaxMask, xClampedLoss);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (HasEmptyTensor(data, clampMin, clampMax)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto dataContiguous = l0op::Contiguous(data, uniqueExecutor.get());
    CHECK_RET(dataContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto cminContiguous = l0op::Contiguous(clampMin, uniqueExecutor.get());
    CHECK_RET(cminContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto cmaxContiguous = l0op::Contiguous(clampMax, uniqueExecutor.get());
    CHECK_RET(cmaxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto result = l0op::ActsUlq(dataContiguous, cminContiguous, cmaxContiguous,
                                 fixedMin, numBits,
                                 output, clampMinMask, clampMaxMask, xClampedLoss,
                                 uniqueExecutor.get());
    CHECK_RET(result, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" __attribute__((visibility("default"))) aclnnStatus aclnnActsUlq(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnActsUlq);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
