/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_sync_bn_training_update.h"
#include "sync_bn_training_update.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn/aclnn_base.h"
#include "op_api/op_api_def.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"

using namespace op;

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* meanAll, const aclTensor* runningMean, aclTensor* runningMeanUpdate)
{
    OP_CHECK_NULL(meanAll, return false);
    OP_CHECK_NULL(runningMean, return false);
    OP_CHECK_NULL(runningMeanUpdate, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* meanAll, const aclTensor* runningMean, aclTensor* runningMeanUpdate)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(meanAll, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(runningMean, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(runningMeanUpdate, DTYPE_SUPPORT_LIST, return false);
    return true;
}

static bool CheckFormat(const aclTensor* meanAll, const aclTensor* runningMean)
{
    if (op::IsPrivateFormat(meanAll->GetStorageFormat()) || op::IsPrivateFormat(runningMean->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format only support ND.");
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* meanAll, const aclTensor* runningMean, aclTensor* runningMeanUpdate)
{
    // OP_CHECK_SHAPE_NOT_MATCH(meanAll, runningMean, return false);
    // OP_CHECK_SHAPE_NOT_MATCH(meanAll, runningMeanUpdate, return false);
    return true;
}

static aclnnStatus CheckSyncBNTrainingUpdateParams(
    const aclTensor* meanAll, const aclTensor* runningMean, double momentum, aclTensor* runningMeanUpdate)
{
    CHECK_COND(CheckNotNull(meanAll, runningMean, runningMeanUpdate), ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed!");
    CHECK_COND(CheckDtypeValid(meanAll, runningMean, runningMeanUpdate), ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed!");
    CHECK_COND(CheckFormat(meanAll, runningMean), ACLNN_ERR_PARAM_INVALID, "CheckFormat failed!");
    CHECK_COND(CheckShape(meanAll, runningMean, runningMeanUpdate), ACLNN_ERR_PARAM_INVALID, "CheckShape failed!");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSyncBNTrainingUpdateGetWorkspaceSize(
    const aclTensor* meanAll, const aclTensor* runningMean, double momentum, aclTensor* runningMeanUpdate,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnSyncBNTrainingUpdate, DFX_IN(meanAll, runningMean, momentum), DFX_OUT(runningMeanUpdate));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckSyncBNTrainingUpdateParams(meanAll, runningMean, momentum, runningMeanUpdate);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (meanAll->IsEmpty()) {
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto meanAllContiguous = l0op::Contiguous(meanAll, uniqueExecutor.get());
    CHECK_RET(meanAllContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto meanAllCast = l0op::Cast(meanAllContiguous, op::DataType::DT_FLOAT, uniqueExecutor.get());
    CHECK_RET(meanAllCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto runningMeanContiguous = l0op::Contiguous(runningMean, uniqueExecutor.get());
    CHECK_RET(runningMeanContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto runningMeanCast = l0op::Cast(runningMeanContiguous, op::DataType::DT_FLOAT, uniqueExecutor.get());
    CHECK_RET(runningMeanCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto runningMeanUpdateOutput =
        l0op::SyncBNTrainingUpdate(meanAllCast, runningMeanCast, static_cast<float>(momentum), uniqueExecutor.get());
    CHECK_RET(runningMeanUpdateOutput != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto runningMeanUpdateCast = runningMeanUpdateOutput;
    if (runningMeanUpdateOutput->GetDataType() != runningMeanUpdate->GetDataType()) {
        runningMeanUpdateCast = l0op::Cast(runningMeanUpdateOutput, runningMeanUpdate->GetDataType(), uniqueExecutor.get());
        CHECK_RET(runningMeanUpdateCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto viewCopyResult = l0op::ViewCopy(runningMeanUpdateCast, runningMeanUpdate, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSyncBNTrainingUpdate(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSyncBNTrainingUpdate);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}