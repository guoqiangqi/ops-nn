/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_scatter_add.h"
#include "scatter_add.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr size_t MIN_INPUT_DIM_NUM = 1;
constexpr size_t MAX_INPUT_DIM_NUM = 8;

const std::initializer_list<op::DataType> DATA_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_INT32};
const std::initializer_list<op::DataType> INDEX_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT32,
                                                                       op::DataType::DT_INT64};
const std::initializer_list<op::DataType> EMPTY_DTYPE_SUPPORT_LIST = {};

const std::initializer_list<op::DataType>& GetDtypeSupportList()
{
    if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910 ||
        (GetCurrentPlatformInfo().GetSocVersion() >= SocVersion::ASCEND910B &&
         GetCurrentPlatformInfo().GetSocVersion() <= SocVersion::ASCEND910E)) {
        return DATA_DTYPE_SUPPORT_LIST;
    }
    return EMPTY_DTYPE_SUPPORT_LIST;
}

bool CheckNotNull(const aclTensor* varRef, const aclTensor* indices, const aclTensor* updates)
{
    OP_CHECK_NULL(varRef, return false);
    OP_CHECK_NULL(indices, return false);
    OP_CHECK_NULL(updates, return false);
    return true;
}

bool CheckDtypeValid(const aclTensor* varRef, const aclTensor* indices, const aclTensor* updates)
{
    auto supportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(varRef, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(indices, INDEX_DTYPE_SUPPORT_LIST, return false);
    if (varRef->GetDataType() != updates->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "updates dtype %s should be same as varRef dtype %s.",
                op::ToString(updates->GetDataType()).GetString(),
                op::ToString(varRef->GetDataType()).GetString());
        return false;
    }
    return true;
}

bool CheckShapeForScatterAdd(const aclTensor* varRef, const aclTensor* indices, const aclTensor* updates)
{
    OP_CHECK_MIN_DIM(varRef, MIN_INPUT_DIM_NUM, return false);
    OP_CHECK_MIN_DIM(indices, MIN_INPUT_DIM_NUM, return false);
    OP_CHECK_MIN_DIM(updates, MIN_INPUT_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(varRef, MAX_INPUT_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(indices, MAX_INPUT_DIM_NUM, return false);
    OP_CHECK_MAX_DIM(updates, MAX_INPUT_DIM_NUM, return false);

    op::Shape varShape = varRef->GetViewShape();
    op::Shape indicesShape = indices->GetViewShape();
    op::Shape updatesShape = updates->GetViewShape();

    size_t varDimNum = varShape.GetDimNum();
    size_t indicesDimNum = indicesShape.GetDimNum();
    size_t updatesDimNum = updatesShape.GetDimNum();
    if (varShape.GetDim(0) == 0 && !indices->IsEmpty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "when varRef.shape[0] = 0, indices tensor must be empty.");
        return false;
    }
    if (updatesDimNum != indicesDimNum + varDimNum - 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "updatesDimNum must equal indicesDimNum + varDimNum - 1.");
        return false;
    }
    for (size_t i = 0; i < indicesDimNum; ++i) {
        if (updatesShape.GetDim(i) != indicesShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "updates prefix shape must equal indices shape.");
            return false;
        }
    }
    for (size_t i = 1; i < varDimNum; ++i) {
        if (updatesShape.GetDim(indicesDimNum + i - 1) != varShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "updates suffix shape must equal varRef.shape[1:].");
            return false;
        }
    }
    return true;
}

aclnnStatus CheckParams(const aclTensor* varRef, const aclTensor* indices, const aclTensor* updates)
{
    CHECK_RET(CheckNotNull(varRef, indices, updates), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(varRef, indices, updates), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeForScatterAdd(varRef, indices, updates), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
}  // namespace

aclnnStatus aclnnScatterAddGetWorkspaceSize(aclTensor* varRef, const aclTensor* indices, const aclTensor* updates,
                                            uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnScatterAdd, DFX_IN(varRef, indices, updates), DFX_OUT(varRef));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(varRef, indices, updates);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (varRef->IsEmpty() || indices->IsEmpty() || updates->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto varRefContiguous = l0op::Contiguous(varRef, uniqueExecutor.get());
    CHECK_RET(varRefContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto indicesContiguous = l0op::Contiguous(indices, uniqueExecutor.get());
    CHECK_RET(indicesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto updatesContiguous = l0op::Contiguous(updates, uniqueExecutor.get());
    CHECK_RET(updatesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto scatterAddRes = l0op::ScatterAdd(varRefContiguous, indicesContiguous, updatesContiguous, false,
                                          uniqueExecutor.get());
    CHECK_RET(scatterAddRes != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(scatterAddRes, varRef, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnScatterAdd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnScatterAdd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
