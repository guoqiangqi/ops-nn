/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_index_check.h"
#include "index_check.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_util.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr int64_t MAX_INDEX_CHECK_DIM_NUM = 8;

static const std::initializer_list<DataType> SELF_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT,   DataType::DT_FLOAT16, DataType::DT_INT32,   DataType::DT_INT64,
    DataType::DT_BOOL,    DataType::DT_UINT8,   DataType::DT_INT8,    DataType::DT_UINT16,
    DataType::DT_INT16,   DataType::DT_UINT32,  DataType::DT_UINT64,  DataType::DT_DOUBLE,
    DataType::DT_BF16,    DataType::DT_COMPLEX64, DataType::DT_COMPLEX128};

static const std::initializer_list<DataType> INDICES_DTYPE_SUPPORT_LIST = {DataType::DT_INT32, DataType::DT_INT64};

static bool CheckNotNull(const aclTensor* self, const aclTensorList* indices)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(indices, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensorList* indices)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(self, SELF_DTYPE_SUPPORT_LIST, return false);

    for (size_t i = 0; i < indices->Size(); i++) {
        const aclTensor* indexTensor = (*indices)[i];
        OP_CHECK_NULL(indexTensor, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(indexTensor, INDICES_DTYPE_SUPPORT_LIST, return false);
    }
    return true;
}

static bool CheckShape(const aclTensor* self, const aclTensorList* indices)
{
    OP_CHECK_MAX_DIM(self, MAX_INDEX_CHECK_DIM_NUM, return false);

    size_t selfDimNum = self->GetViewShape().GetDimNum();
    if (indices->Size() != selfDimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "indices size [%zu] must be equal to self dim num [%zu].",
                indices->Size(), selfDimNum);
        return false;
    }

    if (indices->Size() == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "indices can not be empty.");
        return false;
    }

    const aclTensor* firstIndex = (*indices)[0];
    OP_CHECK_NULL(firstIndex, return false);
    for (size_t i = 1; i < indices->Size(); i++) {
        const aclTensor* indexTensor = (*indices)[i];
        OP_CHECK_NULL(indexTensor, return false);
        OP_CHECK_SHAPE_NOT_EQUAL(firstIndex, indexTensor, return false);
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclTensorList* indices)
{
    CHECK_RET(CheckNotNull(self, indices), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(self, indices), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(self, indices), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnIndexCheckGetWorkspaceSize(const aclTensor* self, const aclTensorList* indices,
                                            uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnIndexCheck, DFX_IN(self, indices), DFX_OUT());
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(self, indices);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (self->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    l0op::IndexCheck(selfContiguous, indices, uniqueExecutor.get());

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnIndexCheck(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnIndexCheck);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
