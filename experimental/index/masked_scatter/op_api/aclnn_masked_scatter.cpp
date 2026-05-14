/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_masked_scatter.cpp
 * \brief Experimental MaskedScatter aclnn API implementation (out-of-place)
 *
 * Experimental version with x + mask + updates -> y support.
 * Supports BF16 data type in addition to existing types.
 */
#include "aclnn_masked_scatter.h"
#include "masked_scatter.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

constexpr size_t MAX_DIM_LEN = 8;

static const std::initializer_list<op::DataType> X_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT,   op::DataType::DT_INT32,  op::DataType::DT_INT64,
    op::DataType::DT_FLOAT16, op::DataType::DT_INT16,  op::DataType::DT_INT8,
    op::DataType::DT_UINT8,   op::DataType::DT_DOUBLE, op::DataType::DT_BOOL,
    op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> MASK_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_UINT8, op::DataType::DT_BOOL};

static bool CheckNotNull(const aclTensor* x, const aclTensor* mask, const aclTensor* updates)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(mask, return false);
    OP_CHECK_NULL(updates, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* mask, const aclTensor* updates)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(mask, MASK_DTYPE_SUPPORT_LIST, return false);
    if (x->GetDataType() != updates->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "updates dtype %s should be same as x dtype %s.",
            op::ToString(updates->GetDataType()).GetString(),
            op::ToString(x->GetDataType()).GetString());
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* mask, const aclTensor* updates)
{
    OP_CHECK_MAX_DIM(x, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(mask, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(updates, MAX_DIM_LEN, return false);

    // x and mask must have same shape
    if (x->GetViewShape() != mask->GetViewShape()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "mask shape %s must match x shape %s.",
            op::ToString(mask->GetViewShape()).GetString(),
            op::ToString(x->GetViewShape()).GetString());
        return false;
    }

    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* mask, const aclTensor* updates)
{
    CHECK_RET(CheckNotNull(x, mask, updates), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, mask, updates), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, mask, updates), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMaskedScatterGetWorkspaceSize(
    const aclTensor* x, const aclTensor* mask, const aclTensor* updates,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMaskedScatter, DFX_IN(x, mask, updates), DFX_OUT());

    // Create executor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Parameter validation
    auto ret = CheckParams(x, mask, updates);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty() || mask->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Make tensors contiguous
    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto maskContiguous = l0op::Contiguous(mask, uniqueExecutor.get());
    CHECK_RET(maskContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    /* Mask dtype already validated as BOOL or UINT8, skip cast */
    auto maskBool = maskContiguous;
    CHECK_RET(maskBool != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Make updates contiguous
    auto updatesContiguous = l0op::Contiguous(updates, uniqueExecutor.get());
    CHECK_RET(updatesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Execute MaskedScatter (out-of-place)
    auto opOut = l0op::MaskedScatter(xContiguous, maskBool, updatesContiguous, uniqueExecutor.get());
    CHECK_RET(opOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Get workspace size
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus
aclnnMaskedScatter(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMaskedScatter);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnInplaceMaskedScatterGetWorkspaceSize(
    const aclTensor* self, const aclTensor* mask, const aclTensor* source,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnInplaceMaskedScatter, DFX_IN(self, mask, source), DFX_OUT());

    // Create executor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Parameter validation (same as out-of-place, using self as x)
    auto ret = CheckParams(self, mask, source);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (self->IsEmpty() || mask->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Make tensors contiguous
    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto maskContiguous = l0op::Contiguous(mask, uniqueExecutor.get());
    CHECK_RET(maskContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto maskBool = maskContiguous;
    CHECK_RET(maskBool != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Make source contiguous
    auto sourceContiguous = l0op::Contiguous(source, uniqueExecutor.get());
    CHECK_RET(sourceContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Inplace: use selfContiguous as both input and output
    auto opOut = l0op::InplaceMaskedScatter(selfContiguous, maskBool, sourceContiguous, uniqueExecutor.get());
    CHECK_RET(opOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Get workspace size
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus
aclnnInplaceMaskedScatter(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceMaskedScatter);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
