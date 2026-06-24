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
 * @file aclnn_apply_adagrad_dad.cpp
 * @brief ACLNN L2 API implementation for ApplyAdagradDAD (ops-nn pattern)
 *
 * Uses the ops-nn L2 pattern: CREATE_EXECUTOR + Contiguous + L0 dispatch + ViewCopy.
 * In-place semantics: output tensors alias input Ref tensors.
 */

#include "aclnn_apply_adagrad_dad.h"
#include "aclnn_kernels/contiguous.h"
#include "apply_adagrad_dad.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> ASCEND950_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16
};

static bool CheckNotNull(aclTensor* varRef, aclTensor* gradientAccumulatorRef,
                         aclTensor* gradientSquaredAccumulatorRef,
                         const aclTensor* grad, const aclTensor* lr,
                         const aclTensor* l1, const aclTensor* l2,
                         const aclTensor* globalStep)
{
    OP_CHECK_NULL(varRef, return false);
    OP_CHECK_NULL(gradientAccumulatorRef, return false);
    OP_CHECK_NULL(gradientSquaredAccumulatorRef, return false);
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(lr, return false);
    OP_CHECK_NULL(l1, return false);
    OP_CHECK_NULL(l2, return false);
    OP_CHECK_NULL(globalStep, return false);
    return true;
}

static bool CheckDatatype(aclTensor* varRef, aclTensor* gradientAccumulatorRef,
                          aclTensor* gradientSquaredAccumulatorRef,
                          const aclTensor* grad, const aclTensor* lr,
                          const aclTensor* l1, const aclTensor* l2)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(varRef, ASCEND950_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gradientAccumulatorRef, ASCEND950_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gradientSquaredAccumulatorRef, ASCEND950_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(grad, ASCEND950_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(lr, ASCEND950_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(l1, ASCEND950_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(l2, ASCEND950_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(varRef, gradientAccumulatorRef, return false);
    OP_CHECK_DTYPE_NOT_SAME(varRef, gradientSquaredAccumulatorRef, return false);
    OP_CHECK_DTYPE_NOT_SAME(varRef, grad, return false);
    OP_CHECK_DTYPE_NOT_SAME(varRef, lr, return false);
    OP_CHECK_DTYPE_NOT_SAME(varRef, l1, return false);
    OP_CHECK_DTYPE_NOT_SAME(varRef, l2, return false);
    return true;
}

static bool CheckShape(aclTensor* varRef, aclTensor* gradientAccumulatorRef,
                       aclTensor* gradientSquaredAccumulatorRef,
                       const aclTensor* grad)
{
    OP_CHECK_SHAPE_NOT_EQUAL(gradientAccumulatorRef, varRef, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(gradientSquaredAccumulatorRef, varRef, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(grad, varRef, return false);
    return true;
}

static aclnnStatus CheckParams(aclTensor* varRef, aclTensor* gradientAccumulatorRef,
                               aclTensor* gradientSquaredAccumulatorRef,
                               const aclTensor* grad, const aclTensor* lr,
                               const aclTensor* l1, const aclTensor* l2,
                               const aclTensor* globalStep)
{
    CHECK_RET(CheckNotNull(varRef, gradientAccumulatorRef, gradientSquaredAccumulatorRef,
                           grad, lr, l1, l2, globalStep), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDatatype(varRef, gradientAccumulatorRef, gradientSquaredAccumulatorRef,
                            grad, lr, l1, l2), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(varRef, gradientAccumulatorRef, gradientSquaredAccumulatorRef,
                         grad), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnApplyAdagradDADGetWorkspaceSize(
    aclTensor* varRef,
    aclTensor* gradientAccumulatorRef,
    aclTensor* gradientSquaredAccumulatorRef,
    const aclTensor* grad,
    const aclTensor* lr,
    const aclTensor* l1,
    const aclTensor* l2,
    const aclTensor* globalStep,
    bool useLocking,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnApplyAdagradDAD,
        DFX_IN(varRef, gradientAccumulatorRef, gradientSquaredAccumulatorRef,
               grad, lr, l1, l2, globalStep, useLocking),
        DFX_OUT(varRef, gradientAccumulatorRef, gradientSquaredAccumulatorRef));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(varRef, gradientAccumulatorRef, gradientSquaredAccumulatorRef,
                           grad, lr, l1, l2, globalStep);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Empty tensor scenario
    if (varRef->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Make in-place Ref tensors contiguous (shared by input and output)
    auto varContiguous = l0op::Contiguous(varRef, uniqueExecutor.get());
    CHECK_RET(varContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto gAccContiguous = l0op::Contiguous(gradientAccumulatorRef, uniqueExecutor.get());
    CHECK_RET(gAccContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto ggAccContiguous = l0op::Contiguous(gradientSquaredAccumulatorRef, uniqueExecutor.get());
    CHECK_RET(ggAccContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Make non-in-place input contiguous
    auto gradContiguous = l0op::Contiguous(grad, uniqueExecutor.get());
    CHECK_RET(gradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Call L0: in-place Ref tensors serve as both input and output
    auto [varResult, gAccResult, ggAccResult] = l0op::ApplyAdagradDAD(
        varContiguous, gAccContiguous, ggAccContiguous,
        gradContiguous, lr, l1, l2, globalStep,
        useLocking, uniqueExecutor.get());
    CHECK_RET(varResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gAccResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(ggAccResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Copy results back to Ref tensors if non-contiguous
    if (!IsContiguous(varRef)) {
        auto viewCopyResult = l0op::ViewCopy(varResult, varRef, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (!IsContiguous(gradientAccumulatorRef)) {
        auto viewCopyResult = l0op::ViewCopy(gAccResult, gradientAccumulatorRef, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (!IsContiguous(gradientSquaredAccumulatorRef)) {
        auto viewCopyResult = l0op::ViewCopy(ggAccResult, gradientSquaredAccumulatorRef, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnApplyAdagradDAD(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnApplyAdagradDAD);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
