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

/**
 * @file aclnn_apply_add_sign.cpp
 * @brief ACLNN L2 API implementation for ApplyAddSign
 *
 * Two-phase ACLNN interface:
 * 1. aclnnApplyAddSignGetWorkspaceSize - param check, Contiguous, implicit type conversion, scalar-to-tensor, call L0 op
 * 2. aclnnApplyAddSign - execute computation
 *
 * var and m are inplace -- no separate output allocation needed.
 * Scalar parameters (lr, sign_decay, alpha, beta) are converted to 1-element float32 tensors.
 *
 * Implicit type conversion: if m or grad have a different dtype from var, they are
 * Cast to var's dtype before dispatching to the kernel. The computation dtype is
 * always determined by var's dtype.
 */

#include "aclnn_apply_add_sign.h"
#include "apply_add_sign.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

#define ACLNN_MAX_SHAPE_RANK 8

static const std::initializer_list<op::DataType> SUPPORTED_DTYPES = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16
};

static bool CheckNotNull(const aclTensor* var, const aclTensor* m, const aclTensor* grad,
                          const aclScalar* lr, const aclScalar* signDecay,
                          const aclScalar* alpha, const aclScalar* beta)
{
    OP_CHECK_NULL(var, return false);
    OP_CHECK_NULL(m, return false);
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(lr, return false);
    OP_CHECK_NULL(signDecay, return false);
    OP_CHECK_NULL(alpha, return false);
    OP_CHECK_NULL(beta, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* var, const aclTensor* m, const aclTensor* grad)
{
    if (!CheckType(var->GetDataType(), SUPPORTED_DTYPES)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "ApplyAddSign: var dtype not supported: %d. Supported: FLOAT, FLOAT16.",
                static_cast<int>(var->GetDataType()));
        return false;
    }
    if (!CheckType(m->GetDataType(), SUPPORTED_DTYPES)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "ApplyAddSign: m dtype not supported: %d.",
                static_cast<int>(m->GetDataType()));
        return false;
    }
    if (!CheckType(grad->GetDataType(), SUPPORTED_DTYPES)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "ApplyAddSign: grad dtype not supported: %d.",
                static_cast<int>(grad->GetDataType()));
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* var, const aclTensor* m, const aclTensor* grad)
{
    OP_CHECK_MAX_DIM(var, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(m, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(grad, ACLNN_MAX_SHAPE_RANK, return false);

    // var, m, grad must have the same shape
    auto varShape = var->GetViewShape();
    auto mShape = m->GetViewShape();
    auto gradShape = grad->GetViewShape();

    if (varShape.GetShapeSize() != mShape.GetShapeSize() ||
        varShape.GetShapeSize() != gradShape.GetShapeSize()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "ApplyAddSign: shape mismatch: var=%ld, m=%ld, grad=%ld",
                varShape.GetShapeSize(), mShape.GetShapeSize(), gradShape.GetShapeSize());
        return false;
    }
    return true;
}

static bool HasEmptyTensor(const aclTensor* var, const aclTensor* grad)
{
    return var->IsEmpty() || grad->IsEmpty();
}

static aclnnStatus CheckParams(const aclTensor* var, const aclTensor* m, const aclTensor* grad,
                                const aclScalar* lr, const aclScalar* signDecay,
                                const aclScalar* alpha, const aclScalar* beta)
{
    if (!CheckNotNull(var, m, grad, lr, signDecay, alpha, beta)) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!CheckDtypeValid(var, m, grad)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckShape(var, m, grad)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnApplyAddSignGetWorkspaceSize(
    const aclTensor* var,
    const aclTensor* m,
    const aclScalar* lr,
    const aclScalar* signDecay,
    const aclScalar* alpha,
    const aclScalar* beta,
    const aclTensor* grad,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnApplyAddSign, DFX_IN(var, m, lr, signDecay, alpha, beta, grad), DFX_OUT(var, m));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(var, m, grad, lr, signDecay, alpha, beta);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (HasEmptyTensor(var, grad)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Ensure contiguous for tensor inputs
    auto varContiguous = l0op::Contiguous(var, uniqueExecutor.get());
    CHECK_RET(varContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto mContiguous = l0op::Contiguous(m, uniqueExecutor.get());
    CHECK_RET(mContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto gradContiguous = l0op::Contiguous(grad, uniqueExecutor.get());
    CHECK_RET(gradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Implicit type conversion: Cast m and grad to var's dtype if they differ.
    // The computation dtype is determined by var's dtype (per design section 3.7).
    auto computeDtype = static_cast<op::DataType>(var->GetDataType());

    if (static_cast<op::DataType>(mContiguous->GetDataType()) != computeDtype) {
        mContiguous = l0op::Cast(mContiguous, computeDtype, uniqueExecutor.get());
        CHECK_RET(mContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (static_cast<op::DataType>(gradContiguous->GetDataType()) != computeDtype) {
        gradContiguous = l0op::Cast(gradContiguous, computeDtype, uniqueExecutor.get());
        CHECK_RET(gradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // Convert scalar parameters to 1-element float32 tensors
    auto lrTensor = uniqueExecutor->ConvertToTensor(lr, DataType::DT_FLOAT);
    CHECK_RET(lrTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto signDecayTensor = uniqueExecutor->ConvertToTensor(signDecay, DataType::DT_FLOAT);
    CHECK_RET(signDecayTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto alphaTensor = uniqueExecutor->ConvertToTensor(alpha, DataType::DT_FLOAT);
    CHECK_RET(alphaTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto betaTensor = uniqueExecutor->ConvertToTensor(beta, DataType::DT_FLOAT);
    CHECK_RET(betaTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Call L0 API with all tensor inputs (all now share var's dtype after Cast)
    auto opResults = l0op::ApplyAddSign(varContiguous, mContiguous,
                                        lrTensor, signDecayTensor, alphaTensor, betaTensor,
                                        gradContiguous, uniqueExecutor.get());
    CHECK_RET(opResults.first != nullptr && opResults.second != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Inplace: ViewCopy results back to original var and m
    auto viewCopyVar = l0op::ViewCopy(opResults.first, var, uniqueExecutor.get());
    CHECK_RET(viewCopyVar != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyM = l0op::ViewCopy(opResults.second, m, uniqueExecutor.get());
    CHECK_RET(viewCopyM != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnApplyAddSign(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnApplyAddSign);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
