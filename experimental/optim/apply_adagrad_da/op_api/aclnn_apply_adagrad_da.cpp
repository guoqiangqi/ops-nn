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
 * @file aclnn_apply_adagrad_da.cpp
 * @brief ACLNN L2 API 实现 - ApplyAdagradDA
 */

#include "aclnn_apply_adagrad_da.h"
#include "apply_adagrad_da.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

namespace {
constexpr size_t ACLNN_MAX_SHAPE_RANK = 8;

const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT,
    DataType::DT_FLOAT16,
    DataType::DT_BF16
};

bool IsDtypeSupported(DataType dtype)
{
    return CheckType(dtype, AICORE_DTYPE_SUPPORT_LIST);
}

bool CheckNotNull(const aclTensor* var, const aclTensor* ga, const aclTensor* gsa,
                  const aclTensor* grad)
{
    OP_CHECK_NULL(var,  return false);
    OP_CHECK_NULL(ga,   return false);
    OP_CHECK_NULL(gsa,  return false);
    OP_CHECK_NULL(grad, return false);
    return true;
}

bool CheckDtypeConsistent(const aclTensor* var, const aclTensor* ga, const aclTensor* gsa,
                          const aclTensor* grad)
{
    auto varDtype = var->GetDataType();
    OP_CHECK(IsDtypeSupported(varDtype),
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
            "Dtype not supported: var_dtype=%d. Only FLOAT/FLOAT16/BF16 supported.",
            static_cast<int>(varDtype)),
        return false);
    OP_CHECK_DTYPE_NOT_MATCH(ga,   varDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(gsa,  varDtype, return false);
    OP_CHECK_DTYPE_NOT_MATCH(grad, varDtype, return false);
    return true;
}

bool CheckShape(const aclTensor* var, const aclTensor* ga, const aclTensor* gsa,
                const aclTensor* grad)
{
    OP_CHECK_MAX_DIM(var,  ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(ga,   ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(gsa,  ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(grad, ACLNN_MAX_SHAPE_RANK, return false);

    OP_CHECK(var->GetViewShape() == ga->GetViewShape(),
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ApplyAdagradDA: var and ga shape mismatch"),
        return false);
    OP_CHECK(var->GetViewShape() == gsa->GetViewShape(),
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ApplyAdagradDA: var and gsa shape mismatch"),
        return false);
    OP_CHECK(var->GetViewShape() == grad->GetViewShape(),
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ApplyAdagradDA: var and grad shape mismatch"),
        return false);
    return true;
}

aclnnStatus CheckParams(const aclTensor* var, const aclTensor* ga, const aclTensor* gsa,
                        const aclTensor* grad)
{
    CHECK_COND(CheckNotNull(var, ga, gsa, grad),
        ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
    CHECK_COND(CheckDtypeConsistent(var, ga, gsa, grad),
        ACLNN_ERR_PARAM_INVALID, "CheckDtypeConsistent failed");
    CHECK_COND(CheckShape(var, ga, gsa, grad),
        ACLNN_ERR_PARAM_INVALID, "CheckShape failed");
    return ACLNN_SUCCESS;
}

}  // namespace

extern "C" aclnnStatus aclnnApplyAdagradDAGetWorkspaceSize(
    const aclTensor*  var,
    const aclTensor*  ga,
    const aclTensor*  gsa,
    const aclTensor*  grad,
    double            lr,
    double            l1,
    double            l2,
    int64_t           globalStep,
    const aclTensor*  varOutOut,
    const aclTensor*  gaOutOut,
    const aclTensor*  gsaOutOut,
    uint64_t*         workspaceSize,
    aclOpExecutor**   executor)
{
    aclTensor* varRef = const_cast<aclTensor*>(var);
    aclTensor* gaRef  = const_cast<aclTensor*>(ga);
    aclTensor* gsaRef = const_cast<aclTensor*>(gsa);
    (void)varOutOut; (void)gaOutOut; (void)gsaOutOut;

    L2_DFX_PHASE_1(aclnnApplyAdagradDA,
        DFX_IN(varRef, gaRef, gsaRef, grad, lr, l1, l2, globalStep),
        DFX_OUT(varRef, gaRef, gsaRef));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(varRef, gaRef, gsaRef, grad);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (varRef->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    float lrVal = static_cast<float>(lr);
    float l1Val = static_cast<float>(l1);
    float l2Val = static_cast<float>(l2);

    auto varCont  = l0op::Contiguous(varRef,  uniqueExecutor.get());
    CHECK_RET(varCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gaCont   = l0op::Contiguous(gaRef,   uniqueExecutor.get());
    CHECK_RET(gaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gsaCont  = l0op::Contiguous(gsaRef,  uniqueExecutor.get());
    CHECK_RET(gsaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gradCont = l0op::Contiguous(grad,    uniqueExecutor.get());
    CHECK_RET(gradCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto varOut = uniqueExecutor->AllocTensor(varCont->GetViewShape(), varCont->GetDataType());
    CHECK_RET(varOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gaOut  = uniqueExecutor->AllocTensor(gaCont->GetViewShape(),  gaCont->GetDataType());
    CHECK_RET(gaOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto gsaOut = uniqueExecutor->AllocTensor(gsaCont->GetViewShape(), gsaCont->GetDataType());
    CHECK_RET(gsaOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto retL0 = l0op::ApplyAdagradDA(varCont, gaCont, gsaCont, gradCont,
                                      lrVal, l1Val, l2Val, globalStep,
                                      varOut, gaOut, gsaOut,
                                      uniqueExecutor.get());
    CHECK_RET(retL0 == ACLNN_SUCCESS, retL0);

    auto vcVar = l0op::ViewCopy(varOut, const_cast<aclTensor*>(varOutOut), uniqueExecutor.get());
    CHECK_RET(vcVar != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto vcGa  = l0op::ViewCopy(gaOut,  const_cast<aclTensor*>(gaOutOut),  uniqueExecutor.get());
    CHECK_RET(vcGa != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto vcGsa = l0op::ViewCopy(gsaOut, const_cast<aclTensor*>(gsaOutOut), uniqueExecutor.get());
    CHECK_RET(vcGsa != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnApplyAdagradDA(
    void*           workspace,
    uint64_t        workspaceSize,
    aclOpExecutor*  executor,
    aclrtStream     stream)
{
    L2_DFX_PHASE_2(aclnnApplyAdagradDA);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
