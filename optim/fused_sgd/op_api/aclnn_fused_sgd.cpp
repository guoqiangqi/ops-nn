/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_fused_sgd.h"
#include "aclnn_kernels/contiguous.h"
#include "fused_sgd.h"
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
#include "op_api/aclnn_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> ASCEND910_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16};

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> ASCEND950_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static inline const std::initializer_list<op::DataType>& GetDtypeSupportListFromSocVersion()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    switch (curArch) {
        case NpuArch::DAV_2201: {
            return ASCEND910B_DTYPE_SUPPORT_LIST;
        }
        case NpuArch::DAV_3510: {
            return ASCEND950_DTYPE_SUPPORT_LIST;
        }
        case NpuArch::DAV_1001: {
            return ASCEND910_DTYPE_SUPPORT_LIST;
        }
        default: {
            return ASCEND910B_DTYPE_SUPPORT_LIST;
        }
    }
}

static bool CheckNotNull(
    const aclTensorList *params,
    const aclTensorList *grads,
    const aclTensorList *momentumBufferList)
{
    OP_CHECK_NULL(params, return false);
    for (uint64_t i = 0; i < params->Size(); i++) {
        OP_CHECK_NULL((*params)[i], return false);
    }
    OP_CHECK_NULL(grads, return false);
    for (uint64_t i = 0; i < grads->Size(); i++) {
        OP_CHECK_NULL((*grads)[i], return false);
    }
    OP_CHECK_NULL(momentumBufferList, return false);
    for (uint64_t i = 0; i < momentumBufferList->Size(); i++) {
        OP_CHECK_NULL((*momentumBufferList)[i], return false);
    }
    return true;
}

static bool CheckTensorListCount(
    const aclTensorList *params,
    const aclTensorList *grads,
    const aclTensorList *momentumBufferList)
{
    auto tensorCount = params->Size();
    if (tensorCount == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "params tensor list is empty.");
        return false;
    }
    if (grads->Size() != tensorCount) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "grads tensor count does not match params.");
        return false;
    }
    if (momentumBufferList->Size() != tensorCount) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "momentumBufferList tensor count does not match params.");
        return false;
    }
    return true;
}

static bool CheckDtype(
    const aclTensorList *params,
    const aclTensorList *grads,
    const aclTensorList *momentumBufferList)
{
    const std::initializer_list<op::DataType> dtypeSupportList = GetDtypeSupportListFromSocVersion();
    auto paramsTensor = (*params)[0];
    auto gradsTensor = (*grads)[0];
    auto momentumTensor = (*momentumBufferList)[0];

    OP_CHECK_DTYPE_NOT_SUPPORT(paramsTensor, dtypeSupportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gradsTensor, dtypeSupportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(momentumTensor, dtypeSupportList, return false);
    OP_CHECK_DTYPE_NOT_SAME(paramsTensor, gradsTensor, return false);
    OP_CHECK_DTYPE_NOT_SAME(paramsTensor, momentumTensor, return false);
    op::DataType inputType = paramsTensor->GetDataType();
    for (uint64_t i = 1; i < params->Size(); i++) {
        if ((*params)[i]->GetDataType() != inputType || (*grads)[i]->GetDataType() != inputType ||
            (*momentumBufferList)[i]->GetDataType() != inputType) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "expects all input tensors with the same dtype.");
            return false;
        }
    }
    return true;
}

static aclnnStatus CheckParams(
    const aclTensorList *params,
    const aclTensorList *grads,
    const aclTensorList *momentumBufferList)
{
    CHECK_RET(CheckNotNull(params, grads, momentumBufferList), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckTensorListCount(params, grads, momentumBufferList), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtype(params, grads, momentumBufferList), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static const aclTensorList* MakeContiguousTensorList(
    const aclTensorList* tensorList, aclOpExecutor* executor)
{
    op::FVector<const aclTensor*> contiguousTensors;
    for (uint64_t i = 0; i < tensorList->Size(); i++) {
        auto contiguous = l0op::Contiguous((*tensorList)[i], executor);
        CHECK_RET(contiguous != nullptr, nullptr);
        contiguousTensors.emplace_back(contiguous);
    }
    return executor->AllocTensorList(contiguousTensors.data(), contiguousTensors.size());
}

static void ViewCopyTensorList(
    const aclTensorList* src, const aclTensorList* dst, aclOpExecutor* executor)
{
    for (uint64_t i = 0; i < dst->Size(); i++) {
        if (!IsContiguous((*dst)[i])) {
            l0op::ViewCopy((*src)[i], (*dst)[i], executor);
        }
    }
}

aclnnStatus aclnnFusedSgdGetWorkspaceSize(
    const aclTensorList *params,
    const aclTensorList *grads,
    const aclTensorList *momentumBufferList,
    const aclTensor *gradScale,
    const aclTensor *foundInf,
    float weightDecay,
    float momentum,
    float lr,
    float dampening,
    bool nesterov,
    bool maximize,
    bool isFirstStep,
    uint64_t *workspaceSize,
    aclOpExecutor **executor)
{
    L2_DFX_PHASE_1(aclnnFusedSgd,
        DFX_IN(params, grads, momentumBufferList, gradScale, foundInf,
               weightDecay, momentum, lr, dampening, nesterov, maximize, isFirstStep),
        DFX_OUT(params, grads, momentumBufferList));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if (params->Size() == 0) {
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto ret = CheckParams(params, grads, momentumBufferList);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // if ((*params)[0]->IsEmpty()) {
    //     *workspaceSize = 0;
    //     uniqueExecutor.ReleaseTo(executor);
    //     return ACLNN_SUCCESS;
    // }

    auto paramsContiguous = MakeContiguousTensorList(params, uniqueExecutor.get());
    CHECK_RET(paramsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto gradsContiguous = MakeContiguousTensorList(grads, uniqueExecutor.get());
    CHECK_RET(gradsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto momentumContiguous = MakeContiguousTensorList(momentumBufferList, uniqueExecutor.get());
    CHECK_RET(momentumContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto [paramsOut, gradsOut, momentumOut] = l0op::FusedSgd(
        paramsContiguous, gradsContiguous, momentumContiguous,
        gradScale, foundInf,
        weightDecay, momentum, lr, dampening, nesterov, maximize, isFirstStep,
        uniqueExecutor.get());
    CHECK_RET(paramsOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gradsOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(momentumOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    ViewCopyTensorList(paramsOut, params, uniqueExecutor.get());
    ViewCopyTensorList(gradsOut, grads, uniqueExecutor.get());
    ViewCopyTensorList(momentumOut, momentumBufferList, uniqueExecutor.get());

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedSgd(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedSgd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
