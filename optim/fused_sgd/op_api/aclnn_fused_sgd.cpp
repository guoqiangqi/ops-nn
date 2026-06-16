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
#include "aclnn_kernels/cast.h"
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
            return ASCEND910_DTYPE_SUPPORT_LIST;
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
        op::Shape shape = (*params)[i]->GetViewShape();
        if (shape.GetDimNum() == 1 && shape.GetDim(0) == 0) {
            return false;
        }
    }
    OP_CHECK_NULL(grads, return false);
    for (uint64_t i = 0; i < grads->Size(); i++) {
        OP_CHECK_NULL((*grads)[i], return false);
        op::Shape shape = (*grads)[i]->GetViewShape();
        if (shape.GetDimNum() == 1 && shape.GetDim(0) == 0) {
            return false;
        }
    }
    if(momentumBufferList != nullptr) {
        for (uint64_t i = 0; i < momentumBufferList->Size(); i++) {
            OP_CHECK_NULL((*momentumBufferList)[i], return false);
            op::Shape shape = (*momentumBufferList)[i]->GetViewShape();
            if (shape.GetDimNum() == 1 && shape.GetDim(0) == 0) {
                return false;
            }
        }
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
    if (momentumBufferList != nullptr && momentumBufferList->Size() != tensorCount) {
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

    OP_CHECK_DTYPE_NOT_SUPPORT(paramsTensor, dtypeSupportList, return false);
    op::DataType inputType = paramsTensor->GetDataType();
    for (uint64_t i = 0; i < params->Size(); i++) {
        if ((*params)[i]->GetDataType() != inputType || (*grads)[i]->GetDataType() != inputType) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "expects all input tensors with the same dtype.");
            return false;
        }
    }
    if(momentumBufferList != nullptr) {
        auto momentumTensor = (*momentumBufferList)[0];
        OP_CHECK_DTYPE_NOT_SUPPORT(momentumTensor, dtypeSupportList, return false);
        OP_CHECK_DTYPE_NOT_SAME(paramsTensor, momentumTensor, return false);
        for (uint64_t i = 0; i < momentumBufferList->Size(); i++) {
            if ((*momentumBufferList)[i]->GetDataType() != inputType) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "expects all input tensors with the same dtype.");
                return false;
            }
        }
    }
    return true;
}

static void CheckOptionalTensorListEmpty(const aclTensorList *&tensorList)
{
    if (tensorList == nullptr) {
        OP_LOGI("momentumBufferList is nullptr");
        return;
    }
    if (tensorList->Size() == 0) {
        OP_LOGI("momentumBufferList is set nullptr because len(momentumBufferList) is 0.");
        tensorList = nullptr;
    } else {
        for (uint64_t i = 0; i < tensorList->Size(); i++) {
            if ((*tensorList)[i] == nullptr) {
                OP_LOGI("momentumBufferList is set nullptr because one of tensors in momentumBufferList is nullptr.");
                tensorList = nullptr;
                break;
            }
            op::Shape shape = (*tensorList)[i]->GetViewShape();
            if (shape.GetDimNum() < 1 && (*tensorList)[i]->Numel() < 1) {
                OP_LOGI("momentumBufferList is set nullptr because one of tensors in momentumBufferList has no element.");
                tensorList = nullptr;
            } else {
                for (size_t j = 0; j < shape.GetDimNum(); j++) {
                    if (shape.GetDim(j) == 0) {
                        OP_LOGI("momentumBufferList is set nullptr because one of tensors in momentumBufferList has no element.");
                        tensorList = nullptr;
                        break;
                    }
                }
            }
            if (tensorList == nullptr) {
                break;
            }
        }
    }
}

static void CheckIsFirstStep(bool isFirstStep)
{
    if (isFirstStep) {
        OP_LOGW("isFirstStep argument has no effect when momentumBufferList is empty");
    }
}

static bool CheckAttr(
    const aclTensorList *momentumBufferList, 
    float weightDecay, float momentum, float lr, 
    float dampening, bool nesterov) 
{
    if (weightDecay < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "weightDecay[%f] shoule be greater or equal than 0", weightDecay);
        return false;
    }
    if (momentum < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "momentum[%f] shoule be greater or equal than 0", momentum);
        return false;
    }
    if (lr < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "lr[%f] shoule be greater or equal than 0", lr);
        return false;
    }
    const float EPS = 1e-6f;
    if (nesterov && (momentum <= 0 || std::abs(dampening) >= EPS)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "nesterov[%d] momentum requires a momentum[%f] and zero dampening[%f].", static_cast<int32_t>(nesterov), momentum, dampening);
        return false;
    }
    if ((momentumBufferList == nullptr && std::abs(momentum) >= EPS)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "momentum[%f] is invalid. momentum shoube be 0 when momentumBufferList is nullptr.", momentum);
        return false;
    }
    if ((momentumBufferList != nullptr && (momentum < 0.0 || std::abs(momentum) < EPS))) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "momentum[%f] is invalid. momentum shoube be greater than 0 when momentumBufferList is not nullptr.", momentum);
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor *gradScale) 
{
    if (gradScale != nullptr && !(gradScale->IsEmpty())) {
        op::Shape shape = gradScale->GetViewShape();
        if (shape.GetDimNum() != 1 || shape.GetDim(0) != 1) {
            return false;
        }
    }
    return true;
}

static aclnnStatus CheckParams(
    const aclTensorList *params,
    const aclTensorList *grads,
    const aclTensorList *momentumBufferList,
    const aclTensor *gradScale,
    float weightDecay, float momentum, float lr, float dampening, bool nesterov)
{
    CHECK_RET(CheckAttr(momentumBufferList, weightDecay, momentum, lr, dampening, nesterov), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckNotNull(params, grads, momentumBufferList), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckTensorListCount(params, grads, momentumBufferList), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtype(params, grads, momentumBufferList), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(gradScale), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

const aclTensor* MergeLastDims(const aclTensor* tensor, aclOpExecutor* executor)
{
    op::Shape shapeTensor = tensor->GetViewShape();
    int64_t dimNum = shapeTensor.GetDimNum();
    
    op::Shape newShape;
    int64_t catdimSize = 1;
    for (int64_t i = 0; i < dimNum; i++) {
        catdimSize *= shapeTensor.GetDim(i);
    }
    newShape.AppendDim(catdimSize);
    auto reshapeTensor = executor->CreateView(tensor, tensor->GetViewShape(), tensor->GetViewOffset());
    reshapeTensor->SetViewShape(newShape);
    reshapeTensor->SetOriginalShape(newShape);
    reshapeTensor->SetStorageShape(newShape);
    return reshapeTensor;
}

static const aclTensorList* MakeContiguousTensorList(
    const aclTensorList* tensorList, aclOpExecutor* executor)
{
    op::FVector<const aclTensor*> contiguousTensors;
    for (uint64_t i = 0; i < tensorList->Size(); i++) {
        auto contiguous = l0op::Contiguous((*tensorList)[i], executor);
        CHECK_RET(contiguous != nullptr, nullptr);
        contiguous = MergeLastDims(contiguous, executor);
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
        DFX_IN(params, grads, momentumBufferList, gradScale,
               weightDecay, momentum, lr, dampening, nesterov, maximize, isFirstStep),
        DFX_OUT(params, grads, momentumBufferList));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if (params->Size() == 0) {
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    CheckOptionalTensorListEmpty(momentumBufferList);

    CheckIsFirstStep(isFirstStep);

    auto ret = CheckParams(params, grads, momentumBufferList, gradScale, weightDecay, momentum, lr, dampening, nesterov);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (gradScale != nullptr && !(gradScale->IsEmpty())) {
        gradScale = l0op::Cast(gradScale, DataType::DT_FLOAT, uniqueExecutor.get());
    }

    auto paramsContiguous = MakeContiguousTensorList(params, uniqueExecutor.get());
    CHECK_RET(paramsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto gradsContiguous = MakeContiguousTensorList(grads, uniqueExecutor.get());
    CHECK_RET(gradsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensorList* momentumContiguous = nullptr;
    if(momentumBufferList != nullptr) {
        momentumContiguous = MakeContiguousTensorList(momentumBufferList, uniqueExecutor.get());
    }

    auto [paramsOut, gradsOut, momentumOut] = l0op::FusedSgd(
        paramsContiguous, gradsContiguous, momentumContiguous,
        gradScale,
        weightDecay, momentum, lr, dampening, nesterov, maximize, isFirstStep,
        uniqueExecutor.get());
    CHECK_RET(paramsOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gradsOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(momentumContiguous == nullptr || momentumOut != nullptr, ACLNN_ERR_INNER_NULLPTR);


    ViewCopyTensorList(paramsOut, params, uniqueExecutor.get());
    ViewCopyTensorList(gradsOut, grads, uniqueExecutor.get());
    if(momentumBufferList != nullptr) {
        ViewCopyTensorList(momentumOut, momentumBufferList, uniqueExecutor.get());
    }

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
