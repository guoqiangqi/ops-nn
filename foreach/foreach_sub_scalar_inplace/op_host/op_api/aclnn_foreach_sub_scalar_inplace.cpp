/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_foreach_sub_scalar_inplace.h"
#include <initializer_list>
#include "foreach_sub_scalar_inplace_l0op.h"
#include "foreach_contiguous_helper.h"
#include "foreach_null_check_helper.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def_nn.h"
#include "op_api/aclnn_util.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

static constexpr uint64_t MAX_TENSOR_COUNT = 256;
static const std::initializer_list<DataType> TENSOR_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                          DataType::DT_INT32, DataType::DT_BF16};
static const std::initializer_list<DataType> EMPTY_LIST = {};

// scalar 的 dtype 须与 xRef 的 dtype 按 def 的组合一致：
// FLOAT16 -> {FLOAT16, FLOAT}，FLOAT -> {FLOAT}，INT32 -> {INT32}，BFLOAT16 -> {FLOAT}
static const std::initializer_list<DataType> SCALAR_FLOAT16_SUPPORT_LIST = {DataType::DT_FLOAT16, DataType::DT_FLOAT};
static const std::initializer_list<DataType> SCALAR_FLOAT_SUPPORT_LIST = {DataType::DT_FLOAT};
static const std::initializer_list<DataType> SCALAR_INT_SUPPORT_LIST = {DataType::DT_INT32};

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    // 该算子仅交付 ascend950（regbase）平台，与 op_host def 的 AICore config 保持一致
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (Ops::NN::AclnnUtil::IsRegbase(curArch)) {
        return TENSOR_DTYPE_SUPPORT_LIST;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "ForeachSubScalarInplace is not supported on the current platform.");
    return EMPTY_LIST;
}

static inline aclnnStatus CheckScalarDtype(const aclTensor* scalar, DataType selfDtype)
{
    if (selfDtype == DataType::DT_FLOAT16) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scalar, SCALAR_FLOAT16_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    } else if (selfDtype == DataType::DT_FLOAT || selfDtype == DataType::DT_BF16) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scalar, SCALAR_FLOAT_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    } else {
        OP_CHECK_DTYPE_NOT_SUPPORT(scalar, SCALAR_INT_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParams(const aclTensorList* xRef, const aclTensor* scalar)
{
    OP_CHECK_NULL(xRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(scalar, return ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckTensorListNotNull(xRef, "xRef"), ACLNN_ERR_PARAM_INVALID);

    const auto& dtypeSupportList = GetDtypeSupportList();
    CHECK_RET(dtypeSupportList.size() != 0, ACLNN_ERR_PARAM_INVALID);
    if (xRef->Size() > MAX_TENSOR_COUNT) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "The tensor list xRef must contain at most 256 tensors.");
        return ACLNN_ERR_INNER_TILING_ERROR;
    }
    if (xRef->Size() == 0) {
        return ACLNN_SUCCESS;
    }

    // scalar 元素个数必须为 1，且维度不超过 8 维
    OP_CHECK_MAX_DIM(scalar, MAX_SUPPORT_DIMS_NUMS, return ACLNN_ERR_INNER_TILING_ERROR);
    if (scalar->GetViewShape().GetShapeSize() != 1) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "The scalar tensor must contain exactly one element.");
        return ACLNN_ERR_INNER_TILING_ERROR;
    }
    if (IsPrivateFormat(scalar->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Private formats are not supported for scalar.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto dtype = (*xRef)[0]->GetDataType();
    OP_CHECK_DTYPE_NOT_SUPPORT((*xRef)[0], dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    auto scalarRet = CheckScalarDtype(scalar, dtype);
    CHECK_RET(scalarRet == ACLNN_SUCCESS, scalarRet);
    for (uint64_t i = 0; i < xRef->Size(); i++) {
        auto tensor = (*xRef)[i];
        OP_CHECK_DTYPE_NOT_SUPPORT(tensor, dtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_MATCH(tensor, dtype, return ACLNN_ERR_INNER_TILING_ERROR);
        OP_CHECK_MAX_DIM(tensor, MAX_SUPPORT_DIMS_NUMS, return ACLNN_ERR_INNER_TILING_ERROR);
        if (IsPrivateFormat(tensor->GetStorageFormat())) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Private formats are not supported for xRef.");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static bool AllViewsEmpty(const aclTensorList* xRef)
{
    for (uint64_t i = 0; i < xRef->Size(); i++) {
        if ((*xRef)[i]->GetViewShape().GetShapeSize() != 0) {
            return false;
        }
    }
    return true;
}

static aclnnStatus ExecForeachSubScalarInplaceGetWorkspaceSize(const aclTensorList* xRef, const aclTensor* scalar,
                                                               uint64_t* workspaceSize, aclOpExecutor** executor)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = CheckParams(xRef, scalar);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (AllViewsEmpty(xRef)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 就地参数如果非连续，需要转连续；kernel 在连续 buffer 上就地计算
    auto contiguousTensors = ForeachMakeContiguousTensorList(xRef, uniqueExecutor.get());
    CHECK_RET(contiguousTensors != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // scalar 为单元素 Tensor，恒连续，直接透传
    ret = l0op::ForeachSubScalarInplace(contiguousTensors, scalar, contiguousTensors, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 将连续 buffer 的计算结果回写到原始（可能非连续的）就地参数
    CHECK_RET(ForeachViewCopyToOutputTensorList(contiguousTensors, xRef, uniqueExecutor.get()),
              ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnForeachSubScalarInplaceGetWorkspaceSize(const aclTensorList* xRef, const aclTensor* scalar,
                                                         uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnForeachSubScalarInplace, DFX_IN(xRef, scalar), DFX_OUT(xRef));
    return ExecForeachSubScalarInplaceGetWorkspaceSize(xRef, scalar, workspaceSize, executor);
}

aclnnStatus aclnnForeachSubScalarInplace(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnForeachSubScalarInplace);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
