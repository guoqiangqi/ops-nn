/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "foreach_mul_scalar_list.h"
#include "aclnn_foreach_mul_scalar_list.h"
#include "../../foreach_utils/op_api/foreach_contiguous_helper.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def.h"
#include "op_api/aclnn_util.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<DataType> ASCEND910BC_TENSOR_DTYPE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_INT32, DataType::DT_BF16};

static const std::initializer_list<DataType> EMPTY_LIST = {};

static inline bool CheckNotNull(const aclTensorList* x, const aclScalarList* scalars, const aclTensorList* out)
{
    OP_CHECK_NULL(out, return false);
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(scalars, return false);
    return true;
}

static inline bool CheckShape(const aclTensorList* x, const aclTensorList* out)
{
    for (uint64_t i = 0; i < x->Size(); i++) {
        OP_CHECK_MAX_DIM((*x)[i], MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_SHAPE_NOT_EQUAL((*x)[i], (*out)[i], return false);
    }
    return true;
}

static inline bool CheckFormat(const aclTensorList* x, const aclTensorList* out)
{
    for (uint64_t i = 0; i < x->Size(); i++) {
        if (IsPrivateFormat((*out)[i]->GetStorageFormat()) || IsPrivateFormat((*x)[i]->GetStorageFormat())) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format only support ND、NCHW、NHWC、HWCN、NDHWC、NCDHW.");
            return false;
        }
    }
    return true;
}

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch != NpuArch::DAV_2201 && !Ops::NN::AclnnUtil::IsRegbase(npuArch)) {
        return EMPTY_LIST;
    }
    return ASCEND910BC_TENSOR_DTYPE_DTYPE_SUPPORT_LIST;
}

static inline bool CheckDtypeValid(const aclTensorList* x, const aclTensorList* out)
{
    if (x->Size() == 0) {
        return true;
    }

    const auto& dtypeSupportList = GetDtypeSupportList();
    if (dtypeSupportList.size() == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "support for %s is not implemented",
                op::ToString(GetCurrentPlatformInfo().GetSocVersion()).GetString());
        return false;
    }

    auto selfDtyte = (*x)[0]->GetDataType();
    OP_CHECK_DTYPE_NOT_SUPPORT((*x)[0], dtypeSupportList, return false);

    for (uint64_t i = 0; i < x->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*x)[i], selfDtyte, return false);
    }
    for (uint64_t i = 0; i < out->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*out)[i], selfDtyte, return false);
    }
    return true;
}

static inline aclnnStatus CheckParams(const aclTensorList* x, const aclScalarList* scalars, const aclTensorList* out)
{
    CHECK_RET(CheckNotNull(x, scalars, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(x->Size() == scalars->Size(), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(x->Size() == out->Size(), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtypeValid(x, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus ExecForeachMulScalarListGetWorkspaceSize(const aclTensorList* x, const aclScalarList* scalars,
                                                            const aclTensorList* out, uint64_t* workspaceSize,
                                                            aclOpExecutor** executor)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto paramRet = CheckParams(x, scalars, out);
    CHECK_RET(paramRet == ACLNN_SUCCESS, paramRet);

    if (x->Size() == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto contiguousOut = ForeachMakeContiguousTensorList(out, uniqueExecutor.get());
    CHECK_RET(contiguousOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto contiguousTensors = ForeachMakeContiguousTensorList(x, uniqueExecutor.get());
    CHECK_RET(contiguousTensors != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 从aclScalarList*取出每个标量�?ToFloat/ToInt64)，用AllocHostTensor拼成单个连续tensor�?
    // kernel侧scalars按GlobalTensor按下标读(GetValue(index))，需要单个连续tensor，而非TensorList�?
    // scalar dtype使用DtypeTensor2Scalar映射：FP16→FLOAT, BF16→FLOAT, INT32→INT64
    auto inputDtype = (*x)[0]->GetDataType();
    const aclTensor* scalarTensor = nullptr;
    if (inputDtype == DataType::DT_INT32) {
        std::vector<int64_t> scalarVals;
        scalarVals.reserve(scalars->Size());
        for (uint64_t i = 0; i < scalars->Size(); i++) {
            scalarVals.push_back((*scalars)[i]->ToInt64());
        }
        scalarTensor = uniqueExecutor.get()->AllocHostTensor(scalarVals.data(), scalarVals.size(), DataType::DT_INT64);
    } else {
        std::vector<float> scalarVals;
        scalarVals.reserve(scalars->Size());
        for (uint64_t i = 0; i < scalars->Size(); i++) {
            scalarVals.push_back((*scalars)[i]->ToFloat());
        }
        scalarTensor = uniqueExecutor.get()->AllocHostTensor(scalarVals.data(), scalarVals.size(), DataType::DT_FLOAT);
    }
    CHECK_RET(scalarTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 调用l0算子ForeachMulScalarList进行计算，scalars作为单个连续tensor传入，输出到连续buffer
    auto result = l0op::ForeachMulScalarList(contiguousTensors, scalarTensor, contiguousOut, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将连续计算结果拷贝到输出out上，out可能是非连续的tensor（空/连续跳过�?
    CHECK_RET(ForeachViewCopyToOutputTensorList(contiguousOut, out, uniqueExecutor.get()), ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnForeachMulScalarListGetWorkspaceSize(const aclTensorList* x, const aclScalarList* scalars,
                                                      aclTensorList* out, uint64_t* workspaceSize,
                                                      aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnForeachMulScalarList, DFX_IN(x, scalars), DFX_OUT(out));
    return ExecForeachMulScalarListGetWorkspaceSize(x, scalars, out, workspaceSize, executor);
}

aclnnStatus aclnnForeachMulScalarList(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                      const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnForeachMulScalarList);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
