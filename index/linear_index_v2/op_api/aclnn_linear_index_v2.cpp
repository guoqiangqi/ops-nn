/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_linear_index_v2.cpp
 * \brief linear_index_v2 Aclnn file
 */
#include "aclnn_linear_index_v2.h"

#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "linear_index_v2.h"
#include "op_api/aclnn_util.h"
#include "op_api/op_api_def_nn.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> INDICES_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT32,
                                                                               op::DataType::DT_INT64};

static bool CheckPtrValid(const aclTensorList* indicesList, const aclTensor* stride, const aclTensor* valueSize,
                          const aclTensor* index)
{
    OP_CHECK_NULL(indicesList, return false);
    OP_CHECK_NULL(stride, return false);
    OP_CHECK_NULL(valueSize, return false);
    OP_CHECK_NULL(index, return false);
    for (uint64_t i = 0; i < indicesList->Size(); i++) {
        OP_CHECK_NULL((*indicesList)[i], return false);
    }
    return true;
}

static bool CheckDtypeValid(const aclTensorList* indicesList)
{
    for (uint64_t i = 0; i < indicesList->Size(); i++) {
        OP_CHECK_DTYPE_NOT_SUPPORT((*indicesList)[i], INDICES_DTYPE_SUPPORT_LIST, return false);
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensorList* indicesList, const aclTensor* stride, const aclTensor* valueSize,
                               const aclTensor* index)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckPtrValid(indicesList, stride, valueSize, index), ACLNN_ERR_PARAM_NULLPTR);
    // 2. 检查indices的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(indicesList), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnLinearIndexV2GetWorkspaceSize(const aclTensorList* indicesList, const aclTensor* stride,
                                               const aclTensor* valueSize, const aclTensor* index,
                                               uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnLinearIndexV2, DFX_IN(indicesList, stride, valueSize), DFX_OUT(index));
    // 固定写法，创建OpExecutor，参数检查
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = CheckParams(indicesList, stride, valueSize, index);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 调用LinearIndexV2算子kernel
    auto opOut = l0op::LinearIndexV2(indicesList, stride, valueSize, uniqueExecutor.get());
    CHECK_RET(opOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出index上，index可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(opOut, index, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnLinearIndexV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                               const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnLinearIndexV2);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
