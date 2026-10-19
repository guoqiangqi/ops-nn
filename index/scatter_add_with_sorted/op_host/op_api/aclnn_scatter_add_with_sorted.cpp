/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_scatter_add_with_sorted.cpp
 * \brief
 */

#include "aclnn_scatter_add_with_sorted.h"
#include <string>
#include "scatter_add_with_sorted.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static bool CheckNotNull(const aclTensor* var, const aclTensor* value, const aclTensor* sortedIndex,
                         const aclTensor* varOut)
{
    OP_CHECK_NULL(var, return false);
    OP_CHECK_NULL(value, return false);
    OP_CHECK_NULL(sortedIndex, return false);
    OP_CHECK_NULL(varOut, return false);
    return true;
}

aclnnStatus aclnnScatterAddWithSortedGetWorkspaceSize(const aclTensor* var, const aclTensor* value,
                                                      const aclTensor* sortedIndex, const aclTensor* pos,
                                                      char* reduction, aclTensor* varOut, uint64_t* workspaceSize,
                                                      aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnScatterAddWithSorted, DFX_IN(var, value, sortedIndex, pos, reduction), DFX_OUT(varOut));

    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(var, value, sortedIndex, varOut), ACLNN_ERR_PARAM_NULLPTR);

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if (var->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入转换成连续的tensor
    auto varContiguous = l0op::Contiguous(var, uniqueExecutor.get());
    CHECK_RET(varContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto valueContiguous = l0op::Contiguous(value, uniqueExecutor.get());
    CHECK_RET(valueContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto indicesContiguous = l0op::Contiguous(sortedIndex, uniqueExecutor.get());
    CHECK_RET(indicesContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // pos为可选输入，不使用时为nullptr
    const aclTensor* posContiguous = nullptr;
    if (pos != nullptr) {
        posContiguous = l0op::Contiguous(pos, uniqueExecutor.get());
        CHECK_RET(posContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    // reduction为可选属性，缺省为add
    std::string reductionStr = (reduction == nullptr) ? "add" : reduction;

    // 进行ScatterAddWithSorted计算
    const aclTensor* scatterAddRes = l0op::ScatterAddWithSorted(varContiguous, valueContiguous, indicesContiguous,
                                                                posContiguous, reductionStr, uniqueExecutor.get());
    CHECK_RET(scatterAddRes != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，将计算结果拷贝到输出varOut上，varOut可能是非连续的tensor
    auto viewCopyResult = l0op::ViewCopy(scatterAddRes, varOut, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    // 需要把 uniqueExecutor持有executor转移给executor
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnScatterAddWithSorted(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                      aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnScatterAddWithSorted);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
