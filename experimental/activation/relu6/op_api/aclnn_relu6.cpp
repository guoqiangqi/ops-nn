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
 * @file aclnn_relu6.cpp
 * @brief ACLNN L2 API 实现 - Relu6 激活函数
 *
 * ACLNN 接口采用两段式设计：
 * 1. aclnnRelu6GetWorkspaceSize - 计算 workspace 大小，创建执行器
 * 2. aclnnRelu6 - 执行计算
 *
 * 文件组织：
 * - aclnn_relu6.h/cpp -> L2 API（本文件）：参数检查、Contiguous/ViewCopy 处理
 * - relu6.h/cpp       -> L0 API（底层实现）：形状推导、Kernel 调度
 */

#include "aclnn_relu6.h"
#include "relu6.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

#define ACLNN_MAX_SHAPE_RANK 8

// AI Core 支持的数据类型列表
static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT, DataType::DT_INT32, DataType::DT_BF16
};

/// \brief 检查 dtype 是否在支持列表中
static bool IsDtypeSupported(DataType dtype)
{
    return CheckType(dtype, AICORE_DTYPE_SUPPORT_LIST);
}

/// \brief 检查是否存在空 Tensor（空 Tensor 快速返回）
static bool HasEmptyTensor(const aclTensor* x)
{
    return x->IsEmpty();
}

/// \brief 检查指针非空
static bool CheckNotNull(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

/// \brief 检查 dtype 有效性
static bool CheckDtypeValid(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_MATCH(x, out->GetDataType(), return false);
    if (!IsDtypeSupported(x->GetDataType())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dtype not supported: dtype=%d", static_cast<int>(x->GetDataType()));
        return false;
    }
    return true;
}

/// \brief 检查格式有效性
static bool CheckFormat(const aclTensor* x, const aclTensor* out)
{
    auto formatX = x->GetStorageFormat();
    auto formatOut = out->GetStorageFormat();
    if (IsPrivateFormat(formatX) || IsPrivateFormat(formatOut)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Private format not supported");
        return false;
    }
    return true;
}

/// \brief 检查 shape 有效性（最大维度数）
static bool CheckShape(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_MAX_DIM(x, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(out, ACLNN_MAX_SHAPE_RANK, return false);
    return true;
}

/// \brief 综合参数校验
static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* out)
{
    if (!CheckNotNull(x, out)) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (!CheckDtypeValid(x, out)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckFormat(x, out)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckFormat failed");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckShape(x, out)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "CheckShape failed");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

/**
 * @brief 第一段接口：计算 workspace 大小
 *
 * 标准流程：
 * 1. CREATE_EXECUTOR()         - 创建执行器
 * 2. CheckParams()             - 参数检查
 * 3. HasEmptyTensor()          - 空 Tensor 快速返回
 * 4. Contiguous()              - 非连续 Tensor 转换
 * 5. l0op::Relu6()             - 调用 L0 算子
 * 6. ViewCopy()                - 输出非连续处理
 * 7. GetWorkspaceSize()        - 获取 workspace 大小
 */
extern "C" aclnnStatus aclnnRelu6GetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnRelu6, DFX_IN(x), DFX_OUT(y));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (HasEmptyTensor(x)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* opResult = l0op::Relu6(xContiguous, uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(opResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

/**
 * @brief 第二段接口：执行计算
 */
extern "C" aclnnStatus aclnnRelu6(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRelu6);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
