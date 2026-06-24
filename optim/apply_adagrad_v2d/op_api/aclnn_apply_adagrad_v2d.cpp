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
 * @file aclnn_apply_adagrad_v2d.cpp
 * @brief ACLNN L2 API 实现 - ApplyAdagradV2D
 *
 * 标准流程：
 * 1. CREATE_EXECUTOR()         - 创建执行器
 * 2. CheckParams()             - 参数检查
 * 3. HasEmptyTensor()          - 空 Tensor 快速返回
 * 4. Contiguous()              - 非连续 Tensor 转换
 * 5. l0op::ApplyAdagradV2D()   - 调用 L0 算子
 * 6. ViewCopy()                - 输出非连续处理
 * 7. GetWorkspaceSize()        - 获取 workspace 大小
 */

#include "aclnn_apply_adagrad_v2d.h"
#include "apply_adagrad_v2d.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

#define ACLNN_MAX_SHAPE_RANK 8

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_BF16
};

static bool IsDtypeSupported(DataType dtype)
{
    return CheckType(dtype, AICORE_DTYPE_SUPPORT_LIST);
}

static bool HasEmptyTensor(const aclTensor* var, const aclTensor* accum, const aclTensor* grad)
{
    return var->IsEmpty() || accum->IsEmpty() || grad->IsEmpty();
}

static bool CheckNotNull(
    const aclTensor* var, const aclTensor* accum, const aclTensor* grad,
    const aclTensor* outVar, const aclTensor* outAccum)
{
    OP_CHECK_NULL(var, return false);
    OP_CHECK_NULL(accum, return false);
    OP_CHECK_NULL(grad, return false);
    OP_CHECK_NULL(outVar, return false);
    OP_CHECK_NULL(outAccum, return false);
    return true;
}

static bool CheckDtypeValid(
    const aclTensor* var, const aclTensor* accum, const aclTensor* grad,
    const aclTensor* outVar, const aclTensor* outAccum)
{
    OP_CHECK_DTYPE_NOT_MATCH(var, accum->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(var, grad->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(outVar, var->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(outAccum, accum->GetDataType(), return false);

    OP_CHECK(IsDtypeSupported(var->GetDataType()),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Dtype not supported: dtype=%d. Supported: FLOAT, FLOAT16, BF16.",
                     static_cast<int>(var->GetDataType())),
             return false);
    return true;
}

static bool CheckShape(
    const aclTensor* var, const aclTensor* accum, const aclTensor* grad,
    const aclTensor* outVar, const aclTensor* outAccum)
{
    OP_CHECK_MAX_DIM(var, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(accum, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(grad, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(outVar, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(outAccum, ACLNN_MAX_SHAPE_RANK, return false);

    // shape 一致性校验
    auto varShape = var->GetViewShape();
    auto accumShape = accum->GetViewShape();
    auto gradShape = grad->GetViewShape();
    auto outVarShape = outVar->GetViewShape();
    auto outAccumShape = outAccum->GetViewShape();

    OP_CHECK(varShape == accumShape,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Shape mismatch: var and accum shapes differ."),
             return false);
    OP_CHECK(varShape == gradShape,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Shape mismatch: var and grad shapes differ."),
             return false);
    // output shape 一致性校验 (outVar.shape == var.shape, outAccum.shape == accum.shape)
    OP_CHECK(outVarShape == varShape,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Shape mismatch: outVar and var shapes differ."),
             return false);
    OP_CHECK(outAccumShape == accumShape,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Shape mismatch: outAccum and accum shapes differ."),
             return false);
    return true;
}

static aclnnStatus CheckParams(
    const aclTensor* var, const aclTensor* accum, const aclTensor* grad,
    const aclTensor* outVar, const aclTensor* outAccum)
{
    CHECK_COND(CheckNotNull(var, accum, grad, outVar, outAccum),
               ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
    CHECK_COND(CheckDtypeValid(var, accum, grad, outVar, outAccum),
               ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed");
    CHECK_COND(CheckShape(var, accum, grad, outVar, outAccum),
               ACLNN_ERR_PARAM_INVALID, "CheckShape failed");
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnApplyAdagradV2DGetWorkspaceSize(
    const aclTensor* var,
    const aclTensor* accum,
    const aclTensor* grad,
    double lr,
    double epsilon,
    bool updateSlots,
    aclTensor* outVar,
    aclTensor* outAccum,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnApplyAdagradV2D, DFX_IN(var, accum, grad), DFX_OUT(outVar, outAccum));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(var, accum, grad, outVar, outAccum);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (HasEmptyTensor(var, accum, grad)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto varContiguous = l0op::Contiguous(var, uniqueExecutor.get());
    CHECK_RET(varContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto accumContiguous = l0op::Contiguous(accum, uniqueExecutor.get());
    CHECK_RET(accumContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto gradContiguous = l0op::Contiguous(grad, uniqueExecutor.get());
    CHECK_RET(gradContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto result = l0op::ApplyAdagradV2D(
        varContiguous, accumContiguous, gradContiguous, lr,
        epsilon, updateSlots,
        outVar, outAccum, uniqueExecutor.get());
    CHECK_RET(result, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnApplyAdagradV2D(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnApplyAdagradV2D);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
