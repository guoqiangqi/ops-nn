/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_prelu_backward_update.h"
#include "aclnn_kernels/contiguous.h"
#include "prelu_grad_update.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const size_t MAX_DIM = 8;
static const std::initializer_list<DataType> OP_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_DOUBLE
};

static inline bool CheckNotNull(
    const aclTensor* gradOutput, const aclTensor* self, const aclTensor* weight,
    aclTensor* gradInput, aclTensor* update)
{
    OP_CHECK_NULL(gradOutput, return false);
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(weight, return false);
    OP_CHECK_NULL(gradInput, return false);
    OP_CHECK_NULL(update, return false);
    return true;
}

static inline bool CheckSupportArch()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (Ops::NN::AclnnUtil::IsRegbase(curArch)) {
        return true;
    }
    return false;
}

static bool CheckDtypeValid(
    const aclTensor* gradOutput, const aclTensor* self, const aclTensor* weight,
    aclTensor* gradInput, aclTensor* update)
{
    // 检查输入的数据类型是否在PReluBackwardUpdate算子的支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(gradOutput, OP_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(gradOutput, self, return false);
    OP_CHECK_DTYPE_NOT_SAME(gradOutput, weight, return false);
    OP_CHECK_DTYPE_NOT_SAME(gradOutput, gradInput, return false);
    OP_CHECK_DTYPE_NOT_SAME(gradOutput, update, return false);
    return true;
}

static inline bool CheckShape(
    const aclTensor* gradOutput, const aclTensor* self, const aclTensor* weight,
    aclTensor* gradInput, aclTensor* update)
{
    OP_CHECK_MAX_DIM(gradOutput, MAX_DIM, return false);

    op::Shape broadcastShape;
    op::Shape broadcastShapeForThreeInput;
    OP_CHECK_BROADCAST_AND_INFER_SHAPE(gradOutput, self, broadcastShape, return false);
    OP_CHECK_BROADCAST_WITH_SHAPE(weight, broadcastShape, return false);
    BroadcastInferShape(weight->GetViewShape(), broadcastShape, broadcastShapeForThreeInput);

    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gradInput, broadcastShapeForThreeInput, return false);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(update, broadcastShapeForThreeInput, return false);
    return true;
}

static inline aclnnStatus CheckParams(
    const aclTensor* gradOutput, const aclTensor* self, const aclTensor* weight,
    aclTensor* gradInput, aclTensor* update)
{
    // 1. 检查输入输出tensor是否为空指针
    CHECK_RET(CheckNotNull(gradOutput, self, weight, gradInput, update), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(gradOutput, self, weight, gradInput, update), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入tensor的shape是否异常，输出和输入的shape是否满足broadcast
    CHECK_RET(CheckShape(gradOutput, self, weight, gradInput, update), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnPReluBackwardUpdateGetWorkspaceSize(
    const aclTensor* gradOutput, const aclTensor* self, const aclTensor* weight,
    aclTensor* gradInput, aclTensor* update,
    uint64_t* workspaceSize, aclOpExecutor** executor);
{
    L2_DFX_PHASE_1(aclnnPReluBackwardUpdate, DFX_IN(gradOutput, self, negativeSlope, selfIsResult), DFX_OUT(out));

    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if(!CheckSupportArch()) {
        OP_LOGE(ACLNN_ERR_INNER, "aclnnPReluBackwardUpdate only support Ascend950.");
        return ACLNN_ERR_INNER;
    }

    // 参数检查
    auto ret = CheckParams(gradOutput, self, weight, gradInput, update);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 输入为空tensor时，输出也是空tensor
    if (self->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 将输入gradOutput转换成连续的tensor
    auto gradOutputContiguous = l0op::Contiguous(gradOutput, uniqueExecutor.get());
    CHECK_RET(gradOutputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将输入self转换成连续的tensor
    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将输入weight转换成连续的tensor
    auto weightContiguous = l0op::Contiguous(weight, uniqueExecutor.get());
    CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 调用PReluGradUpdate算子kernel，完成计算
    auto preluGradUpdateOut = l0op::PReluGradUpdate(
        gradOutputContiguous, selfContiguous, weightContiguous, uniqueExecutor.get());
    CHECK_RET(preluGradUpdateOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto opDx = std::get<0>(preluGradUpdateOut);
    auto opUpdate = std::get<1>(preluGradUpdateOut);
    CHECK_RET(preluGradInput != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(update != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将计算结果拷贝到输出out上，out可能是非连续的tensor
    auto copyResult = l0op::ViewCopy(opDx, gradInput, uniqueExecutor.get());
    CHECK_RET(copyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto copyResult = l0op::ViewCopy(opUpdate, update, uniqueExecutor.get());
    CHECK_RET(copyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnPReluBackwardUpdate(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnPReluBackwardUpdate);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
