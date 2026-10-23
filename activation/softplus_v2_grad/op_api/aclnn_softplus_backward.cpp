/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_softplus_backward.h"
#include "softplus_v2_grad.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def_nn.h"
#include "opdev/format_utils.h"
#include <cmath>

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

// gradOutput / self / gradInput 所支持的 Dtype（950 交付规格：仅 fp16/fp32/bf16，且三者同 dtype）
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
                                                                       op::DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* gradOutput, const aclTensor* self, const aclScalar* beta,
                         const aclScalar* threshold, const aclTensor* gradInput)
{
    OP_CHECK_NULL(gradOutput, return false);
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(beta, return false);
    OP_CHECK_NULL(threshold, return false);
    OP_CHECK_NULL(gradInput, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* gradOutput, const aclTensor* self, const aclTensor* gradInput)
{
    // 输入在支持的范围内
    OP_CHECK_DTYPE_NOT_SUPPORT(gradOutput, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(self, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gradInput, DTYPE_SUPPORT_LIST, return false);

    // gradOutput / self / gradInput 必须同 dtype，不做隐式 Cast
    if (gradOutput->GetDataType() != self->GetDataType() || gradOutput->GetDataType() != gradInput->GetDataType()) {
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* gradOutput, const aclTensor* self, const aclTensor* gradInput)
{
    OP_CHECK_MAX_DIM(gradOutput, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(self, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(gradInput, MAX_SUPPORT_DIMS_NUMS, return false);

    OP_CHECK_SHAPE_NOT_EQUAL(self, gradOutput, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(self, gradInput, return false);
    return true;
}

static bool CheckFormat(const aclTensor* gradOutput, const aclTensor* self, const aclTensor* gradInput)
{
    // 本算子仅支持 FORMAT_ND，运行时对私有格式（FRACTAL_NZ 等）显式拒绝，
    // 不依赖框架编译期校验与 l0op::Contiguous 的归一化兜底
    if (op::IsPrivateFormat(gradOutput->GetStorageFormat()) || op::IsPrivateFormat(self->GetStorageFormat()) ||
        op::IsPrivateFormat(gradInput->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Private format is not supported, gradOutput [%s], self [%s], gradInput [%s].",
                op::ToString(gradOutput->GetStorageFormat()).GetString(),
                op::ToString(self->GetStorageFormat()).GetString(),
                op::ToString(gradInput->GetStorageFormat()).GetString());
        return false;
    }
    return true;
}

static bool CheckAttrFinite(const aclScalar* beta, const aclScalar* threshold)
{
    // GEIR.03: 文档契约 beta/threshold 仅支持有限 float（不支持 inf/NaN），
    // 第一段接口在此收窄值域做显式拦截
    float betaVal = beta->ToFloat();
    float thresholdVal = threshold->ToFloat();
    if (!std::isfinite(betaVal) || !std::isfinite(thresholdVal)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "beta/threshold must be finite float values, inf/NaN is not supported, beta [%f], threshold [%f].",
                betaVal, thresholdVal);
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* gradOutput, const aclTensor* self, const aclScalar* beta,
                               const aclScalar* threshold, const aclTensor* gradInput)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(gradOutput, self, beta, threshold, gradInput), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查数据类型是否合法
    CHECK_RET(CheckDtypeValid(gradOutput, self, gradInput), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查shape是否支持
    CHECK_RET(CheckShape(gradOutput, self, gradInput), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查数据格式是否支持
    CHECK_RET(CheckFormat(gradOutput, self, gradInput), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查标量属性是否为有限值
    CHECK_RET(CheckAttrFinite(beta, threshold), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSoftplusBackwardGetWorkspaceSize(const aclTensor* gradOutput, const aclTensor* self,
                                                  const aclScalar* beta, const aclScalar* threshold,
                                                  aclTensor* gradInput, uint64_t* workspaceSize,
                                                  aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnSoftplusBackward, DFX_IN(gradOutput, self, beta, threshold), DFX_OUT(gradInput));

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 固定写法，参数检查
    auto ret = CheckParams(gradOutput, self, beta, threshold, gradInput);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 支持空tensor
    if (gradOutput->IsEmpty() || self->IsEmpty() || gradInput->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 将输入转连续
    auto gradOutputContiguous = l0op::Contiguous(gradOutput, uniqueExecutor.get());
    CHECK_RET(gradOutputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    float betaVal = beta->ToFloat();
    float thresholdVal = threshold->ToFloat();

    auto SoftplusV2GradOut = l0op::SoftplusV2Grad(gradOutputContiguous, selfContiguous, betaVal, thresholdVal,
                                                  uniqueExecutor.get());
    CHECK_RET(SoftplusV2GradOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // ROUTE.16: CheckDtypeValid 已强制 gradOutput/self/gradInput 同 dtype，
    // SoftplusV2Grad 输出 dtype 与 gradInput 恒相等，不再插入恒等 Cast
    auto viewCopyResult = l0op::ViewCopy(SoftplusV2GradOut, gradInput, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSoftplusBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSoftplusBackward);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
