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
 * @file aclnn_smooth_l1_loss_grad.cpp
 * @brief ACLNN L2 API 实现 - SmoothL1LossGrad
 *
 * 标准流程（DESIGN.md §2.1）：
 * 1. CREATE_EXECUTOR()        - 创建执行器
 * 2. CheckParams()            - 参数检查（含空指针 → null_input、shape 不一致 → shape_mismatch）
 * 3. HasEmptyTensor()         - 空 Tensor 快速返回（输出同 shape 空 Tensor）
 * 4. Contiguous()             - 非连续输入转换（3 输入均需 Contiguous）
 * 5. l0op::SmoothL1LossGrad() - 调用 L0 算子（sigma 经 OP_ATTR 下发）
 * 6. ViewCopy()               - 输出非连续处理（支持用户 gradient 任意 stride）
 * 7. GetWorkspaceSize()       - 获取 workspace 大小（本算子预期 0）
 */

#include "aclnn_smooth_l1_loss_grad.h"
#include "smooth_l1_loss_grad.h"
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
    DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_FLOAT
};

static bool IsDtypeSupported(DataType dtype)
{
    return CheckType(dtype, AICORE_DTYPE_SUPPORT_LIST);
}

static bool CheckNotNull(const aclTensor* predict, const aclTensor* label,
                         const aclTensor* dout, const aclTensor* gradient)
{
    OP_CHECK_NULL(predict, return false);
    OP_CHECK_NULL(label, return false);
    OP_CHECK_NULL(dout, return false);
    OP_CHECK_NULL(gradient, return false);   // gradient 空指针 → null_input（spec error_codes）
    return true;
}

static bool CheckDtypeValid(const aclTensor* predict, const aclTensor* label,
                            const aclTensor* dout, const aclTensor* gradient)
{
    // 三输入 dtype 必须一致（spec dtype_policy.promotion=same_as_first_input，无提升）
    OP_CHECK_DTYPE_NOT_MATCH(label, predict->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(dout, predict->GetDataType(), return false);
    // gradient.dtype 必须与 predict 一致
    OP_CHECK_DTYPE_NOT_MATCH(gradient, predict->GetDataType(), return false);

    OP_CHECK(IsDtypeSupported(predict->GetDataType()),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Dtype not supported: dtype=%d. Supports FLOAT16/BF16/FLOAT.",
                     static_cast<int>(predict->GetDataType())),
             return false);
    return true;
}

static bool CheckFormat(const aclTensor* predict, const aclTensor* label,
                        const aclTensor* dout, const aclTensor* gradient)
{
    auto formatPredict = predict->GetStorageFormat();
    auto formatLabel = label->GetStorageFormat();
    auto formatDout = dout->GetStorageFormat();
    auto formatGradient = gradient->GetStorageFormat();
    OP_CHECK(!(IsPrivateFormat(formatPredict) || IsPrivateFormat(formatLabel) ||
               IsPrivateFormat(formatDout) || IsPrivateFormat(formatGradient)),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "Private format not supported: predict=%d, label=%d, dout=%d, gradient=%d",
                     static_cast<int>(formatPredict), static_cast<int>(formatLabel),
                     static_cast<int>(formatDout), static_cast<int>(formatGradient)),
             return false);
    return true;
}

static bool CheckShape(const aclTensor* predict, const aclTensor* label,
                       const aclTensor* dout, const aclTensor* gradient)
{
    OP_CHECK_MAX_DIM(predict, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(label, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(dout, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(gradient, ACLNN_MAX_SHAPE_RANK, return false);

    // 三输入 shape 必须一致（spec broadcast.kind=none → shape_mismatch if differ）
    OP_CHECK(predict->GetViewShape() == label->GetViewShape(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape mismatch: predict and label shapes differ."),
             return false);
    OP_CHECK(predict->GetViewShape() == dout->GetViewShape(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape mismatch: predict and dout shapes differ."),
             return false);
    // gradient.shape 必须与 predict 一致
    OP_CHECK(predict->GetViewShape() == gradient->GetViewShape(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape mismatch: predict and gradient shapes differ."),
             return false);
    return true;
}

static bool CheckSigma(double sigma)
{
    // spec machine_constraint: sigma > 0 (lower_exclusive=0.0)
    OP_CHECK(sigma > 0.0,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "sigma must be > 0, got %f", sigma),
             return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* predict, const aclTensor* label,
                               const aclTensor* dout, double sigma, const aclTensor* gradient)
{
    CHECK_COND(CheckNotNull(predict, label, dout, gradient), ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
    CHECK_COND(CheckDtypeValid(predict, label, dout, gradient), ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed");
    CHECK_COND(CheckFormat(predict, label, dout, gradient), ACLNN_ERR_PARAM_INVALID, "CheckFormat failed");
    CHECK_COND(CheckShape(predict, label, dout, gradient), ACLNN_ERR_PARAM_INVALID, "CheckShape failed");
    CHECK_COND(CheckSigma(sigma), ACLNN_ERR_PARAM_INVALID, "CheckSigma failed");
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnSmoothL1LossGradGetWorkspaceSize(
    const aclTensor* predict,
    const aclTensor* label,
    const aclTensor* dout,
    double sigma,
    aclTensor* gradient,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnSmoothL1LossGrad, DFX_IN(predict, label, dout, sigma), DFX_OUT(gradient));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(predict, label, dout, sigma, gradient);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空 Tensor：输出同 shape 空 Tensor，workspace=0（spec 边界：支持空 Tensor）
    if (predict->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto predictContiguous = l0op::Contiguous(predict, uniqueExecutor.get());
    CHECK_RET(predictContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto labelContiguous = l0op::Contiguous(label, uniqueExecutor.get());
    CHECK_RET(labelContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto doutContiguous = l0op::Contiguous(dout, uniqueExecutor.get());
    CHECK_RET(doutContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // L2 入参 sigma 为 double（aclnn 约定），显式转 float 下发 L0：op 属性注册为 Float（4B），
    //   OP_ATTR 按 C++ 变量类型序列化，须与 def.cpp/proto 一致（避免 8B/4B 错位读为 0.0f）。
    const aclTensor* opResult = l0op::SmoothL1LossGrad(
        predictContiguous, labelContiguous, doutContiguous,
        static_cast<float>(sigma), uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(opResult, gradient, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnSmoothL1LossGrad(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSmoothL1LossGrad);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
