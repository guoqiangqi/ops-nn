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
 * @file aclnn_relu6_d.cpp
 * @brief ACLNN L2 API 实现 - Relu6D（aclnn_inner）
 *
 * 标准流程（DESIGN.md §2.1）：
 * 1. CREATE_EXECUTOR()   - 创建执行器
 * 2. CheckParams()       - 参数检查（含 out 空指针 → null_input）
 * 3. HasEmptyTensor()    - 空 Tensor 快速返回（输出同 shape 空 Tensor）
 * 4. Contiguous()        - 非连续输入转换
 * 5. l0op::Relu6D()      - 调用 L0 算子（scale 经 OP_ATTR 下发）
 * 6. ViewCopy()          - 输出非连续处理（支持用户 out 任意 stride）
 * 7. GetWorkspaceSize()  - 获取 workspace 大小（本算子预期 0）
 */

#include "aclnn_relu6_d.h"
#include "relu6_d.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

#define ACLNN_MAX_SHAPE_RANK 8

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT16, DataType::DT_BF16,
                                                                              DataType::DT_FLOAT, DataType::DT_INT32};

static bool IsDtypeSupported(DataType dtype) { return CheckType(dtype, AICORE_DTYPE_SUPPORT_LIST); }

static bool CheckNotNull(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(out, return false); // out 空指针 → null_input（spec error_codes）
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* out)
{
    // out.dtype 必须与 x 一致（无提升、无转换）
    OP_CHECK_DTYPE_NOT_MATCH(out, x->GetDataType(), return false);

    OP_CHECK(IsDtypeSupported(x->GetDataType()),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dtype not supported: dtype=%d. Supports FLOAT16/BF16/FLOAT/INT32.",
                     static_cast<int>(x->GetDataType())),
             return false);
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* out)
{
    auto formatX = x->GetStorageFormat();
    auto formatOut = out->GetStorageFormat();
    OP_CHECK(!(IsPrivateFormat(formatX) || IsPrivateFormat(formatOut)),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Private format not supported: x=%d, out=%d", static_cast<int>(formatX),
                     static_cast<int>(formatOut)),
             return false);
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_MAX_DIM(x, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(out, ACLNN_MAX_SHAPE_RANK, return false);

    // out.shape 必须与 x 一致（无广播）
    OP_CHECK(x->GetViewShape() == out->GetViewShape(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape mismatch: x and out shapes differ."), return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* out)
{
    CHECK_COND(CheckNotNull(x, out), ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
    CHECK_COND(CheckDtypeValid(x, out), ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed");
    CHECK_COND(CheckFormat(x, out), ACLNN_ERR_PARAM_INVALID, "CheckFormat failed");
    CHECK_COND(CheckShape(x, out), ACLNN_ERR_PARAM_INVALID, "CheckShape failed");
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnRelu6DGetWorkspaceSize(const aclTensor* x, double scale, aclTensor* out,
                                                   uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnRelu6D, DFX_IN(x, scale), DFX_OUT(out));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 空 Tensor：输出同 shape 空 Tensor，workspace=0（spec 边界：支持空 Tensor）
    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // L2 入参 scale 为 double（aclnn 约定），显式转 float 下发 L0：op 属性注册为 Float（4B），
    //   OP_ATTR 按 C++ 变量类型序列化，须与 def.cpp/proto 一致（避免 8B/4B 错位读为 0.0f）。
    const aclTensor* opResult = l0op::Relu6D(xContiguous, static_cast<float>(scale), uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(opResult, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnRelu6D(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRelu6D);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
