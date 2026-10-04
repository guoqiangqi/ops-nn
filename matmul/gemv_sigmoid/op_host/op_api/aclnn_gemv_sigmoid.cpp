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
 * \file aclnn_gemv_sigmoid.cpp
 * \brief
 */

#include "aclnn_gemv_sigmoid.h"

#include <limits>
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "gemv_sigmoid.h"

using namespace op;

namespace {
constexpr size_t MATRIX_DIM_NUM = 2;
constexpr size_t VECTOR_DIM_NUM = 1;
constexpr size_t N_DIM_INDEX = 0;
constexpr size_t K_DIM_INDEX = 1;
constexpr int64_t MAX_DIM_SIZE = std::numeric_limits<uint32_t>::max();

static bool CheckNotNull(const aclTensor* x, const aclTensor* weight, const aclTensor* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(weight, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtype(const aclTensor* x, const aclTensor* weight, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_MATCH(x, op::DataType::DT_BF16, return false);
    OP_CHECK_DTYPE_NOT_MATCH(weight, op::DataType::DT_BF16, return false);
    OP_CHECK_DTYPE_NOT_MATCH(out, op::DataType::DT_FLOAT, return false);
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* weight, const aclTensor* out)
{
    OP_CHECK_WRONG_DIMENSION(x, MATRIX_DIM_NUM, return false);
    OP_CHECK_WRONG_DIMENSION(weight, VECTOR_DIM_NUM, return false);
    OP_CHECK_WRONG_DIMENSION(out, VECTOR_DIM_NUM, return false);
    const int64_t n = x->GetViewShape().GetDim(N_DIM_INDEX);
    const int64_t k = x->GetViewShape().GetDim(K_DIM_INDEX);
    if (n < 0 || k < 0 || n > MAX_DIM_SIZE || k > MAX_DIM_SIZE || weight->GetViewShape().GetDim(0) != k ||
        out->GetViewShape().GetDim(0) != n) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Expected x [N, K], weight [K], out [N] with uint32 dimensions.");
        return false;
    }
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* weight, const aclTensor* out)
{
    if (x->GetStorageFormat() != op::Format::FORMAT_ND || weight->GetStorageFormat() != op::Format::FORMAT_ND ||
        out->GetStorageFormat() != op::Format::FORMAT_ND) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "GemvSigmoid only supports ND tensors.");
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* weight, const aclTensor* out)
{
    CHECK_RET(CheckNotNull(x, weight, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtype(x, weight, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, weight, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, weight, out), ACLNN_ERR_PARAM_INVALID);
    const auto socVersion = op::GetCurrentPlatformInfo().GetSocVersion();
    if (socVersion != op::SocVersion::ASCEND950 && socVersion != op::SocVersion::ASCEND350) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "GemvSigmoid only supports Ascend950 and Ascend350 (arch35).");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnGemvSigmoidGetWorkspaceSize(const aclTensor* x, const aclTensor* weight, aclTensor* out,
                                             uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnGemvSigmoid, DFX_IN(x, weight), DFX_OUT(out));

    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    auto ret = CheckParams(x, weight, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    if (out->IsEmpty()) {
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // K == 0 still launches the fused operator to fill out with sigmoid(0).
    const aclTensor* xContiguous = x;
    const aclTensor* weightContiguous = weight;
    if (x->GetViewShape().GetDim(K_DIM_INDEX) != 0) {
        xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
        CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        weightContiguous = l0op::Contiguous(weight, uniqueExecutor.get());
        CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto result = l0op::GemvSigmoid(xContiguous, weightContiguous, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResult = l0op::ViewCopy(result, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGemvSigmoid(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGemvSigmoid);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
