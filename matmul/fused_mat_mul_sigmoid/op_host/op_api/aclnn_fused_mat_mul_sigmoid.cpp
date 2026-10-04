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
 * \file aclnn_fused_mat_mul_sigmoid.cpp
 * \brief
 */

#include "aclnn_fused_mat_mul_sigmoid.h"

#include <initializer_list>
#include <limits>
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "fused_mat_mul_sigmoid.h"

using namespace op;

namespace {
constexpr size_t MATRIX_DIM_NUM = 2;
constexpr int64_t MAX_DIM_SIZE = std::numeric_limits<int32_t>::max();
const std::initializer_list<op::DataType> INPUT_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT16, DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* x1, const aclTensor* x2, const aclTensor* y)
{
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

static bool CheckDtypeAndFormat(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* y)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, INPUT_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(x1, x2, return false);
    OP_CHECK_DTYPE_NOT_SAME(x1, y, return false);
    if (bias != nullptr && bias->GetDataType() != DataType::DT_FLOAT && bias->GetDataType() != x1->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "bias must be FLOAT32 or have the same dtype as x1.");
        return false;
    }
    if (x1->GetStorageFormat() != Format::FORMAT_ND || x2->GetStorageFormat() != Format::FORMAT_ND ||
        y->GetStorageFormat() != Format::FORMAT_ND ||
        (bias != nullptr && bias->GetStorageFormat() != Format::FORMAT_ND)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "FusedMatMulSigmoid only supports ND tensors.");
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* y)
{
    OP_CHECK_WRONG_DIMENSION(x1, MATRIX_DIM_NUM, return false);
    OP_CHECK_WRONG_DIMENSION(x2, MATRIX_DIM_NUM, return false);
    OP_CHECK_WRONG_DIMENSION(y, MATRIX_DIM_NUM, return false);
    const int64_t m = x1->GetViewShape().GetDim(0);
    const int64_t k = x1->GetViewShape().GetDim(1);
    const int64_t n = x2->GetViewShape().GetDim(1);
    if (m < 0 || n < 0 || k < 0 || m > MAX_DIM_SIZE || n > MAX_DIM_SIZE || k > MAX_DIM_SIZE ||
        k != x2->GetViewShape().GetDim(0) || m != y->GetViewShape().GetDim(0) || n != y->GetViewShape().GetDim(1)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Expected x1 [M, K], x2 [K, N], y [M, N] with int32 dimensions.");
        return false;
    }
    if (m != 0 && n != 0 && k == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "K must be positive for a nonempty output.");
        return false;
    }
    if (bias != nullptr) {
        const auto& shape = bias->GetViewShape();
        const bool isVector = shape.GetDimNum() == 1 && shape.GetDim(0) == n;
        const bool isRow = shape.GetDimNum() == MATRIX_DIM_NUM && shape.GetDim(0) == 1 && shape.GetDim(1) == n;
        if (!isVector && !isRow) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "bias must have shape [N] or [1, N].");
            return false;
        }
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* y)
{
    CHECK_RET(CheckNotNull(x1, x2, y), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeAndFormat(x1, x2, bias, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x1, x2, bias, y), ACLNN_ERR_PARAM_INVALID);
    const auto socVersion = op::GetCurrentPlatformInfo().GetSocVersion();
    if (socVersion != op::SocVersion::ASCEND950 && socVersion != op::SocVersion::ASCEND350) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "FusedMatMulSigmoid only supports Ascend950 and Ascend350 (arch35).");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static const aclTensor* PrepareMatrix(const aclTensor* input, bool& transpose, aclOpExecutor* executor)
{
    const auto& shape = input->GetViewShape();
    const auto& strides = input->GetViewStrides();
    transpose = strides.size() == MATRIX_DIM_NUM && strides[0] == 1 && strides[1] == shape.GetDim(0) &&
                (shape.GetDim(0) != 1 || shape.GetDim(1) != 1);
    if (transpose) {
        // Describe the contiguous physical matrix and pass its logical transpose as an operator attribute.
        op::Shape physicalShape = {shape.GetDim(1), shape.GetDim(0)};
        return executor->CreateView(input, physicalShape, input->GetViewOffset());
    }
    return l0op::Contiguous(input, executor);
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnFusedMatMulSigmoidGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                                    aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFusedMatMulSigmoid, DFX_IN(x1, x2, bias), DFX_OUT(y));
    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    auto ret = CheckParams(x1, x2, bias, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    if (y->IsEmpty()) {
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    bool transposeX1 = false;
    bool transposeX2 = false;
    auto x1Prepared = PrepareMatrix(x1, transposeX1, uniqueExecutor.get());
    CHECK_RET(x1Prepared != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto x2Prepared = PrepareMatrix(x2, transposeX2, uniqueExecutor.get());
    CHECK_RET(x2Prepared != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* biasPrepared = nullptr;
    if (bias != nullptr) {
        biasPrepared = l0op::Contiguous(bias, uniqueExecutor.get());
        CHECK_RET(biasPrepared != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    auto result = l0op::FusedMatMulSigmoid(x1Prepared, x2Prepared, biasPrepared, transposeX1, transposeX2,
                                           uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResult = l0op::ViewCopy(result, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedMatMulSigmoid(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedMatMulSigmoid);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
