/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_situ_glu_group_grad.h"
#include "situ_glu_group_grad.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "op_api/aclnn_util.h"
#include <cmath>

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

constexpr int64_t SPLIT_NUM = 2;
constexpr size_t SITU_GLU_GROUP_GRAD_MAX_DIM_LEN = 8;

static const std::initializer_list<DataType> X_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                     DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* gradY, const aclTensor* x, const aclTensor* gradXOut,
                         const aclTensor* gradWeightOut)
{
    OP_CHECK_NULL(gradY, return false);
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(gradXOut, return false);
    OP_CHECK_NULL(gradWeightOut, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* gradY, const aclTensor* x, const aclTensor* weight,
                            const aclTensor* groupIndex, const aclTensor* gradXOut, const aclTensor* gradWeightOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(gradY, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gradXOut, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(gradY, x, return false);
    OP_CHECK_DTYPE_NOT_SAME(gradY, gradXOut, return false);
    OP_CHECK_DTYPE_NOT_MATCH(gradWeightOut, DataType::DT_FLOAT, return false);
    if (weight != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(weight, DataType::DT_FLOAT, return false);
    }
    if (groupIndex != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(groupIndex, DataType::DT_INT64, return false);
    }
    return true;
}

static bool CheckShape(const aclTensor* gradY, const aclTensor* x, const aclTensor* weight,
                       const aclTensor* groupIndex, int64_t dim, const aclTensor* gradXOut,
                       const aclTensor* gradWeightOut)
{
    OP_CHECK_MAX_DIM(x, SITU_GLU_GROUP_GRAD_MAX_DIM_LEN, return false);
    OP_CHECK_MIN_DIM(x, 1, return false);

    // 输出不支持非连续（与文档及 situ 系列算子一致）；非连续输出直接拒绝，返回 161002。
    if (!IsContiguous(gradXOut) || !IsContiguous(gradWeightOut)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "gradXOut and gradWeightOut must be contiguous tensors, but got a non-contiguous tensor.");
        return false;
    }

    auto xShape = x->GetViewShape();
    const int64_t xDimNum = static_cast<int64_t>(xShape.GetDimNum());
    if (dim < -xDimNum || dim >= xDimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dim must be in [-%ld, %ld], but got %ld.", xDimNum, xDimNum - 1, dim);
        return false;
    }
    const int64_t cutDim = dim < 0 ? dim + xDimNum : dim;
    const size_t cutDimIdx = static_cast<size_t>(cutDim);
    const int64_t cutDimSize = xShape.GetDim(cutDimIdx);
    if (cutDimSize < 0 || cutDimSize % SPLIT_NUM != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x size at dim %ld must be divisible by 2, but got %ld.", cutDim, cutDimSize);
        return false;
    }

    // gradY must equal x with the dim axis halved, other axes identical.
    auto gradYShape = gradY->GetViewShape();
    if (static_cast<int64_t>(gradYShape.GetDimNum()) != xDimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradY rank (%zu) must equal x rank (%ld).", gradYShape.GetDimNum(), xDimNum);
        return false;
    }
    for (int64_t i = 0; i < xDimNum; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const int64_t expectDim = (i == cutDim) ? cutDimSize / SPLIT_NUM : xShape.GetDim(idx);
        if (gradYShape.GetDim(idx) != expectDim) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradY shape at dim %ld should be %ld, but got %ld.", i, expectDim,
                    gradYShape.GetDim(idx));
            return false;
        }
    }

    // gradXOut must have the same shape as x.
    OP_CHECK_SHAPE_NOT_EQUAL(gradXOut, x, return false);

    // weight element count must equal the product of x dims before the dim axis (bs).
    int64_t bs = 1;
    for (int64_t i = 0; i < cutDim; ++i) {
        bs *= xShape.GetDim(static_cast<size_t>(i));
    }
    if (weight != nullptr) {
        const int64_t weightElementNum = weight->GetViewShape().GetShapeSize();
        if (weightElementNum != bs) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "weight element num (%ld) must equal product of x dims before dim axis (%ld).", weightElementNum,
                    bs);
            return false;
        }
    }

    if (groupIndex != nullptr) {
        auto groupIndexShape = groupIndex->GetViewShape();
        if (groupIndexShape.GetDimNum() != 1) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "group_index must be 1D, but got %zu dims.", groupIndexShape.GetDimNum());
            return false;
        }
        if (groupIndexShape.GetDim(0) <= 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "group_index must be non-empty, but got %ld elements.",
                    groupIndexShape.GetDim(0));
            return false;
        }
    }

    // gradWeightOut is a required output: same shape as weight when weight is present, empty otherwise.
    if (weight != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(gradWeightOut, weight, return false);
    } else if (gradWeightOut->GetViewShape().GetShapeSize() != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradWeightOut must be empty when weightOptional is nullptr, but got %ld "
                "elements.", gradWeightOut->GetViewShape().GetShapeSize());
        return false;
    }
    return true;
}

static bool CheckAttrs(int64_t groupListType, float beta, float linearBeta)
{
    if (groupListType != 0 && groupListType != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "group_list_type must be 0 (cumsum) or 1 (count), but got %ld.",
                groupListType);
        return false;
    }
    if (!std::isfinite(beta) || beta == 0.0f) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta must be finite and non-zero, but got %f.", beta);
        return false;
    }
    if (!std::isfinite(linearBeta)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "linear_beta must be finite, but got %f.", linearBeta);
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* gradY, const aclTensor* x, const aclTensor* weight,
                               const aclTensor* groupIndex, int64_t dim, float beta, float linearBeta,
                               int64_t groupListType, const aclTensor* gradXOut, const aclTensor* gradWeightOut)
{
    CHECK_RET(CheckNotNull(gradY, x, gradXOut, gradWeightOut), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(gradY, x, weight, groupIndex, gradXOut, gradWeightOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(gradY, x, weight, groupIndex, dim, gradXOut, gradWeightOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckAttrs(groupListType, beta, linearBeta), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSituGluGroupGradGetWorkspaceSize(const aclTensor* gradY, const aclTensor* x,
                                                  const aclTensor* weightOptional, const aclTensor* groupIndexOptional,
                                                  int64_t dim, float beta, float linearBeta, bool activateLeft,
                                                  int64_t groupListType, const aclTensor* gradXOut,
                                                  const aclTensor* gradWeightOut, uint64_t* workspaceSize,
                                                  aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnSituGluGroupGrad,
                   DFX_IN(gradY, x, weightOptional, groupIndexOptional, dim, beta, linearBeta, activateLeft,
                          groupListType),
                   DFX_OUT(gradXOut, gradWeightOut));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(gradY, x, weightOptional, groupIndexOptional, dim, beta, linearBeta, groupListType,
                           gradXOut, gradWeightOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Empty tensor: nothing to compute (after the shape checks gradY is empty if and only if x is).
    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto gradYContiguous = l0op::Contiguous(gradY, uniqueExecutor.get());
    CHECK_RET(gradYContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* weightContiguous = nullptr;
    if (weightOptional != nullptr) {
        weightContiguous = l0op::Contiguous(weightOptional, uniqueExecutor.get());
        CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    const aclTensor* groupIndexContiguous = nullptr;
    if (groupIndexOptional != nullptr) {
        groupIndexContiguous = l0op::Contiguous(groupIndexOptional, uniqueExecutor.get());
        CHECK_RET(groupIndexContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto result = l0op::SituGluGroupGrad(gradYContiguous, xContiguous, weightContiguous, groupIndexContiguous, dim,
                                         beta, linearBeta, activateLeft, groupListType, uniqueExecutor.get());
    CHECK_RET(result[0] != nullptr && result[1] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Outputs are guaranteed contiguous (validated in CheckShape); copy the results into the user outputs.
    auto viewCopyGradX = l0op::ViewCopy(result[0], gradXOut, uniqueExecutor.get());
    CHECK_RET(viewCopyGradX != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // gradWeightOut is only written when weight is present; otherwise it is an empty tensor.
    if (weightOptional != nullptr) {
        auto viewCopyGradWeight = l0op::ViewCopy(result[1], gradWeightOut, uniqueExecutor.get());
        CHECK_RET(viewCopyGradWeight != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSituGluGroupGrad(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSituGluGroupGrad);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
