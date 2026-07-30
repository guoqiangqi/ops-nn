/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_situ_glu_backward.h"
#include "situ_glu_grad.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/aclnn_util.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

constexpr size_t MAX_DIM_LEN = 8;
constexpr int64_t SPLIT_NUM = 2;

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* gradY, const aclTensor* x, const aclTensor* gradX)
{
    OP_CHECK_NULL(gradY, return false);
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(gradX, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* gradY, const aclTensor* x, const aclTensor* gradX)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(gradY, x->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(gradX, x->GetDataType(), return false);
    return true;
}

static bool CheckShapeValid(const aclTensor* gradY, const aclTensor* x, int64_t dim, const aclTensor* gradX)
{
    OP_CHECK_MAX_DIM(x, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(gradY, MAX_DIM_LEN, return false);
    OP_CHECK_MAX_DIM(gradX, MAX_DIM_LEN, return false);

    OP_CHECK_MIN_DIM(x, 1, return false);

    int64_t xDim = static_cast<int64_t>(x->GetViewShape().GetDimNum());
    if (dim < -xDim || dim >= xDim) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dimension out of range (expected to be in range of [%ld, %ld], but got %ld).",
                -xDim, (xDim - 1), dim);
        return false;
    }

    int64_t positiveDim = dim;
    if (dim < 0) {
        positiveDim += xDim;
    }

    int64_t splitShape = x->GetViewShape().GetDim(positiveDim);
    if (splitShape % SPLIT_NUM != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Halving dimension must be even, but dimension %ld is size %ld.", dim, splitShape);
        return false;
    }

    op::Shape gradYShapeExpect = x->GetViewShape();
    int64_t gradYShapeExpectForDim = gradYShapeExpect.GetDim(static_cast<size_t>(positiveDim)) / SPLIT_NUM;
    gradYShapeExpect.SetDim(static_cast<size_t>(positiveDim), gradYShapeExpectForDim);
    if (gradYShapeExpect != gradY->GetViewShape()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The shape of gradY must be %s, but got %s.",
                op::ToString(gradYShapeExpect).GetString(), op::ToString(gradY->GetViewShape()).GetString());
        return false;
    }

    OP_CHECK_SHAPE_NOT_EQUAL(gradX, x, return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* gradY, const aclTensor* x, int64_t dim,
                               const aclTensor* gradX)
{
    CHECK_RET(CheckNotNull(gradY, x, gradX), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(gradY, x, gradX), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShapeValid(gradY, x, dim, gradX), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSituGluBackwardGetWorkspaceSize(const aclTensor* gradY, const aclTensor* x, int64_t dim,
                                                  double beta, double linearBeta, bool activateLeft,
                                                  const aclTensor* gradX, uint64_t* workspaceSize,
                                                  aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnSituGluBackward, DFX_IN(gradY, x, dim, beta, linearBeta, activateLeft), DFX_OUT(gradX));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(gradY, x, dim, gradX);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty() || gradY->IsEmpty() || gradX->IsEmpty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Empty tensor is not supported.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto gradYContiguous = l0op::Contiguous(gradY, uniqueExecutor.get());
    CHECK_RET(gradYContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto result = l0op::SituGluGrad(gradYContiguous, xContiguous, dim, static_cast<float>(beta),
                                    static_cast<float>(linearBeta), activateLeft, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(result, gradX, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSituGluBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                 aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSituGluBackward);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
