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
 * \file aclnn_scatter_add_bwd.cpp
 * \brief
 */
#include "aclnn_scatter_add_bwd.h"
#include "scatter_add_bwd.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def_nn.h"
#include "op_api/aclnn_util.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr size_t Y_GRAD_DIM = 2;
static constexpr size_t X_DIM = 2;
static constexpr size_t S_DIM = 1;
static constexpr size_t INDICES_DIM = 1;

static const std::initializer_list<DataType> DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT16, DataType::DT_BF16};

static inline aclnnStatus CheckNotNull(const aclTensor* yGrad, const aclTensor* x, const aclTensor* s,
                                       const aclTensor* indices, const aclTensor* xGrad, const aclTensor* sGrad,
                                       uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_NULL(yGrad, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(s, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(indices, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(xGrad, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(sGrad, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckDtype(const aclTensor* yGrad, const aclTensor* x, const aclTensor* s,
                                     const aclTensor* indices, const aclTensor* xGrad, const aclTensor* sGrad)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(yGrad, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(s, DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(x, yGrad->GetDataType(), return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(s, yGrad->GetDataType(), return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(xGrad, yGrad->GetDataType(), return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(sGrad, yGrad->GetDataType(), return ACLNN_ERR_PARAM_INVALID);
    if (indices->GetDataType() != DataType::DT_INT32) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "indices dtype should be INT32.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckShape(const aclTensor* yGrad, const aclTensor* x, const aclTensor* s,
                                     const aclTensor* indices, const aclTensor* xGrad, const aclTensor* sGrad)
{
    OP_CHECK(yGrad->GetViewShape().GetDimNum() == Y_GRAD_DIM,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yGrad dim should be 2."), return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(x->GetViewShape().GetDimNum() == X_DIM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x dim should be 2."),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(s->GetViewShape().GetDimNum() == S_DIM, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "s dim should be 1."),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(indices->GetViewShape().GetDimNum() == INDICES_DIM,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "indices dim should be 1."), return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(xGrad->GetViewShape() == x->GetViewShape(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "xGrad shape should be equal to x shape."),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(sGrad->GetViewShape() == s->GetViewShape(),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "sGrad shape should be equal to s shape."),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(yGrad->GetViewShape().GetDim(1) == x->GetViewShape().GetDim(1),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yGrad and x should share the same hidden dim."),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(x->GetViewShape().GetDim(0) == s->GetViewShape().GetDim(0) &&
                 x->GetViewShape().GetDim(0) == indices->GetViewShape().GetDim(0),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x, s and indices should share the same row count."),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckParams(const aclTensor* yGrad, const aclTensor* x, const aclTensor* s,
                                      const aclTensor* indices, const aclTensor* xGrad, const aclTensor* sGrad,
                                      uint64_t* workspaceSize, aclOpExecutor** executor)
{
    CHECK_RET(CheckNotNull(yGrad, x, s, indices, xGrad, sGrad, workspaceSize, executor) == ACLNN_SUCCESS,
              ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtype(yGrad, x, s, indices, xGrad, sGrad) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(yGrad, x, s, indices, xGrad, sGrad) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnScatterAddBwdGetWorkspaceSize(const aclTensor* yGrad, const aclTensor* x, const aclTensor* s,
                                               const aclTensor* indices, aclTensor* xGrad, aclTensor* sGrad,
                                               uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnScatterAddBwd, DFX_IN(yGrad, x, s, indices), DFX_OUT(xGrad, sGrad));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(yGrad, x, s, indices, xGrad, sGrad, workspaceSize, executor);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (yGrad->IsEmpty() || x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 1. 保证输入连续
    auto yGradContig = l0op::Contiguous(yGrad, uniqueExecutor.get());
    CHECK_RET(yGradContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto xContig = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto sContig = l0op::Contiguous(s, uniqueExecutor.get());
    CHECK_RET(sContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto indicesContig = l0op::Contiguous(indices, uniqueExecutor.get());
    CHECK_RET(indicesContig != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 2. 调用 L0 算子
    auto result = l0op::ScatterAddBwd(yGradContig, xContig, sContig, indicesContig, uniqueExecutor.get());
    auto xGradResult = std::get<0>(result);
    auto sGradResult = std::get<1>(result);
    CHECK_RET(xGradResult != nullptr && sGradResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 3. 拷贝到用户输出
    auto xGradCopy = l0op::ViewCopy(xGradResult, xGrad, uniqueExecutor.get());
    auto sGradCopy = l0op::ViewCopy(sGradResult, sGrad, uniqueExecutor.get());
    CHECK_RET(xGradCopy != nullptr && sGradCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnScatterAddBwd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnScatterAddBwd);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
