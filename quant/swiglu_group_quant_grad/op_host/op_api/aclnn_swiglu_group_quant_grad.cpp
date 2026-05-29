/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_swiglu_group_quant_grad.h"
#include "swiglu_group_quant_grad.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"

#include <new>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> GRADY_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT16, op::DataType::DT_BF16, op::DataType::DT_FLOAT};

static inline bool CheckNotNull(
    const aclTensor* gradY, const aclTensor* x, const aclTensor* gradX)
{
    OP_CHECK_NULL(gradY, return false);
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(gradX, return false);
    return true;
}

static inline bool CheckDtypeValid(const aclTensor* gradY, const aclTensor* x, const aclTensor* gradX)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(gradY, GRADY_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x, GRADY_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gradX, GRADY_DTYPE_SUPPORT_LIST, return false);
    
    if (gradY->GetDataType() != x->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradY and x dtype must be same.");
        return false;
    }
    
    if (gradX->GetDataType() != x->GetDataType()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradX dtype must be same as x.");
        return false;
    }
    
    return true;
}

static inline bool CheckShapeValid(const aclTensor* gradY, const aclTensor* x, const aclTensor* gradX)
{
    auto gradYShape = gradY->GetViewShape();
    auto xShape = x->GetViewShape();
    auto gradXShape = gradX->GetViewShape();
    
    if (gradYShape.GetDimNum() != xShape.GetDimNum()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradY and x shape dimension must be same.");
        return false;
    }
    
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        if (gradYShape.GetDim(i) != xShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradY and x shape must be same except last dim.");
            return false;
        }
    }
    
    int64_t xDimLast = xShape.GetDim(xShape.GetDimNum() - 1);
    int64_t gradYDimLast = gradYShape.GetDim(gradYShape.GetDimNum() - 1);
    
    if (xDimLast % 2 != 0 && xDimLast != -1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Input x last dim must be divisible by 2.");
        return false;
    }
    
    if (gradYDimLast != xDimLast / 2 && gradYDimLast != -1 && xDimLast != -1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Input gradY last dim must be half of x last dim.");
        return false;
    }
    
    if (gradXShape != xShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gradX shape must be same as x.");
        return false;
    }
    
    return true;
}

aclnnStatus aclnnSwigluGroupQuantGradGetWorkspaceSize(
    const aclTensor* gradY, const aclTensor* x, const aclTensor* topkWeightOptional,
    const aclTensor* yOriginOptional, const aclTensor* groupIndexOptional,
    double clampValue, const aclTensor* gradX, const aclTensor* gradWeightOptional,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_NULL(workspaceSize, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    
    if (!CheckNotNull(gradY, x, gradX)) {
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    
    if (!CheckDtypeValid(gradY, x, gradX)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    if (!CheckShapeValid(gradY, x, gradX)) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    
    auto gradYContiguous = l0op::Contiguous(gradY, uniqueExecutor.get());
    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    auto gradXContiguous = l0op::Contiguous(gradX, uniqueExecutor.get());
    
    const aclTensor* topkWeightContiguous = nullptr;
    if (topkWeightOptional != nullptr) {
        topkWeightContiguous = l0op::Contiguous(topkWeightOptional, uniqueExecutor.get());
    }
    
    const aclTensor* yOriginContiguous = nullptr;
    if (yOriginOptional != nullptr) {
        yOriginContiguous = l0op::Contiguous(yOriginOptional, uniqueExecutor.get());
    }
    
    const aclTensor* groupIndexContiguous = nullptr;
    if (groupIndexOptional != nullptr) {
        groupIndexContiguous = l0op::Contiguous(groupIndexOptional, uniqueExecutor.get());
    }
    
    const aclTensor* gradWeightContiguous = nullptr;
    if (gradWeightOptional != nullptr) {
        gradWeightContiguous = l0op::Contiguous(gradWeightOptional, uniqueExecutor.get());
    }
    
    auto [gradXOut, gradWeightOut] = l0op::SwigluGroupQuantGrad(
        gradYContiguous, xContiguous, topkWeightContiguous, yOriginContiguous,
        groupIndexContiguous, clampValue, uniqueExecutor.get());
    
    CHECK_RET(gradXOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSwigluGroupQuantGrad(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    OP_CHECK_NULL(workspaceSize == 0 ? nullptr : workspace, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(executor, return ACLNN_ERR_PARAM_NULLPTR);
    
    auto ret = CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif