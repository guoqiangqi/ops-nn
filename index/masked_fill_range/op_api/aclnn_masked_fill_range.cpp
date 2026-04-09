/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_masked_fill_range.cpp
 * \brief
 */

#include "aclnn_masked_fill_range.h"
#include "masked_fill_range.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/framework_op.h"
#include "op_api/aclnn_util.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

constexpr size_t MAX_DIM = 8;

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16,
    op::DataType::DT_INT32, op::DataType::DT_INT8};

static const std::initializer_list<op::DataType> DTYPE_START_END_SUPPORT_LIST = {
    op::DataType::DT_INT32};

static bool CheckNotNull(const aclTensor* x, const aclTensor* start, const aclTensor* end,
                          const aclTensor* value, const aclTensor* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(start, return false);
    OP_CHECK_NULL(end, return false);
    OP_CHECK_NULL(value, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* start, const aclTensor* end,
                             const aclTensor* value, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(start, DTYPE_START_END_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(end, DTYPE_START_END_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(x, value, return false);
    OP_CHECK_DTYPE_NOT_SAME(x, out, return false);
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* start, const aclTensor* end,
                        const aclTensor* value, int64_t axis, const aclTensor* out)
{
    OP_CHECK_SHAPE_NOT_EQUAL(x, out, return false);
    OP_CHECK_MAX_DIM(x, MAX_DIM, return false);

    auto xDimNum = static_cast<int64_t>(x->GetViewShape().GetDimNum());
    if (xDimNum == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x must have at least 1 dimension.");
        return false;
    }

    // Validate axis
    int64_t normalizedAxis = axis >= 0 ? axis : axis + xDimNum;
    if (normalizedAxis < 0 || normalizedAxis >= xDimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "axis %ld is out of range for tensor with %ld dimensions.", axis, xDimNum);
        return false;
    }

    // start and end must have same shape
    auto startShape = start->GetViewShape();
    auto endShape = end->GetViewShape();
    if (startShape.GetDimNum() != endShape.GetDimNum()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "start and end must have same number of dimensions.");
        return false;
    }
    for (size_t i = 0; i < startShape.GetDimNum(); i++) {
        if (startShape.GetDim(i) != endShape.GetDim(i)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "start and end must have same shape.");
            return false;
        }
    }

    // start shape should be (num, N) where N matches batch size
    if (startShape.GetDimNum() != 2) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "start and end must be 2D tensors with shape (num, N).");
        return false;
    }

    // value shape should be (num,)
    auto valueShape = value->GetViewShape();
    if (valueShape.GetDimNum() != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "value must be 1D tensor with shape (num,).");
        return false;
    }
    if (valueShape.GetDim(0) != startShape.GetDim(0)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "value length %ld must match start/end first dimension %ld.",
                valueShape.GetDim(0), startShape.GetDim(0));
        return false;
    }

    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* start, const aclTensor* end,
                                const aclTensor* value, int64_t axis, const aclTensor* out)
{
    CHECK_RET(CheckNotNull(x, start, end, value, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, start, end, value, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, start, end, value, axis, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMaskedFillRangeGetWorkspaceSize(
    const aclTensor* x, const aclTensor* start, const aclTensor* end,
    const aclTensor* value, int64_t axis, aclTensor* out,
    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnMaskedFillRange, DFX_IN(x, start, end, value, axis), DFX_OUT(out));

    auto ret = CheckParams(x, start, end, value, axis, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto startContiguous = l0op::Contiguous(start, uniqueExecutor.get());
    CHECK_RET(startContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto endContiguous = l0op::Contiguous(end, uniqueExecutor.get());
    CHECK_RET(endContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto valueContiguous = l0op::Contiguous(value, uniqueExecutor.get());
    CHECK_RET(valueContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto maskedFillRangeOut = l0op::MaskedFillRange(xContiguous, startContiguous, endContiguous,
                                                     valueContiguous, axis, uniqueExecutor.get());
    CHECK_RET(maskedFillRangeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(maskedFillRangeOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMaskedFillRange(void* workspace, uint64_t workspaceSize,
                                  aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMaskedFillRange);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
