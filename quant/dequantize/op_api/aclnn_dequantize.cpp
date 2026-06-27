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
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

#include "aclnn_dequantize.h"
#include "dequantize.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include <string>

using namespace op;

#define ACLNN_MAX_SHAPE_RANK 8

static const std::initializer_list<op::DataType> X_DTYPE_SUPPORT_LIST = {
    DataType::DT_INT8, DataType::DT_UINT8, DataType::DT_INT32
};

static bool CheckNotNull(const aclTensor* x, const aclTensor* minRange,
                          const aclTensor* maxRange, const aclTensor* y)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(minRange, return false);
    OP_CHECK_NULL(maxRange, return false);
    OP_CHECK_NULL(y, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* minRange,
                             const aclTensor* maxRange, const aclTensor* y)
{
    OP_CHECK(CheckType(x->GetDataType(), X_DTYPE_SUPPORT_LIST),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "x dtype not supported: %d. Supported: INT8, UINT8, INT32.",
                     static_cast<int>(x->GetDataType())),
             return false);
    OP_CHECK(minRange->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "minRange must be FLOAT32"),
             return false);
    OP_CHECK(maxRange->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "maxRange must be FLOAT32"),
             return false);
    OP_CHECK(y->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y must be FLOAT32"),
             return false);
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* minRange,
                        const aclTensor* maxRange, const aclTensor* y)
{
    OP_CHECK_MAX_DIM(x, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(minRange, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(maxRange, ACLNN_MAX_SHAPE_RANK, return false);
    OP_CHECK_MAX_DIM(y, ACLNN_MAX_SHAPE_RANK, return false);
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* minRange,
                                const aclTensor* maxRange, const char* mode, const aclTensor* y)
{
    CHECK_COND(CheckNotNull(x, minRange, maxRange, y), ACLNN_ERR_PARAM_NULLPTR, "CheckNotNull failed");
    CHECK_COND(CheckDtypeValid(x, minRange, maxRange, y), ACLNN_ERR_PARAM_INVALID, "CheckDtypeValid failed");
    CHECK_COND(CheckShape(x, minRange, maxRange, y), ACLNN_ERR_PARAM_INVALID, "CheckShape failed");
    OP_CHECK(mode != nullptr,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "mode must not be null"),
             return ACLNN_ERR_PARAM_INVALID);
    std::string modeStr(mode);
    OP_CHECK(modeStr == "MIN_COMBINED" || modeStr == "MIN_FIRST" || modeStr == "SCALED",
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "mode must be \"MIN_COMBINED\", \"MIN_FIRST\", or \"SCALED\", got \"%s\"", mode),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnDequantizeGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* minRange,
    const aclTensor* maxRange,
    char* mode,
    aclTensor* y,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnDequantize, DFX_IN(x, minRange, maxRange), DFX_OUT(y));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, minRange, maxRange, mode, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto minContiguous = l0op::Contiguous(minRange, uniqueExecutor.get());
    CHECK_RET(minContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto maxContiguous = l0op::Contiguous(maxRange, uniqueExecutor.get());
    CHECK_RET(maxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* opResult = l0op::Dequantize(xContiguous, minContiguous, maxContiguous,
                                                   mode, uniqueExecutor.get());
    CHECK_RET(opResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(opResult, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

extern "C" aclnnStatus aclnnDequantize(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnDequantize);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
