/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_foreach_sub_scalar_inplace.h"
#include "foreach_sub_scalar_inplace.h"
#include "../../foreach_utils/op_host/foreach_contiguous_helper.h"
#include "aclnn_kernels/contiguous.h"
#include "op_api/op_api_def_nn.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_util.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include "../../foreach_utils/op_host/foreach_null_check_helper.h"
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr uint64_t MAX_TENSOR_COUNT = 256;

static const std::initializer_list<DataType> TENSOR_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                          DataType::DT_BF16, DataType::DT_INT32};

static inline bool IsScalarDtypeValid(DataType xDtype, DataType scalarDtype)
{
    switch (xDtype) {
        case DataType::DT_FLOAT:
            return scalarDtype == DataType::DT_FLOAT;
        case DataType::DT_FLOAT16:
            return scalarDtype == DataType::DT_FLOAT16 || scalarDtype == DataType::DT_FLOAT;
        case DataType::DT_INT32:
            return scalarDtype == DataType::DT_INT32;
        case DataType::DT_BF16:
            return scalarDtype == DataType::DT_FLOAT;
        default:
            return false;
    }
}

static inline aclnnStatus CheckParams(const aclTensorList* x, const aclTensor* scalar)
{
    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(scalar, return ACLNN_ERR_PARAM_NULLPTR);

    if (x->Size() > MAX_TENSOR_COUNT) {
        const std::string reason = ("The tensorlist x must contain at most 256 tensors, but got " +
                                    std::to_string(x->Size()) + ".");
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0038",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_size", "reason"}),
                                  (std::vector<const char*>{"x", "aclnnForeachSubScalarInplace",
                                                            (std::to_string(x->Size())).c_str(), reason.c_str()}));
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (x->Size() == 0) {
        return ACLNN_SUCCESS;
    }

    CHECK_RET(CheckTensorListNotNull(x, "x"), ACLNN_ERR_PARAM_INVALID);

    const auto xDtype = (*x)[0]->GetDataType();
    OP_CHECK_DTYPE_NOT_SUPPORT((*x)[0], TENSOR_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);

    for (uint64_t i = 0; i < x->Size(); ++i) {
        OP_CHECK_DTYPE_NOT_MATCH((*x)[i], xDtype, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_MAX_DIM((*x)[i], MAX_SUPPORT_DIMS_NUMS, return ACLNN_ERR_PARAM_INVALID);
        if (IsPrivateFormat((*x)[i]->GetStorageFormat())) {
            const std::string reason = "Private formats are not supported for x.";
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
            REPORT_PREDEFINED_ERR_MSG(
                "EZ0035", (std::vector<const char*>{"param_name", "op_name", "incorrect_format", "reason"}),
                (std::vector<const char*>{"x", "aclnnForeachSubScalarInplace",
                                          (std::to_string(static_cast<int>((*x)[i]->GetStorageFormat()))).c_str(),
                                          reason.c_str()}));
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    if (!IsScalarDtypeValid(xDtype, scalar->GetDataType())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The dtype of scalar %s is not supported for x dtype %s.",
                op::ToString(scalar->GetDataType()).GetString(), op::ToString(xDtype).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    OP_CHECK_MAX_DIM(scalar, MAX_SUPPORT_DIMS_NUMS, return ACLNN_ERR_PARAM_INVALID);

    if (scalar->GetViewShape().GetShapeSize() != 1) {
        const std::string reason = ("The scalar must contain exactly one element, but got " +
                                    std::to_string(scalar->GetViewShape().GetShapeSize()) + ".");
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG(
            "EZ0038", (std::vector<const char*>{"param_name", "op_name", "incorrect_size", "reason"}),
            (std::vector<const char*>{"scalar", "aclnnForeachSubScalarInplace",
                                      (std::to_string(scalar->GetViewShape().GetShapeSize())).c_str(),
                                      reason.c_str()}));
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus ExecForeachSubScalarInplaceGetWorkspaceSize(const aclTensorList* x, const aclTensor* scalar,
                                                               uint64_t* workspaceSize, aclOpExecutor** executor)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, scalar);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->Size() == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto contiguousTensors = ForeachMakeContiguousTensorList(x, uniqueExecutor.get());
    CHECK_RET(contiguousTensors != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // The kernel reads the scalar by a single flat offset; a view backed by a larger storage (for example a
    // sliced one-element tensor) must be materialized, otherwise tiling rejects it or the wrong value is read.
    auto contiguousScalar = ForeachMakeContiguousTensor(scalar, uniqueExecutor.get());
    CHECK_RET(contiguousScalar != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto result = l0op::ForeachSubScalarInplace(contiguousTensors, contiguousScalar, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    CHECK_RET(ForeachViewCopyToOutputTensorList(contiguousTensors, x, uniqueExecutor.get()), ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnForeachSubScalarInplaceGetWorkspaceSize(aclTensorList* xRef, const aclTensor* scalar,
                                                         uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnForeachSubScalarInplace, DFX_IN(xRef, scalar), DFX_OUT(xRef));
    return ExecForeachSubScalarInplaceGetWorkspaceSize(xRef, scalar, workspaceSize, executor);
}

aclnnStatus aclnnForeachSubScalarInplace(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnForeachSubScalarInplace);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
