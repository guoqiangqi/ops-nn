/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "op_common/op_host/util/op_const_def.h"
#include "aclnn_foreach_sub_scalar_inplace.h"
#include <initializer_list>
#include "foreach_sub_scalar_inplace_l0op.h"
#include "foreach_contiguous_helper.h"
#include "foreach_null_check_helper.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def_nn.h"
#include "op_api/aclnn_util.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "opdev/tensor_view_utils.h"
#include <algorithm>
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace op;

static constexpr uint64_t MAX_TENSOR_COUNT = 256;
static const std::initializer_list<DataType> TENSOR_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                          DataType::DT_INT32, DataType::DT_BF16};
static const std::initializer_list<DataType> EMPTY_LIST = {};

// scalar 的 dtype 须与 xRef 的 dtype 按 def 的组合一致：
// FLOAT16 -> {FLOAT16, FLOAT}，FLOAT -> {FLOAT}，INT32 -> {INT32}，BFLOAT16 -> {FLOAT}
static const std::initializer_list<DataType> SCALAR_FLOAT16_SUPPORT_LIST = {DataType::DT_FLOAT16, DataType::DT_FLOAT};
static const std::initializer_list<DataType> SCALAR_FLOAT_SUPPORT_LIST = {DataType::DT_FLOAT};
static const std::initializer_list<DataType> SCALAR_INT_SUPPORT_LIST = {DataType::DT_INT32};

static std::string DtypesToString(const std::initializer_list<DataType>& dtypes)
{
    std::string result;
    for (const auto& dtype : dtypes) {
        if (!result.empty()) {
            result += ", ";
        }
        result += op::ToString(dtype).GetString();
    }
    return result;
}

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    // 该算子仅交付 ascend950/ascend350（regbase）平台，与 op_host def 的 AICore config 保持一致
    auto subScalarInplaceArch = GetCurrentPlatformInfo().GetCurNpuArch();
    switch (subScalarInplaceArch) {
        case Ops::Base::DAV_3510: // Ascend950 / Ascend350
            return TENSOR_DTYPE_SUPPORT_LIST;
        default:
            return EMPTY_LIST;
    }
}

static inline aclnnStatus CheckScalarDtype(const aclTensor* scalar, DataType selfDtype)
{
    const std::initializer_list<DataType>* scalarSupportList = nullptr;
    if (selfDtype == DataType::DT_FLOAT16) {
        scalarSupportList = &SCALAR_FLOAT16_SUPPORT_LIST;
    } else if (selfDtype == DataType::DT_FLOAT || selfDtype == DataType::DT_BF16) {
        scalarSupportList = &SCALAR_FLOAT_SUPPORT_LIST;
    } else {
        scalarSupportList = &SCALAR_INT_SUPPORT_LIST;
    }
    auto scalarDtype = scalar->GetDataType();
    if (std::find(scalarSupportList->begin(), scalarSupportList->end(), scalarDtype) == scalarSupportList->end()) {
        const std::string expected = DtypesToString(*scalarSupportList);
        const std::string reason = ("The dtype of scalar must be one of [" + expected + "], but got " +
                                    op::ToString(scalarDtype).GetString() + ".");
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG(
            "EZ0019", (std::vector<const char*>{"param_name", "op_name", "incorrect_dtype", "correct_dtype"}),
            (std::vector<const char*>{"scalar", "aclnnForeachSubScalarInplace", op::ToString(scalarDtype).GetString(),
                                      expected.c_str()}));
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParams(const aclTensorList* xRef, const aclTensor* scalar)
{
    OP_CHECK_NULL(xRef, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(scalar, return ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckTensorListNotNull(xRef, "xRef"), ACLNN_ERR_PARAM_INVALID);

    const auto& dtypeSupportList = GetDtypeSupportList();
    if (dtypeSupportList.size() == 0) {
        const std::string reason = (("support for " +
                                     std::string(op::ToString(GetCurrentPlatformInfo().GetSocVersion()).GetString()) +
                                     " is not implemented"));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ3002", (std::vector<const char*>{"optype", "opskernel", "reason"}),
                                  (std::vector<const char*>{"ForeachSubScalarInplace", "AiCore", reason.c_str()}));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (xRef->Size() > MAX_TENSOR_COUNT) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "The tensor list xRef must contain at most 256 tensors.");
        return ACLNN_ERR_INNER_TILING_ERROR;
    }
    if (xRef->Size() == 0) {
        return ACLNN_SUCCESS;
    }

    // scalar 元素个数必须为 1，且维度不超过 8 维
    const auto scalarDim = scalar->GetViewShape().GetDimNum();
    if (scalarDim > MAX_SUPPORT_DIMS_NUMS) {
        const std::string reason = ("The rank of scalar must not exceed " + std::to_string(MAX_SUPPORT_DIMS_NUMS) +
                                    ".");
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_TILING_ERROR, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0012",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_dim", "reason"}),
                                  (std::vector<const char*>{"scalar", "aclnnForeachSubScalarInplace",
                                                            (std::to_string(scalarDim)).c_str(), reason.c_str()}));
        return ACLNN_ERR_INNER_TILING_ERROR;
    }
    const int64_t scalarSize = scalar->GetViewShape().GetShapeSize();
    if (scalarSize != 1) {
        const std::string reason = ("The element count of scalar must be 1, but got " + std::to_string(scalarSize) +
                                    ".");
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_TILING_ERROR, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0014",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_size", "correct_size"}),
                                  (std::vector<const char*>{"scalar", "aclnnForeachSubScalarInplace",
                                                            (std::to_string(scalarSize)).c_str(), "1"}));
        return ACLNN_ERR_INNER_TILING_ERROR;
    }
    if (IsPrivateFormat(scalar->GetStorageFormat())) {
        const std::string reason = "Private formats are not supported for scalar.";
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG(
            "EZ0035", (std::vector<const char*>{"param_name", "op_name", "incorrect_format", "reason"}),
            (std::vector<const char*>{"scalar", "aclnnForeachSubScalarInplace",
                                      (std::to_string(static_cast<int>(scalar->GetStorageFormat()))).c_str(),
                                      reason.c_str()}));
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto subScalarInplaceDtype = (*xRef)[0]->GetDataType();
    if (std::find(dtypeSupportList.begin(), dtypeSupportList.end(), subScalarInplaceDtype) == dtypeSupportList.end()) {
        const std::string expected = DtypesToString(dtypeSupportList);
        const std::string reason = ("The dtype of xRef must be one of [" + expected + "], but got " +
                                    op::ToString(subScalarInplaceDtype).GetString() + ".");
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG(
            "EZ0019", (std::vector<const char*>{"param_name", "op_name", "incorrect_dtype", "correct_dtype"}),
            (std::vector<const char*>{"xRef", "aclnnForeachSubScalarInplace",
                                      op::ToString(subScalarInplaceDtype).GetString(), expected.c_str()}));
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto scalarRet = CheckScalarDtype(scalar, subScalarInplaceDtype);
    CHECK_RET(scalarRet == ACLNN_SUCCESS, scalarRet);
    for (uint64_t i = 0; i < xRef->Size(); i++) {
        auto tensor = (*xRef)[i];
        auto tensorDtype = tensor->GetDataType();
        if (std::find(dtypeSupportList.begin(), dtypeSupportList.end(), tensorDtype) == dtypeSupportList.end()) {
            const std::string expected = DtypesToString(dtypeSupportList);
            const std::string reason = ("The dtype of xRef[" + std::to_string(i) + "] must be one of [" + expected +
                                        "], but got " + op::ToString(tensorDtype).GetString() + ".");
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
            REPORT_PREDEFINED_ERR_MSG(
                "EZ0019", (std::vector<const char*>{"param_name", "op_name", "incorrect_dtype", "correct_dtype"}),
                (std::vector<const char*>{"xRef", "aclnnForeachSubScalarInplace", op::ToString(tensorDtype).GetString(),
                                          expected.c_str()}));
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (tensorDtype != subScalarInplaceDtype) {
            const std::string reason = ("The dtypes of all tensors in xRef must be the same, but xRef[" +
                                        std::to_string(i) + "] is inconsistent with xRef[0].");
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_TILING_ERROR, "%s", reason.c_str());
            REPORT_PREDEFINED_ERR_MSG(
                "EZ0021", (std::vector<const char*>{"param_names", "op_name", "incorrect_dtypes", "reason"}),
                (std::vector<const char*>{"xRef", "aclnnForeachSubScalarInplace", op::ToString(tensorDtype).GetString(),
                                          reason.c_str()}));
            return ACLNN_ERR_INNER_TILING_ERROR;
        }
        const auto tensorDim = tensor->GetViewShape().GetDimNum();
        if (tensorDim > MAX_SUPPORT_DIMS_NUMS) {
            const std::string reason = ("The rank of xRef[" + std::to_string(i) + "] must not exceed " +
                                        std::to_string(MAX_SUPPORT_DIMS_NUMS) + ".");
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_TILING_ERROR, "%s", reason.c_str());
            REPORT_PREDEFINED_ERR_MSG("EZ0012",
                                      (std::vector<const char*>{"param_name", "op_name", "incorrect_dim", "reason"}),
                                      (std::vector<const char*>{"xRef", "aclnnForeachSubScalarInplace",
                                                                (std::to_string(tensorDim)).c_str(), reason.c_str()}));
            return ACLNN_ERR_INNER_TILING_ERROR;
        }
        if (IsPrivateFormat(tensor->GetStorageFormat())) {
            const std::string reason = "Private formats are not supported for xRef.";
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
            REPORT_PREDEFINED_ERR_MSG(
                "EZ0035", (std::vector<const char*>{"param_name", "op_name", "incorrect_format", "reason"}),
                (std::vector<const char*>{"xRef", "aclnnForeachSubScalarInplace",
                                          (std::to_string(static_cast<int>(tensor->GetStorageFormat()))).c_str(),
                                          reason.c_str()}));
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static bool AllViewsEmpty(const aclTensorList* xRef)
{
    for (uint64_t i = 0; i < xRef->Size(); i++) {
        if ((*xRef)[i]->GetViewShape().GetShapeSize() != 0) {
            return false;
        }
    }
    return true;
}

static aclnnStatus ExecForeachSubScalarInplaceGetWorkspaceSize(const aclTensorList* xRef, const aclTensor* scalar,
                                                               uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (workspaceSize == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "workspaceSize is nullptr");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "executor is nullptr");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = CheckParams(xRef, scalar);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (AllViewsEmpty(xRef)) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 就地参数如果非连续，需要转连续；kernel 在连续 buffer 上就地计算
    auto contiguousTensors = ForeachMakeContiguousTensorList(xRef, uniqueExecutor.get());
    CHECK_RET(contiguousTensors != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // scalar 可能为带 offset/stride 的视图，先转连续（连续且非视图时直接透传）
    auto contiguousScalar = ForeachMakeContiguousTensor(scalar, uniqueExecutor.get());
    CHECK_RET(contiguousScalar != nullptr, ACLNN_ERR_INNER_NULLPTR);
    ret = l0op::ForeachSubScalarInplace(contiguousTensors, contiguousScalar, contiguousTensors, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 将连续 buffer 的计算结果回写到原始（可能非连续的）就地参数
    CHECK_RET(ForeachViewCopyToOutputTensorList(contiguousTensors, xRef, uniqueExecutor.get()),
              ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnForeachSubScalarInplaceGetWorkspaceSize(const aclTensorList* xRef, const aclTensor* scalar,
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
