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
#include "aclnn_foreach_addcdiv_list.h"
#include "foreach_addcdiv_list.h"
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
#include <algorithm>
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr uint64_t MAX_TENSOR_COUNT = 256;

static const std::initializer_list<DataType> TENSOR_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                          DataType::DT_BF16};

// kirin 平台不支持 BFLOAT16，与 op_host def 中 kirin config 的 dtype 列表保持一致
static const std::initializer_list<DataType> KIRIN_TENSOR_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT,
                                                                                DataType::DT_FLOAT16};

static const std::initializer_list<DataType> EMPTY_LIST = {};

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

static std::string ShapeToString(const aclTensor* tensor)
{
    std::string result = "(";
    const auto& shape = tensor->GetViewShape();
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += std::to_string(shape.GetDim(i));
    }
    result += ")";
    return result;
}

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    auto addcdivListArch = GetCurrentPlatformInfo().GetCurNpuArch();
    switch (addcdivListArch) {
        case Ops::Base::DAV_2201: // Ascend910B / Ascend910_93
        case Ops::Base::DAV_3510: // Ascend950 / Ascend350
            return TENSOR_DTYPE_SUPPORT_LIST;
        case Ops::Base::DAV_3003: // KirinX90
        case Ops::Base::DAV_3113: // Kirin9030
            return KIRIN_TENSOR_DTYPE_SUPPORT_LIST;
        default:
            return EMPTY_LIST;
    }
}

static inline aclnnStatus CheckFormat(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                      const aclTensorList* out)
{
    for (uint64_t i = 0; i < x1->Size(); i++) {
        const aclTensor* addcdivListTensors[] = {(*out)[i], (*x1)[i], (*x2)[i], (*x3)[i]};
        const char* addcdivListNames[] = {"out", "x1", "x2", "x3"};
        for (size_t j = 0; j < sizeof(addcdivListTensors) / sizeof(addcdivListTensors[0]); j++) {
            if (IsPrivateFormat(addcdivListTensors[j]->GetStorageFormat())) {
                const std::string reason = "Format only support ND, NCHW, NHWC, HWCN, NDHWC, NCDHW.";
                OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ0035", (std::vector<const char*>{"param_name", "op_name", "incorrect_format", "reason"}),
                    (std::vector<const char*>{
                        addcdivListNames[j], "aclnnForeachAddcdivList",
                        (std::to_string(static_cast<int>(addcdivListTensors[j]->GetStorageFormat()))).c_str(),
                        reason.c_str()}));
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckDtypeValid(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                          const aclTensor* scalars, const aclTensorList* out)
{
    const auto& dtypeSupportList = GetDtypeSupportList();
    if (dtypeSupportList.size() == 0) {
        const std::string reason = (("support for " +
                                     std::string(op::ToString(GetCurrentPlatformInfo().GetSocVersion()).GetString()) +
                                     " is not implemented"));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ3002", (std::vector<const char*>{"optype", "opskernel", "reason"}),
                                  (std::vector<const char*>{"ForeachAddcdivList", "AiCore", reason.c_str()}));
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto addcdivListDtype = (*x1)[0]->GetDataType();
    if (std::find(dtypeSupportList.begin(), dtypeSupportList.end(), addcdivListDtype) == dtypeSupportList.end()) {
        const std::string expected = DtypesToString(dtypeSupportList);
        const std::string reason = ("The dtype of x1 must be one of [" + expected + "], but got " +
                                    op::ToString(addcdivListDtype).GetString() + ".");
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG(
            "EZ0019", (std::vector<const char*>{"param_name", "op_name", "incorrect_dtype", "correct_dtype"}),
            (std::vector<const char*>{"x1", "aclnnForeachAddcdivList", op::ToString(addcdivListDtype).GetString(),
                                      expected.c_str()}));
        return ACLNN_ERR_PARAM_INVALID;
    }

    // scalars 的数据类型与 x1 一致（kernel 中 ScalarT 与 T 相同）
    auto addcdivListScalarDtype = scalars->GetDataType();
    if (addcdivListScalarDtype != addcdivListDtype) {
        const std::string reason = "The dtype of scalars must be the same as that of x1.";
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG(
            "EZ0021", (std::vector<const char*>{"param_names", "op_name", "incorrect_dtypes", "reason"}),
            (std::vector<const char*>{"scalars, x1", "aclnnForeachAddcdivList",
                                      op::ToString(addcdivListScalarDtype).GetString(), reason.c_str()}));
        return ACLNN_ERR_PARAM_INVALID;
    }

    const aclTensorList* addcdivListInputs[] = {x1, x2, x3, out};
    const char* addcdivListInputNames[] = {"x1", "x2", "x3", "out"};
    for (size_t listIdx = 0; listIdx < sizeof(addcdivListInputs) / sizeof(addcdivListInputs[0]); listIdx++) {
        for (uint64_t i = 0; i < addcdivListInputs[listIdx]->Size(); i++) {
            auto tensorDtype = (*addcdivListInputs[listIdx])[i]->GetDataType();
            if (tensorDtype != addcdivListDtype) {
                const std::string reason = ("The dtypes of all tensors in " +
                                            std::string(addcdivListInputNames[listIdx]) +
                                            " must be the same as that of x1.");
                OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ0021", (std::vector<const char*>{"param_names", "op_name", "incorrect_dtypes", "reason"}),
                    (std::vector<const char*>{addcdivListInputNames[listIdx], "aclnnForeachAddcdivList",
                                              op::ToString(tensorDtype).GetString(), reason.c_str()}));
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckShape(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                     const aclTensor* scalars, const aclTensorList* out)
{
    // scalars 的元素个数与 x1 中 Tensor 的个数相等，且维度不超过 8 维
    const auto scalarsDim = scalars->GetViewShape().GetDimNum();
    if (scalarsDim > MAX_SUPPORT_DIMS_NUMS) {
        const std::string reason = ("The rank of scalars must not exceed " + std::to_string(MAX_SUPPORT_DIMS_NUMS) +
                                    ".");
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_TILING_ERROR, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0012",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_dim", "reason"}),
                                  (std::vector<const char*>{"scalars", "aclnnForeachAddcdivList",
                                                            (std::to_string(scalarsDim)).c_str(), reason.c_str()}));
        return ACLNN_ERR_INNER_TILING_ERROR;
    }
    const int64_t scalarsSize = scalars->GetViewShape().GetShapeSize();
    if (static_cast<uint64_t>(scalarsSize) != x1->Size()) {
        const std::string reason = ("The element count of scalars must be equal to the size of x1; scalars=" +
                                    std::to_string(scalarsSize) + ", x1=" + std::to_string(x1->Size()) + ".");
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_TILING_ERROR, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0038",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_size", "reason"}),
                                  (std::vector<const char*>{"scalars", "aclnnForeachAddcdivList",
                                                            (std::to_string(scalarsSize)).c_str(), reason.c_str()}));
        return ACLNN_ERR_INNER_TILING_ERROR;
    }

    const aclTensorList* addcdivListInputs[] = {x1, x2, x3, out};
    const char* addcdivListInputNames[] = {"x1", "x2", "x3", "out"};
    for (uint64_t i = 0; i < x1->Size(); i++) {
        for (size_t listIdx = 0; listIdx < sizeof(addcdivListInputs) / sizeof(addcdivListInputs[0]); listIdx++) {
            auto tensor = (*addcdivListInputs[listIdx])[i];
            const auto tensorDim = tensor->GetViewShape().GetDimNum();
            if (tensorDim > MAX_SUPPORT_DIMS_NUMS) {
                const std::string reason = ("The rank of " + std::string(addcdivListInputNames[listIdx]) + "[" +
                                            std::to_string(i) + "] must not exceed " +
                                            std::to_string(MAX_SUPPORT_DIMS_NUMS) + ".");
                OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_TILING_ERROR, "%s", reason.c_str());
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ0012", (std::vector<const char*>{"param_name", "op_name", "incorrect_dim", "reason"}),
                    (std::vector<const char*>{addcdivListInputNames[listIdx], "aclnnForeachAddcdivList",
                                              (std::to_string(tensorDim)).c_str(), reason.c_str()}));
                return ACLNN_ERR_INNER_TILING_ERROR;
            }
        }
    }

    // x1、x2、x3、out 对应位置的 Tensor shape 必须一致
    for (uint64_t i = 0; i < x1->Size(); i++) {
        for (size_t listIdx = 1; listIdx < sizeof(addcdivListInputs) / sizeof(addcdivListInputs[0]); listIdx++) {
            auto tensor = (*addcdivListInputs[listIdx])[i];
            if ((*x1)[i]->GetViewShape() != tensor->GetViewShape()) {
                const std::string incorrect = ("x1[" + std::to_string(i) + "]=" + ShapeToString((*x1)[i]) + ", " +
                                               std::string(addcdivListInputNames[listIdx]) + "[" + std::to_string(i) +
                                               "]=" + ShapeToString(tensor));
                const std::string reason = ("The shape of " + std::string(addcdivListInputNames[listIdx]) + "[" +
                                            std::to_string(i) + "] must be the same as that of x1[" +
                                            std::to_string(i) + "].");
                OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_TILING_ERROR, "%s", reason.c_str());
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ0010", (std::vector<const char*>{"param_names", "op_name", "incorrect_shapes", "reason"}),
                    (std::vector<const char*>{("x1, " + std::string(addcdivListInputNames[listIdx])).c_str(),
                                              "aclnnForeachAddcdivList", incorrect.c_str(), reason.c_str()}));
                return ACLNN_ERR_INNER_TILING_ERROR;
            }
        }
    }
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckParams(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                      const aclTensor* scalars, const aclTensorList* out)
{
    // 1. 检查参数是否为空指针
    OP_CHECK_NULL(x1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x2, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x3, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(scalars, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    // 2. 张量列表 x1、x2、x3、out 包含的 Tensor 个数必须相等
    if (x1->Size() != x2->Size() || x1->Size() != x3->Size() || x1->Size() != out->Size()) {
        const bool x2Mismatch = x1->Size() != x2->Size();
        const bool x3Mismatch = x1->Size() != x3->Size();
        const char* paramName = x2Mismatch ? "x2" : (x3Mismatch ? "x3" : "out");
        const uint64_t actualSize = x2Mismatch ? x2->Size() : (x3Mismatch ? x3->Size() : out->Size());
        const std::string reason = ("Tensor lists must have the same number of tensors; x1=" +
                                    std::to_string(x1->Size()) + ", x2=" + std::to_string(x2->Size()) + ", x3=" +
                                    std::to_string(x3->Size()) + ", out=" + std::to_string(out->Size()) + ".");
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0038",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_size", "reason"}),
                                  (std::vector<const char*>{paramName, "aclnnForeachAddcdivList",
                                                            (std::to_string(actualSize)).c_str(), reason.c_str()}));
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Check every entry in tensor lists is not null, to avoid null pointer
    // dereference in CheckDtypeValid/CheckShape/CheckFormat.
    CHECK_RET(CheckTensorListNotNull(x1, "x1"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(x2, "x2"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(x3, "x3"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(out, "out"), ACLNN_ERR_PARAM_INVALID);

    // 3. 单个 Tensor 列表中 Tensor 的数量不超过 256 个
    if (x1->Size() > MAX_TENSOR_COUNT) {
        OP_LOGE(ACLNN_ERR_INNER_TILING_ERROR, "The tensor list must contain at most 256 tensors.");
        return ACLNN_ERR_INNER_TILING_ERROR;
    }

    // 空 TensorList 无需后续校验
    if (x1->Size() == 0) {
        return ACLNN_SUCCESS;
    }

    // 4. 检查输入的数据类型是否在API支持的数据类型范围之内
    auto ret = CheckDtypeValid(x1, x2, x3, scalars, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 5. 检查shape是否满足约束
    ret = CheckShape(x1, x2, x3, scalars, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // 6. 检查Format是否满足约束
    ret = CheckFormat(x1, x2, x3, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    return ACLNN_SUCCESS;
}

static aclnnStatus ExecForeachAddcdivListGetWorkspaceSize(const aclTensorList* x1, const aclTensorList* x2,
                                                          const aclTensorList* x3, const aclTensor* scalars,
                                                          const aclTensorList* out, uint64_t* workspaceSize,
                                                          aclOpExecutor** executor)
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

    auto ret = CheckParams(x1, x2, x3, scalars, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x1->Size() == 0 || x2->Size() == 0 || x3->Size() == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 输入如果非连续，需要转连续（空tensor直接用，保持索引一致）
    auto contiguousTensorsX1 = ForeachMakeContiguousTensorList(x1, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto contiguousTensorsX2 = ForeachMakeContiguousTensorList(x2, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto contiguousTensorsX3 = ForeachMakeContiguousTensorList(x3, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX3 != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 输出如果非连续，需要转连续作为kernel输出buffer；连续/空则直接使用
    auto contiguousOut = ForeachMakeContiguousTensorList(out, uniqueExecutor.get());
    CHECK_RET(contiguousOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // scalars按张量下标平坦读取，stride≠1或共享storage的view会取错标量；
    // 与x1/x2/x3/out一致做Contiguous规整，连续且非视图时直接透传。
    auto contiguousScalars = ForeachMakeContiguousTensor(scalars, uniqueExecutor.get());
    CHECK_RET(contiguousScalars != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 调用l0算子ForeachAddcdivList进行计算，输出到连续buffer
    auto result = l0op::ForeachAddcdivList(contiguousTensorsX1, contiguousTensorsX2, contiguousTensorsX3,
                                           contiguousScalars, contiguousOut, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将连续计算结果拷贝到输出out上，out可能是非连续的tensor（空/连续跳过）
    CHECK_RET(ForeachViewCopyToOutputTensorList(contiguousOut, out, uniqueExecutor.get()), ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnForeachAddcdivListGetWorkspaceSize(const aclTensorList* x1, const aclTensorList* x2,
                                                    const aclTensorList* x3, const aclTensor* scalars,
                                                    aclTensorList* out, uint64_t* workspaceSize,
                                                    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnForeachAddcdivList, DFX_IN(x1, x2, x3, scalars), DFX_OUT(out));
    return ExecForeachAddcdivListGetWorkspaceSize(x1, x2, x3, scalars, out, workspaceSize, executor);
}

aclnnStatus aclnnForeachAddcdivList(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnForeachAddcdivList);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
