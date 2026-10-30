/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_grouped_quant_max_v2.h"
#include "grouped_quant_max_v2.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/op_log.h"
#include "log/log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include <string>
#include <cstring>
#include <cmath>

using namespace op;

constexpr int64_t ACLNN_MIN_SHAPE_RANK = 2;
constexpr int64_t ACLNN_MAX_SHAPE_RANK = 8;
constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;

static constexpr const char* kOpName = "aclnnGroupedQuantMaxV2";

// dstType 枚举值：34=HIFLOAT8, 35=FLOAT8_E5M2, 36=FLOAT8_E4M3FN
constexpr int64_t DST_TYPE_HIFLOAT8 = 34;
constexpr int64_t DST_TYPE_FLOAT8_E5M2 = 35;
constexpr int64_t DST_TYPE_FLOAT8_E4M3FN = 36;

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                              DataType::DT_BF16};

static op::DataType GetOutputDtype(int64_t dstType)
{
    switch (dstType) {
        case DST_TYPE_HIFLOAT8:
            return DataType::DT_HIFLOAT8;
        case DST_TYPE_FLOAT8_E5M2:
            return DataType::DT_FLOAT8_E5M2;
        case DST_TYPE_FLOAT8_E4M3FN:
            return DataType::DT_FLOAT8_E4M3FN;
        default:
            return DataType::DT_UNDEFINED;
    }
}

static bool IsShapeEquals(const aclTensor* tensor1, const aclTensor* tensor2)
{
    auto shape1 = tensor1->GetViewShape();
    auto shape2 = tensor2->GetViewShape();
    if (shape1.GetDimNum() != shape2.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < shape1.GetDimNum(); i++) {
        if (shape1.GetDim(i) != shape2.GetDim(i)) {
            return false;
        }
    }
    return true;
}

// 1. 空指针检查
static aclnnStatus CheckNullParams(const aclTensor* x, const aclTensor* y, const aclTensor* amaxOut,
                                   const char* roundMode)
{
    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(y, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(amaxOut, return ACLNN_ERR_PARAM_NULLPTR); // amax 为必选输出
    return ACLNN_SUCCESS;
}

// 2. 输入参数检查（x、scale和groupList）
static aclnnStatus CheckInputParams(const aclTensor* x, const aclTensor* scale, const aclTensor* groupList)
{
    // x 数据类型检查
    if (!CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(kOpName, "x", op::ToString(x->GetDataType()).GetString(),
                                              "The dtype of x must be within the range FLOAT/FLOAT16/BFLOAT16");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // x shape 检查：[2, 8]
    auto xShape = x->GetViewShape();
    if (xShape.GetDimNum() < ACLNN_MIN_SHAPE_RANK || xShape.GetDimNum() > ACLNN_MAX_SHAPE_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(kOpName, "x", std::to_string(xShape.GetDimNum()).c_str(),
                                                 "The shape dim of x must be in range [2D, 8D]");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // scale 数据类型检查：必须为 FLOAT
    if (scale != nullptr && scale->GetDataType() != DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(kOpName, "scale", op::ToString(scale->GetDataType()).GetString(), "FLOAT");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // scale shape 检查：必须为 [num_groups]；不支持空 Tensor；rank 与空 Tensor
    // 分开上报，避免 rank 错误被误报为 empty（ERR-2）
    if (scale != nullptr && scale->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(kOpName, "scale", std::to_string(scale->GetViewShape().GetDimNum()).c_str(),
                                                 "scale must be rank one [num_groups]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (scale != nullptr && scale->IsEmpty()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "scale", "empty", "scale does not support empty tensor");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // groupList 数据类型检查：必须为 INT64
    if (groupList != nullptr && groupList->GetDataType() != DataType::DT_INT64) {
        OP_LOGE_FOR_INVALID_DTYPE(kOpName, "groupList", op::ToString(groupList->GetDataType()).GetString(), "INT64");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // groupList shape 检查：必须为 [num_groups]；不支持空 Tensor；rank 与空 Tensor
    // 分开上报（ERR-2）
    if (groupList != nullptr && groupList->GetViewShape().GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            kOpName, "groupList", std::to_string(groupList->GetViewShape().GetDimNum()).c_str(),
            "groupList must be rank one [num_groups]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (groupList != nullptr && groupList->IsEmpty()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "groupList", "empty", "groupList does not support empty tensor");
        return ACLNN_ERR_PARAM_INVALID;
    }

    const auto groups = groupList == nullptr ? 1 : groupList->GetViewShape().GetDim(0);
    if (groups < 1 || groups > 384 ||
        (scale != nullptr && scale->GetViewShape().GetDim(0) != groups)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            kOpName, "groups", std::to_string(groups).c_str(),
            "group count must be in [1, 384] and scale length must equal groups");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

// 3. dstType 检查
static aclnnStatus CheckDstType(int64_t dstType)
{
    if (dstType != DST_TYPE_HIFLOAT8 && dstType != DST_TYPE_FLOAT8_E5M2 && dstType != DST_TYPE_FLOAT8_E4M3FN) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "dstType", std::to_string(dstType).c_str(),
                                              "dstType must be 34(HIFLOAT8)/35(FLOAT8_E5M2)/36(FLOAT8_E4M3FN)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

// 4. roundMode 检查
// - FLOAT8_E5M2 (35) 或 FLOAT8_E4M3FN (36): 只支持 "rint"
// - HIFLOAT8 (34): 支持 "round" 或 "hybrid"
static aclnnStatus CheckRoundMode(int64_t dstType, const char* roundMode)
{
    // roundMode 不能为 nullptr
    if (roundMode == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "roundMode", "nullptr", "roundMode cannot be nullptr");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    // roundMode 不能为空字符串
    if (strlen(roundMode) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "roundMode", "<empty>", "roundMode cannot be empty string");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 根据 dstType 校验 roundMode
    if (dstType == DST_TYPE_FLOAT8_E5M2 || dstType == DST_TYPE_FLOAT8_E4M3FN) {
        // FLOAT8_E5M2 和 FLOAT8_E4M3FN 只支持 "rint"
        if (strcmp(roundMode, "rint") != 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                kOpName, "roundMode", roundMode,
                "roundMode must be 'rint' for dstType FLOAT8_E5M2(35) or FLOAT8_E4M3FN(36)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (dstType == DST_TYPE_HIFLOAT8) {
        // HIFLOAT8 只支持 "round" 或 "hybrid"
        if (strcmp(roundMode, "round") != 0 && strcmp(roundMode, "hybrid") != 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "roundMode", roundMode,
                                                  "roundMode must be 'round' or 'hybrid' for dstType HIFLOAT8(34)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    return ACLNN_SUCCESS;
}

// 5. 输出参数检查（y、amax 和 yScaleOutOptional）
// amax 为必选输出，shape 恒为 [num_groups]；yScaleOutOptional 仅动态量化输出
static aclnnStatus CheckOutputParams(const aclTensor* x, const aclTensor* groupList, bool isDynamic, int64_t dstType,
                                     const aclTensor* y, const aclTensor* amaxOut,
                                     const aclTensor* yScaleOutOptional)
{
    // y 数据类型检查：必须与 dstType 对应
    auto expectedYDtype = GetOutputDtype(dstType);
    if (y->GetDataType() != expectedYDtype) {
        OP_LOGE_FOR_INVALID_DTYPE(kOpName, "y", op::ToString(y->GetDataType()).GetString(),
                                  op::ToString(expectedYDtype).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }

    // y shape 检查：必须与 x 一致
    if (!IsShapeEquals(y, x)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y shape [%s] must be equal to x shape [%s].",
                op::ToString(y->GetViewShape()).GetString(), op::ToString(x->GetViewShape()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }

    const auto groups = groupList == nullptr ? 1 : groupList->GetViewShape().GetDim(0);
    if (yScaleOutOptional == nullptr) {
        // 静态量化不输出 yScale（传 nullptr）；动态量化必须输出
        if (isDynamic) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "yScale", "nullptr",
                                                  "dynamic quantization must output yScale");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else {
        if (!isDynamic || yScaleOutOptional->GetDataType() != DataType::DT_FLOAT ||
            yScaleOutOptional->GetViewShape().GetDimNum() != 1 ||
            yScaleOutOptional->GetViewShape().GetDim(0) != groups) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "yScale",
                                                  op::ToString(yScaleOutOptional->GetViewShape()).GetString(),
                                                  "yScale must be FLOAT [num_groups] and only output in dynamic mode");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    // amax 数据类型检查：必须与 x 一致
    if (amaxOut->GetDataType() != x->GetDataType()) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(kOpName, "amax", op::ToString(amaxOut->GetDataType()).GetString(),
                                              "The dtype of amax must be the same as x");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // amax shape 检查：必须为 [num_groups]
    const auto& shape = amaxOut->GetViewShape();
    if (shape.GetDimNum() != 1 || shape.GetDim(0) != groups) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "amax", op::ToString(shape).GetString(),
                                              "amax must be [num_groups]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* scale, const aclTensor* groupList,
                               const char* roundMode, int64_t dstType, float dstTypeMax, const aclTensor* y,
                               const aclTensor* amaxOut, const aclTensor* yScaleOutOptional)
{
    // 空指针检查
    auto ret = CheckNullParams(x, y, amaxOut, roundMode);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 输入参数类型、shape检查
    ret = CheckInputParams(x, scale, groupList);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 目的类型检查
    ret = CheckDstType(dstType);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // roundMode 取值检查
    ret = CheckRoundMode(dstType, roundMode);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 输出类型、shape检查
    if (!std::isfinite(dstTypeMax) || dstTypeMax < 0.0f || dstTypeMax > 32768.0f) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "dstTypeMax", std::to_string(dstTypeMax).c_str(),
                                              "dstTypeMax must be finite and in [0.0, 32768.0]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    ret = CheckOutputParams(x, groupList, scale == nullptr, dstType, y, amaxOut, yScaleOutOptional);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGroupedQuantMaxV2GetWorkspaceSize(const aclTensor* x, const aclTensor* xScaleOptional,
                                                   const aclTensor* groupListOptional, const char* roundMode,
                                                   int64_t dstType, float dstTypeMax, const aclTensor* yOut,
                                                   const aclTensor* amaxOut, const aclTensor* yScaleOutOptional,
                                                   uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnGroupedQuantMaxV2, DFX_IN(x, xScaleOptional, groupListOptional, roundMode, dstType, dstTypeMax), DFX_OUT(yOut, amaxOut, yScaleOutOptional));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, xScaleOptional, groupListOptional, roundMode, dstType, dstTypeMax, yOut, amaxOut,
                           yScaleOutOptional);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto scaleContiguous = xScaleOptional == nullptr ? nullptr : l0op::Contiguous(xScaleOptional, uniqueExecutor.get());
    CHECK_RET(xScaleOptional == nullptr || scaleContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto groupListContiguous =
        groupListOptional == nullptr ? nullptr : l0op::Contiguous(groupListOptional, uniqueExecutor.get());
    CHECK_RET(groupListOptional == nullptr || groupListContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto yContiguous = l0op::Contiguous(yOut, uniqueExecutor.get());
    CHECK_RET(yContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto amaxContiguous = l0op::Contiguous(amaxOut, uniqueExecutor.get());
    CHECK_RET(amaxContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto yScaleContiguous =
        yScaleOutOptional == nullptr
            ? uniqueExecutor->AllocTensor(op::Shape({0}), DataType::DT_FLOAT, op::Format::FORMAT_ND)
            : l0op::Contiguous(yScaleOutOptional, uniqueExecutor.get());
    CHECK_RET(yScaleContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // roundMode 已在 CheckParams 中校验，直接使用
    auto opResult = l0op::GroupedQuantMaxV2(xContiguous, scaleContiguous, groupListContiguous, roundMode, dstType,
                                            dstTypeMax, yContiguous, amaxContiguous, yScaleContiguous,
                                            uniqueExecutor.get());
    CHECK_RET(opResult[0] != nullptr && opResult[1] != nullptr && opResult[2] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto yComputeOut = opResult[0];
    auto amaxComputeOut = opResult[1];
    auto yScaleComputeOut = opResult[2];

    // 如果出参是非连续Tensor，需要把计算完的连续Tensor转非连续
    auto viewCopyResultY = l0op::ViewCopy(yComputeOut, yOut, uniqueExecutor.get());
    CHECK_RET(viewCopyResultY != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResultAmax = l0op::ViewCopy(amaxComputeOut, amaxOut, uniqueExecutor.get());
    CHECK_RET(viewCopyResultAmax != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (xScaleOptional == nullptr) {
        auto viewCopyResultYScale = l0op::ViewCopy(yScaleComputeOut, yScaleContiguous, uniqueExecutor.get());
        CHECK_RET(viewCopyResultYScale != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGroupedQuantMaxV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGroupedQuantMaxV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
