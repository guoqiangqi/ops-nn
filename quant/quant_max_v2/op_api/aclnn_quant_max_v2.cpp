/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_quant_max_v2.h"
#include "quant_max_v2.h"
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

static constexpr const char* kOpName = "aclnnQuantMaxV2";

// dstType 枚举值：34=HIFLOAT8, 35=FLOAT8_E5M2, 36=FLOAT8_E4M3FN
constexpr int64_t DST_TYPE_HIFLOAT8 = 34;
constexpr int64_t DST_TYPE_FLOAT8_E5M2 = 35;
constexpr int64_t DST_TYPE_FLOAT8_E4M3FN = 36;

// 目标类型的最大有限值，用于校验 dstTypeMax
constexpr float DST_TYPE_MAX_HIFLOAT8 = 32768.0f;
constexpr float DST_TYPE_MAX_FP8_E5M2 = 57344.0f;
constexpr float DST_TYPE_MAX_FP8_E4M3FN = 448.0f;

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

static float GetDstTypeRangeMax(int64_t dstType)
{
    switch (dstType) {
        case DST_TYPE_FLOAT8_E5M2:
            return DST_TYPE_MAX_FP8_E5M2;
        case DST_TYPE_FLOAT8_E4M3FN:
            return DST_TYPE_MAX_FP8_E4M3FN;
        default:
            return DST_TYPE_MAX_HIFLOAT8;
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

// 1. 空指针检查：x / y / amax 为必选
static aclnnStatus CheckNullParams(const aclTensor* x, const aclTensor* y, const aclTensor* amax)
{
    OP_CHECK_NULL(x, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(y, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(amax, return ACLNN_ERR_PARAM_NULLPTR);
    return ACLNN_SUCCESS;
}

// 2. 输入参数检查（x、xScaleOptional、groupListOptional）
static aclnnStatus CheckInputParams(const aclTensor* x, const aclTensor* xScaleOptional,
                                    const aclTensor* groupListOptional)
{
    if (!CheckType(x->GetDataType(), AICORE_DTYPE_SUPPORT_LIST)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(kOpName, "x", op::ToString(x->GetDataType()).GetString(),
                                              "The dtype of x must be within the range FLOAT/FLOAT16/BFLOAT16");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto xShape = x->GetViewShape();
    if (xShape.GetDimNum() < ACLNN_MIN_SHAPE_RANK || xShape.GetDimNum() > ACLNN_MAX_SHAPE_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(kOpName, "x", std::to_string(xShape.GetDimNum()).c_str(),
                                                 "The shape dim of x must be in range [2D, 8D]");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (xScaleOptional != nullptr) {
        if (xScaleOptional->GetDataType() != DataType::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(kOpName, "xScaleOptional",
                                      op::ToString(xScaleOptional->GetDataType()).GetString(), "FLOAT");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (xScaleOptional->IsEmpty() || xScaleOptional->GetViewShape().GetDimNum() != 1) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "xScaleOptional", "empty",
                                                  "xScaleOptional must be a non-empty 1D tensor");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    if (groupListOptional != nullptr) {
        if (groupListOptional->GetDataType() != DataType::DT_INT64) {
            OP_LOGE_FOR_INVALID_DTYPE(kOpName, "groupListOptional",
                                      op::ToString(groupListOptional->GetDataType()).GetString(), "INT64");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (groupListOptional->IsEmpty() || groupListOptional->GetViewShape().GetDimNum() != 1) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "groupListOptional", "empty",
                                                  "groupListOptional must be a non-empty 1D tensor");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    const auto groups = groupListOptional == nullptr ? 1 : groupListOptional->GetViewShape().GetDim(0);
    if (groups < 1 || groups > 384 ||
        (xScaleOptional != nullptr && xScaleOptional->GetViewShape().GetDim(0) != groups)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "groupListOptional", std::to_string(groups).c_str(),
                                              "group count must be in range [1, 384] and match xScaleOptional");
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
    if (roundMode == nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "roundMode", "nullptr", "roundMode cannot be nullptr");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (strlen(roundMode) == 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "roundMode", "<empty>", "roundMode cannot be empty string");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (dstType == DST_TYPE_FLOAT8_E5M2 || dstType == DST_TYPE_FLOAT8_E4M3FN) {
        if (strcmp(roundMode, "rint") != 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                kOpName, "roundMode", roundMode,
                "roundMode must be 'rint' for dstType FLOAT8_E5M2(35) or FLOAT8_E4M3FN(36)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (dstType == DST_TYPE_HIFLOAT8) {
        if (strcmp(roundMode, "round") != 0 && strcmp(roundMode, "hybrid") != 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "roundMode", roundMode,
                                                  "roundMode must be 'round' or 'hybrid' for dstType HIFLOAT8(34)");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    return ACLNN_SUCCESS;
}

// 5. 输出参数检查（y / amax 必选，yScaleOutOptional 动态模式必选）
static aclnnStatus CheckOutputParams(const aclTensor* x, const aclTensor* groupListOptional, bool isDynamic,
                                     int64_t dstType, const aclTensor* y, const aclTensor* amax,
                                     const aclTensor* yScaleOutOptional)
{
    auto expectedYDtype = GetOutputDtype(dstType);
    if (y->GetDataType() != expectedYDtype) {
        OP_LOGE_FOR_INVALID_DTYPE(kOpName, "y", op::ToString(y->GetDataType()).GetString(),
                                  op::ToString(expectedYDtype).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!IsShapeEquals(y, x)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y shape [%s] must be equal to x shape [%s].",
                op::ToString(y->GetViewShape()).GetString(), op::ToString(x->GetViewShape()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }

    const auto groups = groupListOptional == nullptr ? 1 : groupListOptional->GetViewShape().GetDim(0);

    // amax 为必选输出，shape 恒为 [numGroups]，dtype 与 x 一致
    if (amax->GetDataType() != x->GetDataType()) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(kOpName, "amax", op::ToString(amax->GetDataType()).GetString(),
                                              "The dtype of amax must be the same as x");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto& amaxShape = amax->GetViewShape();
    if (amaxShape.GetDimNum() != 1 || amaxShape.GetDim(0) != groups) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "amax", op::ToString(amaxShape).GetString(),
                                              "amax shape must be [numGroups]");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // yScaleOutOptional：动态量化必须输出；静态量化必须为 nullptr
    if (isDynamic) {
        if (yScaleOutOptional == nullptr) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "yScaleOutOptional", "nullptr",
                                                  "yScaleOutOptional is required for dynamic quantization");
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (yScaleOutOptional->GetDataType() != DataType::DT_FLOAT ||
            yScaleOutOptional->GetViewShape().GetDimNum() != 1 ||
            yScaleOutOptional->GetViewShape().GetDim(0) != groups) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "yScaleOutOptional",
                                                  op::ToString(yScaleOutOptional->GetViewShape()).GetString(),
                                                  "yScaleOutOptional must be FLOAT with shape [numGroups]");
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (yScaleOutOptional != nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "yScaleOutOptional", "non-nullptr",
                                              "yScaleOutOptional must be nullptr for static quantization");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* xScaleOptional, const aclTensor* groupListOptional,
                               const char* roundMode, int64_t dstType, float dstTypeMax, const aclTensor* y,
                               const aclTensor* amax, const aclTensor* yScaleOutOptional)
{
    auto ret = CheckNullParams(x, y, amax);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    ret = CheckInputParams(x, xScaleOptional, groupListOptional);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    ret = CheckDstType(dstType);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    ret = CheckRoundMode(dstType, roundMode);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // dstTypeMax 必须落在目标类型可表示范围内，否则量化系数会使 y 整体饱和
    if (!std::isfinite(dstTypeMax) || dstTypeMax <= 0.0f || dstTypeMax > GetDstTypeRangeMax(dstType)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(kOpName, "dstTypeMax", std::to_string(dstTypeMax).c_str(),
                                              "dstTypeMax must be in (0, dstType range max]");
        return ACLNN_ERR_PARAM_INVALID;
    }

    ret = CheckOutputParams(x, groupListOptional, xScaleOptional == nullptr, dstType, y, amax, yScaleOutOptional);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnQuantMaxV2GetWorkspaceSize(const aclTensor* x, const aclTensor* xScaleOptional,
                                                   const aclTensor* groupListOptional, const char* roundMode,
                                                   int64_t dstType, float dstTypeMax, const aclTensor* yOut,
                                                   const aclTensor* amaxOut, const aclTensor* yScaleOutOptional,
                                                   uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnQuantMaxV2, DFX_IN(x, xScaleOptional, groupListOptional, roundMode, dstType, dstTypeMax),
                   DFX_OUT(yOut, amaxOut, yScaleOutOptional));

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

    // Keep the compiled kernel's output/workspace/tiling argument slots intact. Static callers
    // still pass nullptr and receive no y_scale; only the internal launcher sees this empty tensor.
    auto yScaleContiguous = yScaleOutOptional == nullptr
                                ? uniqueExecutor->AllocTensor(op::Shape({0}), DataType::DT_FLOAT, op::Format::FORMAT_ND)
                                : l0op::Contiguous(yScaleOutOptional, uniqueExecutor.get());
    CHECK_RET(yScaleContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto opResult = l0op::QuantMaxV2(xContiguous, scaleContiguous, groupListContiguous, roundMode, dstType,
                                            dstTypeMax, yContiguous, amaxContiguous, yScaleContiguous,
                                            uniqueExecutor.get());
    CHECK_RET(opResult[0] != nullptr && opResult[1] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto yComputeOut = opResult[0];
    auto amaxComputeOut = opResult[1];
    auto yScaleComputeOut = opResult[2];

    // 如果出参y是非连续Tensor，需要把计算完的连续Tensor转非连续
    auto viewCopyResultY = l0op::ViewCopy(yComputeOut, yOut, uniqueExecutor.get());
    CHECK_RET(viewCopyResultY != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResultAmax = l0op::ViewCopy(amaxComputeOut, amaxOut, uniqueExecutor.get());
    CHECK_RET(viewCopyResultAmax != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (xScaleOptional == nullptr) {
        // yScaleComputeOut is always materialised in dynamic mode, so the copy target is never null.
        auto viewCopyResultYScale = l0op::ViewCopy(yScaleComputeOut, yScaleOutOptional, uniqueExecutor.get());
        CHECK_RET(viewCopyResultYScale != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnQuantMaxV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnQuantMaxV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
