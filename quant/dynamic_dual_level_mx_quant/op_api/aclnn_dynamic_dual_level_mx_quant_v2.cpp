/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_dynamic_dual_level_mx_quant_v2.h"

#include <cmath>
#include <string>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "dynamic_dual_level_mx_quant_v2.h"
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

static constexpr int64_t LEVEL0_BLOCK_SIZE = 512;
static constexpr int64_t LEVEL1_BLOCK_SIZE = 32;
static constexpr int64_t MX_SCALE_ALIGN = 2;
static constexpr int64_t FP4_PACK_FACTOR = 2;
static constexpr int64_t MAX_X_DIM_NUM = 7;
static constexpr int64_t SCALE_ALG_OCP = 0;
static constexpr int64_t SCALE_ALG_CEIL = 1;
static constexpr int64_t SCALE_ALG_DYNAMIC = 2;
static constexpr double DST_TYPE_MAX_MIN = 6.0;
static constexpr double DST_TYPE_MAX_MAX = 12.0;

static const std::initializer_list<op::DataType> X_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                         op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> Y_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT4_E2M1};
static const std::initializer_list<op::DataType> LEVEL0_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT};
static const std::initializer_list<op::DataType> LEVEL1_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT8_E8M0};

static bool IsDoubleZero(double value) { return std::fpclassify(value) == FP_ZERO; }

static int64_t CeilDiv(int64_t value, int64_t factor) { return (value + factor - 1) / factor; }

static inline bool CheckNotNull(const aclTensor* x, const aclTensor* yOut, const aclTensor* level0ScaleOut,
                                const aclTensor* level1ScaleOut)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(level0ScaleOut, return false);
    OP_CHECK_NULL(level1ScaleOut, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* smoothScaleOptional, const aclTensor* yOut,
                            const aclTensor* level0ScaleOut, const aclTensor* level1ScaleOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(yOut, Y_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(level0ScaleOut, LEVEL0_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(level1ScaleOut, LEVEL1_DTYPE_SUPPORT_LIST, return false);
    if (smoothScaleOptional != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(smoothScaleOptional, x->GetDataType(), return false);
    }
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* smoothScaleOptional, const aclTensor* yOut,
                       const aclTensor* level0ScaleOut, const aclTensor* level1ScaleOut)
{
    auto xShape = x->GetViewShape();
    auto dimNum = xShape.GetDimNum();
    OP_CHECK(dimNum >= 1, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x must be at least 1-dimensional."), return false);
    OP_CHECK_MAX_DIM(x, MAX_X_DIM_NUM, return false);

    int64_t lastDim = xShape.GetDim(dimNum - 1);
    if (!x->IsEmpty()) {
        OP_CHECK(lastDim > 0 && lastDim % FP4_PACK_FACTOR == 0,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                         "the last dimension of x must be positive and even for FLOAT4_E2M1, but got %ld.", lastDim),
                 return false);
    }

    OP_CHECK_SHAPE_NOT_EQUAL(yOut, x, return false);

    if (smoothScaleOptional != nullptr) {
        auto smoothShape = smoothScaleOptional->GetViewShape();
        OP_CHECK(smoothShape.GetDimNum() == 1 && smoothShape.GetDim(0) == lastDim,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                         "smoothScale must be 1-D and its size must equal the last dimension of x, but got rank %zu "
                         "and size %ld.",
                         smoothShape.GetDimNum(), smoothShape.GetDim(0)),
                 return false);
    }

    auto level0Expected = xShape;
    level0Expected.SetDim(dimNum - 1, CeilDiv(lastDim, LEVEL0_BLOCK_SIZE));
    OP_CHECK(
        level0ScaleOut->GetViewShape() == level0Expected,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "level0Scale shape mismatch, expected %s, got %s.",
                op::ToString(level0Expected).GetString(), op::ToString(level0ScaleOut->GetViewShape()).GetString()),
        return false);

    auto level1Expected = xShape;
    level1Expected.SetDim(dimNum - 1, CeilDiv(lastDim, LEVEL1_BLOCK_SIZE * MX_SCALE_ALIGN));
    level1Expected.AppendDim(MX_SCALE_ALIGN);
    OP_CHECK(
        level1ScaleOut->GetViewShape() == level1Expected,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "level1Scale shape mismatch, expected %s, got %s.",
                op::ToString(level1Expected).GetString(), op::ToString(level1ScaleOut->GetViewShape()).GetString()),
        return false);

    return true;
}

static bool CheckAttrs(const char* roundMode, int64_t level0BlockSize, int64_t level1BlockSize, int64_t scaleAlg,
                       double dstTypeMax)
{
    const std::string mode = (roundMode == nullptr) ? "rint" : std::string(roundMode);
    OP_CHECK(
        mode == "rint" || mode == "round" || mode == "floor",
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "roundMode must be 'rint', 'round' or 'floor', but got '%s'.", mode.c_str()),
        return false);
    OP_CHECK(level0BlockSize == LEVEL0_BLOCK_SIZE,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "level0BlockSize only supports 512, but got %ld.", level0BlockSize),
             return false);
    OP_CHECK(level1BlockSize == LEVEL1_BLOCK_SIZE,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "level1BlockSize only supports 32, but got %ld.", level1BlockSize),
             return false);
    OP_CHECK(scaleAlg == SCALE_ALG_OCP || scaleAlg == SCALE_ALG_CEIL || scaleAlg == SCALE_ALG_DYNAMIC,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleAlg must be 0, 1 or 2, but got %ld.", scaleAlg), return false);
    OP_CHECK(std::isfinite(dstTypeMax),
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dstTypeMax must be finite, but got %f.", dstTypeMax), return false);

    if (scaleAlg == SCALE_ALG_DYNAMIC) {
        OP_CHECK(IsDoubleZero(dstTypeMax) || (dstTypeMax >= DST_TYPE_MAX_MIN && dstTypeMax <= DST_TYPE_MAX_MAX),
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dstTypeMax must be 0 or in [6.0, 12.0], but got %f.", dstTypeMax),
                 return false);
    } else {
        OP_CHECK(
            IsDoubleZero(dstTypeMax),
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dstTypeMax must be 0 when scaleAlg is not 2, but got %f.", dstTypeMax),
            return false);
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* smoothScaleOptional, const char* roundMode,
                               int64_t level0BlockSize, int64_t level1BlockSize, int64_t scaleAlg, double dstTypeMax,
                               const aclTensor* yOut, const aclTensor* level0ScaleOut, const aclTensor* level1ScaleOut)
{
    CHECK_RET(CheckNotNull(x, yOut, level0ScaleOut, level1ScaleOut), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, smoothScaleOptional, yOut, level0ScaleOut, level1ScaleOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, smoothScaleOptional, yOut, level0ScaleOut, level1ScaleOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckAttrs(roundMode, level0BlockSize, level1BlockSize, scaleAlg, dstTypeMax), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDynamicDualLevelMxQuantV2GetWorkspaceSize(const aclTensor* x, const aclTensor* smoothScaleOptional,
                                                           char* roundModeOptional, int64_t level0BlockSize,
                                                           int64_t level1BlockSize, int64_t scaleAlg, double dstTypeMax,
                                                           const aclTensor* yOut, const aclTensor* level0ScaleOut,
                                                           const aclTensor* level1ScaleOut, uint64_t* workspaceSize,
                                                           aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(
        aclnnDynamicDualLevelMxQuantV2,
        DFX_IN(x, smoothScaleOptional, roundModeOptional, level0BlockSize, level1BlockSize, scaleAlg, dstTypeMax),
        DFX_OUT(yOut, level0ScaleOut, level1ScaleOut));

    if (workspaceSize == nullptr || executor == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "workspaceSize and executor cannot be nullptr.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    const char* roundMode = (roundModeOptional == nullptr) ? "rint" : roundModeOptional;
    auto ret = CheckParams(x, smoothScaleOptional, roundMode, level0BlockSize, level1BlockSize, scaleAlg, dstTypeMax,
                           yOut, level0ScaleOut, level1ScaleOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    if (!IsContiguous(yOut)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "yOut must be contiguous when its dtype is FLOAT4_E2M1.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* smoothContiguous = nullptr;
    if (smoothScaleOptional != nullptr) {
        smoothContiguous = l0op::Contiguous(smoothScaleOptional, uniqueExecutor.get());
        CHECK_RET(smoothContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto result = l0op::DynamicDualLevelMxQuantV2(xContiguous, smoothContiguous, roundMode, level0BlockSize,
                                                  level1BlockSize, scaleAlg, static_cast<float>(dstTypeMax), yOut,
                                                  level0ScaleOut, level1ScaleOut, uniqueExecutor.get());
    const aclTensor* y = std::get<0>(result);
    const aclTensor* level0Scale = std::get<1>(result);
    const aclTensor* level1Scale = std::get<2>(result);
    CHECK_RET(y != nullptr && level0Scale != nullptr && level1Scale != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyY = l0op::ViewCopy(y, yOut, uniqueExecutor.get());
    CHECK_RET(viewCopyY != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyLevel0 = l0op::ViewCopy(level0Scale, level0ScaleOut, uniqueExecutor.get());
    CHECK_RET(viewCopyLevel0 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyLevel1 = l0op::ViewCopy(level1Scale, level1ScaleOut, uniqueExecutor.get());
    CHECK_RET(viewCopyLevel1 != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnDynamicDualLevelMxQuantV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnDynamicDualLevelMxQuantV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
