/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cstring>
#include <vector>

#include "aclnn/aclnn_base.h"

#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/format_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "op_api/aclnn_util.h"

#include "add_rms_norm_dynamic_mx_quant.h"
#include "aclnn_add_rms_norm_dynamic_mx_quant.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr int IDX_2 = 2;
constexpr int IDX_3 = 3;

static bool CheckNotNull(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, aclTensor* yOut,
                         aclTensor* xOut, aclTensor* mxscaleOut, const char* roundMode, bool outputRstd,
                         aclTensor* rstdOut)
{
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(gamma, return false);
    // beta 是可选输入，不校验nullptr
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(xOut, return false);
    OP_CHECK_NULL(mxscaleOut, return false);
    CHECK_RET(roundMode != nullptr, false);
    if (outputRstd) {
        OP_CHECK_NULL(rstdOut, return false);
    }
    return true;
}

static bool CheckEmptyInput(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* beta,
                            const aclTensor* x3Optional)
{
    const std::vector<op::DataType> xDtypes = {op::DataType::DT_FLOAT16, op::DataType::DT_BF16};
    const std::vector<op::DataType> gammaDtypes = {op::DataType::DT_FLOAT16, op::DataType::DT_BF16,
                                                   op::DataType::DT_FLOAT};
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, xDtypes, return false);
    OP_CHECK_DTYPE_NOT_SAME(x1, x2, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, gammaDtypes, return false);
    OP_CHECK_MIN_DIM(x1, 1, return false);
    OP_CHECK_MAX_DIM(x1, 7, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, x2, return false);
    OP_CHECK_WRONG_DIMENSION(gamma, 1, return false);

    const auto& xShape = x1->GetViewShape();
    for (size_t i = 0; i < xShape.GetDimNum(); ++i) {
        if (xShape.GetDim(i) < 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x1 dimension %zu must be nonnegative, but got %ld.", i, xShape.GetDim(i));
            return false;
        }
    }
    const op::Shape gammaShape({xShape.GetDim(xShape.GetDimNum() - 1)});
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(gamma, gammaShape, return false);
    // Match tiling: a provided zero-element beta does not enable the bias.
    // A rank-0 scalar has one element and must still satisfy the beta contract.
    if (beta != nullptr && !beta->IsEmpty()) {
        OP_CHECK_SHAPE_NOT_EQUAL(gamma, beta, return false);
        OP_CHECK_DTYPE_NOT_SAME(gamma, beta, return false);
    }
    if (x3Optional != nullptr) {
        OP_CHECK_SHAPE_NOT_EQUAL(x1, x3Optional, return false);
        OP_CHECK_DTYPE_NOT_SAME(x1, x3Optional, return false);
    }
    return true;
}

static bool CheckEmptyOutput(const aclTensor* x1, const aclTensor* yOut, const aclTensor* xOut,
                             const aclTensor* mxscaleOut, const aclTensor* rstdOut, bool outputRstd)
{
    const std::vector<op::DataType> yDtypes = {op::DataType::DT_FLOAT4_E2M1, op::DataType::DT_FLOAT4_E1M2,
                                               op::DataType::DT_FLOAT8_E4M3FN, op::DataType::DT_FLOAT8_E5M2};
    OP_CHECK_DTYPE_NOT_SUPPORT(yOut, yDtypes, return false);
    OP_CHECK_DTYPE_NOT_SAME(x1, xOut, return false);
    OP_CHECK_DTYPE_NOT_MATCH(mxscaleOut, op::DataType::DT_FLOAT8_E8M0, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, yOut, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, xOut, return false);

    const auto& xShape = x1->GetViewShape();
    const size_t lastDim = xShape.GetDimNum() - 1;
    const int64_t cols = xShape.GetDim(lastDim);
    constexpr int64_t mxScaleGroupSize = 64;
    op::Shape mxscaleShape = xShape;
    // ceil(ceil(R / 32) / 2), without overflowing R + 63.
    mxscaleShape.SetDim(lastDim, cols / mxScaleGroupSize + (cols % mxScaleGroupSize != 0));
    mxscaleShape.AppendDim(2);
    OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(mxscaleOut, mxscaleShape, return false);
    if (outputRstd) {
        OP_CHECK_DTYPE_NOT_MATCH(rstdOut, op::DataType::DT_FLOAT, return false);
        op::Shape rstdShape = xShape;
        rstdShape.SetDim(lastDim, 1);
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(rstdOut, rstdShape, return false);
    }
    return true;
}

static bool CheckEmptyQuantParams(const aclTensor* x1, const aclTensor* yOut, int64_t scaleAlg, const char* roundMode,
                                  int64_t dstType)
{
    // CheckEmptyOutput has already restricted yOut to the four MX output dtypes.
    if (dstType != static_cast<int64_t>(yOut->GetDataType())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dstType must match yOut dtype %ld, but got %ld.",
                static_cast<int64_t>(yOut->GetDataType()), dstType);
        return false;
    }
    const bool isFp4 = yOut->GetDataType() == op::DataType::DT_FLOAT4_E2M1 ||
                       yOut->GetDataType() == op::DataType::DT_FLOAT4_E1M2;
    if (scaleAlg < 0 || scaleAlg > 1 || (isFp4 && scaleAlg != 0)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scaleAlg must be 0 for FP4 or 0/1 for FP8, but got %ld.", scaleAlg);
        return false;
    }
    const bool isRint = std::strcmp(roundMode, "rint") == 0;
    if (!isRint && (!isFp4 || (std::strcmp(roundMode, "floor") != 0 && std::strcmp(roundMode, "round") != 0))) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "roundMode must be rint for FP8 or rint/floor/round for FP4, but got %s.",
                roundMode);
        return false;
    }
    const auto& xShape = x1->GetViewShape();
    if (isFp4 && xShape.GetDim(xShape.GetDimNum() - 1) % 2 != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x1 last dimension must be even for FP4, but got %ld.",
                xShape.GetDim(xShape.GetDimNum() - 1));
        return false;
    }
    return true;
}

static aclnnStatus DoComputeAddRmsNormDynamicMxQuant(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                                     const aclTensor* beta, const aclTensor* x3Optional, double epsilon,
                                                     int64_t scaleAlg, char* roundMode, int64_t dstType,
                                                     bool outputRstd, aclTensor* yOut, aclTensor* xOut,
                                                     aclTensor* mxscaleOut, aclTensor* rstdOut, aclOpExecutor* executor)
{
    aclTensor* y_output = executor->AllocTensor(yOut->GetViewShape(), yOut->GetDataType(), yOut->GetViewFormat());
    aclTensor* x_output = executor->AllocTensor(xOut->GetViewShape(), xOut->GetDataType(), xOut->GetViewFormat());
    aclTensor* mxscale_output = executor->AllocTensor(mxscaleOut->GetViewShape(), mxscaleOut->GetDataType(),
                                                      mxscaleOut->GetViewFormat());
    aclTensor* rstd_output = (outputRstd) ?
                                 executor->AllocTensor(rstdOut->GetViewShape(), rstdOut->GetDataType(),
                                                       rstdOut->GetViewFormat()) :
                                 executor->AllocTensor(op::Shape({0}), op::DataType::DT_FLOAT, op::Format::FORMAT_ND);

    auto addRmsNormDynamicMxQuantOuts = l0op::AddRmsNormDynamicMxQuant(
        x1, x2, gamma, beta, x3Optional, epsilon, scaleAlg, roundMode, dstType, outputRstd, y_output, x_output,
        mxscale_output, rstd_output, executor);

    auto yComputeOut = std::get<IDX_0>(addRmsNormDynamicMxQuantOuts);
    auto xComputeOut = std::get<IDX_1>(addRmsNormDynamicMxQuantOuts);
    auto mxscaleComputeOut = std::get<IDX_2>(addRmsNormDynamicMxQuantOuts);
    auto rstdComputeOut = std::get<IDX_3>(addRmsNormDynamicMxQuantOuts);

    CHECK_RET(yComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(xComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(mxscaleComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyYResult = l0op::ViewCopy(yComputeOut, yOut, executor);
    CHECK_RET(viewCopyYResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyXResult = l0op::ViewCopy(xComputeOut, xOut, executor);
    CHECK_RET(viewCopyXResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyMxscaleResult = l0op::ViewCopy(mxscaleComputeOut, mxscaleOut, executor);
    CHECK_RET(viewCopyMxscaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (outputRstd) {
        CHECK_RET(rstdComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyRstdResult = l0op::ViewCopy(rstdComputeOut, rstdOut, executor);
        CHECK_RET(viewCopyRstdResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus GetWorkspaceSizeImpl(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                        const aclTensor* beta, const aclTensor* x3Optional, double epsilon,
                                        int64_t scaleAlg, char* roundMode, int64_t dstType, bool outputRstd,
                                        aclTensor* yOut, aclTensor* xOut, aclTensor* mxscaleOut, aclTensor* rstdOut,
                                        uint64_t* workspaceSize, aclOpExecutor** executor)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    CHECK_RET(CheckNotNull(x1, x2, gamma, yOut, xOut, mxscaleOut, roundMode, outputRstd, rstdOut),
              ACLNN_ERR_PARAM_NULLPTR);

    auto x1Shape = x1->GetViewShape();
    auto gammaDimNum = gamma->GetViewShape().GetDimNum();
    for (int64_t i = 0; i < static_cast<int64_t>(x1Shape.GetDimNum() - gammaDimNum); ++i) {
        if (x1Shape.GetDim(i) == 0) {
            // This path skips tiling, so validate its RegBase contract before returning success.
            if (Ops::NN::AclnnUtil::IsRegbase()) {
                CHECK_RET(CheckEmptyInput(x1, x2, gamma, beta, x3Optional), ACLNN_ERR_PARAM_INVALID);
                CHECK_RET(CheckEmptyOutput(x1, yOut, xOut, mxscaleOut, rstdOut, outputRstd), ACLNN_ERR_PARAM_INVALID);
                CHECK_RET(CheckEmptyQuantParams(x1, yOut, scaleAlg, roundMode, dstType), ACLNN_ERR_PARAM_INVALID);
            }
            OP_LOGW("Got empty tensor in aclnnAddRmsNormDynamicMxQuant!");
            *workspaceSize = 0;
            uniqueExecutor.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
    }

    auto x1Cont = l0op::Contiguous(x1, uniqueExecutor.get());
    auto x2Cont = l0op::Contiguous(x2, uniqueExecutor.get());
    auto gammaCont = l0op::Contiguous(gamma, uniqueExecutor.get());

    CHECK_RET(x1Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(x2Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gammaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* betaCont = (beta == nullptr) ? nullptr : l0op::Contiguous(beta, uniqueExecutor.get());
    const aclTensor* x3OptionalCont = (x3Optional == nullptr) ? nullptr :
                                                                l0op::Contiguous(x3Optional, uniqueExecutor.get());
    if (x3Optional != nullptr) {
        CHECK_RET(x3OptionalCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(x3OptionalCont->GetViewShape() == x1Cont->GetViewShape(), ACLNN_ERR_PARAM_INVALID);
        CHECK_RET(x3OptionalCont->GetDataType() == x1Cont->GetDataType(), ACLNN_ERR_PARAM_INVALID);
    }

    auto ret = DoComputeAddRmsNormDynamicMxQuant(x1Cont, x2Cont, gammaCont, betaCont, x3OptionalCont, epsilon, scaleAlg,
                                                 roundMode, dstType, outputRstd, yOut, xOut, mxscaleOut, rstdOut,
                                                 uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2,
                                                          const aclTensor* gamma, const aclTensor* beta, double epsilon,
                                                          int64_t scaleAlg, char* roundMode, int64_t dstType,
                                                          bool outputRstd, aclTensor* yOut, aclTensor* xOut,
                                                          aclTensor* mxscaleOut, aclTensor* rstdOut,
                                                          uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("Enter aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize.");
    L2_DFX_PHASE_1(aclnnAddRmsNormDynamicMxQuant,
                   DFX_IN(x1, x2, gamma, beta, epsilon, scaleAlg, roundMode, dstType, outputRstd),
                   DFX_OUT(yOut, xOut, mxscaleOut, rstdOut));

    auto ret = GetWorkspaceSizeImpl(x1, x2, gamma, beta, nullptr, epsilon, scaleAlg, roundMode, dstType, outputRstd,
                                    yOut, xOut, mxscaleOut, rstdOut, workspaceSize, executor);
    OP_LOGD("Finish aclnnAddRmsNormDynamicMxQuantGetWorkspaceSize.");
    return ret;
}

aclnnStatus aclnnAddRmsNormDynamicMxQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAddRmsNormDynamicMxQuant);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize(const aclTensor* x1, const aclTensor* x2,
                                                            const aclTensor* gamma, const aclTensor* beta,
                                                            const aclTensor* x3Optional, double epsilon,
                                                            int64_t scaleAlg, char* roundMode, int64_t dstType,
                                                            bool outputRstd, aclTensor* yOut, aclTensor* xOut,
                                                            aclTensor* mxscaleOut, aclTensor* rstdOut,
                                                            uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_LOGD("Enter aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize.");
    L2_DFX_PHASE_1(aclnnAddRmsNormDynamicMxQuantV2,
                   DFX_IN(x1, x2, gamma, beta, x3Optional, epsilon, scaleAlg, roundMode, dstType, outputRstd),
                   DFX_OUT(yOut, xOut, mxscaleOut, rstdOut));

    auto ret = GetWorkspaceSizeImpl(x1, x2, gamma, beta, x3Optional, epsilon, scaleAlg, roundMode, dstType, outputRstd,
                                    yOut, xOut, mxscaleOut, rstdOut, workspaceSize, executor);
    OP_LOGD("Finish aclnnAddRmsNormDynamicMxQuantV2GetWorkspaceSize.");
    return ret;
}

aclnnStatus aclnnAddRmsNormDynamicMxQuantV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAddRmsNormDynamicMxQuantV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
