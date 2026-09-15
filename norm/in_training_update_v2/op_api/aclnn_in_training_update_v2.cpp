/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// in_training_update_v2_package/op_api/aclnn_in_training_update_v2.cpp
// =============================================================================
//
// ROLE: L2 public ACLNN implementation for INTrainingUpdateV2.
//   Stage 1 (GetWorkspaceSize): validate parameters, build the executor plan
//   (Contiguous per input -> L0 -> ViewCopy per output), report the workspace
//   size. Stage 2: hand the recorded plan to the framework.
//
//   The public header op_api/aclnn_in_training_update_v2.h is byte-identical
//   to the op_build autogen contract (the L2 signature contract).
// =============================================================================

#include "aclnn_in_training_update_v2.h"
#include "in_training_update_v2.h"

#include <initializer_list>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"

using namespace op;

namespace {

// dtype whitelist from in_training_update_v2_def.cpp:
//   x / y           : fp16 or fp32 (same)
//   sum / square_sum / gamma / beta / mean / variance / batch_mean /
//   batch_variance  : fp32
const std::initializer_list<op::DataType> IN_TRAINING_UPDATE_V2_X_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                                        op::DataType::DT_FLOAT};

bool CheckNotNull(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* yOut,
                  const aclTensor* batchMeanOut, const aclTensor* batchVarianceOut)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(sum, return false);
    OP_CHECK_NULL(squareSum, return false);
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(batchMeanOut, return false);
    OP_CHECK_NULL(batchVarianceOut, return false);
    return true;
}

bool CheckDtypeValid(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* gamma,
                     const aclTensor* beta, const aclTensor* mean, const aclTensor* variance, const aclTensor* yOut,
                     const aclTensor* batchMeanOut, const aclTensor* batchVarianceOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, IN_TRAINING_UPDATE_V2_X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_MATCH(yOut, x->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(sum, op::DataType::DT_FLOAT, return false);
    OP_CHECK_DTYPE_NOT_MATCH(squareSum, op::DataType::DT_FLOAT, return false);
    OP_CHECK_DTYPE_NOT_MATCH(batchMeanOut, op::DataType::DT_FLOAT, return false);
    OP_CHECK_DTYPE_NOT_MATCH(batchVarianceOut, op::DataType::DT_FLOAT, return false);
    if (gamma != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(gamma, op::DataType::DT_FLOAT, return false);
    }
    if (beta != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(beta, op::DataType::DT_FLOAT, return false);
    }
    if (mean != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(mean, op::DataType::DT_FLOAT, return false);
    }
    if (variance != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(variance, op::DataType::DT_FLOAT, return false);
    }
    return true;
}

bool CheckFormat(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* yOut,
                 const aclTensor* batchMeanOut, const aclTensor* batchVarianceOut)
{
    if (op::IsPrivateFormat(x->GetStorageFormat()) || op::IsPrivateFormat(sum->GetStorageFormat()) ||
        op::IsPrivateFormat(squareSum->GetStorageFormat()) || op::IsPrivateFormat(yOut->GetStorageFormat()) ||
        op::IsPrivateFormat(batchMeanOut->GetStorageFormat()) ||
        op::IsPrivateFormat(batchVarianceOut->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "INTrainingUpdateV2 only supports ND (non-private) formats.");
        return false;
    }
    return true;
}

// Every input whose shape is broadcast against x must be numpy-broadcast
// compatible: equal along N/C, singleton-or-equal along the spatial axes.
bool CheckBroadcastCompatible(const aclTensor* x, const aclTensor* other, const char* name)
{
    const op::Shape xShape = x->GetViewShape();
    const op::Shape oShape = other->GetViewShape();
    const size_t rank = xShape.GetDimNum();
    if (oShape.GetDimNum() != rank) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rank(%s) = %zu != rank(x) = %zu.", name, oShape.GetDimNum(), rank);
        return false;
    }
    for (size_t d = 0; d < rank; ++d) {
        const int64_t xd = xShape.GetDim(d);
        const int64_t od = oShape.GetDim(d);
        if (d < 2) {
            if (od != xd) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s dim %zu = %ld != x dim %ld.", name, d, od, xd);
                return false;
            }
        } else if (od != 1 && od != xd) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s spatial dim %zu = %ld is not broadcastable to x dim %ld.", name, d, od,
                    xd);
            return false;
        }
    }
    return true;
}

bool CheckShape(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* gamma,
                const aclTensor* beta, const aclTensor* mean, const aclTensor* variance, const aclTensor* yOut,
                const aclTensor* batchMeanOut, const aclTensor* batchVarianceOut)
{
    // rank(x) must be 4 (NCHW) or 5 (NCDHW).
    const size_t xRank = x->GetViewShape().GetDimNum();
    if (xRank != 4 && xRank != 5) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rank(x) = %zu, must be 4 or 5.", xRank);
        return false;
    }
    // Spatial reduction dims must be >= 1 (num = prod(x.shape[2:]) > 0).
    for (size_t d = 2; d < xRank; ++d) {
        if (x->GetViewShape().GetDim(d) < 1) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x spatial dim %zu = %ld must be >= 1.", d, x->GetViewShape().GetDim(d));
            return false;
        }
    }
    if (!CheckBroadcastCompatible(x, sum, "sum") || !CheckBroadcastCompatible(x, squareSum, "square_sum")) {
        return false;
    }
    if (gamma != nullptr && !CheckBroadcastCompatible(x, gamma, "gamma")) {
        return false;
    }
    if (beta != nullptr && !CheckBroadcastCompatible(x, beta, "beta")) {
        return false;
    }
    if (mean != nullptr && !CheckBroadcastCompatible(x, mean, "mean")) {
        return false;
    }
    if (variance != nullptr && !CheckBroadcastCompatible(x, variance, "variance")) {
        return false;
    }

    // Output shapes must match the shared derivation: y follows x, the batch
    // statistics follow sum.
    op::Shape yShape;
    op::Shape statShape;
    if (!l0op::INTrainingUpdateV2OutShape(x, sum, yShape, statShape)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "INTrainingUpdateV2 output shape derivation failed.");
        return false;
    }
    if (yOut->GetViewShape() != yShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y shape mismatch.");
        return false;
    }
    if (batchMeanOut->GetViewShape() != statShape || batchVarianceOut->GetViewShape() != statShape) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "batch_mean/batch_variance shape mismatch.");
        return false;
    }
    return true;
}

aclnnStatus CheckParams(const aclTensor* x, const aclTensor* sum, const aclTensor* squareSum, const aclTensor* gamma,
                        const aclTensor* beta, const aclTensor* mean, const aclTensor* variance, const aclTensor* yOut,
                        const aclTensor* batchMeanOut, const aclTensor* batchVarianceOut)
{
    CHECK_RET(CheckNotNull(x, sum, squareSum, yOut, batchMeanOut, batchVarianceOut), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, sum, squareSum, gamma, beta, mean, variance, yOut, batchMeanOut, batchVarianceOut),
              ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x, sum, squareSum, yOut, batchMeanOut, batchVarianceOut), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, sum, squareSum, gamma, beta, mean, variance, yOut, batchMeanOut, batchVarianceOut),
              ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnInTrainingUpdateV2GetWorkspaceSize(const aclTensor* x, const aclTensor* sum,
                                                    const aclTensor* squareSum, const aclTensor* gammaOptional,
                                                    const aclTensor* betaOptional, const aclTensor* meanOptional,
                                                    const aclTensor* varianceOptional, double momentum, double epsilon,
                                                    const aclTensor* yOut, const aclTensor* batchMeanOut,
                                                    const aclTensor* batchVarianceOut, uint64_t* workspaceSize,
                                                    aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(
        aclnnInTrainingUpdateV2,
        DFX_IN(x, sum, squareSum, gammaOptional, betaOptional, meanOptional, varianceOptional, momentum, epsilon),
        DFX_OUT(yOut, batchMeanOut, batchVarianceOut));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Optional-input pair semantics (design/Interface.md): gamma/beta are used
    // only when BOTH are provided, and mean/variance only when BOTH are
    // provided; a singly-provided optional is treated as absent.
    const bool hasAffine = (gammaOptional != nullptr && betaOptional != nullptr);
    const bool hasMomentum = (meanOptional != nullptr && varianceOptional != nullptr);
    const aclTensor* gammaIn = hasAffine ? gammaOptional : nullptr;
    const aclTensor* betaIn = hasAffine ? betaOptional : nullptr;
    const aclTensor* meanIn = hasMomentum ? meanOptional : nullptr;
    const aclTensor* varianceIn = hasMomentum ? varianceOptional : nullptr;

    auto ret = CheckParams(x, sum, squareSum, gammaIn, betaIn, meanIn, varianceIn, yOut, batchMeanOut,
                           batchVarianceOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Empty output (N == 0 or C == 0): nothing to compute, nothing to launch.
    if (yOut->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // One Contiguous per data input; optional inputs stay null when absent.
    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto sumContiguous = l0op::Contiguous(sum, uniqueExecutor.get());
    CHECK_RET(sumContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto squareSumContiguous = l0op::Contiguous(squareSum, uniqueExecutor.get());
    CHECK_RET(squareSumContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* gammaContiguous = (gammaIn != nullptr) ? l0op::Contiguous(gammaIn, uniqueExecutor.get()) : nullptr;
    CHECK_RET(gammaIn == nullptr || gammaContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* betaContiguous = (betaIn != nullptr) ? l0op::Contiguous(betaIn, uniqueExecutor.get()) : nullptr;
    CHECK_RET(betaIn == nullptr || betaContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* meanContiguous = (meanIn != nullptr) ? l0op::Contiguous(meanIn, uniqueExecutor.get()) : nullptr;
    CHECK_RET(meanIn == nullptr || meanContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* varianceContiguous = (varianceIn != nullptr) ? l0op::Contiguous(varianceIn, uniqueExecutor.get()) :
                                                                    nullptr;
    CHECK_RET(varianceIn == nullptr || varianceContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto result = l0op::INTrainingUpdateV2(xContiguous, sumContiguous, squareSumContiguous, gammaContiguous,
                                           betaContiguous, meanContiguous, varianceContiguous, momentum, epsilon,
                                           uniqueExecutor.get());
    CHECK_RET(result[0] != nullptr && result[1] != nullptr && result[2] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    CHECK_RET(l0op::ViewCopy(result[0], yOut, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(result[1], batchMeanOut, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(result[2], batchVarianceOut, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnInTrainingUpdateV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInTrainingUpdateV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
