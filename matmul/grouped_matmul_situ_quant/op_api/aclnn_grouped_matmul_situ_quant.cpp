/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.openhuawei.com
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License is
 * distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and limitations under the License.
 */

/*!
 * \file aclnn_grouped_matmul_situ_quant.cpp
 * \brief aclnn two-segment entry of GroupedMatmulSituQuant (pattern copied from
 *        aclnn_quant_matmul_activation_quant.cpp).
 */
#include "aclnn_grouped_matmul_situ_quant.h"

#include <memory>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "grouped_matmul_situ_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr char API_NAME[] = "aclnnGroupedMatmulSituQuant";

struct GroupedMatmulSituQuantParams {
    const aclTensor* x;
    const aclTensor* weight;
    const aclTensor* deqScale;
    const aclTensor* perTokenScale;
    const aclTensor* groupList;
    const aclTensor* y;
    const aclTensor* yScale;
    double beta;
    double linearBeta;
    bool activateLeft;
    int64_t groupListType;
};

aclnnStatus CheckNotNull(const GroupedMatmulSituQuantParams& params)
{
    CHECK_RET(params.x != nullptr && params.weight != nullptr && params.deqScale != nullptr &&
                  params.perTokenScale != nullptr && params.groupList != nullptr && params.y != nullptr &&
                  params.yScale != nullptr,
              ACLNN_ERR_PARAM_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus CheckDtypeAndShape(const GroupedMatmulSituQuantParams& params)
{
    CHECK_COND(params.x->GetDataType() == ACL_FLOAT8_E4M3FN &&
                   params.weight->GetDataType() == ACL_FLOAT4_E2M1,
               ACLNN_ERR_PARAM_INVALID, "x/weight must be FLOAT8_E4M3FN/FLOAT4_E2M1.");
    CHECK_COND(params.deqScale->GetDataType() == ACL_FLOAT8_E8M0 &&
                   params.perTokenScale->GetDataType() == ACL_FLOAT8_E8M0,
               ACLNN_ERR_PARAM_INVALID, "scaleB and scaleA must both be FLOAT8_E8M0.");
    CHECK_COND(params.groupList->GetDataType() == ACL_INT64, ACLNN_ERR_PARAM_INVALID,
               "groupList dtype must be INT64.");
    CHECK_COND(params.y->GetDataType() == ACL_FLOAT8_E4M3FN, ACLNN_ERR_PARAM_INVALID,
               "y dtype must be FLOAT8_E4M3FN.");
    CHECK_COND(params.yScale->GetDataType() == ACL_FLOAT8_E8M0, ACLNN_ERR_PARAM_INVALID,
               "yScale dtype must be FLOAT8_E8M0.");

    const op::Shape wShape = params.weight->GetViewShape();
    const op::Shape xShape = params.x->GetViewShape();
    CHECK_COND(wShape.GetDimNum() == 3, ACLNN_ERR_PARAM_INVALID,
               "weight must be 3D (E, K, N), got dimNum %zu.", wShape.GetDimNum());
    CHECK_COND(xShape.GetDimNum() == 2, ACLNN_ERR_PARAM_INVALID, "x must be 2D (M,K).");
    const int64_t e = wShape.GetDim(0);
    const int64_t k = wShape.GetDim(1);
    const int64_t n = wShape.GetDim(2);
    const int64_t m = xShape.GetDim(0);
    CHECK_COND(xShape.GetDim(1) == k, ACLNN_ERR_PARAM_INVALID, "x K must equal weight K.");
    CHECK_COND(n % 2 == 0, ACLNN_ERR_PARAM_INVALID, "weight N (%lld) must be even.",
               static_cast<long long>(n));
    CHECK_COND(wShape.GetDim(1) % 64 == 0 && n % 64 == 0, ACLNN_ERR_PARAM_INVALID,
               "MX path requires K and N multiples of 64.");
    const op::Shape scaleBShape = params.deqScale->GetViewShape();
    const op::Shape scaleAShape = params.perTokenScale->GetViewShape();
    CHECK_COND(scaleBShape.GetDimNum() == 4 && scaleBShape.GetDim(0) == e && scaleBShape.GetDim(1) == n &&
                   scaleBShape.GetDim(2) == k / 64 && scaleBShape.GetDim(3) == 2,
               ACLNN_ERR_PARAM_INVALID, "scaleB must be [E,N,K/64,2].");
    CHECK_COND(scaleAShape.GetDimNum() == 3 && scaleAShape.GetDim(0) == m && scaleAShape.GetDim(1) == k / 64 &&
                   scaleAShape.GetDim(2) == 2,
               ACLNN_ERR_PARAM_INVALID, "scaleA must be [M,K/64,2].");
    const int64_t h = n / 2;
    const op::Shape yShape = params.y->GetViewShape();
    const op::Shape yScaleShape = params.yScale->GetViewShape();
    CHECK_COND(yShape.GetDimNum() == 2 && yShape.GetDim(0) == m && yShape.GetDim(1) == h,
               ACLNN_ERR_PARAM_INVALID, "y must be [M,N/2].");
    CHECK_COND(yScaleShape.GetDimNum() == 3 && yScaleShape.GetDim(0) == m &&
                   yScaleShape.GetDim(1) == (h + 63) / 64 && yScaleShape.GetDim(2) == 2,
               ACLNN_ERR_PARAM_INVALID, "yScale must be [M,ceil((N/2)/64),2].");
    return ACLNN_SUCCESS;
}

aclnnStatus GroupedMatmulSituQuantGetWorkspaceSizeCommon(const GroupedMatmulSituQuantParams& params,
                                                         aclOpExecutor* executorPtr)
{
    auto results = l0op::GroupedMatmulSituQuant(params.x, params.weight, params.deqScale, params.perTokenScale,
                                                params.groupList, params.beta, params.linearBeta, params.activateLeft,
                                                params.groupListType, executorPtr);
    auto yComputeOut = std::get<0>(results);
    auto yScaleComputeOut = std::get<1>(results);
    CHECK_RET(yComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(yScaleComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyYResult = l0op::ViewCopy(yComputeOut, params.y, executorPtr);
    CHECK_RET(viewCopyYResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyYScaleResult = l0op::ViewCopy(yScaleComputeOut, params.yScale, executorPtr);
    CHECK_RET(viewCopyYScaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnGroupedMatmulSituQuantGetWorkspaceSize(const aclTensor* x, const aclTensor* weight,
                                                        const aclTensor* deqScale, const aclTensor* perTokenScale,
                                                        const aclTensor* groupList, double beta, double linearBeta,
                                                        bool activateLeft, int64_t groupListType, aclTensor* y,
                                                        aclTensor* yScale, uint64_t* workspaceSize,
                                                        aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnGroupedMatmulSituQuant,
                   DFX_IN(x, weight, deqScale, perTokenScale, groupList, beta, linearBeta, activateLeft,
                          groupListType),
                   DFX_OUT(y, yScale));

    GroupedMatmulSituQuantParams params{x,      weight,   deqScale, perTokenScale, groupList,
                                        y,       yScale,   beta,     linearBeta,    activateLeft,
                                        groupListType};
    CHECK_RET(CheckNotNull(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_NULLPTR);
    // Preserve the first failing check's detailed error instead of replacing
    // it with a generic CheckDtypeAndShape message.
    const auto checkStatus = CheckDtypeAndShape(params);
    CHECK_RET(checkStatus == ACLNN_SUCCESS, checkStatus);
    CHECK_COND(beta > 0.0, ACLNN_ERR_PARAM_INVALID, "beta must be greater than zero, got %f.", beta);
    CHECK_COND(groupListType == 0 || groupListType == 1, ACLNN_ERR_PARAM_INVALID,
               "groupListType must be 0 or 1, got %lld.", static_cast<long long>(groupListType));
    CHECK_COND(groupList->GetViewShape().GetDimNum() == 1 &&
                   groupList->GetViewShape().GetDim(0) == weight->GetViewShape().GetDim(0),
               ACLNN_ERR_PARAM_INVALID, "groupList must be rank 1 with E entries.");

    // Empty-tensor fast fail (the fused kernel has no empty fast path).
    if (params.x->IsEmpty() || params.weight->IsEmpty() || params.deqScale->IsEmpty() ||
        params.perTokenScale->IsEmpty() || params.groupList->IsEmpty() || params.y->IsEmpty() ||
        params.yScale->IsEmpty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "inputs/outputs of GroupedMatmulSituQuant cannot be empty.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Fixed pattern: create the op executor.
    auto uniqueExecutor = CREATE_EXECUTOR();
    auto executorPtr = uniqueExecutor.get();
    CHECK_RET(executorPtr != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = GroupedMatmulSituQuantGetWorkspaceSizeCommon(params, executorPtr);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Standard syntax, get the size of workspace needed during computation.
    CHECK_RET(workspaceSize != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(executor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGroupedMatmulSituQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                        aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGroupedMatmulSituQuant);
    CHECK_COND(CommonOpExecutorRun(workspace, workspaceSize, executor, stream) == ACLNN_SUCCESS, ACLNN_ERR_INNER,
               "This is an error in GroupedMatmulSituQuant launch aicore.");
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
