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
    const bool isMx = params.x->GetDataType() == ACL_FLOAT8_E4M3FN &&
                      params.weight->GetDataType() == ACL_FLOAT4_E2M1;
    const bool isInteger = params.x->GetDataType() == ACL_INT8 &&
                           (params.weight->GetDataType() == ACL_INT4 || params.weight->GetDataType() == ACL_INT8);
    CHECK_COND(isMx || isInteger, ACLNN_ERR_PARAM_INVALID,
               "supported dtype pairs are INT8x(INT4/INT8) and FLOAT8_E4M3FNxFLOAT4_E2M1.");
    CHECK_COND((isMx && params.deqScale->GetDataType() == ACL_FLOAT8_E8M0 &&
                params.perTokenScale->GetDataType() == ACL_FLOAT8_E8M0) ||
                   (isInteger && params.deqScale->GetDataType() == ACL_UINT64 &&
                    params.perTokenScale->GetDataType() == ACL_FLOAT),
               ACLNN_ERR_PARAM_INVALID,
               "MX requires E8M0 scaleB/scaleA; integer path requires UINT64/FLOAT scales.");
    CHECK_COND(params.groupList->GetDataType() == ACL_INT64, ACLNN_ERR_PARAM_INVALID,
               "groupList dtype must be INT64.");
    CHECK_COND(params.y->GetDataType() == ACL_INT8, ACLNN_ERR_PARAM_INVALID, "y dtype must be INT8.");
    CHECK_COND(params.yScale->GetDataType() == ACL_FLOAT, ACLNN_ERR_PARAM_INVALID, "yScale dtype must be FLOAT.");

    const op::Shape wShape = params.weight->GetViewShape();
    CHECK_COND(wShape.GetDimNum() == 3, ACLNN_ERR_PARAM_INVALID,
               "weight must be 3D (E, K, N), got dimNum %zu.", wShape.GetDimNum());
    const int64_t n = wShape.GetDim(2);
    CHECK_COND(n % 2 == 0, ACLNN_ERR_PARAM_INVALID, "weight N (%lld) must be even.",
               static_cast<long long>(n));
    CHECK_COND(!isMx || (wShape.GetDim(1) % 64 == 0 && n % 64 == 0), ACLNN_ERR_PARAM_INVALID,
               "MX minimal path requires K and N multiples of 64.");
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
    CHECK_COND(CheckDtypeAndShape(params) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID, "CheckDtypeAndShape failed.");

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
