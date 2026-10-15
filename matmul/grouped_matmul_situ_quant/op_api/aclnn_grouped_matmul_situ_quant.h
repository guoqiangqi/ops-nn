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
 * \file aclnn_grouped_matmul_situ_quant.h
 * \brief aclnn two-segment API of GroupedMatmulSituQuant.
 */
#ifndef OP_API_INC_ACLNN_GROUPED_MATMUL_SITU_QUANT_H
#define OP_API_INC_ACLNN_GROUPED_MATMUL_SITU_QUANT_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnGroupedMatmulSituQuant的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 * 算子功能：MoE MXFP8×MXFP4 grouped matmul + SituMxQuant（ascend950）。
 * @param [in] x: (totalM, K) FLOAT8_E4M3FN ND。
 * @param [in] weight: (E, K, N) FLOAT4_E2M1 FRACTAL_NZ。
 * @param [in] deqScale: (E, N, K/64, 2) FLOAT8_E8M0 scaleB。
 * @param [in] perTokenScale: (totalM, K/64, 2) FLOAT8_E8M0 scaleA。
 * @param [in] groupList: 专家分组列表，(E,) INT64。
 * @param [in] beta: Situ门控系数，默认4.0。
 * @param [in] linearBeta: Situ线性支路系数，默认25.0。
 * @param [in] activateLeft: true时gate取前半（N/2），up取后半。
 * @param [in] groupListType: 0=offset型，1=length型。
 * @param [out] y: 输出tensor，(totalM, N/2) FLOAT8_E4M3FN ND。
 * @param [out] yScale: 输出scale tensor，(totalM, ceil((N/2)/64), 2) FLOAT8_E8M0 ND。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnGroupedMatmulSituQuantGetWorkspaceSize(
    const aclTensor* x, const aclTensor* weight, const aclTensor* deqScale, const aclTensor* perTokenScale,
    const aclTensor* groupList, double beta, double linearBeta, bool activateLeft, int64_t groupListType,
    aclTensor* y, aclTensor* yScale, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnGroupedMatmulSituQuant的第二段接口，用于执行计算。
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，
 * 由第一段接口aclnnGroupedMatmulSituQuantGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnGroupedMatmulSituQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                  aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_ACLNN_GROUPED_MATMUL_SITU_QUANT_H
