/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_ACLNN_QUANT_MATMUL_SITU_QUANT_NZ_H
#define OP_API_INC_ACLNN_QUANT_MATMUL_SITU_QUANT_NZ_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnQuantMatmulSituQuantWeightNz的第一段接口，根据具体的计算流程，计算workspace大小。
 * @domain aclnn_ops_infer
 * 算子功能：实现QuantMatmulSituQuantWeightNz计算
 * @param [in] x1: matmul左矩阵，数据类型支持：FLOAT8_E4M3FN、FLOAT8_E5M2数据类型，数据格式支持ND。
 * @param [in] x2: matmul右矩阵，数据类型支持：FLOAT8_E4M3FN数据类型，数据格式支持NZ。
 * @param [in] situType: Situ 激活类型，当前仅支持 "situ"（SiTU），缺省为 "situ"。
 * @param [in] activateLeft: 是否前一半为激活支路，true 表示 x2[:, :N] 为激活支路。
 * @param [in] beta: Situ 门控支路比例系数，建议为非零值，默认 1.0。
 * @param [in] linearBeta: Situ up 支路线性 tanh 比例系数，小于等于 0 时 up 支路不做变换，默认 0.0。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnQuantMatmulSituQuantWeightNzGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* x1ScaleOptional, const aclTensor* x2Scale,
    const aclTensor* biasOptional, bool transposeX1, bool transposeX2, int64_t groupSize, const char* situType,
    bool activateLeft, double beta, double linearBeta, char* quantMode, char* roundMode, int64_t scaleAlg,
    double dstTypeMax, aclTensor* yOut, aclTensor* yScaleOut, uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnQuantMatmulSituQuant的第二段接口，用于执行计算。
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspace_size: 在npu
 * device侧申请的workspace大小，由第一段接口aclnnQuantMatmulSituQuantGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码
 */
ACLNN_API aclnnStatus aclnnQuantMatmulSituQuantWeightNz(void* workspace, uint64_t workspaceSize,
                                                              aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // QuantMatmulSituQuantWeightNz
