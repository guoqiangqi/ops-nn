/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file aclnn_fused_mat_mul_sigmoid.h
 * \brief
 */

#ifndef OP_API_ACLNN_FUSED_MAT_MUL_SIGMOID_H_
#define OP_API_ACLNN_FUSED_MAT_MUL_SIGMOID_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnFusedMatMulSigmoid的第一段接口，计算workspace大小。
 * @domain aclnn_ops_infer
 * 算子功能：y = sigmoid(x1 @ x2 + bias)，支持Ascend 950和Ascend 350。
 * @param [in] x1: ND格式二维Tensor，shape为[M, K]，支持FLOAT16、BFLOAT16。
 * @param [in] x2: ND格式二维Tensor，shape为[K, N]，数据类型与x1一致。
 * @param [in] bias: 可选偏置，shape为[N]或[1, N]，数据类型为FLOAT或与x1一致。
 * @param [out] y: ND格式二维Tensor，shape为[M, N]，数据类型与x1一致。
 * 输入输出支持非连续Tensor，非空输出要求K大于0。
 * @param [out] workspaceSize: 返回device侧workspace大小。
 * @param [out] executor: 返回包含算子计算流程的执行器。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnFusedMatMulSigmoidGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2,
                                                              const aclTensor* bias, aclTensor* y,
                                                              uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnFusedMatMulSigmoid的第二段接口，执行计算。
 * @param [in] workspace: device侧workspace地址。
 * @param [in] workspaceSize: 第一段接口返回的workspace大小。
 * @param [in] executor: 算子执行器。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnFusedMatMulSigmoid(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                              aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_ACLNN_FUSED_MAT_MUL_SIGMOID_H_
