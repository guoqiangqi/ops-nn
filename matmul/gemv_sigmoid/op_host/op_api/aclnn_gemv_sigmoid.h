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
 * \file aclnn_gemv_sigmoid.h
 * \brief
 */

#ifndef OP_API_INC_LEVEL2_ACLNN_GEMV_SIGMOID_H_
#define OP_API_INC_LEVEL2_ACLNN_GEMV_SIGMOID_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnGemvSigmoid的第一段接口，计算workspace大小。
 * @domain aclnn_ops_infer
 *
 * 算子功能：out = sigmoid(x @ weight)，支持Ascend 950和Ascend 350。
 * @param [in] x: device侧的aclTensor，BFLOAT16类型，ND格式，shape为[N, K]，支持非连续Tensor。
 * @param [in] weight: device侧的aclTensor，BFLOAT16类型，ND格式，shape为[K]，支持非连续Tensor。
 * @param [out] out: device侧的aclTensor，FLOAT类型，ND格式，shape为[N]，支持非连续Tensor。
 * @param [out] workspaceSize: 返回需要在device侧申请的workspace大小。
 * @param [out] executor: 返回包含算子计算流程的执行器。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnGemvSigmoidGetWorkspaceSize(const aclTensor* x, const aclTensor* weight, aclTensor* out,
                                                       uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnGemvSigmoid的第二段接口，执行融合矩阵向量乘和sigmoid计算。
 * @param [in] workspace: device侧的workspace内存地址。
 * @param [in] workspaceSize: 第一段接口返回的workspace大小。
 * @param [in] executor: 包含算子计算流程的执行器。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
ACLNN_API aclnnStatus aclnnGemvSigmoid(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                       aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_LEVEL2_ACLNN_GEMV_SIGMOID_H_
