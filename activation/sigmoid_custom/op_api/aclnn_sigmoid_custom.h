/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_SIGMOID_CUSTOM_H_
#define OP_API_INC_SIGMOID_CUSTOM_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnSigmoidCustom first-phase API: compute workspace size.
 * @domain aclnn_ops_infer
 *
 * Computes: y = 1 / (1 + exp(-x))
 * @param [in] self: input aclTensor on NPU, supports FLOAT, FLOAT16, BF16, INT8, UINT8, ND format.
 * @param [in] out: output aclTensor on NPU, same shape and dtype as self.
 * @param [out] workspaceSize: workspace size to allocate on NPU device.
 * @param [out] executor: op executor containing computation flow.
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnSigmoidCustomGetWorkspaceSize(const aclTensor* self, aclTensor* out,
                                                          uint64_t* workspaceSize, aclOpExecutor** executor);

/**
 * @brief aclnnSigmoidCustom second-phase API: execute computation.
 * @param [in] workspace: NPU device workspace memory.
 * @param [in] workspaceSize: workspace size from first-phase API.
 * @param [in] executor: op executor.
 * @param [in] stream: acl stream.
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnSigmoidCustom(void* workspace, uint64_t workspaceSize,
                                          aclOpExecutor* executor, const aclrtStream stream);

/**
 * @brief aclnnInplaceSigmoidCustom first-phase API: compute workspace size for in-place operation.
 * @domain aclnn_ops_infer
 *
 * Computes in-place: self = 1 / (1 + exp(-self))
 * @param [in] selfRef: input/output aclTensor on NPU.
 * @param [out] workspaceSize: workspace size to allocate on NPU device.
 * @param [out] executor: op executor containing computation flow.
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnInplaceSigmoidCustomGetWorkspaceSize(aclTensor* selfRef, uint64_t* workspaceSize,
                                                                 aclOpExecutor** executor);

/**
 * @brief aclnnInplaceSigmoidCustom second-phase API: execute in-place computation.
 * @param [in] workspace: NPU device workspace memory.
 * @param [in] workspaceSize: workspace size from first-phase API.
 * @param [in] executor: op executor.
 * @param [in] stream: acl stream.
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnInplaceSigmoidCustom(void* workspace, uint64_t workspaceSize,
                                                  aclOpExecutor* executor, const aclrtStream stream);

/**
 * @brief aclnnSigmoidCustomAdd first-phase API: fused sigmoid + add, compute workspace size.
 * @domain aclnn_ops_infer
 *
 * Computes: y = sigmoid(x) + bias
 * @param [in] self: input aclTensor on NPU.
 * @param [in] bias: bias aclTensor on NPU, same shape as self.
 * @param [in] out: output aclTensor on NPU, same shape and dtype as self.
 * @param [out] workspaceSize: workspace size to allocate on NPU device.
 * @param [out] executor: op executor containing computation flow.
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnSigmoidCustomAddGetWorkspaceSize(const aclTensor* self, const aclTensor* bias,
                                                             aclTensor* out, uint64_t* workspaceSize,
                                                             aclOpExecutor** executor);

/**
 * @brief aclnnSigmoidCustomAdd second-phase API: execute fused sigmoid+add computation.
 * @param [in] workspace: NPU device workspace memory.
 * @param [in] workspaceSize: workspace size from first-phase API.
 * @param [in] executor: op executor.
 * @param [in] stream: acl stream.
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnSigmoidCustomAdd(void* workspace, uint64_t workspaceSize,
                                              aclOpExecutor* executor, const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_SIGMOID_CUSTOM_H_
