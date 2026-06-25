/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_ACLNN_LOG_SIGMOID_BACKWARD_H_
#define OP_API_ACLNN_LOG_SIGMOID_BACKWARD_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Build the executor for `aclnnLogSigmoidBackward` and return workspace size.
 *
 * @param gradOutput Upstream gradient tensor.
 * @param self Forward input tensor.
 * @param buffer Reserved tensor input kept for interface compatibility.
 * @param gradInput Output gradient tensor.
 * @param workspaceSize Output workspace size in bytes.
 * @param executor Output executor handle for the second-stage launch.
 * @return `ACLNN_SUCCESS` on success, otherwise an ACLNN error code.
 */
ACLNN_API aclnnStatus aclnnLogSigmoidBackwardGetWorkspaceSize(
    const aclTensor *gradOutput,
    const aclTensor *self,
    const aclTensor *buffer,
    aclTensor *gradInput,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief Launch `aclnnLogSigmoidBackward` with the executor created in stage 1.
 *
 * @param workspace Workspace buffer returned by `aclnnLogSigmoidBackwardGetWorkspaceSize`.
 * @param workspaceSize Workspace size in bytes.
 * @param executor Executor returned by `aclnnLogSigmoidBackwardGetWorkspaceSize`.
 * @param stream Runtime stream used to launch the operator.
 * @return `ACLNN_SUCCESS` on success, otherwise an ACLNN error code.
 */
ACLNN_API aclnnStatus aclnnLogSigmoidBackward(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
