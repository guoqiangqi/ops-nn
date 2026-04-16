/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */

/**
 * @file aclnn_apply_add_sign.h
 * @brief ACLNN L2 API declaration for ApplyAddSign
 *
 * Two-phase ACLNN interface:
 * - aclnnApplyAddSignGetWorkspaceSize: compute workspace size, create executor
 * - aclnnApplyAddSign: execute computation
 *
 * var and m are inplace operations -- output writes back to input tensor address.
 */

#ifndef ACLNN_APPLY_ADD_SIGN_H_
#define ACLNN_APPLY_ADD_SIGN_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute workspace size for aclnnApplyAddSign
 * @param var [in/out] Weight variable tensor (inplace)
 * @param m [in/out] Momentum tensor (inplace)
 * @param lr [in] Learning rate scalar
 * @param signDecay [in] Sign decay rate scalar
 * @param alpha [in] Base scaling factor scalar
 * @param beta [in] Exponential decay rate scalar
 * @param grad [in] Gradient tensor
 * @param workspaceSize [out] Required workspace size
 * @param executor [out] Executor handle
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnApplyAddSignGetWorkspaceSize(
    const aclTensor *var,
    const aclTensor *m,
    const aclScalar *lr,
    const aclScalar *signDecay,
    const aclScalar *alpha,
    const aclScalar *beta,
    const aclTensor *grad,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief Execute ApplyAddSign computation
 * @param workspace [in] Workspace memory address
 * @param workspaceSize [in] Workspace size
 * @param executor [in] Executor handle
 * @param stream [in] ACL stream
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnApplyAddSign(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_APPLY_ADD_SIGN_H_
