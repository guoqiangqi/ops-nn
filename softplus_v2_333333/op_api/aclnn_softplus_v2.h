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
 * @file aclnn_softplus_v2.h
 * @brief ACLNN L2 API declaration for SoftplusV2
 *
 * Two-phase interface:
 * - GetWorkspaceSize: compute workspace size, create executor
 * - aclnnSoftplusV2: execute computation
 */

#ifndef ACLNN_SOFTPLUS_V2_H_
#define ACLNN_SOFTPLUS_V2_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Compute workspace size for aclnnSoftplusV2
 * @param x [in] Input tensor
 * @param beta [in] Scaling factor (aclScalar, default 1.0)
 * @param threshold [in] Linearization threshold (aclScalar, default 20.0)
 * @param y [in] Output tensor
 * @param workspaceSize [out] Required workspace size
 * @param executor [out] Op executor
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnSoftplusV2GetWorkspaceSize(
    const aclTensor *x,
    const aclScalar *beta,
    const aclScalar *threshold,
    const aclTensor *y,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

/**
 * @brief Execute SoftplusV2 computation
 * @param workspace [in] Workspace memory
 * @param workspaceSize [in] Workspace size
 * @param executor [in] Op executor
 * @param stream [in] ACL stream
 * @return aclnnStatus
 */
ACLNN_API aclnnStatus aclnnSoftplusV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_SOFTPLUS_V2_H_
