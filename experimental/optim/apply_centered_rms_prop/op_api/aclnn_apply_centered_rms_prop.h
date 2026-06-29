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
 * @file aclnn_apply_centered_rms_prop.h
 * @brief ACLNN L2 API declaration for ApplyCenteredRMSProp
 *
 * Two-stage interface:
 * - aclnnApplyCenteredRMSPropGetWorkspaceSize: compute workspace size, create executor
 * - aclnnApplyCenteredRMSProp: execute computation
 */

#ifndef ACLNN_APPLY_CENTERED_RMS_PROP_H_
#define ACLNN_APPLY_CENTERED_RMS_PROP_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnApplyCenteredRMSPropGetWorkspaceSize(
    const aclTensor *var,
    const aclTensor *mg,
    const aclTensor *ms,
    const aclTensor *mom,
    const aclTensor *lr,
    const aclTensor *rho,
    const aclTensor *momentum,
    const aclTensor *epsilon,
    const aclTensor *grad,
    aclTensor *varOut,
    aclTensor *mgOut,
    aclTensor *msOut,
    aclTensor *momOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnApplyCenteredRMSProp(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_APPLY_CENTERED_RMS_PROP_H_
