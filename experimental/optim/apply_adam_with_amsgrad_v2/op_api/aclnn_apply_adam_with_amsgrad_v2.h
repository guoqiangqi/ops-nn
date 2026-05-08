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
 * @file aclnn_apply_adam_with_amsgrad_v2.h
 * @brief ACLNN L2 API declaration for ApplyAdamWithAmsgradV2
 *
 * Two-stage interface:
 * - aclnnApplyAdamWithAmsgradV2GetWorkspaceSize: compute workspace size, create executor
 * - aclnnApplyAdamWithAmsgradV2: execute computation
 *
 * The six scalar parameters (beta1Power, beta2Power, lr, beta1, beta2, epsilon)
 * are passed as aclScalar (refactored from the original aclTensor[1] design in
 * the canonical TF/REG_OP schema).
 */

#ifndef ACLNN_APPLY_ADAM_WITH_AMSGRAD_V2_H_
#define ACLNN_APPLY_ADAM_WITH_AMSGRAD_V2_H_

#include "aclnn/aclnn_base.h"

#ifndef ACLNN_API
#define ACLNN_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnApplyAdamWithAmsgradV2GetWorkspaceSize(
    const aclTensor *var,
    const aclTensor *m,
    const aclTensor *v,
    const aclTensor *vhat,
    const aclScalar *beta1Power,
    const aclScalar *beta2Power,
    const aclScalar *lr,
    const aclScalar *beta1,
    const aclScalar *beta2,
    const aclScalar *epsilon,
    const aclTensor *grad,
    aclTensor *varOut,
    aclTensor *mOut,
    aclTensor *vOut,
    aclTensor *vhatOut,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

ACLNN_API aclnnStatus aclnnApplyAdamWithAmsgradV2(
    void *workspace,
    uint64_t workspaceSize,
    aclOpExecutor *executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_APPLY_ADAM_WITH_AMSGRAD_V2_H_
