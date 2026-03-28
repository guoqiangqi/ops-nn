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
 * 我们正常的版权申明，下面是我们的备注
 *
 * NOTE: Portions of this code were AI-generated and have been
 * technically reviewed for functional accuracy and security
 */ 

#ifndef ACLNN_SOFT_MARGIN_LOSS_GRAD_H
#define ACLNN_SOFT_MARGIN_LOSS_GRAD_H

#include "acl/acl.h"
#include "acl/acl_op.h"
#include "aclnn/acl_meta.h"

#ifdef __cplusplus
extern "C" {
#endif

aclError aclnnSoftMarginLossGradGetWorkspaceSize(
    const aclTensor* grad_output,
    const aclTensor* predict,
    const aclTensor* target,
    int64_t reduction,
    aclTensor* grad_input,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclError aclnnSoftMarginLossGrad(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_SOFT_MARGIN_LOSS_GRAD_H
