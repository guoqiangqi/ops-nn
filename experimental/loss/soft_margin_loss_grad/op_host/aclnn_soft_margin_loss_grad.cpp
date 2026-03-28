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

#include "aclnn_soft_margin_loss_grad.h"
#include "acl/acl_op_compiler.h"
#include "aclnn/acl_meta.h"

aclError aclnnSoftMarginLossGradGetWorkspaceSize(
    const aclTensor* grad_output,
    const aclTensor* predict,
    const aclTensor* target,
    int64_t reduction,
    aclTensor* grad_input,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    if (grad_output == nullptr || predict == nullptr || target == nullptr ||
        grad_input == nullptr || workspaceSize == nullptr || executor == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    const char* opType = "SoftMarginLossGrad";
    aclopAttr* attr = aclopCreateAttr();
    if (attr == nullptr) {
        return ACL_ERROR_INTERNAL_ERROR;
    }

    aclopSetAttrInt(attr, "reduction", reduction);

    const aclTensor* inputs[] = {grad_output, predict, target};
    *executor = aclCreateOpExecutor(opType, 3, inputs, 1, &grad_input, attr);
    aclopDestroyAttr(attr);

    if (*executor == nullptr) {
        return ACL_ERROR_INTERNAL_ERROR;
    }

    aclError ret = aclGetOpExecutorWorkspaceSize(*executor, workspaceSize);
    if (ret != ACL_SUCCESS) {
        aclDestroyOpExecutor(*executor);
        *executor = nullptr;
        return ret;
    }

    return ACL_SUCCESS;
}

aclError aclnnSoftMarginLossGrad(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    if (executor == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    aclError ret = aclRunOpExecutor(executor, workspace, workspaceSize, stream);
    aclDestroyOpExecutor(executor);

    return ret;
}
