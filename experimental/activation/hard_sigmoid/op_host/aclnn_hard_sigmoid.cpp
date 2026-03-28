/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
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

/*!
 * \file aclnn_hard_sigmoid.cpp
 * \brief aclnnHardSigmoid 接口实现
 */

#include "aclnn_hard_sigmoid.h"
#include "acl/acl_op_compiler.h"

aclError aclnnHardSigmoidGetWorkspaceSize(
    const aclTensor* x,
    aclTensor* out,
    uint64_t* workspaceSize,
    aclOpExecutor** executor)
{
    if (x == nullptr || out == nullptr || workspaceSize == nullptr || executor == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    // 创建算子描述
    const char* opType = "HardSigmoid";
    aclopAttr* attr = aclopCreateAttr();
    if (attr == nullptr) {
        return ACL_ERROR_INTERNAL_ERROR;
    }

    // 创建 executor
    *executor = aclCreateOpExecutor(opType, 1, &x, 1, &out, attr);
    aclopDestroyAttr(attr);

    if (*executor == nullptr) {
        return ACL_ERROR_INTERNAL_ERROR;
    }

    // 获取 workspace 大小
    aclError ret = aclGetOpExecutorWorkspaceSize(*executor, workspaceSize);
    if (ret != ACL_SUCCESS) {
        aclDestroyOpExecutor(*executor);
        *executor = nullptr;
        return ret;
    }

    return ACL_SUCCESS;
}

aclError aclnnHardSigmoid(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream)
{
    if (executor == nullptr) {
        return ACL_ERROR_INVALID_PARAM;
    }

    // 执行算子
    aclError ret = aclRunOpExecutor(executor, workspace, workspaceSize, stream);

    // 销毁 executor
    aclDestroyOpExecutor(executor);

    return ret;
}
