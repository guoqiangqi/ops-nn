/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_DUAL_MATMUL_ADD_H
#define ACLNN_DUAL_MATMUL_ADD_H

#include "aclnn/aclnn_base.h"

aclnnStatus aclnnDualMatmulAddGetWorkspaceSize(
    const aclTensor* x,
    const aclTensor* wHigh,
    const aclTensor* wLow,
    double scale,
    bool transposeX,
    bool transposeW,
    int64_t yDtype,
    const aclTensor* result,
    uint64_t* workspaceSize,
    aclOpExecutor** executor);

aclnnStatus aclnnDualMatmulAdd(
    void* workspace,
    uint64_t workspaceSize,
    aclOpExecutor* executor,
    aclrtStream stream);

#endif // ACLNN_DUAL_MATMUL_ADD_H
