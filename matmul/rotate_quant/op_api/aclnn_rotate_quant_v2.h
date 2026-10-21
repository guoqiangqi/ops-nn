/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef ACLNN_ROTATE_QUANT_V2_H
#define ACLNN_ROTATE_QUANT_V2_H
#include "aclnn/acl_meta.h"
#ifdef __cplusplus
extern "C" {
#endif

// groupList: optional device int64[E], 1 <= E <= 1024.
// groupListType: 0 = cumulative M ends, 1 = M counts.
// Grouped mode requires Ascend950, x[M,N], rotation[E,K,K] or [E,N/K,K,K].
// Outputs y[M,N], scale[M,ceil(N/64),2] retain their uncovered rows.
// A null groupList preserves the original RotateQuant semantics.
__attribute__((visibility("default"))) aclnnStatus aclnnRotateQuantV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* rotation, const aclTensor* alpha, const aclTensor* groupList,
    int64_t groupListType, int64_t axis, char* roundMode, int64_t scaleAlg, double dstTypeMax,
    bool trans, aclTensor* yOut, aclTensor* scaleOut, uint64_t* workspaceSize, aclOpExecutor** executor);

__attribute__((visibility("default"))) aclnnStatus aclnnRotateQuantV2(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif
#endif // ACLNN_ROTATE_QUANT_V2_H
