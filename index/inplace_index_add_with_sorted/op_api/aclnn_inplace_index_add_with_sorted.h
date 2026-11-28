/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_INPLACE_INDEX_ADD_WITH_SORTED_H_
#define OP_API_INC_INPLACE_INDEX_ADD_WITH_SORTED_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Accumulate contiguous FP32 source slices into self along axis 1 on Ascend 950.
 * Source and destination have shape [1,N,768] and [1,I,768], with dynamic
 * N and I. sortedIndices is a prevalidated, nondecreasing INT32 or INT64
 * vector of length N. An empty source leaves the destination unchanged.
 * The source and indices must not alias self.
 */
ACLNN_API aclnnStatus aclnnInplaceIndexAddWithSortedGetWorkspaceSize(
    aclTensor* self, int64_t dim, const aclTensor* sortedIndices, const aclTensor* source,
    uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnInplaceIndexAddWithSorted(
    void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif
#endif
