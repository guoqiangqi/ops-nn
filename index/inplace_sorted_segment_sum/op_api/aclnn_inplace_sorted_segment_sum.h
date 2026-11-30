/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_INPLACE_SORTED_SEGMENT_SUM_H_
#define OP_API_INC_INPLACE_SORTED_SEGMENT_SUM_H_

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Accumulate contiguous FP32, FP16 or BF16 source slices into self by sorted segment ID on Ascend 950.
 * Source and destination have shape [B,N,C] and [B,I,C], respectively. sortedIndices is a prevalidated, nondecreasing
 * INT32 or INT64 vector of length N. An empty source leaves the destination unchanged. The source and indices must not
 * alias self.
 */
ACLNN_API aclnnStatus aclnnInplaceSortedSegmentSumGetWorkspaceSize(aclTensor* self, const aclTensor* source,
                                                                   const aclTensor* sortedIndices,
                                                                   uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnInplaceSortedSegmentSum(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                   aclrtStream stream);

#ifdef __cplusplus
}
#endif
#endif
