/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OP_API_INC_ACLNN_UNION_SPARSE_GEN_H
#define OP_API_INC_ACLNN_UNION_SPARSE_GEN_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

// INT64 cu prefixes select variable storage independently; INT32 seqUsed gives effective lengths.
// Without cuQ, seqUsedQ and maxQSeqlen > 0 are required, with T=B*maxQSeqlen.
// Without cuKv, seqUsedKv is required. Both max attrs must be >=-1; positive maxQ bounds effective Q.
ACLNN_API aclnnStatus aclnnUnionSparseGenGetWorkspaceSize(
    const aclTensor* sparseBlockIdx, const aclTensor* sparseBlockCount, const aclTensor* cuSqlenQOptional,
    const aclTensor* cuSqlenKvOptional, const aclTensor* seqUsedQOptional, const aclTensor* seqUsedKvOptional,
    const aclIntArray* blockShape, int64_t unionSize, int64_t maskType, int64_t maxQSeqlen, int64_t maxKvSeqlen,
    int64_t layoutSparsePattern, bool isInputIdxSorted, int64_t residualBlockMode, int64_t totalqUnionNum,
    int64_t maxLogicalBlocks, aclTensor* unionSparseIdx, aclTensor* unionSparseCount, aclTensor* exactMask,
    uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnUnionSparseGen(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                          aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
