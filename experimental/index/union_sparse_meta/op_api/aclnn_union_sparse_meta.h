/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#ifndef OP_API_INC_ACLNN_UNION_SPARSE_META_H
#define OP_API_INC_ACLNN_UNION_SPARSE_META_H

#include "aclnn/aclnn_base.h"
#include "aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

ACLNN_API aclnnStatus aclnnUnionSparseMetaGetWorkspaceSize(
    const aclTensor* sparseIdx, const aclTensor* sparseCount, const aclTensor* cuSqlenQ,
    const aclTensor* cuSqlenKv, const aclTensor* seqUsedQ, const aclTensor* seqUsedKv,
    int64_t blockX, int64_t blockY, int64_t unionSize, bool isCausal, int64_t maxUnionSparseCount,
    int64_t numQUnionGroups, int64_t maxLogicalBlocks, aclTensor* unionSparseIdx,
    aclTensor* unionSparseCount, aclTensor* exactMask, uint64_t* workspaceSize, aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnUnionSparseMeta(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
