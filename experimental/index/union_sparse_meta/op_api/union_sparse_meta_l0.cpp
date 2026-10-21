/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#include "union_sparse_meta_l0.h"

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"

using namespace op;

namespace l0op {
OP_TYPE_REGISTER(UnionSparseMeta);

UnionSparseMetaOutputs UnionSparseMeta(
    const aclTensor* sparseIdx, const aclTensor* sparseCount, const aclTensor* cuSqlenQ,
    const aclTensor* cuSqlenKv, const aclTensor* seqUsedQ, const aclTensor* seqUsedKv,
    int64_t blockX, int64_t blockY, int64_t unionSize, bool isCausal, int64_t maxUnionSparseCount,
    int64_t numQUnionGroups, int64_t maxLogicalBlocks, aclOpExecutor* executor)
{
    L0_DFX(UnionSparseMeta, sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv, blockX, blockY,
           unionSize, isCausal, maxUnionSparseCount, numQUnionGroups, maxLogicalBlocks);
    const auto heads = sparseIdx->GetViewShape().GetDim(0);
    Shape unionShape({heads, numQUnionGroups, maxUnionSparseCount});
    Shape countShape({heads, numQUnionGroups});
    Shape maskShape({heads, numQUnionGroups, maxUnionSparseCount * blockY});
    const aclTensor* unionIdx = executor->AllocTensor(unionShape, DataType::DT_INT32, Format::FORMAT_ND);
    const aclTensor* unionCount = executor->AllocTensor(countShape, DataType::DT_INT32, Format::FORMAT_ND);
    const aclTensor* exactMask = executor->AllocTensor(maskShape, DataType::DT_INT32, Format::FORMAT_ND);
    if (unionIdx == nullptr || unionCount == nullptr || exactMask == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "UnionSparseMeta alloc output failed.");
        return UnionSparseMetaOutputs{nullptr, nullptr, nullptr};
    }
    const auto ret = ADD_TO_LAUNCHER_LIST_AICORE(
        UnionSparseMeta, OP_INPUT(sparseIdx, sparseCount, cuSqlenQ, cuSqlenKv, seqUsedQ, seqUsedKv),
        OP_OUTPUT(unionIdx, unionCount, exactMask),
        OP_ATTR(blockX, blockY, unionSize, isCausal, maxUnionSparseCount, numQUnionGroups, maxLogicalBlocks));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "UnionSparseMeta ADD_TO_LAUNCHER_LIST_AICORE failed.");
        return UnionSparseMetaOutputs{nullptr, nullptr, nullptr};
    }
    return {unionIdx, unionCount, exactMask};
}
} // namespace l0op
