/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#ifndef UNION_SPARSE_META_L0_H
#define UNION_SPARSE_META_L0_H

#include <array>

#include "opdev/op_executor.h"

namespace l0op {
using UnionSparseMetaOutputs = std::array<const aclTensor*, 3>;

UnionSparseMetaOutputs UnionSparseMeta(
    const aclTensor* sparseIdx, const aclTensor* sparseCount, const aclTensor* cuSqlenQ,
    const aclTensor* cuSqlenKv, const aclTensor* seqUsedQ, const aclTensor* seqUsedKv,
    int64_t blockX, int64_t blockY, int64_t unionSize, bool isCausal, int64_t maxUnionSparseCount,
    int64_t numQUnionGroups, int64_t maxLogicalBlocks, aclOpExecutor* executor);
} // namespace l0op

#endif
