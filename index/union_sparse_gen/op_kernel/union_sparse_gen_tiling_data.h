/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef UNION_SPARSE_GEN_TILING_DATA_H
#define UNION_SPARSE_GEN_TILING_DATA_H

#include <cstdint>

struct UnionSparseGenCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct UnionSparseGenTilingData {
    int64_t batchSize = 0;
    int64_t headCount = 0;
    int64_t totalQ = 0;
    int64_t topK = 0;
    int64_t numGroups = 0;
    int64_t maxLogicalBlocks = 0;
    int64_t unionCapacity = 0;
    int64_t unionSize = 0;
    int64_t blockY = 0;
    int64_t maskType = 0;
    int64_t usedCoreNum = 0;
    int64_t workPerCore = 0;
    int64_t workTail = 0;
    int64_t useInt32 = 0;
    int64_t hasSeqUsedQ = 0;
    int64_t hasSeqUsedKv = 0;
    // SIMD-only UB plan; zero for the SIMT backend.
    int64_t simdInputWindow = 0;
    int64_t simdTileBlocks = 0;
    int64_t simdAlgorithmBytes = 0;
    int64_t isInputIdxSorted = 1;
    int64_t residualBlockMode = 0;
    int64_t hasCuSqlenKv = 1;
};

#endif
