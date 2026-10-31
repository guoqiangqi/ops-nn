/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 */

#ifndef UNION_SPARSE_META_TILING_DATA_H
#define UNION_SPARSE_META_TILING_DATA_H

#include <cstdint>

struct UnionSparseMetaCompileInfo {
    int64_t coreNum = 0;
    int64_t ubSize = 0;
};

struct UnionSparseMetaTilingData {
    int64_t batchSize = 0;
    int64_t headCount = 0;
    int64_t totalQ = 0;
    int64_t topK = 0;
    int64_t numGroups = 0;
    int64_t maxLogicalBlocks = 0;
    int64_t bitsetWords = 0;
    int64_t unionCapacity = 0;
    int64_t unionSize = 0;
    int64_t blockY = 0;
    int64_t usedCoreNum = 0;
    int64_t workPerCore = 0;
    int64_t workTail = 0;
    int64_t blockMaskCapacity = 0;
    int64_t blockMaskChunks = 0;
    int64_t useInt32 = 0;
    int64_t threadNum = 0;
    int64_t hasSeqUsedQ = 0;
    int64_t hasSeqUsedKv = 0;
    // SIMD-only UB plan; zero for the SIMT backend.
    int64_t simdInputWindow = 0;
    int64_t simdTileBlocks = 0;
    int64_t simdAlgorithmBytes = 0;
};

#endif
