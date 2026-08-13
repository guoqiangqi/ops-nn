/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UNSORTED_SEGMENT_STRUCT_H
#define UNSORTED_SEGMENT_STRUCT_H

#include <cstdint>
#include "kernel_tiling/kernel_tiling.h"

namespace UnsortedSegment {

struct UnsortedSegmentSimtTilingData {
    uint64_t inputOuterDim;  // totalSampleNum_
    uint64_t outputOuterDim; // segmentNum_
    uint64_t innerDim;
    uint64_t maxThread;
};

struct UnsortedSegmentSortSimtTilingData {
    uint64_t inputOuterDim;
    uint64_t outputOuterDim;
    uint64_t innerDim;
    uint64_t maxIndexNum;
    uint64_t oneCoreUbLoopTimes;
    uint64_t tailCoreUbLoopTimes;
    uint64_t maxThread;
    uint64_t usedCoreNum;
    uint64_t sortTmpSize;
    uint64_t tailIndexNum;
    uint64_t narrowSortKey;
};

struct UnsortedSegmentSimdSplitColTilingData {
    uint64_t inputOuterDim;
    uint64_t outputOuterDim;
    uint64_t innerDim;
    uint64_t normBlockData;
    uint64_t tailBlockData;
    uint64_t baseS;
    uint64_t baseA;
};

// prod v10: SplitCol input 行分核(整数专用)。仅 UnsortedSegmentProd 使用,
// max/min/sum 不引用本结构体。
struct UnsortedSegmentProdInputPartTilingData {
    uint64_t inputOuterDim;
    uint64_t outputOuterDim;
    uint64_t innerDim;
    uint64_t normRowNum;   // 每核负责的 input 行数
    uint64_t baseS;        // 单次 CopyIn 的 input 行数
    uint64_t partCoreNum;  // stage1 实际产出部分积的核数(= merge 需累乘的份数)
    uint64_t mergeNormNum; // stage2 每核负责的 output 元素数(innerAlign 的整数倍)
    uint64_t mergeChunk;   // stage2 单次 merge 的元素数(innerAlign 的整数倍)
};

struct UnsortedSegmentSimdNonSortTilingData {
    uint64_t inputOuterDim;
    uint64_t outputOuterDim;
    uint64_t innerDim;
    uint64_t sTileNum;
    uint64_t aTileNum;
    uint64_t normBlockS;
    uint64_t tailBlockS;
    uint64_t normBlockA;
    uint64_t tailBlockA;
    uint64_t baseS;
    uint64_t baseA;
    uint64_t usedCoreNum;
};

struct UnsortedSegmentSimdDynSortTilingData {
    uint64_t outputOuterDim;
    uint64_t innerDim;
    uint64_t sTileNum;
    uint64_t aTileNum;
    uint64_t normBlockS;
    uint64_t tailBlockS;
    uint64_t normBlockA;
    uint64_t tailBlockA;
    uint64_t baseS;
    uint64_t baseA;
    uint64_t sortBaseS;
    uint64_t sortBaseA;
    int64_t sortSharedBufSize;
    uint64_t idCastMode;
};

struct UnsortedSegmentOutFlTilingData {
    uint64_t inputOuterDim;
    uint64_t outputOuterDim;
    uint64_t innerDim;
    uint64_t maxIndexNum;
    uint64_t oneCoreUbLoopTimes;
    uint64_t rowNumUb;
    uint64_t parallelNum;
    uint64_t oneRowOutNumAlign;
    uint64_t accStride;
};

// prod v13: segment 排序归约(全局并行归并排序 + 每核连续段累乘)。仅 UnsortedSegmentProd 使用,
// max/min/sum 不引用本结构体。语义: 按 segment_ids 全局排序后, 每核按 count-balanced 位置区间
// 拥有若干 segment, 对各自 segment 的 input 行整行连乘, 独占写 output(零 CAS)。
struct UnsortedSegmentProdSegmentSortTilingData {
    uint64_t blockNum;            // 实际使用的核数
    uint64_t blockTilingSize;     // 每个前置核负责的 x 元素数 = perCoreRows × innerDim
    uint64_t tailBlockTilingSize; // 末核负责的 x 元素数
    uint64_t innerDim;            // 每个 segment 的元素数(x/output 的行宽)
    uint64_t outputOuterDim;      // output 行数(= segment 数, 亦为 segment_id 上界)
};

} // namespace UnsortedSegment
#endif
