/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_norm_grad_v3_tiling_def.h
 * \brief
 */

#ifndef __BATCH_NORM_GRAD_V3_TILING_H__
#define __BATCH_NORM_GRAD_V3_TILING_H__

#include <cstdint>
#include <cstring>
#include "kernel_tiling/kernel_tiling.h"

#define DTYPE_DY float_t
#define DTYPE_WEIGHT float_t
#define DTYPE_RUNNING_VAR float_t
#define DTYPE_SAVE_MEAN float_t
#define __CCE_UT_TEST__

#pragma pack(1)

struct BatchNormGradV3BaseTilingData {
    int64_t r1Dim;
    int64_t aDim;
    int64_t r0Dim;
    int64_t rAlign;
    int64_t blockNum;
    int64_t tailBlockNum;
    int64_t formerBlockDim;
    int64_t tailBlockDim;
};

struct BatchNormGradV3BinaryAddTilingData {
    int64_t binaryAddQuotient;
    int64_t binaryAddk;
    int64_t binaryAddLastNum;
};

struct BatchNormGradV3RARFullLoadTilingData {
    BatchNormGradV3BaseTilingData baseTilingData;
    BatchNormGradV3BinaryAddTilingData binaryAddTilingData;
    int64_t formerUbDim;
    int64_t ubLoopOfFormerBlock;
    int64_t ubTailOfFormerBlock;
    int64_t ubLoopOfTailBlock;
    int64_t ubTailOfTailBlock;
    int64_t outputMask;
};

struct BatchNormGradV3RARRecomputeTilingData {
    BatchNormGradV3BaseTilingData baseTilingData;
    BatchNormGradV3BinaryAddTilingData generalBinAddTilingData;
    BatchNormGradV3BinaryAddTilingData tailBinAddTilingData;
    int64_t ubRDimFactor;
    int64_t ubRDimFactorAlign;
    int64_t ubRDimLoopNum;
    int64_t ubRDimTail;
    int64_t ubRDimTailFactor;
    int64_t ubRDimTailFactorAlign;
    int64_t ubRDimTailLoopNum;
    int64_t ubRDimTailTail;
    int64_t ubRDimTailTailFactor;
    int64_t ubRDimTailTailFactorAlign;
    int64_t ubRDimTailTailLoopNum;
    int64_t outputMask;
};

struct BatchNormGradV3RAFullLoadTilingData {
    BatchNormGradV3BaseTilingData baseTilingData;
    BatchNormGradV3BinaryAddTilingData binaryAddTilingData;
    int64_t numBlocks;
    int64_t mainBlockFactor;
    int64_t tailBlockFactor;
    int64_t mainBlockCount;
    int64_t tailBlockCount;
    int64_t mainALoopFactor;
    int64_t mainALoopFactorAligned;
    int64_t tailALoopFactor;
    int64_t tailALoopFactorAligned;
    int64_t foldLoopStep1;
    int64_t foldLoopOffset1;
    int64_t foldLoopStep2;
    int64_t foldLoopOffset2;
    int64_t foldLoopStep3;
    int64_t foldLoopOffset3;
    int64_t reduceRecursionLoop;
    int64_t reduceLoopTimes;
    int64_t outputMask;
};

struct BatchNormGradV3RARecomputeTilingData {
    BatchNormGradV3BaseTilingData baseTilingData;
    BatchNormGradV3BinaryAddTilingData binaryAddTilingData;
    int64_t numBlocks;
    int64_t mainBlockFactor;
    int64_t tailBlockFactor;
    int64_t mainBlockCount;
    int64_t tailBlockCount;
    int64_t aLoopFactor;
    int64_t aLoopFactorAligned;
    int64_t rLoopFactor;
    int64_t rLoopTimes;
    int64_t rLoopTail;
    int64_t binaryFoldPoint;
    int64_t binaryBlockCount;
    int64_t binaryTailBlock;
    int64_t cacheBufferCount;
    float reciprocal;
    int64_t outputMask;
};

struct BatchNormGradV3RARSplitCoreR1TilingData {
    BatchNormGradV3BaseTilingData baseTilingData;
    int64_t r1Dim;
    int64_t aDim;
    int64_t aDimAligned;
    int64_t r0Dim;
    int64_t usedCoreNums;
    int64_t r1Inner;
    int64_t r1Tail;
    int64_t r0InnerStg0;
    int64_t r0OuterStg0;
    int64_t r0TailStg0;
    int64_t r0TailAlignedStg0;
    int64_t r1InnerInnerStg0;
    int64_t r1InnerOuterStg0;
    int64_t r1InnerTailStg0;
    int64_t r1TailOuterStg0;
    int64_t r1TailTailStg0;
    int64_t aInnerStg0;
    int64_t aInnerAlignedStg0;
    int64_t aOuterStg0;
    int64_t aTailStg0;
    int64_t aInnerStg1;
    int64_t aOuterStg1;
    int64_t aTailStg1;
    int64_t r0InnerStg2;
    int64_t r0OuterStg2;
    int64_t r0TailStg2;
    int64_t r0TailAlignedStg2;
    int64_t r1InnerInnerStg2;
    int64_t r1InnerOuterStg2;
    int64_t r1InnerTailStg2;
    int64_t r1TailOuterStg2;
    int64_t r1TailTailStg2;
    int64_t aInnerStg2;
    int64_t aInnerAlignedStg2;
    int64_t aOuterStg2;
    int64_t aTailStg2;
    int64_t binAddBasicBlockLoop;
    int64_t binAddMainFoldCount;
    int64_t binAddCacheBufferCount;
    int64_t binAddResultCacheID;
    int64_t lastCoreBinAddBasicBlockLoop;
    int64_t lastCoreBinAddMainFoldCount;
    int64_t lastCoreBinAddResultCacheID;
    int64_t outputMask;
};

struct BatchNormGradV3RASplitRTilingData {
    int64_t rDim;
    int64_t aDim;
    int64_t usedCoreNum;
    int64_t rLoopFactor;
    int64_t blockFactor;
    int64_t tailBlockFactor;
    int64_t binaryBlockCnt;
    int64_t binaryFoldPoint;
    int64_t binaryBlockTail;
    int64_t lastCoreBlockCnt;
    int64_t lastCoreFoldPoint;
    int64_t lastCoreLoopTail;
    int64_t aFactor;
    int64_t aFactorAlign;
    int64_t aFactorTail;
    int64_t aLoopTimes;
    int64_t dxLoopFactor;
    int64_t dxLoopTail;
    int64_t dxLoopTimes;
    int64_t dxLastCoreFactor;
    int64_t dxLastCoreTail;
    int64_t dxLastCoreTimes;
    int64_t cacheBuffCnt;
    int64_t outputMask;
};

struct BatchNormGradV3InferChannelLastTilingData {
    int64_t totalTiles;
    int64_t tilesPerCore;
    int64_t usedCoreNums;
    int64_t totalALen;
    int64_t aOuter;
    int64_t bOuter;
    int64_t tileBlockALen;
    int64_t tileBlockATail;
    int64_t tileBlockAPaddingNum;
    int64_t tileBlockBLen;
    int64_t tileBlockBTail;
    float epsilon;
    int64_t outputMask;
};

struct BatchNormGradV3InferTilingData {
    int64_t totalTiles;
    int64_t tilesPerCore;
    int64_t usedCoreNums;
    int64_t totalB0Len;
    int64_t totalALen;
    int64_t totalB1Len;
    int64_t b0Outer;
    int64_t aOuter;
    int64_t b1Outer;
    int64_t tileBlockB0Len;
    int64_t tileBlockB0Tail;
    int64_t tileBlockALen;
    int64_t tileBlockATail;
    int64_t tileBlockB1Len;
    int64_t tileBlockB1Tail;
    int64_t tileBlockAPaddingNum;
    float epsilon;
    int64_t outputMask;
};

struct BatchNormGradV3EmptyTilingData {
    int64_t usedCoreNum;
    int64_t rowsPerCore;
    int64_t rowsPerTailCore;
    int64_t tailCoreStartIndex;
    int64_t rowsPerLoop;
};


#pragma pack()

template <typename T>
inline void InitTilingData(uint8_t* tiling, T* const_data)
{
    memcpy(const_data, tiling, sizeof(T));
};

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingData<tiling_struct>(tiling_arg, &tiling_data)

#endif
