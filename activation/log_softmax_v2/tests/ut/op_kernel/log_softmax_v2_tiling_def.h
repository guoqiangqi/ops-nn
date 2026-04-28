/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file log_softmax_v2_tiling_def.h
 * \brief Tiling data definition for log_softmax_v2 kernel UT
 */

#ifndef LOG_SOFTMAX_V2_TILING_DEF_H_
#define LOG_SOFTMAX_V2_TILING_DEF_H_

#include "kernel_tiling/kernel_tiling.h"

#define __CCE_UT_TEST__

#pragma pack(push, 8)
struct alignas(8) SoftmaxV2ArSmallRTilingData {
    int64_t totalA0Len = 0;
    int64_t totalRLen = 0;
    int64_t totalTiles = 0;
    int64_t tilesPerCore = 0;
    int64_t tileA0Len = 0;
    int64_t tileA0Tail = 0;
    int64_t rTileBase = 0;
    int64_t rAligned = 0;

    void set_totalA0Len(int64_t v)
    {
        totalA0Len = v;
    }
    void set_totalRLen(int64_t v)
    {
        totalRLen = v;
    }
    void set_totalTiles(int64_t v)
    {
        totalTiles = v;
    }
    void set_tilesPerCore(int64_t v)
    {
        tilesPerCore = v;
    }
    void set_tileA0Len(int64_t v)
    {
        tileA0Len = v;
    }
    void set_tileA0Tail(int64_t v)
    {
        tileA0Tail = v;
    }
    void set_rTileBase(int64_t v)
    {
        rTileBase = v;
    }
    void set_rAligned(int64_t v)
    {
        rAligned = v;
    }
};
#pragma pack(pop)

#pragma pack(push, 8)
struct alignas(8) SoftmaxV2ARTilingData {
    int64_t a = 0;
    int64_t r = 0;
    int64_t rAligned = 0;
    int64_t ubFactor = 0;
    int64_t aBlockFactor = 0;
    int64_t rLoopCount = 0;

    void set_a(int64_t v)
    {
        a = v;
    }
    void set_r(int64_t v)
    {
        r = v;
    }
    void set_rAligned(int64_t v)
    {
        rAligned = v;
    }
    void set_ubFactor(int64_t v)
    {
        ubFactor = v;
    }
    void set_aBlockFactor(int64_t v)
    {
        aBlockFactor = v;
    }
    void set_rLoopCount(int64_t v)
    {
        rLoopCount = v;
    }
};
#pragma pack(pop)

#pragma pack(push, 8)
struct alignas(8) SoftmaxV2ArRecomputeTilingData {
    int64_t a = 0;
    int64_t r = 0;
    int64_t ubFactor = 0;
    int64_t ubFactorTail = 0;
    int64_t aBlockFactor = 0;
    int64_t aLoopCountCeil = 0;
    int64_t basicBlockLoop = 0;
    int64_t mainFoldCount = 0;

    void set_a(int64_t v)
    {
        a = v;
    }
    void set_r(int64_t v)
    {
        r = v;
    }
    void set_ubFactor(int64_t v)
    {
        ubFactor = v;
    }
    void set_ubFactorTail(int64_t v)
    {
        ubFactorTail = v;
    }
    void set_aBlockFactor(int64_t v)
    {
        aBlockFactor = v;
    }
    void set_aLoopCountCeil(int64_t v)
    {
        aLoopCountCeil = v;
    }
    void set_basicBlockLoop(int64_t v)
    {
        basicBlockLoop = v;
    }
    void set_mainFoldCount(int64_t v)
    {
        mainFoldCount = v;
    }
};
#pragma pack(pop)

#pragma pack(push, 8)
struct alignas(8) SoftmaxV2ARATilingData {
    int64_t totalA1Len = 0;
    int64_t totalRLen = 0;
    int64_t totalA0Len = 0;
    int64_t totalTiles = 0;
    int64_t tilesPerCore = 0;
    int64_t usedCoreNums = 0;
    int64_t a1Outer = 0;
    int64_t tileA1Len = 0;
    int64_t tileA1Tail = 0;
    int64_t a0Outer = 0;
    int64_t tileA0Len = 0;
    int64_t tileA0Tail = 0;
    uint16_t binaryAddK = 0;
    uint16_t binaryAddLast = 0;
    uint16_t binaryAddInnerLoop = 0;
    uint16_t remainderLoopCount = 0;
    uint16_t quotientLoopCount = 0;
    uint16_t remainderTailCount = 0;
    uint32_t remainderOffset = 0;
    uint32_t baseLineOffset = 0;
    uint32_t validNumInXUb = 0;
    uint32_t quotientTailOffset = 0;
    uint32_t remainderTailOffset = 0;
    uint32_t remainderTailOffset0 = 0;
    uint32_t remainderTailOffset1 = 0;
    uint32_t remainderTailOffset2 = 0;
    uint32_t remainderTailOffset3 = 0;
    uint32_t remainderTailOffset4 = 0;
    uint32_t remainderTailOffset5 = 0;
    uint32_t remainderTailOffset6 = 0;
    uint32_t remainderTailOffset7 = 0;

    void set_totalA1Len(int64_t v)
    {
        totalA1Len = v;
    }
    void set_totalRLen(int64_t v)
    {
        totalRLen = v;
    }
    void set_totalA0Len(int64_t v)
    {
        totalA0Len = v;
    }
    void set_totalTiles(int64_t v)
    {
        totalTiles = v;
    }
    void set_tilesPerCore(int64_t v)
    {
        tilesPerCore = v;
    }
    void set_usedCoreNums(int64_t v)
    {
        usedCoreNums = v;
    }
    void set_a1Outer(int64_t v)
    {
        a1Outer = v;
    }
    void set_tileA1Len(int64_t v)
    {
        tileA1Len = v;
    }
    void set_tileA1Tail(int64_t v)
    {
        tileA1Tail = v;
    }
    void set_a0Outer(int64_t v)
    {
        a0Outer = v;
    }
    void set_tileA0Len(int64_t v)
    {
        tileA0Len = v;
    }
    void set_tileA0Tail(int64_t v)
    {
        tileA0Tail = v;
    }
    void set_binaryAddK(uint16_t v)
    {
        binaryAddK = v;
    }
    void set_binaryAddLast(uint16_t v)
    {
        binaryAddLast = v;
    }
    void set_binaryAddInnerLoop(uint16_t v)
    {
        binaryAddInnerLoop = v;
    }
    void set_remainderLoopCount(uint16_t v)
    {
        remainderLoopCount = v;
    }
    void set_quotientLoopCount(uint16_t v)
    {
        quotientLoopCount = v;
    }
    void set_remainderTailCount(uint16_t v)
    {
        remainderTailCount = v;
    }
    void set_remainderOffset(uint32_t v)
    {
        remainderOffset = v;
    }
    void set_baseLineOffset(uint32_t v)
    {
        baseLineOffset = v;
    }
    void set_validNumInXUb(uint32_t v)
    {
        validNumInXUb = v;
    }
    void set_quotientTailOffset(uint32_t v)
    {
        quotientTailOffset = v;
    }
    void set_remainderTailOffset(uint32_t v)
    {
        remainderTailOffset = v;
    }
    void set_remainderTailOffset0(uint32_t v)
    {
        remainderTailOffset0 = v;
    }
    void set_remainderTailOffset1(uint32_t v)
    {
        remainderTailOffset1 = v;
    }
    void set_remainderTailOffset2(uint32_t v)
    {
        remainderTailOffset2 = v;
    }
    void set_remainderTailOffset3(uint32_t v)
    {
        remainderTailOffset3 = v;
    }
    void set_remainderTailOffset4(uint32_t v)
    {
        remainderTailOffset4 = v;
    }
    void set_remainderTailOffset5(uint32_t v)
    {
        remainderTailOffset5 = v;
    }
    void set_remainderTailOffset6(uint32_t v)
    {
        remainderTailOffset6 = v;
    }
    void set_remainderTailOffset7(uint32_t v)
    {
        remainderTailOffset7 = v;
    }
};
#pragma pack(pop)

#pragma pack(push, 8)
struct alignas(8) SoftmaxV2ARARecomputeTilingData {
    int64_t totalRLen = 0;
    int64_t totalA0Len = 0;
    int64_t totalTiles = 0;
    int64_t tilesPerCore = 0;
    int64_t usedCoreNums = 0;
    int64_t tileA0Outer = 0;
    int64_t tileA0Len = 0;
    int64_t tileA0Tail = 0;
    int64_t binAddRFactor = 0;
    int64_t binAddRLoop = 0;
    int64_t binAddRTotalLoop = 0;
    int64_t binAddRTail = 0;
    int64_t binAddBasicBlockLoop = 0;
    int64_t binAddMainFoldCount = 0;
    int64_t binAddCacheBufferCount = 0;
    int64_t binAddResultCacheID = 0;

    void set_totalRLen(int64_t v)
    {
        totalRLen = v;
    }
    void set_totalA0Len(int64_t v)
    {
        totalA0Len = v;
    }
    void set_totalTiles(int64_t v)
    {
        totalTiles = v;
    }
    void set_tilesPerCore(int64_t v)
    {
        tilesPerCore = v;
    }
    void set_usedCoreNums(int64_t v)
    {
        usedCoreNums = v;
    }
    void set_tileA0Outer(int64_t v)
    {
        tileA0Outer = v;
    }
    void set_tileA0Len(int64_t v)
    {
        tileA0Len = v;
    }
    void set_tileA0Tail(int64_t v)
    {
        tileA0Tail = v;
    }
    void set_binAddRFactor(int64_t v)
    {
        binAddRFactor = v;
    }
    void set_binAddRLoop(int64_t v)
    {
        binAddRLoop = v;
    }
    void set_binAddRTotalLoop(int64_t v)
    {
        binAddRTotalLoop = v;
    }
    void set_binAddRTail(int64_t v)
    {
        binAddRTail = v;
    }
    void set_binAddBasicBlockLoop(int64_t v)
    {
        binAddBasicBlockLoop = v;
    }
    void set_binAddMainFoldCount(int64_t v)
    {
        binAddMainFoldCount = v;
    }
    void set_binAddCacheBufferCount(int64_t v)
    {
        binAddCacheBufferCount = v;
    }
    void set_binAddResultCacheID(int64_t v)
    {
        binAddResultCacheID = v;
    }
};
#pragma pack(pop)

template <typename T>
inline void InitTilingData(uint8_t* tiling, T* const_data)
{
    memcpy(const_data, tiling, sizeof(T));
};

#define GET_TILING_DATA_WITH_STRUCT(tiling_struct, tiling_data, tiling_arg) \
    tiling_struct tiling_data;                                              \
    InitTilingData<tiling_struct>(tiling_arg, &tiling_data)

#endif // LOG_SOFTMAX_V2_TILING_DEF_H_