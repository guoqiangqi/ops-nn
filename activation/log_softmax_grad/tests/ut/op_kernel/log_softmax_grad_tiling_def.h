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
 * \file log_softmax_grad_tiling_def.h
 * \brief Tiling data definition for log_softmax_grad kernel UT
 */

#ifndef LOG_SOFTMAX_GRAD_TILING_DEF_H_
#define LOG_SOFTMAX_GRAD_TILING_DEF_H_

#include "kernel_tiling/kernel_tiling.h"

#define __CCE_UT_TEST__

#pragma pack(push, 8)
struct alignas(8) SoftmaxGradARSmallRTilingData {
    int64_t totalA0Len = 0;
    int64_t totalRLen = 0;
    int64_t tileA0Outer = 0;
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
    void set_tileA0Outer(int64_t v)
    {
        tileA0Outer = v;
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
struct alignas(8) SoftmaxGradARTilingData {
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
struct alignas(8) SoftmaxGradARRecomputeTilingData {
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
struct alignas(8) SoftmaxGradARATilingData {
    int64_t totalRLen = 0;
    int64_t totalA0Len = 0;
    int64_t totalTiles = 0;
    int64_t tilesPerCore = 0;
    int64_t tileA0Outer = 0;
    int64_t tileA0Len = 0;
    int64_t tileA0Tail = 0;
    int64_t a1Outer = 0;
    int64_t a1Inner = 0;
    int64_t a1Tail = 0;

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
    void set_a1Outer(int64_t v)
    {
        a1Outer = v;
    }
    void set_a1Inner(int64_t v)
    {
        a1Inner = v;
    }
    void set_a1Tail(int64_t v)
    {
        a1Tail = v;
    }
};
#pragma pack(pop)

#pragma pack(push, 8)
struct alignas(8) SoftmaxGradARARecomputeTilingData {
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

#endif