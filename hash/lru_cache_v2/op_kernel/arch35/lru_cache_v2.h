/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lru_cache_v2.h
 * \brief
 */

#ifndef LRU_CACHE_V2_KERNEL_H_
#define LRU_CACHE_V2_KERNEL_H_

#pragma once

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"

namespace Lru {
#ifdef __DAV_FPGA__
constexpr uint32_t THREAD_NUM = 128;
#else
constexpr uint32_t THREAD_NUM = 512;
#endif
constexpr uint32_t THREAD_NUM_LAUNCH_BOUND = 512;

__simt_callee__ __aicore__ inline int64_t LoadIdx(__gm__ int8_t* base, int64_t index, int64_t isInt64)
{
    if (isInt64 != 0) {
        return reinterpret_cast<__gm__ int64_t*>(base)[index];
    }
    return static_cast<int64_t>(reinterpret_cast<__gm__ int32_t*>(base)[index]);
}

__simt_callee__ __aicore__ inline void StoreIdx(__gm__ int8_t* base, int64_t index, int64_t value, int64_t isInt64)
{
    if (isInt64 != 0) {
        reinterpret_cast<__gm__ int64_t*>(base)[index] = value;
    } else {
        reinterpret_cast<__gm__ int32_t*>(base)[index] = static_cast<int32_t>(value);
    }
}

__simt_callee__ __aicore__ inline void CopyBytes(__gm__ int8_t* dst, __gm__ int8_t* src, int64_t bytes)
{
    for (int64_t k = 0; k < bytes; ++k) {
        dst[k] = src[k];
    }
}

__simt_callee__ __aicore__ inline int64_t AtomicFetchAdd(__gm__ int8_t* base, int64_t index, int64_t isInt64)
{
    if (isInt64 != 0) {
        return asc_atomic_add(reinterpret_cast<__gm__ int64_t*>(base) + index, static_cast<int64_t>(1));
    }
    return static_cast<int64_t>(asc_atomic_add(reinterpret_cast<__gm__ int32_t*>(base) + index,
                                                static_cast<int32_t>(1)));
}

__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM_LAUNCH_BOUND) inline void LruCacheV2Process(
    uint32_t blockId, uint32_t blockNum, int64_t setNumber, int64_t wayNumber, int64_t embeddingBytes,
    int64_t indexListLen, int64_t preRouteShift, int64_t isInt64, __gm__ int8_t* indexList, __gm__ int8_t* dataIn,
    __gm__ int8_t* dataRef, __gm__ int8_t* cacheRef, __gm__ int8_t* tagRef, __gm__ int8_t* indexOffsetList,
    __gm__ int8_t* notInCacheIndexList, __gm__ int8_t* notInCacheNumber, __gm__ int8_t* isLastCall,
    __gm__ int64_t* timeStamp)
{
    uint64_t globalThreadId = static_cast<uint64_t>(blockId) * blockDim.x + threadIdx.x;
    uint64_t totalThreadNum = static_cast<uint64_t>(blockNum) * blockDim.x;

    if (globalThreadId == 0) {
        StoreIdx(notInCacheNumber, 0, 0, isInt64);
    }
    for (int64_t set = 0; set < setNumber; ++set) {
        if (static_cast<uint64_t>(set) % totalThreadNum != globalThreadId) {
            continue;
        }
        for (int64_t way = 0; way < wayNumber; ++way) {
            timeStamp[set * wayNumber + way] = 0;
        }
    }

    int64_t isLast = LoadIdx(isLastCall, 0, isInt64);
    if (isLast != 0) {
        for (int64_t set = 0; set < setNumber; ++set) {
            if (static_cast<uint64_t>(set) % totalThreadNum != globalThreadId) {
                continue;
            }
            for (int64_t way = 0; way < wayNumber; ++way) {
                int64_t slot = set * wayNumber + way;
                int64_t tagValue = LoadIdx(tagRef, slot, isInt64);
                CopyBytes(dataRef + tagValue * embeddingBytes, cacheRef + slot * embeddingBytes, embeddingBytes);
            }
        }
        return;
    }

    int64_t localTime = 0;
    for (int64_t i = 0; i < indexListLen; ++i) {
        int64_t index = LoadIdx(indexList, i, isInt64);
        int64_t set = (index >> preRouteShift) % setNumber;
        if (static_cast<uint64_t>(set) % totalThreadNum != globalThreadId) {
            continue;
        }
        int64_t base = set * wayNumber;

        int64_t hitWay = -1;
        for (int64_t way = 0; way < wayNumber; ++way) {
            if (LoadIdx(tagRef, base + way, isInt64) == index) {
                hitWay = way;
                break;
            }
        }

        if (hitWay >= 0) {
            timeStamp[base + hitWay] = ++localTime;
            StoreIdx(indexOffsetList, i, base + hitWay, isInt64);
            continue;
        }

        int64_t victimWay = 0;
        int64_t minTime = timeStamp[base];
        for (int64_t way = 1; way < wayNumber; ++way) {
            int64_t wayTime = timeStamp[base + way];
            if (wayTime < minTime) {
                minTime = wayTime;
                victimWay = way;
            }
        }
        int64_t victimSlot = base + victimWay;
        int64_t victimTag = LoadIdx(tagRef, victimSlot, isInt64);

        CopyBytes(dataRef + victimTag * embeddingBytes, cacheRef + victimSlot * embeddingBytes, embeddingBytes);
        CopyBytes(cacheRef + victimSlot * embeddingBytes, dataIn + index * embeddingBytes, embeddingBytes);
        StoreIdx(tagRef, victimSlot, index, isInt64);
        timeStamp[victimSlot] = ++localTime;
        StoreIdx(indexOffsetList, i, -1, isInt64);

        int64_t missPos = AtomicFetchAdd(notInCacheNumber, 0, isInt64);
        StoreIdx(notInCacheIndexList, missPos, index, isInt64);
    }
}

__aicore__ inline void LruCacheV2Launch(uint32_t blockId, uint32_t blockNum, int64_t setNumber, int64_t wayNumber,
                                        int64_t embeddingBytes, int64_t indexListLen, int64_t preRouteShift,
                                        int64_t isInt64, __gm__ int8_t* indexList, __gm__ int8_t* dataIn,
                                        __gm__ int8_t* dataRef, __gm__ int8_t* cacheRef, __gm__ int8_t* tagRef,
                                        __gm__ int8_t* indexOffsetList, __gm__ int8_t* notInCacheIndexList,
                                        __gm__ int8_t* notInCacheNumber, __gm__ int8_t* isLastCall,
                                        __gm__ int64_t* timeStamp)
{
    asc_vf_call<LruCacheV2Process>(dim3{static_cast<uint32_t>(THREAD_NUM)}, blockId, blockNum, setNumber, wayNumber,
                                  embeddingBytes, indexListLen, preRouteShift, isInt64, indexList, dataIn, dataRef,
                                  cacheRef, tagRef, indexOffsetList, notInCacheIndexList, notInCacheNumber,
                                  isLastCall, timeStamp);
}

} // namespace Lru

#endif // LRU_CACHE_V2_KERNEL_H_
