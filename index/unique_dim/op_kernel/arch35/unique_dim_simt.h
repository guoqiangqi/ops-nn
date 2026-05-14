/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UNIQUE_DIM_SIMT_H
#define UNIQUE_DIM_SIMT_H

#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t SIMT_BLOCK_DIM = 256;
constexpr int32_t ITEMS_PER_THREAD = 2;
constexpr int32_t SIMT_TILE_SIZE = SIMT_BLOCK_DIM * ITEMS_PER_THREAD; // 512

// ============================================================
// Scalar compare helper: bf16 doesn't support < > operators
// For bf16, flip sign bit and compare as uint16 (totalOrder trick)
// ============================================================

// Version for simt context (called from __simt_callee__/__simt_vf__)
template <typename T>
__simt_callee__ __aicore__ inline int SimtScalarCompare(T lhs, T rhs)
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        uint16_t lu = *reinterpret_cast<const uint16_t *>(&lhs);
        uint16_t ru = *reinterpret_cast<const uint16_t *>(&rhs);
        if (lu == 0x8000U) lu = 0;  // -0 → +0
        if (ru == 0x8000U) ru = 0;
        if (lu & 0x8000U) { lu = ~lu; } else { lu ^= 0x8000U; }
        if (ru & 0x8000U) { ru = ~ru; } else { ru ^= 0x8000U; }
        if (lu < ru) return -1;
        if (lu > ru) return 1;
        return 0;
    } else if constexpr (IsSameType<T, double>::value) {
        uint64_t lu = *reinterpret_cast<const uint64_t *>(&lhs);
        uint64_t ru = *reinterpret_cast<const uint64_t *>(&rhs);
        if (lu == 0x8000000000000000ULL) lu = 0;  // -0 → +0
        if (ru == 0x8000000000000000ULL) ru = 0;
        if (lu & 0x8000000000000000ULL) { lu = ~lu; } else { lu ^= 0x8000000000000000ULL; }
        if (ru & 0x8000000000000000ULL) { ru = ~ru; } else { ru ^= 0x8000000000000000ULL; }
        if (lu < ru) return -1;
        if (lu > ru) return 1;
        return 0;
    } else {
        if (lhs < rhs) return -1;
        if (lhs > rhs) return 1;
        return 0;
    }
}

// ============================================================
// Simt helper: Row comparison with sentinel support
// Returns -1 if a<b, 0 if equal, 1 if a>b
// Sentinel -1 sorts last (greater than any real index)
// ============================================================
template <typename T>
__simt_callee__ __aicore__ inline int SimtRowCompare(__gm__ T *inputFlat, int64_t rowLen, int64_t a, int64_t b)
{
    if (a == -1 && b == -1) {
        return 0;
    }
    if (a == -1) {
        return 1;
    }
    if (b == -1) {
        return -1;
    }
    for (int64_t j = 0; j < rowLen; ++j) {
        T lhs = inputFlat[a * rowLen + j];
        T rhs = inputFlat[b * rowLen + j];
        int cmp = SimtScalarCompare<T>(lhs, rhs);
        if (cmp != 0) {
            return cmp;
        }
    }
    return 0;
}

// ============================================================
// Simt Phase 0: Initialize indices [0, 1, ..., numInp-1]
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtInitIndices(int64_t coreStart, int64_t coreLen, __gm__ uint32_t *indices)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = coreStart + tid; i < coreStart + coreLen; i += threadNum) {
        indices[i] = static_cast<uint32_t>(i);
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt copy utility: dst[i] = src[i] for i in [start, end)
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtCopyRange(int64_t start, int64_t end, __gm__ uint32_t *src, __gm__ uint32_t *dst)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = start + tid; i < end; i += threadNum) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt transpose: [outerSize, dkSize, innerSize] → [dkSize, outerSize, innerSize]
// Transposes input data so that slices along target dim become contiguous rows.
// For dim=0 (outerSize=1), this is a no-op (identity layout).
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtTransposeDim(int64_t outerSize, int64_t dkSize, int64_t innerSize,
                              __gm__ T *src, __gm__ T *dst)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    int64_t total = outerSize * dkSize * innerSize;
    int64_t dkInner = dkSize * innerSize;

    for (int64_t flat = tid; flat < total; flat += threadNum) {
        int64_t j = flat / dkInner;
        int64_t rem = flat % dkInner;
        int64_t i = rem / innerSize;
        int64_t l = rem % innerSize;
        dst[i * outerSize * innerSize + j * innerSize + l] = src[flat];
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt flat copy: dst[i] = src[i] for i in [0, total)
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtCopyFlat(int64_t total, __gm__ T *src, __gm__ T *dst)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = tid; i < total; i += threadNum) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt helper: Binary-search merge of GM ranges [start,mid) + [mid,end)
// Each thread independently computes its output position via binary search.
// ============================================================
template <typename T>
__simt_callee__ __aicore__ inline void SimtGMMergeRange(
    int32_t tid, int32_t threadNum,
    int64_t start, int64_t mid, int64_t end,
    __gm__ uint32_t *src, __gm__ uint32_t *dst,
    __gm__ T *inputFlat, int64_t rowLen)
{
    int64_t leftLen = mid - start;
    int64_t rightLen = end - mid;
    int64_t mergeLen = end - start;

    for (int64_t outIdx = tid; outIdx < mergeLen; outIdx += threadNum) {
        int64_t lo = (outIdx > rightLen) ? (outIdx - rightLen) : 0;
        lo = (lo < leftLen) ? lo : leftLen;
        int64_t hi = (outIdx < leftLen) ? outIdx : leftLen;

        while (lo < hi) {
            int64_t m = lo + (hi - lo) / 2;
            int64_t j = outIdx - m;
            int cmp = 0;
            if (j > 0) {
                cmp = SimtRowCompare<T>(inputFlat, rowLen,
                      static_cast<int64_t>(src[start + m]),
                      static_cast<int64_t>(src[mid + j - 1]));
            }
            if (j > 0 && cmp <= 0) {
                lo = m + 1;
            } else {
                hi = m;
            }
        }

        int64_t iIdx = lo;
        int64_t jIdx = outIdx - lo;

        if (iIdx < leftLen && (jIdx >= rightLen ||
            SimtRowCompare<T>(inputFlat, rowLen,
                static_cast<int64_t>(src[mid + jIdx]),
                static_cast<int64_t>(src[start + iIdx])) >= 0)) {
            dst[start + outIdx] = src[start + iIdx];
        } else {
            dst[start + outIdx] = src[mid + jIdx];
        }
    }
}

// ============================================================
// Simt helper: Sort a single tile cooperatively in UB
// Computes identity indices, runs sorting network, then
// cooperatively merges via double-buffered UB.
// ============================================================
template <typename T>
__simt_callee__ __aicore__ inline void SimtSortOneTile(
    int32_t tid, int32_t threadNum,
    int64_t tileLen, int64_t tileGlobalStart,
    __gm__ uint32_t *indices,
    __gm__ T *inputFlat, int64_t rowLen,
    __local_mem__ int64_t *ubBuf)
{
    constexpr int32_t HALF = SIMT_TILE_SIZE;

    // Each thread computes identity indices directly (no GM read)
    int64_t items[ITEMS_PER_THREAD];
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {
        int64_t idx = tid * ITEMS_PER_THREAD + j;
        items[j] = (idx < tileLen) ? (tileGlobalStart + idx) : -1;
    }

    // Sorting network for 2 elements (1 compare-and-swap)
    {
        int c = SimtRowCompare<T>(inputFlat, rowLen, items[0], items[1]);
        if (c > 0) { int64_t tmp = items[0]; items[0] = items[1]; items[1] = tmp; }
    }

    // Write sorted items to first half of UB
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {
        ubBuf[tid * ITEMS_PER_THREAD + j] = items[j];
    }
    Simt::ThreadBarrier();

    // Cooperative merge rounds (log2(SIMT_TILE_SIZE/ITEMS_PER_THREAD) = 8 rounds)
    bool readFirst = true;
    for (int32_t mergeWidth = ITEMS_PER_THREAD; mergeWidth < SIMT_TILE_SIZE; mergeWidth *= 2) {
        int32_t pairSize = 2 * mergeWidth;
        int32_t rOff = readFirst ? 0 : HALF;
        int32_t wOff = readFirst ? HALF : 0;

        for (int32_t outIdx = tid; outIdx < SIMT_TILE_SIZE; outIdx += threadNum) {
            int32_t pairIdx = outIdx / pairSize;
            int32_t leftStart = pairIdx * pairSize;
            int32_t rightStart = leftStart + mergeWidth;
            int32_t localOut = outIdx - leftStart;

            int64_t leftLen = (mergeWidth < (tileLen - leftStart)) ? mergeWidth :
                              ((tileLen > leftStart) ? (tileLen - leftStart) : 0);
            int64_t rightLen = (mergeWidth < (tileLen - rightStart)) ? mergeWidth :
                               ((tileLen > rightStart) ? (tileLen - rightStart) : 0);

            if (localOut >= leftLen + rightLen) {
                ubBuf[wOff + outIdx] = -1;
                continue;
            }

            int64_t lo = (localOut > rightLen) ? (localOut - rightLen) : 0;
            lo = (lo < leftLen) ? lo : leftLen;
            int64_t hi = (localOut < leftLen) ? localOut : leftLen;

            while (lo < hi) {
                int64_t mid = lo + (hi - lo) / 2;
                int64_t jIdx = localOut - mid;
                int cmp = 0;
                if (jIdx > 0 && (rightStart + jIdx - 1) < tileLen) {
                    cmp = SimtRowCompare<T>(inputFlat, rowLen,
                        ubBuf[rOff + leftStart + mid], ubBuf[rOff + rightStart + jIdx - 1]);
                }
                if (jIdx > 0 && cmp <= 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }

            int64_t iIdx = lo;
            int64_t jIdx2 = localOut - lo;

            if (iIdx < leftLen && (jIdx2 >= rightLen ||
                SimtRowCompare<T>(inputFlat, rowLen,
                    ubBuf[rOff + rightStart + jIdx2], ubBuf[rOff + leftStart + iIdx]) >= 0)) {
                ubBuf[wOff + outIdx] = ubBuf[rOff + leftStart + iIdx];
            } else {
                ubBuf[wOff + outIdx] = ubBuf[rOff + rightStart + jIdx2];
            }
        }
        Simt::ThreadBarrier();
        readFirst = !readFirst;
    }

    // Write sorted result to GM
    int32_t finalOff = readFirst ? 0 : HALF;
    for (int32_t i = tid; i < tileLen; i += threadNum) {
        indices[tileGlobalStart + i] = static_cast<uint32_t>(ubBuf[finalOff + i]);
    }
}

// ============================================================
// Simt helper: Multi-round GM merge within a single core
// Merges sorted tiles from indices/sortBuf in successive doubling widths.
// ============================================================
template <typename T>
__simt_callee__ __aicore__ inline void SimtMergeTilesGM(
    int32_t tid, int32_t threadNum,
    int64_t coreStart, int64_t coreLen,
    int64_t tileSize,
    __gm__ uint32_t *indices, __gm__ uint32_t *sortBuf,
    __gm__ T *inputFlat, int64_t rowLen)
{
    int64_t width = tileSize;
    int32_t round = 0;

    while (width < coreLen) {
        for (int64_t s = 0; s < coreLen; s += 2 * width) {
            int64_t start = coreStart + s;
            int64_t mid = coreStart + ((s + width < coreLen) ? s + width : coreLen);
            int64_t end = coreStart + ((s + 2 * width < coreLen) ? s + 2 * width : coreLen);

            __gm__ uint32_t *src = (round % 2 == 0) ? indices : sortBuf;
            __gm__ uint32_t *dst = (round % 2 == 0) ? sortBuf : indices;

            if (mid >= end) {
                // Unmerged tail: copy from src to dst as-is
                for (int64_t i = tid; i < end - start; i += threadNum) {
                    dst[start + i] = src[start + i];
                }
                continue;
            }

            SimtGMMergeRange<T>(tid, threadNum, start, mid, end, src, dst, inputFlat, rowLen);
        }
        Simt::ThreadBarrier();
        width *= 2;
        round++;
    }

    // Copy back if odd rounds
    if (round % 2 == 1) {
        for (int64_t i = tid; i < coreLen; i += threadNum) {
            indices[coreStart + i] = sortBuf[coreStart + i];
        }
        Simt::ThreadBarrier();
    }
}

// ============================================================
// Simt Phase 1 All-in-One: Sort tiles in UB + multi-round GM merge
// in a single VF_CALL to avoid cross-VF_CALL GM cache visibility issues.
// Uses identity indices (no Phase0 dependency).
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtPhase1AllInOne(int64_t coreStart, int64_t coreLen,
                                int64_t tileSize, int64_t numLocalTiles,
                                __gm__ uint32_t *indices, __gm__ uint32_t *sortBuf,
                                __gm__ T *inputFlat, int64_t rowLen,
                                __local_mem__ int64_t *ubBuf)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();

    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();

    // Step 1: Sort each tile cooperatively in UB
    for (int64_t t = 0; t < numLocalTiles; t++) {
        int64_t tileOff = t * tileSize;
        int64_t tileLen = (tileOff + tileSize <= coreLen) ? tileSize : (coreLen - tileOff);
        int64_t tileGlobalStart = coreStart + tileOff;
        SimtSortOneTile<T>(tid, threadNum, tileLen, tileGlobalStart,
                           indices, inputFlat, rowLen, ubBuf);
    }

    // Ensure all tiles written to GM before merge reads them
    Simt::ThreadBarrier();

    // Step 2: Multi-round merge from GM
    if (numLocalTiles > 1) {
        SimtMergeTilesGM<T>(tid, threadNum, coreStart, coreLen, tileSize,
                            indices, sortBuf, inputFlat, rowLen);
    }

    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt single-pair GM merge: merge [start, mid) + [mid, end)
// via binary search, reading/writing directly from/to GM.
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtMergePair(int64_t start, int64_t mid, int64_t end,
                           __gm__ uint32_t *src, __gm__ uint32_t *dst,
                           __gm__ T *inputFlat, int64_t rowLen)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    SimtGMMergeRange<T>(Simt::GetThreadIdx(), Simt::GetThreadNum(),
                         start, mid, end, src, dst, inputFlat, rowLen);
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt Phase 3: Adjacent diff
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtAdjacentDiff(int64_t coreStart, int64_t coreLen,
                             __gm__ uint32_t *indices, __gm__ uint32_t *flags,
                             __gm__ T *inputFlat, int64_t rowLen)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = coreStart + tid; i < coreStart + coreLen; i += threadNum) {
        if (i == 0) {
            flags[0] = 1;
        } else {
            int64_t prevKey = static_cast<int64_t>(indices[i - 1]);
            int64_t curKey = static_cast<int64_t>(indices[i]);
            int cmp = SimtRowCompare<T>(inputFlat, rowLen, prevKey, curKey);
            flags[i] = (cmp != 0) ? 1 : 0;
        }
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt Phase 4 Step 1: Local inclusive scan within core
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtLocalScan(int64_t coreStart, int64_t coreLen,
                          __gm__ uint32_t *flags, int64_t coreId,
                          __gm__ uint32_t *partialSum, int64_t psStride)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    if (tid == 0) {
        int64_t runningSum = 0;
        for (int64_t i = 0; i < coreLen; i++) {
            runningSum += static_cast<int64_t>(flags[coreStart + i]);
            flags[coreStart + i] = static_cast<uint32_t>(runningSum);
        }
        partialSum[coreId * psStride] = static_cast<uint32_t>(runningSum);
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt Phase 4 Step 4: Add global prefix to local scan results
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtAddGlobalPrefix(int64_t coreStart, int64_t coreLen,
                                __gm__ uint32_t *flags, int64_t coreId,
                                __gm__ uint32_t *globalPrefix)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    int64_t myPrefix = static_cast<int64_t>(globalPrefix[coreId]);
    for (int64_t i = coreStart + tid; i < coreStart + coreLen; i += threadNum) {
        flags[i] = flags[i] + static_cast<uint32_t>(myPrefix);
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt Phase 5: Scatter inverse indices
// Reads uint32_t workspace, writes int64_t output
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtScatterInverse(int64_t coreStart, int64_t coreLen,
                               __gm__ uint32_t *sortedBackup, __gm__ uint32_t *flags,
                               __gm__ int64_t *inverseOut)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = coreStart + tid; i < coreStart + coreLen; i += threadNum) {
        int64_t origIdx = static_cast<int64_t>(sortedBackup[i]);
        int64_t groupIdx = static_cast<int64_t>(flags[i]) - 1;
        inverseOut[origIdx] = groupIdx;
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt Phase 6: Unique detect
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtUniqueDetect(int64_t coreStart, int64_t coreLen,
                             __gm__ uint32_t *indices, __gm__ uint32_t *flags,
                             __gm__ uint32_t *compactKeys,
                             __gm__ uint32_t *positions, int64_t returnCounts)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = coreStart + tid; i < coreStart + coreLen; i += threadNum) {
        int64_t curGroup = static_cast<int64_t>(flags[i]);
        int64_t prevGroup = (i == 0) ? 0 : static_cast<int64_t>(flags[i - 1]);
        if (curGroup != prevGroup) {
            int64_t origIdx = static_cast<int64_t>(indices[i]);
            int64_t compactPos = curGroup - 1;
            compactKeys[compactPos] = static_cast<uint32_t>(origIdx);
            if (returnCounts != 0) {
                positions[compactPos] = static_cast<uint32_t>(i);
            }
        }
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt Gather rows
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtGatherRows(int64_t outStart, int64_t outEnd,
                           __gm__ uint32_t *compactKeys,
                           __gm__ T *inputFlat, __gm__ T *valueOut,
                           int64_t rowLen)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    int64_t totalElements = (outEnd - outStart) * rowLen;
    for (int64_t flat = tid; flat < totalElements; flat += threadNum) {
        int64_t outIdx = outStart + flat / rowLen;
        int64_t j = flat % rowLen;
        int64_t srcIdx = static_cast<int64_t>(compactKeys[outIdx]);
        valueOut[outIdx * rowLen + j] = inputFlat[srcIdx * rowLen + j];
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt Compute Counts
// Reads uint32_t positions, writes int64_t counts output
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtComputeCounts(int64_t cntStart, int64_t cntEnd,
                              __gm__ uint32_t *positions, __gm__ int64_t *countsOut)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = cntStart + tid; i < cntEnd; i += threadNum) {
        countsOut[i] = static_cast<int64_t>(positions[i + 1]) - static_cast<int64_t>(positions[i]);
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt global prefix scan (Phase 4 Step 2)
// Thread 0 scans partialSum, writes globalPrefix and totalUnique
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtGlobalPrefixScan(int64_t coreNum, int64_t psStride,
                                  __gm__ uint32_t *partialSum,
                                  __gm__ uint32_t *globalPrefix)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    if (tid == 0) {
        int64_t prefix = 0;
        for (int64_t c = 0; c < coreNum; c++) {
            int64_t val = static_cast<int64_t>(partialSum[c * psStride]);
            globalPrefix[c] = static_cast<uint32_t>(prefix);
            prefix += val;
        }
        globalPrefix[coreNum] = static_cast<uint32_t>(prefix);
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt write single uint32_t value
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtWriteValue(__gm__ uint32_t *dst, int64_t offset, uint32_t value)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    if (tid == 0) {
        dst[offset] = value;
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

#endif // UNIQUE_DIM_SIMT_H
