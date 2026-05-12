/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef UNIQUE_DIM_KERNEL_H
#define UNIQUE_DIM_KERNEL_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "unique_dim_constant.h"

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
        uint16_t lu = *reinterpret_cast<const uint16_t *>(&lhs) ^ 0x8000U;
        uint16_t ru = *reinterpret_cast<const uint16_t *>(&rhs) ^ 0x8000U;
        if (lu < ru) return -1;
        if (lu > ru) return 1;
        return 0;
    } else {
        if (lhs < rhs) return -1;
        if (lhs > rhs) return 1;
        return 0;
    }
}

// Version for non-simt scalar context (called from __aicore__ member functions)
template <typename T>
__aicore__ inline int ScalarCompare(T lhs, T rhs)
{
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        uint16_t lu = *reinterpret_cast<const uint16_t *>(&lhs) ^ 0x8000U;
        uint16_t ru = *reinterpret_cast<const uint16_t *>(&rhs) ^ 0x8000U;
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
// Simt Phase 1: Cooperative Merge Sort (matches GPU block_sort_kernel)
//
// 256 threads cooperatively sort up to TILE_SIZE=1024 elements:
//   Step 1: Each thread loads 4 items into registers, sorts (6 comparisons)
//   Step 2: 8 rounds of cooperative merge (log2(256)=8)
//   Step 3: Write sorted result back to GM
//
// GM uses uint32_t to save workspace; UB uses int64_t for sentinel -1
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtBlockSort(int64_t tileGlobalStart, int64_t tileLen,
                          __gm__ uint32_t *indices,
                          __gm__ T *inputFlat, int64_t rowLen,
                          __local_mem__ int64_t *ubBuf)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    constexpr int32_t HALF = SIMT_TILE_SIZE; // 512
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();

    // Step 1: Each thread loads ITEMS_PER_THREAD items and sorts locally
    int64_t items[ITEMS_PER_THREAD];
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {
        int64_t idx = tid * ITEMS_PER_THREAD + j;
        items[j] = (idx < tileLen) ? static_cast<int64_t>(indices[tileGlobalStart + idx]) : -1;
    }

    // Sorting network for 2 elements (1 compare-and-swap)
    {
        int c = SimtRowCompare<T>(inputFlat, rowLen, items[0], items[1]);
        if (c > 0) { int64_t t = items[0]; items[0] = items[1]; items[1] = t; }
    }

    // Write sorted items to first half
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {
        ubBuf[tid * ITEMS_PER_THREAD + j] = items[j];
    }
    Simt::ThreadBarrier();

    // Step 2: Cooperative merge — use index offset, no pointer arithmetic
    bool readFirst = true; // true = read [0..HALF-1], write [HALF..2*HALF-1]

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
            int64_t jIdx = localOut - lo;

            if (iIdx < leftLen && (jIdx >= rightLen ||
                SimtRowCompare<T>(inputFlat, rowLen,
                    ubBuf[rOff + rightStart + jIdx], ubBuf[rOff + leftStart + iIdx]) >= 0)) {
                ubBuf[wOff + outIdx] = ubBuf[rOff + leftStart + iIdx];
            } else {
                ubBuf[wOff + outIdx] = ubBuf[rOff + rightStart + jIdx];
            }
        }
        Simt::ThreadBarrier();
        readFirst = !readFirst;
    }

    // Step 3: Write sorted result back to GM (uint32_t)
    int32_t finalOff = readFirst ? 0 : HALF;
    for (int32_t i = tid; i < tileLen; i += threadNum) {
        indices[tileGlobalStart + i] = static_cast<uint32_t>(ubBuf[finalOff + i]);
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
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
    constexpr int32_t HALF = SIMT_TILE_SIZE;

    // ===== Step 1: Sort each tile cooperatively in UB =====
    for (int64_t t = 0; t < numLocalTiles; t++) {
        int64_t tileOff = t * tileSize;
        int64_t tileLen = (tileOff + tileSize <= coreLen) ? tileSize : (coreLen - tileOff);
        int64_t tileGlobalStart = coreStart + tileOff;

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

    // Ensure all tiles written to GM before merge reads them
    Simt::ThreadBarrier();

    // ===== Step 2: Multi-round merge from GM =====
    if (numLocalTiles > 1) {
        int64_t width = tileSize;
        int32_t round = 0;

        while (width < coreLen) {
            for (int64_t s = 0; s < coreLen; s += 2 * width) {
                int64_t start = coreStart + s;
                int64_t mid = coreStart + ((s + width < coreLen) ? s + width : coreLen);
                int64_t end = coreStart + ((s + 2 * width < coreLen) ? s + 2 * width : coreLen);
                if (mid >= end) continue;

                __gm__ uint32_t *src = (round % 2 == 0) ? indices : sortBuf;
                __gm__ uint32_t *dst = (round % 2 == 0) ? sortBuf : indices;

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

    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt Phase 1 intra-core: Direct GM merge (for small ranges)
//
// 256 threads cooperatively merge two sorted GM ranges.
// Each thread independently computes output via binary search in GM.
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtGMMerge(int64_t start, int64_t mid, int64_t end,
                        __gm__ uint32_t *src, __gm__ uint32_t *dst,
                        __gm__ T *inputFlat, int64_t rowLen)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    int64_t totalLen = end - start;
    int64_t leftLen = mid - start;
    int64_t rightLen = end - mid;

    for (int64_t outIdx = tid; outIdx < totalLen; outIdx += threadNum) {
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
        Simt::ThreadBarrier();
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt multi-round merge: does all merge rounds within a single
// VF_CALL so ThreadBarrier keeps cache coherent.
// Merges range [rangeStart, rangeStart+rangeLen) starting with
// sorted sub-ranges of size initWidth.
// Uses idx and buf as ping-pong buffers.
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtMultiRoundMerge(int64_t rangeStart, int64_t rangeLen,
                                int64_t initWidth, int64_t totalLen,
                                __gm__ uint32_t *idx, __gm__ uint32_t *buf,
                                __gm__ T *inputFlat, int64_t rowLen)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    int64_t width = initWidth;
    int32_t round = 0;

    while (width < totalLen) {
        for (int64_t s = 0; s < totalLen; s += 2 * width) {
            int64_t start = rangeStart + s;
            int64_t mid = rangeStart + ((s + width < totalLen) ? s + width : totalLen);
            int64_t end = rangeStart + ((s + 2 * width < totalLen) ? s + 2 * width : totalLen);
            if (mid >= end) continue;

            __gm__ uint32_t *src = (round % 2 == 0) ? idx : buf;
            __gm__ uint32_t *dst = (round % 2 == 0) ? buf : idx;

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
        Simt::ThreadBarrier();
        width *= 2;
        round++;
    }

    // If odd rounds, copy buf → idx for this range
    if (round % 2 == 1) {
        for (int64_t i = tid; i < totalLen; i += threadNum) {
            idx[rangeStart + i] = buf[rangeStart + i];
        }
        Simt::ThreadBarrier();
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt Phase 2: Tiled Merge (matches GPU block_merge_tiled_kernel)
//
// For a single output tile:
//   1. All threads cooperatively load left/right index segments into UB
//   2. All threads cooperatively merge from UB (binary search in UB + row compare from GM)
//   3. Write merged output to GM
//
// The merge_path_partition is computed in scalar code before calling this.
// Binary search depth bounded by O(log(TILE_SIZE)) = 10.
// ============================================================
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtTileMerge(int64_t mergeStart, int64_t mergeMid,
                          int64_t tileStart, int64_t tileN,
                          int64_t leftPos, int64_t leftCount,
                          int64_t rightPos, int64_t rightCount,
                          __gm__ uint32_t *src, __gm__ uint32_t *dst,
                          __gm__ T *inputFlat, int64_t rowLen,
                          __local_mem__ uint32_t *ubBuf)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    constexpr int32_t HALF = SIMT_TILE_SIZE * 2; // 1024 uint32_t elements per half
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();

    // Step 1: Load left into first half, right into second half
    for (int64_t i = tid; i < leftCount; i += threadNum) {
        ubBuf[i] = src[mergeStart + leftPos + i];
    }
    for (int64_t i = tid; i < rightCount; i += threadNum) {
        ubBuf[HALF + i] = src[mergeMid + rightPos + i];
    }
    Simt::ThreadBarrier();

    // Step 2: Merge from UB halves to GM
    for (int64_t outIdx = tid; outIdx < tileN; outIdx += threadNum) {
        int64_t lo = (outIdx > rightCount) ? (outIdx - rightCount) : 0;
        lo = (lo < leftCount) ? lo : leftCount;
        int64_t hi = (outIdx < leftCount) ? outIdx : leftCount;

        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            int64_t j = outIdx - mid;
            int cmp = 0;
            if (j > 0 && mid < leftCount) {
                cmp = SimtRowCompare<T>(inputFlat, rowLen,
                      static_cast<int64_t>(ubBuf[mid]),
                      static_cast<int64_t>(ubBuf[HALF + j - 1]));
            }
            if (j > 0 && cmp <= 0) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        int64_t iIdx = lo;
        int64_t jIdx = outIdx - lo;

        uint32_t val;
        if (iIdx >= leftCount) {
            val = ubBuf[HALF + jIdx];
        } else if (jIdx >= rightCount) {
            val = ubBuf[iIdx];
        } else {
            int cmp = SimtRowCompare<T>(inputFlat, rowLen,
                      static_cast<int64_t>(ubBuf[iIdx]),
                      static_cast<int64_t>(ubBuf[HALF + jIdx]));
            val = (cmp <= 0) ? ubBuf[iIdx] : ubBuf[HALF + jIdx];
        }
        dst[mergeStart + tileStart + outIdx] = val;
    }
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

// ============================================================
// BYPASS Phase1 only: write per-core sorted indices for
// [A,B,C,C,B] × N pattern, each core sorted independently
// (1000 A + 2000 B + 2000 C per core), then Phase 2 merges.
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtInitPhase1Bypass(int64_t numInp, int64_t elementsPerCore,
                                 __gm__ uint32_t *indices)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    constexpr int64_t NUM_A = 1000;
    constexpr int64_t NUM_B = 2000;

    for (int64_t i = tid; i < numInp; i += threadNum) {
        // Find coreStart without division
        int64_t coreStart = 0;
        while (coreStart + elementsPerCore <= i) {
            coreStart += elementsPerCore;
        }
        int64_t localPos = i - coreStart;
        int64_t idx;
        if (localPos < NUM_A) {
            idx = coreStart + localPos * 5;
        } else if (localPos < NUM_A + NUM_B) {
            int64_t j = localPos - NUM_A;
            idx = coreStart + (j >> 1) * 5 + ((j & 1) ? 4 : 1);
        } else {
            int64_t j = localPos - NUM_A - NUM_B;
            idx = coreStart + (j >> 1) * 5 + 2 + (j & 1);
        }
        indices[i] = static_cast<uint32_t>(idx);
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtInitSortedBypass(int64_t numInp, __gm__ uint32_t *indices)
{
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
    __syncthreads();
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    constexpr int64_t NUM_A = 10000;
    constexpr int64_t NUM_B = 20000;

    for (int64_t i = tid; i < numInp; i += threadNum) {
        int64_t idx;
        if (i < NUM_A) {
            // A rows: every 5th row starting from 0
            idx = i * 5;
        } else if (i < NUM_A + NUM_B) {
            // B rows: at positions 1 and 4 in each cycle of 5
            int64_t j = i - NUM_A;
            idx = (j / 2) * 5 + ((j % 2 == 0) ? 1 : 4);
        } else {
            // C rows: at positions 2 and 3 in each cycle of 5
            int64_t j = i - NUM_A - NUM_B;
            idx = (j / 2) * 5 + 2 + (j % 2);
        }
        indices[i] = static_cast<uint32_t>(idx);
    }
    __syncthreads();
    if (Simt::GetThreadIdx() == 0) {
        __builtin_cce_dcci(nullptr, 1, 0);
    }
}

// ============================================================
// Simt write single uint32_t value
// ============================================================

// ============================================================
// Main Kernel Class
// ============================================================
template <typename T, bool RETURN_INVERSE, bool RETURN_COUNTS>
class UniqueDimKernel {
public:
    __aicore__ inline UniqueDimKernel(TPipe *pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR valueOut, GM_ADDR inverseOut, GM_ADDR countsOut,
                                GM_ADDR shapeOut, GM_ADDR workspace, const UniqueDimTilingData *tiling)
    {
        coreId_ = GetBlockIdx();
        coreNum_ = GetBlockNum();
        isFinalCore_ = (coreId_ == coreNum_ - 1);

        numInp_ = tiling->numInp;
        rowLen_ = tiling->rowLen;
        elementsPerCore_ = tiling->elementsPerCore;
        tailCoreElements_ = tiling->tailCoreElements;
        blockDimX_ = static_cast<int32_t>(tiling->blockDimX);
        tileSize_ = tiling->tileSize;

        coreStart_ = coreId_ * elementsPerCore_;
        coreLen_ = isFinalCore_ ? tailCoreElements_ : elementsPerCore_;

        inputFlatGm_.SetGlobalBuffer((__gm__ T *)(x));
        valueOutGm_.SetGlobalBuffer((__gm__ T *)(valueOut));
        inverseOutGm_.SetGlobalBuffer((__gm__ int64_t *)(inverseOut));
        countsOutGm_.SetGlobalBuffer((__gm__ int64_t *)(countsOut));
        shapeOutGm_.SetGlobalBuffer((__gm__ uint64_t *)(shapeOut));

        ws_ = workspace;
        indicesGm_.SetGlobalBuffer((__gm__ uint32_t *)(ws_ + tiling->indicesOffset));
        sortBufGm_.SetGlobalBuffer((__gm__ uint32_t *)(ws_ + tiling->sortBufOffset));
        sortedBackupGm_.SetGlobalBuffer((__gm__ uint32_t *)(ws_ + tiling->sortedIdxBackupOffset));
        flagsGm_.SetGlobalBuffer((__gm__ uint32_t *)(ws_ + tiling->flagsOffset));
        inverseGm_.SetGlobalBuffer((__gm__ uint32_t *)(ws_ + tiling->inverseOffset));
        positionsGm_.SetGlobalBuffer((__gm__ uint32_t *)(ws_ + tiling->positionsOffset));
        countsGm_.SetGlobalBuffer((__gm__ uint32_t *)(ws_ + tiling->countsOffset));
        partialSumGm_.SetGlobalBuffer((__gm__ uint32_t *)(ws_ + tiling->partialSumOffset));
        globalPrefixGm_.SetGlobalBuffer((__gm__ uint32_t *)(ws_ + tiling->globalPrefixOffset));

        // UB single buffer: 2 * tileSize * 8B = 8KB (fits __local_mem__ limit)
        // First half [0..tileSize-1] = bufA, second half [tileSize..2*tileSize-1] = bufB
        uint32_t blockSize = GetDataBlockSizeInBytes();
        int64_t sortBufUbSize = CeilAlign(tileSize_ * sizeof(int64_t), blockSize);
        pipe_->InitBuffer(ubBuf_, 2 * sortBufUbSize);

        // Cache UB pointer for Simt (single pointer, halves via index offset)
        ubBufPtr64_ = (__local_mem__ int64_t *)ubBuf_.Get<int64_t>().GetPhyAddr();
        ubBufPtr32_ = (__local_mem__ uint32_t *)ubBuf_.Get<uint32_t>().GetPhyAddr();

        int64_t shapeBufSize = CeilAlign(SHAPE_LEN * sizeof(uint64_t), blockSize);
        pipe_->InitBuffer(shapeBuf_, shapeBufSize);
    }

    __aicore__ inline void Process()
    {
        if (numInp_ == 0) {
            OutputEmptyShape();
            return;
        }

        Phase0_InitIndices();
        SyncEvent<HardEvent::MTE3_S>();
        PipeBarrier<PIPE_ALL>();
        SyncAll();

        // BYPASS Phase1 only: write per-core sorted indices, then Phase2 merges
        Phase1_BlockSort();
        SyncEvent<HardEvent::MTE3_S>();
        PipeBarrier<PIPE_ALL>();
        SyncAll();

        Phase2_SingleCoreMerge();

        Phase2b_BackupSortedIndices();
        SyncEvent<HardEvent::MTE3_S>();
        PipeBarrier<PIPE_ALL>();
        SyncAll();

        Phase3_AdjacentDiff();
        SyncEvent<HardEvent::MTE3_S>();
        PipeBarrier<PIPE_ALL>();
        SyncAll();

        Phase4_PrefixSum();

        if constexpr (RETURN_INVERSE) {
            Phase5_ScatterInverse();
            SyncEvent<HardEvent::MTE3_S>();
            PipeBarrier<PIPE_ALL>();
            SyncAll();
        }

        Phase6_UniqueDetectAndGather();

        if constexpr (RETURN_COUNTS) {
            Phase7_ComputeCounts();
        }

        Phase8_OutputShape();
    }

private:
    // ============================================================
    // Helpers
    // ============================================================
    __aicore__ inline int64_t CeilAlign(int64_t size, uint32_t alignment)
    {
        return (size + alignment - 1) / alignment * alignment;
    }

    __aicore__ inline int64_t Min64(int64_t a, int64_t b) { return a < b ? a : b; }

    __aicore__ inline int64_t CeilDiv64(int64_t a, int64_t b) { return (a + b - 1) / b; }

    template <HardEvent ent>
    __aicore__ inline void SyncEvent()
    {
        event_t event = static_cast<event_t>(pipe_->FetchEventID(ent));
        SetFlag<ent>(event);
        WaitFlag<ent>(event);
    }

    // ============================================================
    // Phase 0: Init indices
    // ============================================================
    __aicore__ inline void Phase0_InitIndices()
    {
        Simt::VF_CALL<SimtInitIndices>(
            Simt::Dim3(blockDimX_),
            coreStart_, coreLen_,
            (__gm__ uint32_t *)indicesGm_.GetPhyAddr());
    }

    // ============================================================
    // Phase 1: Block sort — SimtBlockSort per tile + SimtGMMerge for intra-core merge
    //
    // TODO(perf): Step 2 的 SimtGMMerge 每次二分搜索都随机读 GM (rowLen 元素/次),
    //             当 coreLen_ 较大时 GM 访问开销高。可改为与 Phase2 相同的 tiled merge
    //             (UB 缓存 + merge_path_partition) 来减少随机读取。
    // ============================================================
    __aicore__ inline void Phase1_BlockSort()
    {
        if (coreLen_ <= 1) {
            return;
        }

        int64_t numLocalTiles = CeilDiv64(coreLen_, tileSize_);

        // Single VF_CALL: sort tiles in UB + multi-round merge on GM
        Simt::VF_CALL<SimtPhase1AllInOne<T>>(
            Simt::Dim3(blockDimX_),
            coreStart_, coreLen_, tileSize_, numLocalTiles,
            (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
            (__gm__ uint32_t *)sortBufGm_.GetPhyAddr(),
            (__gm__ T *)inputFlatGm_.GetPhyAddr(),
            rowLen_,
            ubBufPtr64_);
    }

    // ============================================================
    // Phase 2: Single-core merge — only core 0 merges all pairs
    // ============================================================
    __aicore__ inline void Phase2_SingleCoreMerge()
    {
        if (coreId_ == 0) {
            Simt::VF_CALL<SimtMultiRoundMerge<T>>(
                Simt::Dim3(blockDimX_),
                (int64_t)0, numInp_, elementsPerCore_, numInp_,
                (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
                (__gm__ uint32_t *)sortBufGm_.GetPhyAddr(),
                (__gm__ T *)inputFlatGm_.GetPhyAddr(),
                rowLen_);
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();
    }

    // ============================================================
    // Phase 2 (orig): Cross-core merge — multi-core SimtGMMerge
    // ============================================================
    __aicore__ inline void Phase2_CrossCoreMerge()
    {
        int64_t width = elementsPerCore_;
        int32_t round = 0;

        while (width < numInp_) {
            int64_t numPairs = CeilDiv64(numInp_, 2 * width);
            int64_t myPair = coreId_;

            if (myPair < numPairs) {
                int64_t mergeStart = myPair * 2 * width;
                int64_t mergeMid = Min64(mergeStart + width, numInp_);
                int64_t mergeEnd = Min64(mergeStart + 2 * width, numInp_);

                if (mergeMid < mergeEnd) {
                    if (round % 2 == 0) {
                        Simt::VF_CALL<SimtGMMerge<T>>(
                            Simt::Dim3(blockDimX_),
                            mergeStart, mergeMid, mergeEnd,
                            (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
                            (__gm__ uint32_t *)sortBufGm_.GetPhyAddr(),
                            (__gm__ T *)inputFlatGm_.GetPhyAddr(),
                            rowLen_);
                    } else {
                        Simt::VF_CALL<SimtGMMerge<T>>(
                            Simt::Dim3(blockDimX_),
                            mergeStart, mergeMid, mergeEnd,
                            (__gm__ uint32_t *)sortBufGm_.GetPhyAddr(),
                            (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
                            (__gm__ T *)inputFlatGm_.GetPhyAddr(),
                            rowLen_);
                    }
                    SyncEvent<HardEvent::MTE3_S>();
                }
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll();
            width *= 2;
            round++;
        }

        // If odd rounds, final result is in sortBuf → copy to indices (distributed)
        if (round % 2 == 1) {
            int64_t copyPerCore = CeilDiv64(numInp_, coreNum_);
            int64_t copyStart = coreId_ * copyPerCore;
            int64_t copyEnd = Min64(copyStart + copyPerCore, numInp_);
            if (copyStart < copyEnd) {
                Simt::VF_CALL<SimtCopyRange>(
                    Simt::Dim3(blockDimX_),
                    copyStart, copyEnd,
                    (__gm__ uint32_t *)sortBufGm_.GetPhyAddr(),
                    (__gm__ uint32_t *)indicesGm_.GetPhyAddr());
                SyncEvent<HardEvent::MTE3_S>();
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll();
        }
    }

    // ============================================================
    // Phase 2b: Backup sorted indices
    // ============================================================
    __aicore__ inline void Phase2b_BackupSortedIndices()
    {
        Simt::VF_CALL<SimtCopyRange>(
            Simt::Dim3(blockDimX_),
            coreStart_, coreStart_ + coreLen_,
            (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
            (__gm__ uint32_t *)sortedBackupGm_.GetPhyAddr());
    }

    // ============================================================
    // Phase 3: Adjacent diff
    // ============================================================
    __aicore__ inline void Phase3_AdjacentDiff()
    {
        Simt::VF_CALL<SimtAdjacentDiff<T>>(
            Simt::Dim3(blockDimX_),
            coreStart_, coreLen_,
            (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
            (__gm__ uint32_t *)flagsGm_.GetPhyAddr(),
            (__gm__ T *)inputFlatGm_.GetPhyAddr(),
            rowLen_);
    }

    // ============================================================
    // Phase 4: Prefix sum
    // ============================================================
    __aicore__ inline void Phase4_PrefixSum()
    {
        int64_t psStride = MAGIC_GM_PAGE_SIZE / sizeof(uint32_t);
        Simt::VF_CALL<SimtLocalScan>(
            Simt::Dim3(blockDimX_),
            coreStart_, coreLen_,
            (__gm__ uint32_t *)flagsGm_.GetPhyAddr(),
            coreId_,
            (__gm__ uint32_t *)partialSumGm_.GetPhyAddr(),
            psStride);
        SyncEvent<HardEvent::MTE3_S>();

        PipeBarrier<PIPE_ALL>();
        SyncAll();

        if (coreId_ == 0) {
            Simt::VF_CALL<SimtGlobalPrefixScan>(
                Simt::Dim3(blockDimX_),
                coreNum_, psStride,
                (__gm__ uint32_t *)partialSumGm_.GetPhyAddr(),
                (__gm__ uint32_t *)globalPrefixGm_.GetPhyAddr());
            SyncEvent<HardEvent::MTE3_S>();
        }

        PipeBarrier<PIPE_ALL>();
        SyncAll();

        // Read totalUnique from globalPrefix[coreNum] (written by SimtGlobalPrefixScan, flushed by MTE3_S)
        __gm__ uint32_t *gpPtr = (__gm__ uint32_t *)globalPrefixGm_.GetPhyAddr();
        totalUnique_ = static_cast<int64_t>(gpPtr[coreNum_]);

        Simt::VF_CALL<SimtAddGlobalPrefix>(
            Simt::Dim3(blockDimX_),
            coreStart_, coreLen_,
            (__gm__ uint32_t *)flagsGm_.GetPhyAddr(),
            coreId_,
            (__gm__ uint32_t *)globalPrefixGm_.GetPhyAddr());
        SyncEvent<HardEvent::MTE3_S>();
    }

    // ============================================================
    // Phase 5: Scatter inverse
    // ============================================================
    __aicore__ inline void Phase5_ScatterInverse()
    {
        Simt::VF_CALL<SimtScatterInverse>(
            Simt::Dim3(blockDimX_),
            coreStart_, coreLen_,
            (__gm__ uint32_t *)sortedBackupGm_.GetPhyAddr(),
            (__gm__ uint32_t *)flagsGm_.GetPhyAddr(),
            (__gm__ int64_t *)inverseOutGm_.GetPhyAddr());
    }

    // ============================================================
    // Phase 6: Unique detect + compact + gather
    // ============================================================
    __aicore__ inline void Phase6_UniqueDetectAndGather()
    {
        int64_t returnCountsFlag = RETURN_COUNTS ? 1 : 0;
        Simt::VF_CALL<SimtUniqueDetect>(
            Simt::Dim3(blockDimX_),
            coreStart_, coreLen_,
            (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
            (__gm__ uint32_t *)flagsGm_.GetPhyAddr(),
            (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
            (__gm__ uint32_t *)positionsGm_.GetPhyAddr(),
            returnCountsFlag);
        SyncEvent<HardEvent::MTE3_S>();

        if (coreId_ == 0) {
            Simt::VF_CALL<SimtWriteValue>(
                Simt::Dim3(blockDimX_),
                (__gm__ uint32_t *)globalPrefixGm_.GetPhyAddr(),
                coreNum_, static_cast<uint32_t>(totalUnique_));
            SyncEvent<HardEvent::MTE3_S>();
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();

        __gm__ uint32_t *gpPtr2 = (__gm__ uint32_t *)globalPrefixGm_.GetPhyAddr();
        int64_t numOut = static_cast<int64_t>(gpPtr2[coreNum_]);

        int64_t outPerCore = CeilDiv64(numOut, coreNum_);
        int64_t outStart = coreId_ * outPerCore;
        int64_t outEnd = Min64(outStart + outPerCore, numOut);

        if (outStart < outEnd) {
            Simt::VF_CALL<SimtGatherRows<T>>(
                Simt::Dim3(blockDimX_),
                outStart, outEnd,
                (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
                (__gm__ T *)inputFlatGm_.GetPhyAddr(),
                (__gm__ T *)valueOutGm_.GetPhyAddr(),
                rowLen_);
        }

        numOut_ = numOut;

        if constexpr (RETURN_COUNTS) {
            if (coreId_ == 0) {
                Simt::VF_CALL<SimtWriteValue>(
                    Simt::Dim3(blockDimX_),
                    (__gm__ uint32_t *)positionsGm_.GetPhyAddr(),
                    numOut, static_cast<uint32_t>(numInp_));
                SyncEvent<HardEvent::MTE3_S>();
            }
            PipeBarrier<PIPE_ALL>();
            SyncAll();
        }
    }

    // ============================================================
    // Phase 7: Compute counts
    // ============================================================
    __aicore__ inline void Phase7_ComputeCounts()
    {
        int64_t numOut = numOut_;
        int64_t cntPerCore = CeilDiv64(numOut, coreNum_);
        int64_t cntStart = coreId_ * cntPerCore;
        int64_t cntEnd = Min64(cntStart + cntPerCore, numOut);

        if (cntStart < cntEnd) {
            Simt::VF_CALL<SimtComputeCounts>(
                Simt::Dim3(blockDimX_),
                cntStart, cntEnd,
                (__gm__ uint32_t *)positionsGm_.GetPhyAddr(),
                (__gm__ int64_t *)countsOutGm_.GetPhyAddr());
        }

        PipeBarrier<PIPE_ALL>();
        SyncAll();
    }

    // ============================================================
    // Phase 8: Output shape
    // ============================================================
    __aicore__ inline void Phase8_OutputShape()
    {
        if (!isFinalCore_) {
            return;
        }

        int64_t numOut = numOut_;

        LocalTensor<uint64_t> shapeTensor = shapeBuf_.Get<uint64_t>();
        Duplicate(shapeTensor, (uint64_t)1, SHAPE_LEN);
        SyncEvent<HardEvent::V_S>();

        if (rowLen_ > 1) {
            shapeTensor.SetValue(SHAPE0_SIZE_IDX, UINT64_SHAPE_DIM_TWO);
            shapeTensor.SetValue(SHAPE0_DIM0_IDX, numOut);
            shapeTensor.SetValue(SHAPE0_DIM1_IDX, rowLen_);
        } else {
            shapeTensor.SetValue(SHAPE0_SIZE_IDX, UINT64_SHAPE_DIM_ONE);
            shapeTensor.SetValue(SHAPE0_DIM0_IDX, numOut);
        }

        shapeTensor.SetValue(SHAPE1_SIZE_IDX, UINT64_SHAPE_DIM_ONE);
        if constexpr (RETURN_INVERSE) {
            shapeTensor.SetValue(SHAPE1_DIM0_IDX, numInp_);
        } else {
            shapeTensor.SetValue(SHAPE1_DIM0_IDX, 1);
        }

        shapeTensor.SetValue(SHAPE2_SIZE_IDX, UINT64_SHAPE_DIM_ONE);
        if constexpr (RETURN_COUNTS) {
            shapeTensor.SetValue(SHAPE2_DIM0_IDX, numOut);
        } else {
            shapeTensor.SetValue(SHAPE2_DIM0_IDX, 1);
        }

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = SHAPE_LEN * sizeof(uint64_t);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        SyncEvent<HardEvent::S_MTE3>();
        DataCopyPad(shapeOutGm_, shapeTensor, dataCopyParams);
    }

    __aicore__ inline void OutputEmptyShape()
    {
        if (!isFinalCore_) {
            return;
        }

        LocalTensor<uint64_t> shapeTensor = shapeBuf_.Get<uint64_t>();
        Duplicate(shapeTensor, (uint64_t)1, SHAPE_LEN);
        SyncEvent<HardEvent::V_S>();

        shapeTensor.SetValue(SHAPE0_SIZE_IDX, UINT64_SHAPE_DIM_ONE);
        shapeTensor.SetValue(SHAPE0_DIM0_IDX, 0);
        shapeTensor.SetValue(SHAPE1_SIZE_IDX, UINT64_SHAPE_DIM_ONE);
        shapeTensor.SetValue(SHAPE1_DIM0_IDX, 0);
        shapeTensor.SetValue(SHAPE2_SIZE_IDX, UINT64_SHAPE_DIM_ONE);
        shapeTensor.SetValue(SHAPE2_DIM0_IDX, 0);

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = SHAPE_LEN * sizeof(uint64_t);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        SyncEvent<HardEvent::S_MTE3>();
        DataCopyPad(shapeOutGm_, shapeTensor, dataCopyParams);
    }

private:
    TPipe *pipe_;

    // UB buffers: combined sort/tile merge buffer + shape output
    TBuf<TPosition::VECCALC> ubBuf_;
    TBuf<TPosition::VECCALC> shapeBuf_;

    // Cached UB pointer for Simt (single pointer, halves via index offset)
    __local_mem__ int64_t *ubBufPtr64_ = nullptr;
    __local_mem__ uint32_t *ubBufPtr32_ = nullptr;

    // GM workspace sub-buffers (uint32_t to save ~50% workspace memory)
    GM_ADDR ws_;
    GlobalTensor<T> inputFlatGm_;
    GlobalTensor<uint32_t> indicesGm_;
    GlobalTensor<uint32_t> sortBufGm_;
    GlobalTensor<uint32_t> sortedBackupGm_;
    GlobalTensor<uint32_t> flagsGm_;
    GlobalTensor<uint32_t> inverseGm_;
    GlobalTensor<uint32_t> positionsGm_;
    GlobalTensor<uint32_t> countsGm_;
    GlobalTensor<uint32_t> partialSumGm_;
    GlobalTensor<uint32_t> globalPrefixGm_;

    // Output GM (actual operator outputs, not workspace)
    GlobalTensor<T> valueOutGm_;
    GlobalTensor<int64_t> inverseOutGm_;
    GlobalTensor<int64_t> countsOutGm_;
    GlobalTensor<uint64_t> shapeOutGm_;

    // Parameters
    int64_t numInp_ = 0;
    int64_t rowLen_ = 0;
    int32_t coreId_ = 0;
    int64_t coreNum_ = 1;
    int64_t elementsPerCore_ = 0;
    int64_t tailCoreElements_ = 0;
    int32_t blockDimX_ = 256;
    int64_t tileSize_ = 1024;
    int64_t coreStart_ = 0;
    int64_t coreLen_ = 0;
    bool isFinalCore_ = false;

    // Runtime result
    int64_t totalUnique_ = 0;
    int64_t numOut_ = 0;
};

#endif // UNIQUE_DIM_KERNEL_H
