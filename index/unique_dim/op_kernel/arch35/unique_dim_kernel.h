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
constexpr int32_t ITEMS_PER_THREAD = 4;
constexpr int32_t SIMT_TILE_SIZE = SIMT_BLOCK_DIM * ITEMS_PER_THREAD; // 1024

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
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = coreStart + tid; i < coreStart + coreLen; i += threadNum) {
        indices[i] = static_cast<uint32_t>(i);
    }
}

// ============================================================
// Simt UB sanity test: mimic SimtBlockSort Step1 access pattern
// Each thread writes ITEMS_PER_THREAD=4 items to fill full tileSize
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtUbTestFull(__local_mem__ int64_t *ubBufA, __local_mem__ int64_t *ubBufB,
                           int64_t tileLen)
{
    int32_t tid = Simt::GetThreadIdx();
    // Step 1 mimic: each thread writes 4 items (same as SimtBlockSort)
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {
        int64_t idx = tid * ITEMS_PER_THREAD + j;
        ubBufA[idx] = (idx < tileLen) ? idx : -1;
    }
    Simt::ThreadBarrier();
    // Read back
    volatile int64_t val = ubBufA[tid];
    (void)val;
    // Also write to ubBufB
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {
        int64_t idx = tid * ITEMS_PER_THREAD + j;
        ubBufB[idx] = ubBufA[idx];
    }
    Simt::ThreadBarrier();
}

// ============================================================
// Simt copy utility: dst[i] = src[i] for i in [start, end)
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtCopyRange(int64_t start, int64_t end, __gm__ uint32_t *src, __gm__ uint32_t *dst)
{
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = start + tid; i < end; i += threadNum) {
        dst[i] = src[i];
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
                          __local_mem__ int64_t *ubBufA, __local_mem__ int64_t *ubBufB)
{
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();

    // Step 1: Each thread loads ITEMS_PER_THREAD items and sorts locally
    int64_t items[ITEMS_PER_THREAD];
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {
        int64_t idx = tid * ITEMS_PER_THREAD + j;
        items[j] = (idx < tileLen) ? static_cast<int64_t>(indices[tileGlobalStart + idx]) : -1;
    }

    // Sorting network for 4 elements (6 compare-and-swap operations)
    {
        int c = SimtRowCompare<T>(inputFlat, rowLen, items[0], items[1]);
        if (c > 0) { int64_t t = items[0]; items[0] = items[1]; items[1] = t; }
    }
    {
        int c = SimtRowCompare<T>(inputFlat, rowLen, items[2], items[3]);
        if (c > 0) { int64_t t = items[2]; items[2] = items[3]; items[3] = t; }
    }
    {
        int c = SimtRowCompare<T>(inputFlat, rowLen, items[0], items[2]);
        if (c > 0) { int64_t t = items[0]; items[0] = items[2]; items[2] = t; }
    }
    {
        int c = SimtRowCompare<T>(inputFlat, rowLen, items[1], items[3]);
        if (c > 0) { int64_t t = items[1]; items[1] = items[3]; items[3] = t; }
    }
    {
        int c = SimtRowCompare<T>(inputFlat, rowLen, items[1], items[2]);
        if (c > 0) { int64_t t = items[1]; items[1] = items[2]; items[2] = t; }
    }

    // Write sorted items to ubBufA
    for (int j = 0; j < ITEMS_PER_THREAD; ++j) {
        ubBufA[tid * ITEMS_PER_THREAD + j] = items[j];
    }
    Simt::ThreadBarrier();

    // Step 2: Cooperative merge — log2(256)=8 rounds
    __local_mem__ int64_t *readBuf = ubBufA;
    __local_mem__ int64_t *writeBuf = ubBufB;

    for (int32_t mergeWidth = ITEMS_PER_THREAD; mergeWidth < SIMT_TILE_SIZE; mergeWidth *= 2) {
        int32_t pairSize = 2 * mergeWidth;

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
                writeBuf[outIdx] = -1;
                continue;
            }

            // Binary search: find split point for this output element
            int64_t lo = (localOut > rightLen) ? (localOut - rightLen) : 0;
            lo = (lo < leftLen) ? lo : leftLen;
            int64_t hi = (localOut < leftLen) ? localOut : leftLen;

            while (lo < hi) {
                int64_t mid = lo + (hi - lo) / 2;
                int64_t jIdx = localOut - mid;
                int cmp = 0;
                if (jIdx > 0 && (rightStart + jIdx - 1) < tileLen) {
                    cmp = SimtRowCompare<T>(inputFlat, rowLen,
                        readBuf[leftStart + mid], readBuf[rightStart + jIdx - 1]);
                }
                if (jIdx > 0 && cmp >= 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }

            int64_t iIdx = lo;
            int64_t jIdx = localOut - lo;

            if (iIdx < leftLen && (jIdx >= rightLen ||
                SimtRowCompare<T>(inputFlat, rowLen,
                    readBuf[rightStart + jIdx], readBuf[leftStart + iIdx]) >= 0)) {
                writeBuf[outIdx] = readBuf[leftStart + iIdx];
            } else {
                writeBuf[outIdx] = readBuf[rightStart + jIdx];
            }
        }
        Simt::ThreadBarrier();

        __local_mem__ int64_t *tmp = readBuf;
        readBuf = writeBuf;
        writeBuf = tmp;
    }

    // Step 3: Write sorted result back to GM (uint32_t)
    for (int32_t i = tid; i < tileLen; i += threadNum) {
        indices[tileGlobalStart + i] = static_cast<uint32_t>(readBuf[i]);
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
            if (j > 0 && cmp >= 0) {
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
                          __local_mem__ uint32_t *ubLeft, __local_mem__ uint32_t *ubRight)
{
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();

    // Step 1: Cooperatively load left/right segments into UB (coalesced reads)
    for (int64_t i = tid; i < leftCount; i += threadNum) {
        ubLeft[i] = src[mergeStart + leftPos + i];
    }
    for (int64_t i = tid; i < rightCount; i += threadNum) {
        ubRight[i] = src[mergeMid + rightPos + i];
    }
    Simt::ThreadBarrier();

    // Step 2: Cooperatively merge from UB to GM
    for (int64_t outIdx = tid; outIdx < tileN; outIdx += threadNum) {
        // Binary search in ubLeft/ubRight (bounded by TILE_SIZE)
        int64_t lo = (outIdx > rightCount) ? (outIdx - rightCount) : 0;
        lo = (lo < leftCount) ? lo : leftCount;
        int64_t hi = (outIdx < leftCount) ? outIdx : leftCount;

        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            int64_t j = outIdx - mid;
            int cmp = 0;
            if (j > 0 && mid < leftCount) {
                cmp = SimtRowCompare<T>(inputFlat, rowLen,
                      static_cast<int64_t>(ubLeft[mid]),
                      static_cast<int64_t>(ubRight[j - 1]));
            }
            if (j > 0 && cmp >= 0) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        int64_t iIdx = lo;
        int64_t jIdx = outIdx - lo;

        uint32_t val;
        if (iIdx >= leftCount) {
            val = ubRight[jIdx];
        } else if (jIdx >= rightCount) {
            val = ubLeft[iIdx];
        } else {
            int cmp = SimtRowCompare<T>(inputFlat, rowLen,
                      static_cast<int64_t>(ubLeft[iIdx]),
                      static_cast<int64_t>(ubRight[jIdx]));
            val = (cmp <= 0) ? ubLeft[iIdx] : ubRight[jIdx];
        }
        dst[mergeStart + tileStart + outIdx] = val;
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
}

// ============================================================
// Simt Phase 4 Step 1: Local inclusive scan within core
// ============================================================
__simt_vf__ __aicore__ LAUNCH_BOUND(SIMT_BLOCK_DIM)
inline void SimtLocalScan(int64_t coreStart, int64_t coreLen,
                          __gm__ uint32_t *flags, int64_t coreId,
                          __gm__ uint32_t *partialSum, int64_t psStride)
{
    int32_t tid = Simt::GetThreadIdx();
    if (tid == 0) {
        int64_t runningSum = 0;
        for (int64_t i = 0; i < coreLen; i++) {
            runningSum += static_cast<int64_t>(flags[coreStart + i]);
            flags[coreStart + i] = static_cast<uint32_t>(runningSum);
        }
        partialSum[coreId * psStride] = static_cast<uint32_t>(runningSum);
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
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    int64_t myPrefix = static_cast<int64_t>(globalPrefix[coreId]);
    for (int64_t i = coreStart + tid; i < coreStart + coreLen; i += threadNum) {
        flags[i] = flags[i] + static_cast<uint32_t>(myPrefix);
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
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = coreStart + tid; i < coreStart + coreLen; i += threadNum) {
        int64_t origIdx = static_cast<int64_t>(sortedBackup[i]);
        int64_t groupIdx = static_cast<int64_t>(flags[i]) - 1;
        inverseOut[origIdx] = groupIdx;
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
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    int64_t totalElements = (outEnd - outStart) * rowLen;
    for (int64_t flat = tid; flat < totalElements; flat += threadNum) {
        int64_t outIdx = outStart + flat / rowLen;
        int64_t j = flat % rowLen;
        int64_t srcIdx = static_cast<int64_t>(compactKeys[outIdx]);
        valueOut[outIdx * rowLen + j] = inputFlat[srcIdx * rowLen + j];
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
    int32_t tid = Simt::GetThreadIdx();
    int32_t threadNum = Simt::GetThreadNum();
    for (int64_t i = cntStart + tid; i < cntEnd; i += threadNum) {
        countsOut[i] = static_cast<int64_t>(positions[i + 1]) - static_cast<int64_t>(positions[i]);
    }
}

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

        // UB double-buffer for cooperative merge sort: 2 * tileSize * 8B = 16KB
        // Reused for Phase 2 tiled merge as left_buf / right_buf (cast to uint32_t*)
        uint32_t blockSize = GetDataBlockSizeInBytes();
        int64_t sortBufUbSize = CeilAlign(tileSize_ * sizeof(int64_t), blockSize);
        pipe_->InitBuffer(ubBufA_, sortBufUbSize);
        pipe_->InitBuffer(ubBufB_, sortBufUbSize);

        // Cache UB pointers for Simt: int64_t for BlockSort sentinel, uint32_t for TileMerge
        ubBufAPtr64_ = (__local_mem__ int64_t *)ubBufA_.Get<int64_t>().GetPhyAddr();
        ubBufBPtr64_ = (__local_mem__ int64_t *)ubBufB_.Get<int64_t>().GetPhyAddr();
        ubBufAPtr32_ = (__local_mem__ uint32_t *)ubBufA_.Get<uint32_t>().GetPhyAddr();
        ubBufBPtr32_ = (__local_mem__ uint32_t *)ubBufB_.Get<uint32_t>().GetPhyAddr();

        int64_t shapeBufSize = CeilAlign(SHAPE_LEN * sizeof(uint64_t), blockSize);
        pipe_->InitBuffer(shapeBuf_, shapeBufSize);

        // ---- Simt UB sanity test (full tileSize access) ----
        Simt::VF_CALL<SimtUbTestFull>(
            Simt::Dim3(blockDimX_),
            ubBufAPtr64_, ubBufBPtr64_, tileSize_);
        // ---- end Simt UB sanity test ----
    }

    __aicore__ inline void Process()
    {
        if (numInp_ == 0) {
            OutputEmptyShape();
            return;
        }

        Phase0_InitIndices();
        PipeBarrier<PIPE_ALL>();
        SyncAll();

        // Phase1_BlockSort();
        // PipeBarrier<PIPE_ALL>();
        // SyncAll();

        // Phase2_CrossCoreMerge();

        // Phase2b_BackupSortedIndices();
        // PipeBarrier<PIPE_ALL>();
        // SyncAll();

        // Phase3_AdjacentDiff();
        // PipeBarrier<PIPE_ALL>();
        // SyncAll();

        // Phase4_PrefixSum();

        // if constexpr (RETURN_INVERSE) {
        //     Phase5_ScatterInverse();
        //     PipeBarrier<PIPE_ALL>();
        //     SyncAll();
        // }

        // Phase6_UniqueDetectAndGather();

        // if constexpr (RETURN_COUNTS) {
        //     Phase7_ComputeCounts();
        // }

        // Phase8_OutputShape();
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

    // Scalar row comparison for merge_path_partition (reads from GM via GlobalTensor)
    __aicore__ inline int ScalarRowCompare(int64_t a, int64_t b)
    {
        for (int64_t j = 0; j < rowLen_; j++) {
            T lhs = inputFlatGm_.GetValue(a * rowLen_ + j);
            T rhs = inputFlatGm_.GetValue(b * rowLen_ + j);
            int cmp = ScalarCompare<T>(lhs, rhs);
            if (cmp != 0) {
                return cmp;
            }
        }
        return 0;
    }

    // merge_path_partition: binary search in the merge matrix
    // Finds the number of elements taken from the left half at diagonal `diag`
    __aicore__ inline int64_t MergePathPartition(GlobalTensor<uint32_t> &src, int64_t mergeStart,
                                                   int64_t leftLen, int64_t mergeMid,
                                                   int64_t rightLen, int64_t diag)
    {
        int64_t lo = (diag > rightLen) ? (diag - rightLen) : 0;
        lo = (lo < leftLen) ? lo : leftLen;
        int64_t hi = (diag < leftLen) ? diag : leftLen;

        while (lo < hi) {
            int64_t mid = lo + (hi - lo) / 2;
            int64_t j = diag - mid;
            if (j > 0 && mid < leftLen) {
                int64_t a = static_cast<int64_t>(src.GetValue(mergeStart + mid));
                int64_t b = static_cast<int64_t>(src.GetValue(mergeMid + j - 1));
                int cmp = ScalarRowCompare(a, b);
                if (cmp < 0) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            } else {
                hi = mid;
            }
        }
        return lo;
    }

    // Tiled merge of a single merge pair (matches GPU block_merge_tiled_kernel)
    // Processes the merge in tiles of tileSize_, using UB staging
    __aicore__ inline void TiledMergePair(GlobalTensor<uint32_t> &srcTensor,
                                           GlobalTensor<uint32_t> &dstTensor,
                                           int64_t mergeStart, int64_t mergeMid, int64_t mergeEnd)
    {
        int64_t leftLen = mergeMid - mergeStart;
        int64_t rightLen = mergeEnd - mergeMid;
        int64_t totalLen = leftLen + rightLen;
        int64_t numTiles = CeilDiv64(totalLen, tileSize_);

        __gm__ uint32_t *srcPtr = (__gm__ uint32_t *)srcTensor.GetPhyAddr();
        __gm__ uint32_t *dstPtr = (__gm__ uint32_t *)dstTensor.GetPhyAddr();
        __gm__ T *inputFlatPtr = (__gm__ T *)inputFlatGm_.GetPhyAddr();

        for (int64_t tile = 0; tile < numTiles; tile++) {
            int64_t tileStart = tile * tileSize_;
            int64_t tileEnd = Min64(tileStart + tileSize_, totalLen);
            int64_t tileN = tileEnd - tileStart;

            // merge_path_partition for tile boundaries (scalar, O(log(L)) row compares each)
            int64_t leftPos = MergePathPartition(srcTensor, mergeStart, leftLen, mergeMid, rightLen, tileStart);
            int64_t leftNext = MergePathPartition(srcTensor, mergeStart, leftLen, mergeMid, rightLen, tileEnd);

            int64_t rightPos = tileStart - leftPos;
            int64_t leftCount = leftNext - leftPos;
            int64_t rightCount = tileN - leftCount;

            Simt::VF_CALL<SimtTileMerge<T>>(
                Simt::Dim3(blockDimX_),
                mergeStart, mergeMid,
                tileStart, tileN,
                leftPos, leftCount, rightPos, rightCount,
                srcPtr, dstPtr,
                inputFlatPtr, rowLen_,
                ubBufAPtr32_, ubBufBPtr32_);
        }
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

        // Step 1: Sort each tile using Simt cooperative merge sort
        for (int64_t t = 0; t < numLocalTiles; t++) {
            int64_t tileOff = t * tileSize_;
            int64_t tileLen = Min64(tileSize_, coreLen_ - tileOff);

            Simt::VF_CALL<SimtBlockSort<T>>(
                Simt::Dim3(blockDimX_),
                coreStart_ + tileOff, tileLen,
                (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
                (__gm__ T *)inputFlatGm_.GetPhyAddr(),
                rowLen_,
                ubBufAPtr64_, ubBufBPtr64_);
        }

        // Step 2: Merge sorted tiles within core (if multiple tiles)
        if (numLocalTiles > 1) {
            int64_t width = tileSize_;
            int32_t round = 0;

            while (width < coreLen_) {
                for (int64_t i = 0; i < coreLen_; i += 2 * width) {
                    int64_t left = coreStart_ + i;
                    int64_t mid = coreStart_ + Min64(i + width, coreLen_);
                    int64_t right = coreStart_ + Min64(i + 2 * width, coreLen_);
                    if (mid < right) {
                        if (round % 2 == 0) {
                            Simt::VF_CALL<SimtGMMerge<T>>(
                                Simt::Dim3(blockDimX_),
                                left, mid, right,
                                (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
                                (__gm__ uint32_t *)sortBufGm_.GetPhyAddr(),
                                (__gm__ T *)inputFlatGm_.GetPhyAddr(),
                                rowLen_);
                        } else {
                            Simt::VF_CALL<SimtGMMerge<T>>(
                                Simt::Dim3(blockDimX_),
                                left, mid, right,
                                (__gm__ uint32_t *)sortBufGm_.GetPhyAddr(),
                                (__gm__ uint32_t *)indicesGm_.GetPhyAddr(),
                                (__gm__ T *)inputFlatGm_.GetPhyAddr(),
                                rowLen_);
                        }
                    }
                }
                width *= 2;
                round++;
            }

            if (round % 2 == 1) {
                Simt::VF_CALL<SimtCopyRange>(
                    Simt::Dim3(blockDimX_),
                    coreStart_, coreStart_ + coreLen_,
                    (__gm__ uint32_t *)sortBufGm_.GetPhyAddr(),
                    (__gm__ uint32_t *)indicesGm_.GetPhyAddr());
            }
        }
    }

    // ============================================================
    // Phase 2: Cross-core tiled merge (matches GPU block_merge_tiled_kernel)
    //
    // For each merge width, each active core handles one merge pair.
    // The merge pair is processed tile-by-tile with UB staging.
    // Alternates src/dst buffers to avoid copy-back between rounds.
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
                        // Read indices, write sortBuf
                        TiledMergePair(indicesGm_, sortBufGm_, mergeStart, mergeMid, mergeEnd);
                    } else {
                        // Read sortBuf, write indices
                        TiledMergePair(sortBufGm_, indicesGm_, mergeStart, mergeMid, mergeEnd);
                    }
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

        PipeBarrier<PIPE_ALL>();
        SyncAll();

        if (coreId_ == 0) {
            int64_t prefix = 0;
            for (int64_t c = 0; c < coreNum_; c++) {
                int64_t val = static_cast<int64_t>(partialSumGm_.GetValue(c * psStride));
                globalPrefixGm_.SetValue(c, static_cast<uint32_t>(prefix));
                prefix += val;
            }
            totalUnique_ = prefix;
        }

        PipeBarrier<PIPE_ALL>();
        SyncAll();

        Simt::VF_CALL<SimtAddGlobalPrefix>(
            Simt::Dim3(blockDimX_),
            coreStart_, coreLen_,
            (__gm__ uint32_t *)flagsGm_.GetPhyAddr(),
            coreId_,
            (__gm__ uint32_t *)globalPrefixGm_.GetPhyAddr());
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

        if (coreId_ == 0) {
            globalPrefixGm_.SetValue(coreNum_, static_cast<uint32_t>(totalUnique_));
        }
        PipeBarrier<PIPE_ALL>();
        SyncAll();

        int64_t numOut = static_cast<int64_t>(globalPrefixGm_.GetValue(coreNum_));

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
                positionsGm_.SetValue(numOut, static_cast<uint32_t>(numInp_));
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

    // UB buffers: double-buffer for sort/tile merge + shape output
    TBuf<TPosition::VECCALC> ubBufA_;
    TBuf<TPosition::VECCALC> ubBufB_;
    TBuf<TPosition::VECCALC> shapeBuf_;

    // Cached UB pointers for Simt (TBuf has no GetPhyAddr, must go through LocalTensor)
    __local_mem__ int64_t *ubBufAPtr64_ = nullptr;
    __local_mem__ int64_t *ubBufBPtr64_ = nullptr;
    __local_mem__ uint32_t *ubBufAPtr32_ = nullptr;
    __local_mem__ uint32_t *ubBufBPtr32_ = nullptr;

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
