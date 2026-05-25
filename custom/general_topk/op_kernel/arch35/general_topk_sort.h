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
 * \file general_topk_sort.h
 * \brief Sorting infrastructure — parallel sort algorithms used by FullSlice, Radix, and MultiBlock paths
 *
 * This file contains 7 sorting-related functions:
 *   1. ParallelBitonicSortUB  — UB-based bitonic merge sort (primary in-UB sort)
 *   2. ParallelOddEvenSortGM  — GM-based odd-even sort (fallback for n > maxMergeSortN)
 *   3. MergeCoRank            — Co-rank computation for parallel merge
 *   4. ParallelMergeSorted    — Parallel merge two sorted GM sequences
 *   5. ParallelMergeSortGM    — Multi-block merge sort (Phase1: bitonic in UB, Phase2: merge in GM)
 *   6. SortSliceParallel      — Sort an already-loaded slice (dispatches to bitonic or merge sort)
 *   7. SortSliceFromSource    — Load + sort a strided source slice (dispatches to bitonic or merge sort)
 *
 * All functions are __simt_callee__ (callable from __simt_vf__ context).
 * Sort direction is controlled by the `Largest` template parameter:
 *   - Largest=true  → sort descending (largest values first)
 *   - Largest=false → sort ascending (smallest values first)
 *
 * Internally, all comparisons use SortType (unsigned integer) produced by TopKTypeTrait<T>::Convert,
 * which maps signed/float values to a monotonic unsigned domain so that ascending unsigned comparison
 * matches the desired order.  The `Largest` parameter then controls whether the final output is reversed
 * (bitonic: sort ascending then reverse; merge: co-rank uses descending comparison).
 */

#ifndef GENERAL_TOPK_SORT_H
#define GENERAL_TOPK_SORT_H

#include "general_topk_base.h"

/*!
 * ParallelBitonicSortUB — In-UB bitonic merge sort for up to UB_SORT_MAX elements
 *
 * \tparam T        Input value type (float, half, int32_t, int64_t, etc.)
 * \tparam Largest  true = descending output (largest first), false = ascending output (smallest first)
 *
 * \param n         Number of valid elements to sort (may be non-power-of-2, up to UB_SORT_MAX=2048)
 * \param ubKeys    [in/out] UB buffer of SortType[UB_SORT_MAX], holding sort keys
 * \param ubValues  [in/out] UB buffer of T[UB_SORT_MAX], holding values to be reordered alongside keys
 * \param ubIndices [in/out] UB buffer of int64_t[UB_SORT_MAX], holding indices to be reordered alongside keys
 * \param tid       Thread ID within the block (threadIdx.x)
 * \param nt        Number of threads per block (blockDim.x, typically 256)
 *
 * Algorithm: Classic bitonic merge sort (Batcher, 1968).
 *   - Rounds: log2(nPow2) * log2(nPow2) / 2, each round fully parallel across nt threads
 *   - Sync barriers: log²(nPow2) total (n=1024→100, n=2048→132)
 *   - GM traffic: zero — entire sort happens in UB
 *
 * Non-power-of-2 handling:
 *   - Pads nPow2 - n positions with sentinel = ~SortType(0) (all bits set)
 *   - Sentinel sorts to the end in ascending order, so valid elements occupy [0..n-1]
 *   - Compare-exchange is unconditional: keys, values, and indices always swap
 *     when the sort direction demands it.  This ensures sentinel positions are
 *     correctly filled and valid elements propagate to [0..n-1].
 *
 * Largest handling:
 *   - Sort ascending first, then reverse [0..n-1] in-place in UB
 *   - Result: descending order (largest first) with stable index ordering
 *
 * Precondition:
 *   - ubKeys[0..n-1] must contain SortType keys (converted from T values)
 *   - ubValues[0..n-1] must contain the original T values
 *   - ubIndices[0..n-1] must contain original indices
 *   - Positions [n..UB_SORT_MAX-1] need NOT be pre-initialized; this function pads them with sentinel
 *
 * Postcondition:
 *   - ubValues[0..n-1] and ubIndices[0..n-1] contain sorted output
 *   - ubKeys[0..n-1] contain sorted SortType keys (caller typically ignores these after sort)
 *
 * Usage notes:
 *   - UB buffer size must be UB_SORT_MAX (2048) elements, even if n < 2048
 *   - All 3 buffers (ubKeys, ubValues, ubIndices) must be allocated with AlignAllocN(UB_SORT_MAX, sizeof(...))
 *     to satisfy 32-byte UB alignment
 *   - Caller must load keys/values/indices BEFORE invoking this function
 *   - Caller must read back ubValues/ubIndices AFTER this function and write to GM
 *   - This function is the primary in-UB sort, used by SortSliceParallel/FromSource when n <= UB_SORT_MAX,
 *     and by ParallelMergeSortGM Phase 1 for each UB_SORT_MAX-sized block
 */
template <typename T, bool Largest>
__simt_callee__ inline void ParallelBitonicSortUB(
    int64_t n, __ubuf__ typename TopKTypeTrait<T>::SortType* ubKeys,
    __ubuf__ T* ubValues, __ubuf__ int64_t* ubIndices,
    uint32_t tid, uint32_t nt)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    int64_t nPow2 = 1;
    while (nPow2 < n) nPow2 <<= 1;

    SortType sentinel = static_cast<SortType>(~static_cast<SortType>(0));
    for (int64_t i = n + static_cast<int64_t>(tid); i < nPow2;
         i += static_cast<int64_t>(nt)) {
        ubKeys[i] = sentinel;
        ubValues[i] = static_cast<T>(0);
        ubIndices[i] = static_cast<int64_t>(-1);
    }
    asc_syncthreads();

    for (int64_t sz = 2; sz <= nPow2; sz <<= 1) {
        for (int64_t st = sz >> 1; st > 0; st >>= 1) {
            for (int64_t i = static_cast<int64_t>(tid); i < nPow2 / 2;
                 i += static_cast<int64_t>(nt)) {
                int64_t idx = 2 * i - (i & (st - 1));
                int64_t partner = idx ^ st;
                bool ascBlock = ((idx / sz) % 2 == 0);
                SortType k1 = ubKeys[idx];
                SortType k2 = ubKeys[partner];
                bool sw;
                if (ascBlock) { sw = (idx < partner) ? (k1 > k2) : (k1 < k2); }
                else          { sw = (idx < partner) ? (k1 < k2) : (k1 > k2); }
                if (sw) {
                    SortType tk = ubKeys[idx];
                    ubKeys[idx] = ubKeys[partner];
                    ubKeys[partner] = tk;
                    T tv = ubValues[idx];
                    ubValues[idx] = ubValues[partner];
                    ubValues[partner] = tv;
                    int64_t ti = ubIndices[idx];
                    ubIndices[idx] = ubIndices[partner];
                    ubIndices[partner] = ti;
                }
            }
            asc_syncthreads();
        }
    }

    if constexpr (Largest) {
        for (int64_t i = static_cast<int64_t>(tid); i < n / 2;
             i += static_cast<int64_t>(nt)) {
            int64_t rev = n - 1 - i;
            T tv = ubValues[i]; ubValues[i] = ubValues[rev]; ubValues[rev] = tv;
            int64_t ti = ubIndices[i]; ubIndices[i] = ubIndices[rev]; ubIndices[rev] = ti;
        }
    }
    asc_syncthreads();
}

/*!
 * ParallelOddEvenSortGM — In-GM odd-even transposition sort (fallback for n > maxMergeSortN)
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction
 *
 * \param n         Number of elements to sort
 * \param values    [in/out] GM buffer of T[n], values to be sorted in-place
 * \param indices   [in/out] GM buffer of int64_t[n], indices to be reordered in-place
 * \param tid       Thread ID
 * \param nt        Number of threads
 *
 * Algorithm: Odd-even transposition sort — n passes, each pass swaps adjacent pairs
 *   in alternating even/odd starting positions.  Each pass is partially parallel
 *   (nt/2 threads handle nt/2 pairs simultaneously), followed by asc_syncthreads().
 *
 * Complexity: O(n²) comparisons total, O(n) passes, O(n/nt) sync barriers.
 *   Extremely slow for large n; only used as fallback when workspace is too small
 *   for merge sort (i.e., n > maxMergeSortN).  In normal operation this path is
 *   rarely triggered because maxMergeSortN is sized to accommodate typical inputs.
 *
 * Precondition: values[0..n-1] and indices[0..n-1] are loaded in GM.
 * Postcondition: values and indices are sorted in GM (descending if Largest, ascending if !Largest).
 *
 * Usage notes:
 *   - This is a LAST RESORT fallback; production scenarios should ensure maxMergeSortN is large enough
 *   - n passes means n barriers — performance degrades rapidly with n
 *   - No UB buffers required — everything happens in GM
 */
template <typename T, bool Largest>
__simt_callee__ inline void ParallelOddEvenSortGM(
    int64_t n, __gm__ T* values, __gm__ int64_t* indices,
    uint32_t tid, uint32_t nt)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    for (int64_t pass = 0; pass < n; pass++) {
        int64_t start = (pass % 2 == 0) ? 0 : 1;
        for (int64_t i = start + static_cast<int64_t>(tid) * 2;
             i + 1 < n; i += static_cast<int64_t>(nt) * 2) {
            SortType k1 = TopKTypeTrait<T>::Convert(values[i]);
            SortType k2 = TopKTypeTrait<T>::Convert(values[i + 1]);
            bool sw;
            if constexpr (Largest) { sw = (k1 < k2); }
            else                   { sw = (k1 > k2); }
            if (sw) {
                T tv = values[i]; values[i] = values[i + 1]; values[i + 1] = tv;
                int64_t ti = indices[i]; indices[i] = indices[i + 1]; indices[i + 1] = ti;
            }
        }
        asc_syncthreads();
    }
}

/*!
 * MergeCoRank — Compute co-rank (i, j) for parallel merge of two sorted sequences
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction (affects comparison semantics)
 *
 * \param rank      Target rank in the merged output (0-based)
 * \param na        Length of source sequence A
 * \param nb        Length of source sequence B
 * \param srcA      GM buffer of T[na], sorted sequence A
 * \param srcB      GM buffer of T[nb], sorted sequence B
 * \param coRankI   [out] Number of elements taken from A to reach rank
 * \param coRankJ   [out] Number of elements taken from B to reach rank (= rank - coRankI)
 *
 * Algorithm: Binary search on the co-rank diagonal to find the split point (i, j)
 *   such that A[i-1] and B[j-1] bracket the rank-th element in the merged sequence.
 *   O(log(min(na, nb))) GM reads per call.
 *
 * Comparison semantics depend on Largest:
 *   - !Largest (ascending): li > rj1 → too many from A, iHigh = i
 *   - Largest (descending): li < rj1 → too many from A, iHigh = i
 *
 * Precondition: srcA and srcB are already sorted in the direction specified by Largest.
 * Postcondition: coRankI + coRankJ = rank, and A[coRankI-1] and B[coRankJ] bracket the rank-th value.
 *
 * Usage notes:
 *   - Called by ParallelMergeSorted to partition work among threads
 *   - Each thread calls MergeCoRank twice (for rank and rankNext) to determine its merge segment
 *   - GM reads are uncoalesced (random access pattern inherent to co-rank algorithm)
 *   - For merge sort Phase 2, srcA/srcB point to GM workspace buffers
 */
template <typename T, bool Largest>
__simt_callee__ inline void MergeCoRank(
    int64_t rank, int64_t na, int64_t nb,
    __gm__ T* srcA, __gm__ T* srcB,
    int64_t& coRankI, int64_t& coRankJ)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    int64_t iLow = (rank > nb) ? (rank - nb) : 0;
    int64_t iHigh = (rank < na) ? rank : na;
    while (iLow < iHigh) {
        int64_t i = (iLow + iHigh) >> 1;
        int64_t j = rank - i;
        SortType li  = (i > 0)  ? TopKTypeTrait<T>::Convert(srcA[i - 1]) : SortType(0);
        SortType rj1 = (j < nb) ? TopKTypeTrait<T>::Convert(srcB[j])     : SortType(0);
        SortType rj  = (j > 0)  ? TopKTypeTrait<T>::Convert(srcB[j - 1]) : SortType(0);
        SortType li1 = (i < na) ? TopKTypeTrait<T>::Convert(srcA[i])     : SortType(0);
        if constexpr (!Largest) {
            if (i > 0 && j < nb && li > rj1) { iHigh = i; }
            else if (j > 0 && i < na && rj > li1) { iLow = i + 1; }
            else { iLow = i; iHigh = i; }
        } else {
            if (i > 0 && j < nb && li < rj1) { iHigh = i; }
            else if (j > 0 && i < na && rj < li1) { iLow = i + 1; }
            else { iLow = i; iHigh = i; }
        }
    }
    coRankI = iLow;
    coRankJ = rank - iLow;
}

/*!
 * ParallelMergeSorted — Merge two sorted GM sequences into a destination GM buffer
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction
 *
 * \param na        Length of source sequence A
 * \param nb        Length of source sequence B
 * \param srcVA     GM buffer of T[na], sorted values from A
 * \param srcVB     GM buffer of T[nb], sorted values from B
 * \param srcIA     GM buffer of int64_t[na], sorted indices from A
 * \param srcIB     GM buffer of int64_t[nb], sorted indices from B
 * \param dstV      GM buffer of T[na+nb], destination values
 * \param dstI      GM buffer of int64_t[na+nb], destination indices
 * \param tid       Thread ID
 * \param nt        Number of threads
 *
 * Algorithm: Each thread computes its output segment via MergeCoRank, then serially
 *   merges its assigned portion.  Fully parallel across all threads, no barriers
 *   needed within the merge (each thread writes to a disjoint output segment).
 *
 * Complexity: O((na+nb)/nt) comparisons per thread, O(log(min(na,nb))) GM reads
 *   per thread for co-rank computation.
 *
 * Precondition: srcVA/srcVB and srcIA/srcIB are sorted in the direction specified by Largest.
 * Postcondition: dstV/dstI contain the merged, sorted result.
 *
 * Usage notes:
 *   - Called by ParallelMergeSortGM in Phase 2 (bottom-up merge passes)
 *   - srcVA/srcVB may overlap with dstV (ping-pong buffer pattern) — caller must ensure
 *     no aliasing within each thread's segment (guaranteed by co-rank partitioning)
 *   - After all threads finish their segments, caller must call asc_syncthreads() to sync
 */
template <typename T, bool Largest>
__simt_callee__ inline void ParallelMergeSorted(
    int64_t na, int64_t nb,
    __gm__ T* srcVA, __gm__ T* srcVB,
    __gm__ int64_t* srcIA, __gm__ int64_t* srcIB,
    __gm__ T* dstV, __gm__ int64_t* dstI,
    uint32_t tid, uint32_t nt)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    int64_t total = na + nb;
    if (total <= 0) return;
    int64_t rank     = (static_cast<int64_t>(tid)     * total) / static_cast<int64_t>(nt);
    int64_t rankNext = (static_cast<int64_t>(tid + 1) * total) / static_cast<int64_t>(nt);
    int64_t startI, startJ, endI, endJ;
    MergeCoRank<T, Largest>(rank, na, nb, srcVA, srcVB, startI, startJ);
    if (rankNext < total) {
        MergeCoRank<T, Largest>(rankNext, na, nb, srcVA, srcVB, endI, endJ);
    } else {
        endI = na; endJ = nb;
    }
    int64_t i = startI, j = startJ, outPos = rank;
    while (i < endI && j < endJ) {
        SortType ka = TopKTypeTrait<T>::Convert(srcVA[i]);
        SortType kb = TopKTypeTrait<T>::Convert(srcVB[j]);
        bool pickA;
        if constexpr (!Largest) { pickA = (ka <= kb); }
        else                     { pickA = (ka >= kb); }
        if (pickA) {
            dstV[outPos] = srcVA[i]; dstI[outPos] = srcIA[i]; i++;
        } else {
            dstV[outPos] = srcVB[j]; dstI[outPos] = srcIB[j]; j++;
        }
        outPos++;
    }
    while (i < endI) { dstV[outPos] = srcVA[i]; dstI[outPos] = srcIA[i]; i++; outPos++; }
    while (j < endJ) { dstV[outPos] = srcVB[j]; dstI[outPos] = srcIB[j]; j++; outPos++; }
}

/*!
 * ParallelMergeSortGM — Multi-block merge sort for large slices (n > UB_SORT_MAX)
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction
 *
 * \param n             Number of elements to sort
 * \param values        [in/out] GM buffer of T[n], values to be sorted
 * \param indices       [in/out] GM buffer of int64_t[n], indices to be reordered
 * \param wsV           GM workspace for values ping-pong buffer (at least n elements)
 * \param wsI           GM workspace for indices ping-pong buffer (at least n elements)
 * \param ubKeys        UB buffer SortType[UB_SORT_MAX] for Phase 1 bitonic sort
 * \param ubValues      UB buffer T[UB_SORT_MAX] for Phase 1 bitonic sort
 * \param ubIndices     UB buffer int64_t[UB_SORT_MAX] for Phase 1 bitonic sort
 * \param maxMergeSortN Maximum n this function can handle; if n > maxMergeSortN, falls back to OddEvenSortGM
 * \param tid           Thread ID
 * \param nt            Number of threads
 *
 * Algorithm: Two-phase approach
 *   Phase 1: Divide n into UB_SORT_MAX-sized blocks, sort each block via ParallelBitonicSortUB
 *            (load GM→UB, sort in UB, write UB→GM).  O(n/UB_SORT_MAX) bitonic sorts.
 *   Phase 2: Bottom-up merge passes via ParallelMergeSorted, doubling block size each pass.
 *            Ping-pong between values/wsV and indices/wsI.  O(log(n/UB_SORT_MAX)) merge passes.
 *   If n > maxMergeSortN (workspace too small), falls back to ParallelOddEvenSortGM.
 *
 * Precondition: values[0..n-1] and indices[0..n-1] are loaded in GM.
 * Postcondition: values and indices are sorted in GM.
 *
 * Usage notes:
 *   - wsV and wsI must each have at least n elements, allocated in GM workspace
 *   - Workspace layout: wsV at WS_SORT_OFFSET, wsI at WS_SORT_OFFSET + aligned offset
 *     (see tiling.cpp for alignment calculation)
 *   - maxMergeSortN is computed by tiling based on available workspace size
 *   - ubKeys/ubValues/ubIndices are reused across all Phase 1 blocks (bump allocator, no Free)
 *   - After Phase 2, if final sorted data is in wsV/wsI (not values), this function copies back
 *   - UB buffers must be allocated with AlignAllocN(UB_SORT_MAX, sizeof(...))
 */
template <typename T, bool Largest>
__simt_callee__ inline void ParallelMergeSortGM(
    int64_t n, __gm__ T* values, __gm__ int64_t* indices,
    __gm__ T* wsV, __gm__ int64_t* wsI,
    __ubuf__ typename TopKTypeTrait<T>::SortType* ubKeys,
    __ubuf__ T* ubValues, __ubuf__ int64_t* ubIndices,
    int64_t maxMergeSortN,
    uint32_t tid, uint32_t nt)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    if (n > maxMergeSortN || maxMergeSortN <= 0) {
        ParallelOddEvenSortGM<T, Largest>(n, values, indices, tid, nt);
        return;
    }
    int64_t numBlocks = (n + UB_SORT_MAX - 1) / UB_SORT_MAX;
    for (int64_t b = 0; b < numBlocks; b++) {
        int64_t blockStart = b * UB_SORT_MAX;
        int64_t blockLen = (blockStart + UB_SORT_MAX <= n) ? UB_SORT_MAX : (n - blockStart);
        for (int64_t i = static_cast<int64_t>(tid); i < blockLen;
             i += static_cast<int64_t>(nt)) {
            ubKeys[i]   = TopKTypeTrait<T>::Convert(values[blockStart + i]);
            ubValues[i]  = values[blockStart + i];
            ubIndices[i] = indices[blockStart + i];
        }
        asc_syncthreads();
        ParallelBitonicSortUB<T, Largest>(blockLen, ubKeys, ubValues, ubIndices, tid, nt);
        asc_syncthreads();
        for (int64_t i = static_cast<int64_t>(tid); i < blockLen;
             i += static_cast<int64_t>(nt)) {
            values[blockStart + i]   = ubValues[i];
            indices[blockStart + i]  = ubIndices[i];
        }
        asc_syncthreads();
    }
    __gm__ T* srcV = values;
    __gm__ int64_t* srcI = indices;
    __gm__ T* dstV = wsV;
    __gm__ int64_t* dstI = wsI;
    int64_t blockSize = UB_SORT_MAX;
    while (blockSize < n) {
        int64_t numPairs = n / (2 * blockSize);
        int64_t remainder = n - numPairs * 2 * blockSize;
        for (int64_t p = 0; p < numPairs; p++) {
            int64_t leftStart = p * 2 * blockSize;
            ParallelMergeSorted<T, Largest>(
                blockSize, blockSize,
                srcV + leftStart, srcV + leftStart + blockSize,
                srcI + leftStart, srcI + leftStart + blockSize,
                dstV + leftStart, dstI + leftStart,
                tid, nt);
        }
        if (remainder > blockSize) {
            int64_t leftStart = numPairs * 2 * blockSize;
            ParallelMergeSorted<T, Largest>(
                blockSize, remainder - blockSize,
                srcV + leftStart, srcV + leftStart + blockSize,
                srcI + leftStart, srcI + leftStart + blockSize,
                dstV + leftStart, dstI + leftStart,
                tid, nt);
        } else if (remainder > 0) {
            int64_t leftStart = numPairs * 2 * blockSize;
            for (int64_t i = leftStart + static_cast<int64_t>(tid);
                 i < leftStart + remainder;
                 i += static_cast<int64_t>(nt)) {
                dstV[i] = srcV[i]; dstI[i] = srcI[i];
            }
        }
        asc_syncthreads();
        blockSize *= 2;
        __gm__ T* tmpV = srcV; srcV = dstV; dstV = tmpV;
        __gm__ int64_t* tmpI = srcI; srcI = dstI; dstI = tmpI;
    }
    if (srcV != values) {
        for (int64_t i = static_cast<int64_t>(tid); i < n;
             i += static_cast<int64_t>(nt)) {
            values[i]   = srcV[i];
            indices[i]  = srcI[i];
        }
        asc_syncthreads();
    }
}

/*!
 * SortSliceParallel — Sort a slice whose values/indices are already contiguous in GM
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction
 *
 * \param n             Number of elements to sort
 * \param values        [in/out] GM buffer of T[n], values to be sorted in-place
 * \param indices       [in/out] GM buffer of int64_t[n], indices to be reordered in-place
 * \param ubKeys        UB buffer SortType[UB_SORT_MAX] for bitonic sort
 * \param ubValues      UB buffer T[UB_SORT_MAX] for bitonic sort
 * \param ubIndices     UB buffer int64_t[UB_SORT_MAX] for bitonic sort
 * \param wsV           GM workspace for merge sort values ping-pong
 * \param wsI           GM workspace for merge sort indices ping-pong
 * \param maxMergeSortN Maximum n for merge sort; if n > maxMergeSortN, falls back to OddEven
 * \param tid           Thread ID
 * \param nt            Number of threads
 *
 * Dispatch logic:
 *   - n <= UB_SORT_MAX: Load GM→UB, ParallelBitonicSortUB in UB, write UB→GM
 *   - n > UB_SORT_MAX: ParallelMergeSortGM (Phase1 bitonic + Phase2 merge)
 *
 * Precondition: values[0..n-1] and indices[0..n-1] are loaded in contiguous GM.
 * Postcondition: values and indices are sorted in GM.
 *
 * Usage notes:
 *   - This is the "sort an already-loaded slice" path, used by Radix kernel's Sorted phase
 *     and MergeTopkKernel to sort the gathered top-k result
 *   - Values and indices must be contiguous (stride=1) in GM
 *   - UB buffers must be pre-allocated with AlignAllocN(UB_SORT_MAX, sizeof(...))
 *   - wsV/wsI must be pre-allocated in GM workspace (at least maxMergeSortN elements each)
 */
template <typename T, bool Largest>
__simt_callee__ inline void SortSliceParallel(
    int64_t n, __gm__ T* values, __gm__ int64_t* indices,
    __ubuf__ typename TopKTypeTrait<T>::SortType* ubKeys,
    __ubuf__ T* ubValues, __ubuf__ int64_t* ubIndices,
    __gm__ T* wsV, __gm__ int64_t* wsI, int64_t maxMergeSortN,
    uint32_t tid, uint32_t nt)
{
    if (n <= UB_SORT_MAX) {
        for (int64_t i = static_cast<int64_t>(tid); i < n;
             i += static_cast<int64_t>(nt)) {
            ubKeys[i]   = TopKTypeTrait<T>::Convert(values[i]);
            ubValues[i]  = values[i];
            ubIndices[i] = indices[i];
        }
        asc_syncthreads();
        ParallelBitonicSortUB<T, Largest>(n, ubKeys, ubValues, ubIndices, tid, nt);
        for (int64_t i = static_cast<int64_t>(tid); i < n;
             i += static_cast<int64_t>(nt)) {
            values[i]   = ubValues[i];
            indices[i]  = ubIndices[i];
        }
        asc_syncthreads();
    } else {
        ParallelMergeSortGM<T, Largest>(n, values, indices, wsV, wsI,
            ubKeys, ubValues, ubIndices, maxMergeSortN, tid, nt);
    }
}

/*!
 * SortSliceFromSource — Load a strided source slice into GM, then sort it
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction
 *
 * \param n             Number of elements to sort (= sliceSize for FullSlice path)
 * \param src           GM source buffer of T (accessed with stride: src[i * srcStride])
 * \param srcStride     Stride between consecutive source elements (typically td.sliceStride)
 * \param dstValues     [out] GM destination buffer of T[n], sorted output values
 * \param dstIndices    [out] GM destination buffer of int64_t[n], sorted output indices
 * \param ubKeys        UB buffer SortType[UB_SORT_MAX] for bitonic sort
 * \param ubValues      UB buffer T[UB_SORT_MAX] for bitonic sort
 * \param ubIndices     UB buffer int64_t[UB_SORT_MAX] for bitonic sort
 * \param wsV           GM workspace for merge sort values ping-pong
 * \param wsI           GM workspace for merge sort indices ping-pong
 * \param maxMergeSortN Maximum n for merge sort
 * \param tid           Thread ID
 * \param nt            Number of threads
 *
 * Dispatch logic:
 *   - n <= UB_SORT_MAX: Load strided GM→UB (keys, values, indices=0..n-1),
 *     ParallelBitonicSortUB in UB, write UB→dstValues/dstIndices
 *   - n > UB_SORT_MAX: Load strided GM→dstValues (contiguous, stride=1),
 *     init dstIndices=0..n-1, then ParallelMergeSortGM in-place on dstValues/dstIndices
 *
 * Precondition: src points to the start of the slice in GM.
 * Postcondition: dstValues/dstIndices contain sorted output.
 *
 * Usage notes:
 *   - This is the "load + sort" path, used by FullSlice kernel when Sorted=true
 *   - For n > UB_SORT_MAX, the strided source is first gathered into contiguous dstValues
 *     (this is necessary because merge sort requires contiguous GM buffers)
 *   - srcStride must be > 0 (typically td.sliceStride, usually 1 for contiguous inputs)
 *   - dstValues and dstIndices must NOT overlap with src (different GM regions)
 *   - UB buffers must be pre-allocated with AlignAllocN(UB_SORT_MAX, sizeof(...))
 */
template <typename T, bool Largest>
__simt_callee__ inline void SortSliceFromSource(
    int64_t n, __gm__ T* src, int64_t srcStride, __gm__ T* dstValues,
    __gm__ int64_t* dstIndices,
    __ubuf__ typename TopKTypeTrait<T>::SortType* ubKeys,
    __ubuf__ T* ubValues, __ubuf__ int64_t* ubIndices,
    __gm__ T* wsV, __gm__ int64_t* wsI, int64_t maxMergeSortN,
    uint32_t tid, uint32_t nt)
{
    if (n <= UB_SORT_MAX) {
        for (int64_t i = static_cast<int64_t>(tid); i < n;
             i += static_cast<int64_t>(nt)) {
            ubKeys[i]   = TopKTypeTrait<T>::Convert(src[i * srcStride]);
            ubValues[i]  = src[i * srcStride];
            ubIndices[i] = i;
        }
        asc_syncthreads();
        ParallelBitonicSortUB<T, Largest>(n, ubKeys, ubValues, ubIndices, tid, nt);
        for (int64_t i = static_cast<int64_t>(tid); i < n;
             i += static_cast<int64_t>(nt)) {
            dstValues[i]  = ubValues[i];
            dstIndices[i] = ubIndices[i];
        }
        asc_syncthreads();
    } else {
        for (int64_t i = static_cast<int64_t>(tid); i < n;
             i += static_cast<int64_t>(nt)) {
            dstValues[i]  = src[i * srcStride];
            dstIndices[i] = i;
        }
        asc_syncthreads();
        ParallelMergeSortGM<T, Largest>(n, dstValues, dstIndices, wsV, wsI,
            ubKeys, ubValues, ubIndices, maxMergeSortN, tid, nt);
    }
}

#endif  // GENERAL_TOPK_SORT_H