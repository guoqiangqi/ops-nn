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
 * \file general_topk_multi.h
 * \brief Segment-merge MultiBlock VFs for large single-slice case
 *
 * Architecture: Each core independently processes its segment (RadixSelect + Gather),
 * then core 0 merges all local top-k candidates to find the global top-k.
 * This eliminates the need for per-iteration SyncAll cross-core synchronization
 * that the previous shared-histogram approach required.
 *
 * Segment-merge workflow (2 VF calls, 1 SyncAll):
 *   1. PerCoreRadixGatherKernel: All cores independently do
 *      RadixSelect + GatherOneSlice on their segment → write local top-k to GM
 *   2. SyncAll (ensure all cores' local top-k visible)
 *   3. MergeTopkKernel: Core 0 sorts all needCore*k candidates → extract global top-k
 *
 * Mathematical correctness: If element x is in global top-k, then x must be in
 * its segment's local top-k (at most k-1 elements globally can be better than x,
 * so at most k-1 elements in any segment can be better than x).
 *
 * GM workspace layout:
 *   [0]:           localTopkV (needCore × k × sizeof(T))
 *   [localTopkIOff]: localTopkI (needCore × k × sizeof(int64_t), 8B aligned)
 *   [wsSortOff]:   wsV + wsI (merge sort workspace, 4K aligned)
 *
 * UB buffers (allocated by ProcessMultiBlock):
 *   - histogram[HIST_BUF_N] (for RadixSelectOneSlice in Phase 1)
 *   - gatherCounter (for GatherOneSlice in Phase 1)
 *   - equalCounter (for GatherOneSlice in Phase 1)
 *   - ubSortKeys/ubSortValues/ubSortIndices[UB_SORT_MAX] (for MergeTopkKernel in Phase 2)
 */

#ifndef GENERAL_TOPK_MULTI_H
#define GENERAL_TOPK_MULTI_H

#include "general_topk_base.h"
#include "general_topk_sort.h"
#include "general_topk_select.h"

/*!
 * PerCoreRadixGatherKernel — Each core independently processes its segment
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction (determines "better" comparison for GatherOneSlice)
 *
 * \param segStart    Start index of this core's segment within the slice (inclusive)
 * \param segEnd      End index of this core's segment (exclusive)
 * \param sliceStride Stride between consecutive source elements in inputX
 * \param sliceBase   GM base offset of the single slice (from sliceOffsets[0])
 * \param k           Number of top elements to select per segment
 * \param inputX      GM source buffer
 * \param localTopkV  GM buffer T[needCore*k], per-core local top-k values area
 *                    Core i writes to localTopkV[i*k .. (i+1)*k-1]
 * \param localTopkI  GM buffer int64_t[needCore*k], per-core local top-k indices area
 * \param histogram   UB buffer uint32_t[HIST_BUF_N], for RadixSelectOneSlice
 * \param gatherCounter UB buffer int32_t[32 aligned], for GatherOneSlice Pass 1
 * \param equalCounter  UB buffer int32_t[EQUAL_CNT_N], for GatherOneSlice Pass 2
 *
 * Algorithm: Three-step per-core processing on the assigned segment:
 *   Step 1: RadixSelectOneSlice on seg[segStart..segEnd-1] → find local kthVal
 *   Step 2: GatherOneSlice on seg → collect local top-k into per-core GM area
 *   Step 3: Shift indices from segment-relative (0..segSize-1) to global (+= segStart)
 *   Step 4: DCCI on per-core local top-k GM area (flush cache for cross-core visibility)
 *
 * All steps use UB buffers (histogram, counters) — no GM atomic operations needed.
 * Each core has its own UB, so RadixSelectOneSlice and GatherOneSlice work
 * exactly the same as in the single-core ProcessRadix path.
 *
 * Precondition:
 *   - k < segSize (ensured by Process dispatch condition)
 *   - localTopkV and localTopkI are pre-allocated in GM workspace
 *   - histogram, gatherCounter, equalCounter are pre-allocated in UB
 *
 * Postcondition:
 *   - localTopkV[coreId*k .. (coreId+1)*k-1] contains this core's local top-k values (unordered)
 *   - localTopkI[coreId*k .. (coreId+1)*k-1] contains global indices (0..sliceSize-1)
 *   - Cache is flushed (DCCI) so core 0 can read this data after SyncAll
 *
 * Usage notes:
 *   - Called by all cores (no early-return — all cores participate)
 *   - coreId = blockIdx.x determines the per-core GM offset
 *   - After all cores finish, ProcessMultiBlock calls SyncAll
 *   - No cross-core synchronization within this kernel (each core works independently)
 */
template <typename T, bool Largest>
__simt_vf__ __aicore__ __launch_bounds__(TOPK_THREAD_NUM)
inline void PerCoreRadixGatherKernel(
    int64_t segStart, int64_t segEnd, int64_t sliceStride,
    int64_t sliceBase, int32_t k,
    __gm__ T* inputX,
    __gm__ T* localTopkV, __gm__ int64_t* localTopkI,
    __ubuf__ uint32_t* histogram,
    __ubuf__ int32_t* gatherCounter,
    __ubuf__ int32_t* equalCounter)
{
    uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    uint32_t nt  = static_cast<uint32_t>(blockDim.x);
    int32_t coreId = static_cast<int32_t>(blockIdx.x);

    int64_t segSize = segEnd - segStart;
    int64_t segBase = sliceBase + segStart * sliceStride;
    int64_t outOff  = static_cast<int64_t>(coreId) * static_cast<int64_t>(k);

    uint64_t remK;
    if constexpr (Largest) { remK = static_cast<uint64_t>(segSize) - static_cast<uint64_t>(k) + 1; }
    else                   { remK = static_cast<uint64_t>(k); }

    auto kthVal = RadixSelectOneSlice<T>(segSize, segBase, sliceStride,
        remK, tid, nt, inputX, histogram);

    GatherOneSlice<T, Largest>(segSize, segBase, sliceStride, k, kthVal,
        inputX, localTopkV + outOff, localTopkI + outOff,
        gatherCounter, equalCounter, tid, nt);

    asc_syncthreads();
    for (int64_t i = static_cast<int64_t>(tid); i < static_cast<int64_t>(k);
         i += static_cast<int64_t>(nt)) {
        localTopkI[outOff + i] += segStart;
    }

    asc_syncthreads();
    if (tid == 0) {
        asc_dcci_entire(localTopkV + outOff);
        asc_dcci_entire(localTopkI + outOff);
    }
}

/*!
 * MergeTopkKernel — Core 0 merges all local top-k candidates into global top-k
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction
 *
 * \param k               Number of top elements to select globally
 * \param needCore        Total number of AI cores participating
 * \param localTopkV      GM buffer T[needCore*k], all cores' local top-k values (unordered)
 * \param localTopkI      GM buffer int64_t[needCore*k], all cores' local top-k global indices
 * \param outputValues    GM output buffer T[k] for final global top-k values
 * \param outputIndices   GM output buffer int64_t[k] for final global top-k indices
 * \param ubSortKeys      UB buffer SortType[UB_SORT_MAX] for SortSliceParallel
 * \param ubSortValues    UB buffer T[UB_SORT_MAX] for SortSliceParallel
 * \param ubSortIndices   UB buffer int64_t[UB_SORT_MAX] for SortSliceParallel
 * \param wsV             GM workspace for merge sort values (needed if totalCandidates > UB_SORT_MAX)
 * \param wsI             GM workspace for merge sort indices
 * \param maxMergeSortN   Maximum n for merge sort workspace
 *
 * Algorithm:
 *   1. SortSliceParallel on totalCandidates = needCore*k elements in localTopkV/localTopkI
 *      (bitonic sort in UB if totalCandidates <= UB_SORT_MAX, merge sort in GM otherwise)
 *   2. After sorting, global top-k occupies positions [0..k-1] in the sorted result
 *   3. Copy top-k from sorted localTopkV/localTopkI to output GM buffers
 *
 * Correctness: After sorting, the k best elements are in positions [0..k-1].
 *   - Largest=true: descending order, [0] = largest, [k-1] = k-th largest
 *   - Largest=false: ascending order, [0] = smallest, [k-1] = k-th smallest
 *
 * Precondition:
 *   - localTopkV and localTopkI contain valid local top-k data from all cores (after SyncAll)
 *   - All indices in localTopkI are global (0..sliceSize-1), shifted by PerCoreRadixGatherKernel
 *   - ubSortKeys/ubSortValues/ubSortIndices are pre-allocated in UB
 *
 * Postcondition:
 *   - outputValues[0..k-1] and outputIndices[0..k-1] contain the global top-k result
 *   - Output is in sorted order (descending for Largest, ascending for !Largest)
 *
 * Usage notes:
 *   - Only core 0 executes (blockIdx.x != 0 → early return)
 *   - For typical cases (k small, needCore moderate), totalCandidates ≈ 80-800
 *     → bitonic sort in UB, very fast (~0.5-2μs)
 *   - For large totalCandidates (> UB_SORT_MAX), uses ParallelMergeSortGM in GM
 *   - Output is always sorted (both Sorted=true and Sorted=false produce sorted output;
 *     for Sorted=false, sorted order is a valid "undefined" output order)
 */
template <typename T, bool Largest>
__simt_vf__ __aicore__ __launch_bounds__(TOPK_THREAD_NUM)
inline void MergeTopkKernel(
    int32_t k, int32_t needCore,
    __gm__ T* localTopkV, __gm__ int64_t* localTopkI,
    __gm__ T* outputValues, __gm__ int64_t* outputIndices,
    __ubuf__ typename TopKTypeTrait<T>::SortType* ubSortKeys,
    __ubuf__ T* ubSortValues, __ubuf__ int64_t* ubSortIndices,
    __gm__ T* wsV, __gm__ int64_t* wsI, int64_t maxMergeSortN)
{
    if (static_cast<uint32_t>(blockIdx.x) != 0) return;

    uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    uint32_t nt  = static_cast<uint32_t>(blockDim.x);
    int64_t totalCandidates = static_cast<int64_t>(needCore) * static_cast<int64_t>(k);

    SortSliceParallel<T, Largest>(totalCandidates, localTopkV, localTopkI,
        ubSortKeys, ubSortValues, ubSortIndices,
        wsV, wsI, maxMergeSortN, tid, nt);
    asc_syncthreads();

    for (int64_t i = static_cast<int64_t>(tid); i < static_cast<int64_t>(k);
         i += static_cast<int64_t>(nt)) {
        outputValues[i]  = localTopkV[i];
        outputIndices[i] = localTopkI[i];
    }
}

#endif  // GENERAL_TOPK_MULTI_H