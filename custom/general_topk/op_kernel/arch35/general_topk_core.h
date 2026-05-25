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
 * \file general_topk_core.h
 * \brief Single-core VF entry kernels — 4 kernel functions dispatched by Process
 *
 * This file contains the 4 __simt_vf__ kernel entry points:
 *   1. FullSliceSimtKernel      — k >= sliceSize, select all elements (sorted or unsorted)
 *   2. GeneralTopkSmallKernel   — sliceSize <= 32, bitonic sort in warp (k <= 32)
 *   3. GeneralTopkK1Kernel      — k == 1, warp reduction (fast top-1 path)
 *   4. GeneralTopkRadixKernel   — Default path: RadixSelect + Gather + optional Sort
 *
 * Each kernel is launched via asc_vf_call from Process() with TOPK_THREAD_NUM threads.
 * Kernels receive pre-allocated UB buffers as __ubuf__ pointers (bump allocator, no Free).
 * Kernels iterate over numSlices slices within a batch, reading slice offsets from sliceOffsets[].
 *
 * Dependencies:
 *   - general_topk_sort.h   — Sorting infrastructure (bitonic, merge sort, SortSliceParallel/FromSource)
 *   - general_topk_select.h — Selection algorithms (BitonicSort32/64Lane, SelectTop1, RadixSelect, Gather)
 */

#ifndef GENERAL_TOPK_CORE_H
#define GENERAL_TOPK_CORE_H

#include "general_topk_base.h"
#include "general_topk_sort.h"
#include "general_topk_select.h"

/*!
 * FullSliceSimtKernel — Select all elements when k >= sliceSize
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction (only meaningful when Sorted=true)
 * \tparam Sorted   true = sort output, false = copy without sorting
 *
 * \param numSlices      Number of slices to process in this batch
 * \param sliceSize      Number of elements per slice (= k in this path)
 * \param sliceStride    Stride between consecutive source elements
 * \param inputX         GM source buffer
 * \param outputValues   GM output buffer for values
 * \param outputIndices  GM output buffer for indices
 * \param sliceOffsets   UB buffer int64_t[numSlices], pre-computed slice base offsets
 * \param ubKeys         UB buffer SortType[UB_SORT_MAX] (only used when Sorted=true)
 * \param ubValues       UB buffer T[UB_SORT_MAX] (only used when Sorted=true)
 * \param ubIndices      UB buffer int64_t[UB_SORT_MAX] (only used when Sorted=true)
 * \param wsV            GM workspace for merge sort values (only used when Sorted=true && sliceSize > UB_SORT_MAX)
 * \param wsI            GM workspace for merge sort indices
 * \param maxMergeSortN  Maximum n for merge sort workspace
 *
 * Behavior:
 *   - Sorted=true:  SortSliceFromSource loads strided source, sorts in UB/GM, writes sorted output
 *   - Sorted=false: Direct GM copy (inputX[base + i * stride] → outputValues[outOff + i], index = i)
 *
 * Usage notes:
 *   - This kernel is only invoked when k >= sliceSize (all elements selected)
 *   - When Sorted=false, ubKeys/ubValues/ubIndices/wsV/wsI are unused but still passed as parameters
 *     (bump allocator pre-allocates them regardless; no UB waste since this path has its own allocation)
 *   - Slice offsets must be pre-computed by ComputeSliceOffsets before this kernel is called
 *   - Output layout: outputValues[s * sliceSize + i], outputIndices[s * sliceSize + i]
 */
template <typename T, bool Largest, bool Sorted>
__simt_vf__ __aicore__
__launch_bounds__(TOPK_THREAD_NUM) inline void FullSliceSimtKernel(
    int64_t numSlices, int64_t sliceSize, int64_t sliceStride, __gm__ T *inputX,
    __gm__ T *outputValues, __gm__ int64_t *outputIndices,
    __ubuf__ int64_t *sliceOffsets,
    __ubuf__ typename TopKTypeTrait<T>::SortType *ubKeys,
    __ubuf__ T *ubValues, __ubuf__ int64_t *ubIndices,
    __gm__ T *wsV, __gm__ int64_t *wsI, int64_t maxMergeSortN) {
  using SortType = typename TopKTypeTrait<T>::SortType;
  uint32_t tid = static_cast<uint32_t>(threadIdx.x);
  uint32_t nt = static_cast<uint32_t>(blockDim.x);

  for (int64_t s = 0; s < numSlices; s++) {
    int64_t base = sliceOffsets[s];
    int64_t outOff = s * sliceSize;

    if constexpr (Sorted) {
      SortSliceFromSource<T, Largest>(sliceSize, inputX + base, sliceStride,
          outputValues + outOff, outputIndices + outOff,
          ubKeys, ubValues, ubIndices, wsV, wsI, maxMergeSortN, tid, nt);
    } else {
      for (int64_t i = static_cast<int64_t>(tid); i < sliceSize;
           i += static_cast<int64_t>(nt)) {
        outputValues[outOff + i] = inputX[base + i * sliceStride];
        outputIndices[outOff + i] = i;
      }
    }
  }
}

/*!
 * GeneralTopkSmallKernel — Top-k for sliceSize <= 32 via warp bitonic sort
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction
 *
 * \param numSlices      Number of slices to process in this batch
 * \param sliceSize      Number of elements per slice (<= 32)
 * \param sliceStride    Stride between consecutive source elements
 * \param k              Number of top elements to select
 * \param inputX         GM source buffer
 * \param outputValues   GM output buffer for values
 * \param outputIndices  GM output buffer for indices
 * \param histogram      UB buffer uint32_t[HIST_BUF_N], dual purpose:
 *                        - BitonicSort32Lane: stores sorted keys per lane
 *                        - BitonicSort64Slice: unused (sortKeys/gatherCounter used instead)
 * \param gatherCounter  UB buffer int32_t[32 aligned], dual purpose:
 *                        - BitonicSort32Lane: stores sorted indices per lane
 *                        - BitonicSort64Slice: stores sorted indices per lane (shared with sortKeys)
 * \param sortKeys       UB buffer int64_t[32 aligned], used by BitonicSort64Slice for 64-bit keys
 * \param sliceOffsets   UB buffer int64_t[numSlices], pre-computed slice base offsets
 *
 * Algorithm: Per-slice warp bitonic sort, then extract top-k from sorted result.
 *   - sizeof(SortType) <= 4: BitonicSort32Lane (packed key+idx, 0 barriers)
 *   - sizeof(SortType) > 4:  BitonicSort64Slice (UB-based, 25 barriers)
 *   After sorting, extract top-k:
 *     - Largest: read from end of sorted array (position 31-tid down to 31-k+1)
 *     - !Largest: read from beginning (position 0..k-1)
 *
 * Usage notes:
 *   - Only invoked when sliceSize <= 32 (single warp can sort entire slice)
 *   - k may be > sliceSize; in that case, nv = min(sliceSize, k) elements are output
 *   - Sorted output is implicit (bitonic sort produces sorted order) — no separate Sort step needed
 *   - histogram/gatherCounter/sortKeys buffers are shared across slices within a batch
 *     (bump allocator, no Free; contents are overwritten each slice)
 *   - Output layout: outputValues[s * k + i], outputIndices[s * k + i]
 */
template <typename T, bool Largest>
__simt_vf__ __aicore__ __launch_bounds__(TOPK_THREAD_NUM)
inline void GeneralTopkSmallKernel(
    int64_t numSlices, int64_t sliceSize, int64_t sliceStride, int32_t k,
    __gm__ T* inputX, __gm__ T* outputValues, __gm__ int64_t* outputIndices,
    __ubuf__ uint32_t* histogram,
    __ubuf__ int32_t* gatherCounter,
    __ubuf__ int64_t* sortKeys,
    __ubuf__ int64_t* sliceOffsets)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    uint32_t laneId = tid % 32;
    if (k <= 0) return;

    for (int64_t s = 0; s < numSlices; s++) {
        int64_t base = sliceOffsets[s];
        int64_t outOff = s * static_cast<int64_t>(k);

        if constexpr (sizeof(SortType) <= 4) {
            uint64_t myPair;
            if (static_cast<int64_t>(laneId) < sliceSize) {
                SortType sk = TopKTypeTrait<T>::Convert(inputX[base + laneId * sliceStride]);
                myPair = (static_cast<uint64_t>(sk) << 32) | static_cast<uint64_t>(laneId);
            } else {
                myPair = Largest ? 0 : ~static_cast<uint64_t>(0);
            }
            bool sentinel;
            myPair = BitonicSort32Lane<T, Largest>(myPair, laneId, sliceSize, sentinel);
            gatherCounter[laneId] = static_cast<int32_t>(myPair & 0xFFFFFFFFu);
            histogram[laneId]    = static_cast<uint32_t>(myPair >> 32);
            asc_syncthreads();
        } else {
            BitonicSort64Slice<T, Largest>(sliceSize, laneId, tid,
                inputX, base, sliceStride, sortKeys, gatherCounter);
        }

        uint32_t nv = (sliceSize < k) ? static_cast<uint32_t>(sliceSize) : static_cast<uint32_t>(k);
        if (tid < nv) {
            uint32_t sl;
            if constexpr (Largest) { sl = 32u - 1u - tid; }
            else                   { sl = tid; }
            outputValues[outOff + tid]  = inputX[base + gatherCounter[sl] * sliceStride];
            outputIndices[outOff + tid] = gatherCounter[sl];
        }
        asc_syncthreads();
    }
}

/*!
 * GeneralTopkK1Kernel — Top-1 (k=1) warp reduction for sliceSize > 32
 *
 * \tparam T            Input value type
 * \tparam Largest      Sort direction
 * \tparam IsLargeSlice true = use 64-bit path even for 32-bit SortType (rare, mainly for int64_t)
 *
 * \param numSlices      Number of slices to process in this batch
 * \param sliceSize      Number of elements per slice (> 32)
 * \param sliceStride    Stride between consecutive source elements
 * \param inputX         GM source buffer
 * \param outputValues   GM output buffer for values (1 element per slice)
 * \param outputIndices  GM output buffer for indices (1 element per slice)
 * \param histogram      UB buffer uint32_t[HIST_BUF_N], used by SelectTop1Slice32 for warp results
 * \param gatherCounter  UB buffer int32_t[256 aligned], used by both SelectTop1 variants for warp results
 * \param sortKeys       UB buffer int64_t[256 aligned], used by SelectTop1Slice64 for 64-bit warp results
 * \param sliceOffsets   UB buffer int64_t[numSlices], pre-computed slice base offsets
 *
 * Algorithm: Per-slice warp reduction (SelectTop1Slice32 or SelectTop1Slice64).
 *   - sizeof(SortType) <= 4 && !IsLargeSlice: SelectTop1Slice32 (packed key+idx shfl, 0 barriers)
 *   - Otherwise: SelectTop1Slice64 (dual shfl_down for key+idx, 2 barriers)
 *   Each slice produces 1 output value and 1 output index.
 *
 * Usage notes:
 *   - Only invoked when k == 1 and sliceSize > 32
 *   - For sliceSize <= 32 with k=1, GeneralTopkSmallKernel is used instead
 *   - IsLargeSlice template parameter is a compile-time flag from tiling;
 *     when true, forces 64-bit reduction path regardless of SortType size
 *   - Output layout: outputValues[s], outputIndices[s] (1 element per slice)
 *   - histogram/gatherCounter/sortKeys are shared across slices (overwritten each iteration)
 */
template <typename T, bool Largest, bool IsLargeSlice>
__simt_vf__ __aicore__ __launch_bounds__(TOPK_THREAD_NUM)
inline void GeneralTopkK1Kernel(
    int64_t numSlices, int64_t sliceSize, int64_t sliceStride,
    __gm__ T* inputX, __gm__ T* outputValues, __gm__ int64_t* outputIndices,
    __ubuf__ uint32_t* histogram,
    __ubuf__ int32_t* gatherCounter,
    __ubuf__ int64_t* sortKeys,
    __ubuf__ int64_t* sliceOffsets)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    uint32_t nt  = static_cast<uint32_t>(blockDim.x);

    for (int64_t s = 0; s < numSlices; s++) {
        if constexpr (sizeof(SortType) <= 4 && !IsLargeSlice) {
            SelectTop1Slice32<T, Largest>(sliceSize, sliceOffsets[s], sliceStride,
                inputX, outputValues + s, outputIndices + s,
                histogram, gatherCounter, tid, nt);
        } else {
            SelectTop1Slice64<T, Largest>(sliceSize, sliceOffsets[s], sliceStride,
                inputX, outputValues + s, outputIndices + s,
                sortKeys, gatherCounter, tid, nt);
        }
    }
}

/*!
 * GeneralTopkRadixKernel — General top-k via RadixSelect + Gather + optional Sort
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction
 * \tparam Sorted   true = sort gathered output, false = leave unsorted
 *
 * \param numSlices      Number of slices to process in this batch
 * \param sliceSize      Number of elements per slice (> 32)
 * \param sliceStride    Stride between consecutive source elements
 * \param k              Number of top elements to select (> 1)
 * \param inputX         GM source buffer
 * \param outputValues   GM output buffer for values
 * \param outputIndices  GM output buffer for indices
 * \param histogram      UB buffer uint32_t[HIST_BUF_N], used by RadixSelectOneSlice
 * \param gatherCounter  UB buffer int32_t[32 aligned], used by GatherOneSlice Pass 1
 * \param equalCounter   UB buffer int32_t[EQUAL_CNT_N], used by GatherOneSlice Pass 2
 * \param sortKeys       UB buffer int64_t[32 aligned], used by SelectTop1Slice64 (not used in this kernel)
 * \param sliceOffsets   UB buffer int64_t[numSlices], pre-computed slice base offsets
 * \param ubSortKeys     UB buffer SortType[UB_SORT_MAX], used by SortSliceParallel (only when Sorted=true)
 * \param ubSortValues   UB buffer T[UB_SORT_MAX], used by SortSliceParallel
 * \param ubSortIndices  UB buffer int64_t[UB_SORT_MAX], used by SortSliceParallel
 * \param wsV            GM workspace for merge sort values
 * \param wsI            GM workspace for merge sort indices
 * \param maxMergeSortN  Maximum n for merge sort workspace
 *
 * Algorithm: Three-step per-slice processing:
 *   1. RadixSelectOneSlice — Find the k-th SortType value (kthVal)
 *   2. GatherOneSlice — Collect all elements better-than or equal-to kthVal (two-pass atomic)
 *   3. SortSliceParallel — Sort the gathered k elements (only if Sorted=true)
 *
 * This is the default path for sliceSize > 32, k > 1 (not k=1, not small slice, not full slice).
 *
 * Usage notes:
 *   - RadixSelect is O(sizeof(SortType) * sliceSize/nt) per slice — efficient for large slices
 *   - Gather output is unordered; SortSliceParallel is needed for Sorted=true
 *   - sortKeys buffer is passed but unused in this kernel (allocated for uniformity with K1 path)
 *   - Output layout: outputValues[s * k + i], outputIndices[s * k + i]
 *   - UB buffers: histogram(264), gatherCounter(32), equalCounter(8), sortKeys(32),
 *     ubSortKeys/ubSortValues/ubSortIndices(2048 each) — total UB usage varies by type
 */
template <typename T, bool Largest, bool Sorted>
__simt_vf__ __aicore__ __launch_bounds__(TOPK_THREAD_NUM)
inline void GeneralTopkRadixKernel(
    int64_t numSlices, int64_t sliceSize, int64_t sliceStride, int32_t k,
    __gm__ T* inputX, __gm__ T* outputValues, __gm__ int64_t* outputIndices,
    __ubuf__ uint32_t* histogram,
    __ubuf__ int32_t* gatherCounter,
    __ubuf__ int32_t* equalCounter,
    __ubuf__ int64_t* sortKeys,
    __ubuf__ int64_t* sliceOffsets,
    __ubuf__ typename TopKTypeTrait<T>::SortType* ubSortKeys,
    __ubuf__ T* ubSortValues,
    __ubuf__ int64_t* ubSortIndices,
    __gm__ T* wsV, __gm__ int64_t* wsI, int64_t maxMergeSortN)
{
    uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    uint32_t nt  = static_cast<uint32_t>(blockDim.x);

    for (int64_t s = 0; s < numSlices; s++) {
        int64_t base   = sliceOffsets[s];
        int64_t outOff = s * static_cast<int64_t>(k);

        uint64_t remK;
        if constexpr (Largest) { remK = static_cast<uint64_t>(sliceSize) - static_cast<uint64_t>(k) + 1; }
        else                   { remK = static_cast<uint64_t>(k); }

        auto kthVal = RadixSelectOneSlice<T>(sliceSize, base, sliceStride,
            remK, tid, nt, inputX, histogram);

        GatherOneSlice<T, Largest>(sliceSize, base, sliceStride, k, kthVal,
            inputX, outputValues + outOff, outputIndices + outOff,
            gatherCounter, equalCounter, tid, nt);

        if constexpr (Sorted) {
            if (k > 0) {
                SortSliceParallel<T, Largest>(static_cast<int64_t>(k), outputValues + outOff, outputIndices + outOff,
                    ubSortKeys, ubSortValues, ubSortIndices, wsV, wsI, maxMergeSortN, tid, nt);
            }
        }
    }
}

#endif  // GENERAL_TOPK_CORE_H