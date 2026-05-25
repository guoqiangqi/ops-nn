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
 * \file general_topk_simt.h
 * \brief Entry point + Process dispatch for general_topk operator
 *
 * Architecture:
 *   Process() — Top-level entry, performs common initialization then dispatches to one of 5 paths:
 *     1. ProcessFullSlice()   — k >= sliceSize (select all elements)
 *     2. ProcessMultiBlock()  — totalSliceNum==1 && sliceSize>MB_THRESHOLD && k<sliceSize/needCore (segment-merge)
 *     3. ProcessSmall()       — sliceSize <= 32 (warp bitonic sort)
 *     4. ProcessK1()          — k == 1 && sliceSize > 32 (warp reduction top-1)
 *     5. ProcessRadix()       — Default: RadixSelect + Gather + optional Sort
 *
 * Each ProcessXxx() function:
 *   - Allocates its own UB buffers (via LocalMemAllocator<Hardware::UB> bump allocator)
 *   - Loops over slices in MAX_SLICES-sized batches
 *   - Calls ComputeSliceOffsets + DataSyncBarrier before each batch
 *   - Launches the appropriate VF kernel via asc_vf_call
 *   - Calls SetFlag/WaitFlag after each batch for V→S sync
 *
 * UB buffer management:
 *   All buffers are dynamically allocated via LocalMemAllocator<Hardware::UB> (bump allocator).
 *   - No Free operation: buffers allocated once, reused across all batch iterations
 *   - 32-byte alignment: AlignAllocN(n, elemSize) rounds up n*sizeof(T) to 32 bytes
 *   - UB capacity: ~64KB dynamic pool on ascend950 (ubSize=192KB minus DCACHE_SIZE=128KB)
 */

#ifndef GENERAL_TOPK_SIMT_H
#define GENERAL_TOPK_SIMT_H

#include "general_topk_base.h"
#include "general_topk_core.h"
#include "general_topk_multi.h"

namespace NsGeneralTopk {
using namespace AscendC;

constexpr int64_t MAX_SLICES = 128;

__aicore__ inline int64_t KernelAlignUp(int64_t value, int64_t alignment)
{
    return ((value + alignment - 1) / alignment) * alignment;
}

/*!
 * ComputeSliceOffsets — Compute GM base offsets for each slice in a batch
 *
 * \param numSlices   Number of slices in this batch (1..MAX_SLICES)
 * \param firstSlice  Global index of the first slice in this batch
 * \param td          Tiling data (contains ndim, dim, shape[], strides[])
 * \param sliceOffsets UB buffer int64_t[numSlices], output base offsets
 *
 * Algorithm: For each slice s, decompose the global slice index (firstSlice + s)
 *   into a multi-dimensional offset using the shape and strides from tiling data.
 *   The decomposition skips the `dim` dimension (the TopK axis) because slice offsets
 *   are computed along all other dimensions.
 *
 * Decomposition formula (reverse-lexicographic):
 *   si = firstSlice + s
 *   r = si, off = 0
 *   for d = ndim-1 down to 0:
 *     if d == dim: skip (TopK axis)
 *     off += (r % shape[d]) * strides[d]
 *     r /= shape[d]
 *   sliceOffsets[s] = off
 *
 * Usage notes:
 *   - Must be called before each batch's VF kernel launch
 *   - sliceOffsets buffer is pre-allocated once in Process (MAX_SLICES elements)
 *   - After writing sliceOffsets, caller must call DataSyncBarrier<UB> to ensure
 *     VF kernel can read the offsets from UB
 *   - The TopK axis (dim) is skipped because all elements within a slice share
 *     the same base offset along that axis, and stride within the slice is sliceStride
 */
__aicore__ inline void ComputeSliceOffsets(
    int64_t numSlices, int64_t firstSlice,
    const GeneralTopkTilingData& td, __ubuf__ int64_t* sliceOffsets)
{
    for (int64_t s = 0; s < numSlices; s++) {
        int64_t si = firstSlice + s, r = si, off = 0;
        for (int32_t d = td.ndim - 1; d >= 0; d--) {
            if (d == td.dim) continue;
            off += (r % td.shape[d]) * td.strides[d]; r /= td.shape[d];
        }
        sliceOffsets[s] = off;
    }
}

/*!
 * ProcessMultiBlock — Segment-merge multi-core path for large single-slice case
 *
 * \tparam T          Input value type
 * \tparam Largest    Sort direction
 * \tparam Sorted     Whether to sort the final output
 * \tparam IsLargeSlice Compile-time flag (affects SortType path selection)
 *
 * \param inGm       GM pointer to input data
 * \param outVGm     GM pointer to output values
 * \param outIGm     GM pointer to output indices
 * \param workspace  GM workspace buffer
 * \param blockIdx   Current AI core index
 * \param needCore   Total number of AI cores participating
 * \param td         Tiling data
 * \param ubAlloc    UB bump allocator (sliceOffsets already allocated)
 * \param soPtr      UB pointer to sliceOffsets (already computed for 1 slice)
 *
 * Algorithm: Segment-merge approach (1 SyncAll total, vs previous 26):
 *   Phase 1: Each core independently does RadixSelect + Gather on its segment
 *     → writes local top-k to per-core GM area (localTopkV, localTopkI)
 *     → DCCI flushes per-core cache
 *   SyncAll (ensure all cores' local top-k visible to core 0)
 *   Phase 2: Core 0 sorts all needCore*k candidates via SortSliceParallel
 *     → extracts global top-k → writes to output GM
 *
 * Mathematical correctness: If x is in global top-k, then x must be in
 * its segment's local top-k (at most k-1 elements in any segment can beat x).
 *
 * GM workspace layout:
 *   [0]:           localTopkV (needCore × k × sizeof(T))
 *   [localTopkIOff]: localTopkI (needCore × k × sizeof(int64_t), 8B aligned)
 *   [wsSortOff]:   wsV + wsI (merge sort workspace, 4K aligned)
 *
 * UB allocation (within this function):
 *   - histogram[HIST_BUF_N] — RadixSelectOneSlice (Phase 1)
 *   - gatherCounter[32 aligned] — GatherOneSlice (Phase 1)
 *   - equalCounter[EQUAL_CNT_N] — GatherOneSlice (Phase 1)
 *   - ubSortKeys/ubSortValues/ubSortIndices[UB_SORT_MAX] — MergeTopkKernel (Phase 2)
 *
 * Usage notes:
 *   - Invoked when totalSliceNum==1 && sliceSize > MB_THRESHOLD && k < sliceSize/needCore
 *   - sliceOffsets must be pre-computed (1 slice) before calling this function
 *   - Only 1 SyncAll call (after Phase 1), vs 26 in the old shared-histogram approach
 *   - After this function, caller calls SetFlag/WaitFlag for V→S sync
 */
template <typename T, bool Largest, bool Sorted, bool IsLargeSlice>
__aicore__ inline void ProcessMultiBlock(
    __gm__ T* inGm, __gm__ T* outVGm, __gm__ int64_t* outIGm,
    GM_ADDR workspace, int32_t blockIdx, int32_t needCore,
    const GeneralTopkTilingData& td,
    LocalMemAllocator<Hardware::UB>& ubAlloc, __ubuf__ int64_t* sliceOffsets)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    int64_t sliceBase = sliceOffsets[0];
    int32_t k = td.k;

    int64_t segSize  = (td.sliceSize + needCore - 1) / needCore;
    int64_t segStart = static_cast<int64_t>(blockIdx) * segSize;
    int64_t segEnd   = (segStart + segSize < td.sliceSize) ? (segStart + segSize) : td.sliceSize;

    __gm__ uint8_t* ws = reinterpret_cast<__gm__ uint8_t*>(workspace);
    int64_t localTopkTotal = static_cast<int64_t>(needCore) * static_cast<int64_t>(k);
    int64_t localTopkIOff  = KernelAlignUp(localTopkTotal * static_cast<int64_t>(sizeof(T)), WS_ALIGN);
    int64_t wsSortOff = KernelAlignUp(localTopkIOff + localTopkTotal * INDEX_ELEM_SIZE, ALIGN_4K);
    if (wsSortOff < WS_SORT_OFFSET) { wsSortOff = WS_SORT_OFFSET; }
    __gm__ T* localTopkV = reinterpret_cast<__gm__ T*>(ws);
    __gm__ int64_t* localTopkI = reinterpret_cast<__gm__ int64_t*>(ws + localTopkIOff);
    int64_t maxMSN = td.maxMergeSortN;
    int64_t wsIAlignedOff = wsSortOff + KernelAlignUp(maxMSN * static_cast<int64_t>(sizeof(T)), WS_ALIGN);
    __gm__ T* wsV = reinterpret_cast<__gm__ T*>(ws + wsSortOff);
    __gm__ int64_t* wsI = reinterpret_cast<__gm__ int64_t*>(ws + wsIAlignedOff);

    LocalTensor<uint32_t> hist = ubAlloc.Alloc<uint32_t>(HIST_BUF_N);
    LocalTensor<int32_t> gc = ubAlloc.Alloc<int32_t>(AlignAllocN(32, sizeof(int32_t)));
    LocalTensor<int32_t> ec = ubAlloc.Alloc<int32_t>(EQUAL_CNT_N);
    LocalTensor<SortType> ubSK = ubAlloc.Alloc<SortType>(AlignAllocN(UB_SORT_MAX, sizeof(SortType)));
    LocalTensor<T> ubSV = ubAlloc.Alloc<T>(AlignAllocN(UB_SORT_MAX, sizeof(T)));
    LocalTensor<int64_t> ubSI = ubAlloc.Alloc<int64_t>(AlignAllocN(UB_SORT_MAX, sizeof(int64_t)));

    asc_vf_call<PerCoreRadixGatherKernel<T, Largest>>(
        dim3(TOPK_THREAD_NUM),
        segStart, segEnd, td.sliceStride, sliceBase, k,
        inGm, localTopkV, localTopkI,
        (__ubuf__ uint32_t*)hist.GetPhyAddr(),
        (__ubuf__ int32_t*)gc.GetPhyAddr(),
        (__ubuf__ int32_t*)ec.GetPhyAddr());

    SyncAll();

    asc_vf_call<MergeTopkKernel<T, Largest>>(
        dim3(TOPK_THREAD_NUM),
        k, needCore, localTopkV, localTopkI,
        outVGm, outIGm,
        (__ubuf__ SortType*)ubSK.GetPhyAddr(),
        (__ubuf__ T*)ubSV.GetPhyAddr(),
        (__ubuf__ int64_t*)ubSI.GetPhyAddr(),
        wsV, wsI, maxMSN);

    SetFlag<HardEvent::V_S>(0);
    WaitFlag<HardEvent::V_S>(0);
}

/*!
 * ProcessFullSlice — Select all elements when k >= sliceSize
 *
 * \tparam T, Largest, Sorted, IsLargeSlice  Template parameters (passed through to VF kernel)
 *
 * UB allocation:
 *   - ubKeys:     SortType[UB_SORT_MAX] (aligned) — for SortSliceFromSource
 *   - ubValues:   T[UB_SORT_MAX] (aligned) — for SortSliceFromSource
 *   - ubIndices:  int64_t[UB_SORT_MAX] (aligned) — for SortSliceFromSource
 *
 * GM workspace:
 *   - wsV, wsI: merge sort ping-pong buffers (at WS_SORT_OFFSET)
 *
 * Batch loop:
 *   For each MAX_SLICES-sized batch:
 *     1. ComputeSliceOffsets(batchSize, batchFirst, td, soPtr)
 *     2. DataSyncBarrier<UB>
 *     3. asc_vf_call<FullSliceSimtKernel>
 *     4. SetFlag/WaitFlag (V→S sync)
 *
 * Usage notes:
 *   - Only invoked when k >= sliceSize (all elements selected)
 *   - When Sorted=false, ubKeys/ubValues/ubIndices/wsV/wsI are still allocated
 *     but unused by the kernel (bump allocator waste is acceptable for this rare path)
 *   - Output layout: outVGm[s * sliceSize + i], outIGm[s * sliceSize + i]
 */
template <typename T, bool Largest, bool Sorted, bool IsLargeSlice>
__aicore__ inline void ProcessFullSlice(
    __gm__ T* inGm, __gm__ T* outVGm, __gm__ int64_t* outIGm,
    __gm__ uint8_t* ws, __gm__ T* wsV, __gm__ int64_t* wsI, int64_t maxMSN,
    int64_t numSlices, int64_t firstSlice, int64_t outputSizePerSlice,
    const GeneralTopkTilingData& td,
    LocalMemAllocator<Hardware::UB>& ubAlloc, __ubuf__ int64_t* soPtr)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    LocalTensor<SortType> ubKeys = ubAlloc.Alloc<SortType>(AlignAllocN(UB_SORT_MAX, sizeof(SortType)));
    LocalTensor<T> ubValues = ubAlloc.Alloc<T>(AlignAllocN(UB_SORT_MAX, sizeof(T)));
    LocalTensor<int64_t> ubIndices = ubAlloc.Alloc<int64_t>(AlignAllocN(UB_SORT_MAX, sizeof(int64_t)));

    for (int64_t batchStart = 0; batchStart < numSlices; batchStart += MAX_SLICES) {
        int64_t batchSize = (batchStart + MAX_SLICES < numSlices) ? MAX_SLICES : (numSlices - batchStart);
        int64_t batchFirst = firstSlice + batchStart;
        int64_t batchOutOff = (firstSlice + batchStart) * outputSizePerSlice;

        ComputeSliceOffsets(batchSize, batchFirst, td, soPtr);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::UB>();

        asc_vf_call<FullSliceSimtKernel<T, Largest, Sorted>>(
            dim3(TOPK_THREAD_NUM), batchSize, td.sliceSize, td.sliceStride,
            inGm, outVGm + batchOutOff, outIGm + batchOutOff, soPtr,
            (__ubuf__ SortType*)ubKeys.GetPhyAddr(),
            (__ubuf__ T*)ubValues.GetPhyAddr(),
            (__ubuf__ int64_t*)ubIndices.GetPhyAddr(),
            wsV, wsI, maxMSN);

        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
    }
}

/*!
 * ProcessSmall — Top-k for sliceSize <= 32 via warp bitonic sort
 *
 * \tparam T, Largest  Template parameters
 *
 * UB allocation:
 *   - histogram:     uint32_t[HIST_BUF_N=264] — bitonic sort keys + warp results
 *   - gatherCounter: int32_t[32 aligned] — bitonic sort indices / output indices
 *   - sortKeys:      int64_t[32 aligned] — 64-bit sort keys (BitonicSort64Slice)
 *
 * Batch loop: same pattern as ProcessFullSlice.
 *
 * Usage notes:
 *   - Only invoked when sliceSize <= 32
 *   - BitonicSort32Lane (32-bit) or BitonicSort64Slice (64-bit) sorts entire slice in one warp
 *   - Sorted output is implicit (no separate Sort step needed)
 *   - Output layout: outVGm[s * k + i], outIGm[s * k + i]
 */
template <typename T, bool Largest>
__aicore__ inline void ProcessSmall(
    __gm__ T* inGm, __gm__ T* outVGm, __gm__ int64_t* outIGm,
    int64_t numSlices, int64_t firstSlice, int64_t outputSizePerSlice,
    const GeneralTopkTilingData& td,
    LocalMemAllocator<Hardware::UB>& ubAlloc, __ubuf__ int64_t* soPtr)
{
    LocalTensor<uint32_t> histogram = ubAlloc.Alloc<uint32_t>(HIST_BUF_N);
    LocalTensor<int32_t> gatherCounter = ubAlloc.Alloc<int32_t>(AlignAllocN(32, sizeof(int32_t)));
    LocalTensor<int64_t> sortKeys = ubAlloc.Alloc<int64_t>(AlignAllocN(32, sizeof(int64_t)));

    for (int64_t batchStart = 0; batchStart < numSlices; batchStart += MAX_SLICES) {
        int64_t batchSize = (batchStart + MAX_SLICES < numSlices) ? MAX_SLICES : (numSlices - batchStart);
        int64_t batchFirst = firstSlice + batchStart;
        int64_t batchOutOff = (firstSlice + batchStart) * outputSizePerSlice;

        ComputeSliceOffsets(batchSize, batchFirst, td, soPtr);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::UB>();

        asc_vf_call<GeneralTopkSmallKernel<T, Largest>>(
            dim3(TOPK_THREAD_NUM), batchSize, td.sliceSize, td.sliceStride, td.k,
            inGm, outVGm + batchOutOff, outIGm + batchOutOff,
            (__ubuf__ uint32_t*)histogram.GetPhyAddr(),
            (__ubuf__ int32_t*)gatherCounter.GetPhyAddr(),
            (__ubuf__ int64_t*)sortKeys.GetPhyAddr(), soPtr);

        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
    }
}

/*!
 * ProcessK1 — Top-1 (k=1) warp reduction for sliceSize > 32
 *
 * \tparam T, Largest, IsLargeSlice  Template parameters
 *
 * UB allocation:
 *   - histogram:     uint32_t[HIST_BUF_N=264] — SelectTop1Slice32 warp result keys
 *   - gatherCounter: int32_t[256 aligned] — SelectTop1 warp result indices (8 warps × 32 lanes)
 *   - sortKeys:      int64_t[256 aligned] — SelectTop1Slice64 warp result keys (8 warps)
 *
 * Batch loop: same pattern as ProcessFullSlice.
 *
 * Usage notes:
 *   - Only invoked when k == 1 && sliceSize > 32
 *   - SelectTop1Slice32 (32-bit) or SelectTop1Slice64 (64-bit) via warp reduction
 *   - Output: 1 value + 1 index per slice
 *   - Output layout: outVGm[s], outIGm[s]
 */
template <typename T, bool Largest, bool IsLargeSlice>
__aicore__ inline void ProcessK1(
    __gm__ T* inGm, __gm__ T* outVGm, __gm__ int64_t* outIGm,
    int64_t numSlices, int64_t firstSlice, int64_t outputSizePerSlice,
    const GeneralTopkTilingData& td,
    LocalMemAllocator<Hardware::UB>& ubAlloc, __ubuf__ int64_t* soPtr)
{
    LocalTensor<uint32_t> histogram = ubAlloc.Alloc<uint32_t>(HIST_BUF_N);
    LocalTensor<int32_t> gatherCounter = ubAlloc.Alloc<int32_t>(AlignAllocN(256, sizeof(int32_t)));
    LocalTensor<int64_t> sortKeys = ubAlloc.Alloc<int64_t>(AlignAllocN(256, sizeof(int64_t)));

    for (int64_t batchStart = 0; batchStart < numSlices; batchStart += MAX_SLICES) {
        int64_t batchSize = (batchStart + MAX_SLICES < numSlices) ? MAX_SLICES : (numSlices - batchStart);
        int64_t batchFirst = firstSlice + batchStart;
        int64_t batchOutOff = (firstSlice + batchStart) * outputSizePerSlice;

        ComputeSliceOffsets(batchSize, batchFirst, td, soPtr);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::UB>();

        asc_vf_call<GeneralTopkK1Kernel<T, Largest, IsLargeSlice>>(
            dim3(TOPK_THREAD_NUM), batchSize, td.sliceSize, td.sliceStride,
            inGm, outVGm + batchOutOff, outIGm + batchOutOff,
            (__ubuf__ uint32_t*)histogram.GetPhyAddr(),
            (__ubuf__ int32_t*)gatherCounter.GetPhyAddr(),
            (__ubuf__ int64_t*)sortKeys.GetPhyAddr(), soPtr);

        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
    }
}

/*!
 * ProcessRadix — General top-k via RadixSelect + Gather + optional Sort
 *
 * \tparam T, Largest, Sorted  Template parameters
 *
 * UB allocation:
 *   - histogram:      uint32_t[HIST_BUF_N=264] — RadixSelectOneSlice bin counts + state
 *   - gatherCounter:  int32_t[32 aligned] — GatherOneSlice Pass 1 atomic counter
 *   - equalCounter:   int32_t[EQUAL_CNT_N=8] — GatherOneSlice Pass 2 atomic counter
 *   - sortKeys:       int64_t[32 aligned] — (unused in this path, allocated for uniformity)
 *   - ubSortKeys:     SortType[UB_SORT_MAX] — SortSliceParallel (only when Sorted=true)
 *   - ubSortValues:   T[UB_SORT_MAX] — SortSliceParallel
 *   - ubSortIndices:  int64_t[UB_SORT_MAX] — SortSliceParallel
 *
 * GM workspace:
 *   - wsV, wsI: merge sort ping-pong buffers (at WS_SORT_OFFSET)
 *
 * Batch loop: same pattern as ProcessFullSlice.
 *
 * Usage notes:
 *   - Default path for sliceSize > 32, k > 1 (not k=1, not small, not full slice)
 *   - RadixSelect finds kthVal, Gather collects top-k, Sort orders them (if Sorted=true)
 *   - This is the most UB-intensive path (worst case: int64_t Radix uses ~51KB of 64KB pool)
 *   - Output layout: outVGm[s * k + i], outIGm[s * k + i]
 */
template <typename T, bool Largest, bool Sorted>
__aicore__ inline void ProcessRadix(
    __gm__ T* inGm, __gm__ T* outVGm, __gm__ int64_t* outIGm,
    __gm__ T* wsV, __gm__ int64_t* wsI, int64_t maxMSN,
    int64_t numSlices, int64_t firstSlice, int64_t outputSizePerSlice,
    const GeneralTopkTilingData& td,
    LocalMemAllocator<Hardware::UB>& ubAlloc, __ubuf__ int64_t* soPtr)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    LocalTensor<uint32_t> histogram = ubAlloc.Alloc<uint32_t>(HIST_BUF_N);
    LocalTensor<int32_t> gatherCounter = ubAlloc.Alloc<int32_t>(AlignAllocN(32, sizeof(int32_t)));
    LocalTensor<int32_t> equalCounter = ubAlloc.Alloc<int32_t>(EQUAL_CNT_N);
    LocalTensor<int64_t> sortKeys = ubAlloc.Alloc<int64_t>(AlignAllocN(32, sizeof(int64_t)));
    LocalTensor<SortType> ubSortKeys = ubAlloc.Alloc<SortType>(AlignAllocN(UB_SORT_MAX, sizeof(SortType)));
    LocalTensor<T> ubSortValues = ubAlloc.Alloc<T>(AlignAllocN(UB_SORT_MAX, sizeof(T)));
    LocalTensor<int64_t> ubSortIndices = ubAlloc.Alloc<int64_t>(AlignAllocN(UB_SORT_MAX, sizeof(int64_t)));

    for (int64_t batchStart = 0; batchStart < numSlices; batchStart += MAX_SLICES) {
        int64_t batchSize = (batchStart + MAX_SLICES < numSlices) ? MAX_SLICES : (numSlices - batchStart);
        int64_t batchFirst = firstSlice + batchStart;
        int64_t batchOutOff = (firstSlice + batchStart) * outputSizePerSlice;

        ComputeSliceOffsets(batchSize, batchFirst, td, soPtr);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::UB>();

        asc_vf_call<GeneralTopkRadixKernel<T, Largest, Sorted>>(
            dim3(TOPK_THREAD_NUM), batchSize, td.sliceSize, td.sliceStride, td.k,
            inGm, outVGm + batchOutOff, outIGm + batchOutOff,
            (__ubuf__ uint32_t*)histogram.GetPhyAddr(),
            (__ubuf__ int32_t*)gatherCounter.GetPhyAddr(),
            (__ubuf__ int32_t*)equalCounter.GetPhyAddr(),
            (__ubuf__ int64_t*)sortKeys.GetPhyAddr(), soPtr,
            (__ubuf__ SortType*)ubSortKeys.GetPhyAddr(),
            (__ubuf__ T*)ubSortValues.GetPhyAddr(),
            (__ubuf__ int64_t*)ubSortIndices.GetPhyAddr(),
            wsV, wsI, maxMSN);

        SetFlag<HardEvent::V_S>(0);
        WaitFlag<HardEvent::V_S>(0);
    }
}

/*!
 * Process — Top-level entry point for general_topk operator
 *
 * \tparam T          Input value type (DTYPE_X from apt.cpp)
 * \tparam Largest    true = top-k largest, false = top-k smallest
 * \tparam Sorted     true = sort output, false = unsorted
 * \tparam IsLargeSlice Compile-time flag for 64-bit SortType path selection
 *
 * \param inputX         GM address of input tensor
 * \param outputValues   GM address of output values tensor
 * \param outputIndices  GM address of output indices tensor
 * \param workspace      GM address of workspace buffer
 * \param tilingDataPtr  Pointer to tiling data struct
 *
 * Algorithm:
 *   1. Read tiling data, compute core assignment (blockIdx, numSlices, firstSlice)
 *   2. Initialize UB allocator, allocate sliceOffsets[MAX_SLICES]
 *   3. Compute workspace pointers (wsV, wsI at WS_SORT_OFFSET)
 *   4. Dispatch to one of 5 paths based on tiling conditions:
 *      - k >= sliceSize          → ProcessFullSlice
 *      - totalSliceNum==1 && sliceSize>MB_THRESHOLD && k<sliceSize/needCore → ProcessMultiBlock
 *      - sliceSize <= 32         → ProcessSmall
 *      - k == 1                  → ProcessK1
 *      - default                 → ProcessRadix
 *
 * Path selection is sequential (if/return), not overlapping:
 *   - FullSlice check first (most restrictive: k >= sliceSize)
 *   - MultiBlock second (special case: single large slice)
 *   - Small third (sliceSize <= 32)
 *   - K1 fourth (k == 1)
 *   - Radix last (default for all other cases)
 *
 * Usage notes:
 *   - Called from general_topk_apt.cpp's __global__ entry function
 *   - Each path has its own UB allocation pattern (different buffer sizes)
 *   - Bump allocator means UB is consumed cumulatively — no Free, no reuse across paths
 *   - This is acceptable because only ONE path is executed per Process call
 *   - Early return after each path ensures no UB waste from unused paths
 */
template <typename T, bool Largest, bool Sorted, bool IsLargeSlice>
__aicore__ inline void Process(
    GM_ADDR inputX, GM_ADDR outputValues, GM_ADDR outputIndices,
    GM_ADDR workspace, const GeneralTopkTilingData* tilingDataPtr)
{
    const GeneralTopkTilingData& td = *tilingDataPtr;
    if (td.k <= 0 || td.totalSliceNum <= 0) return;

    __gm__ T* inGm = reinterpret_cast<__gm__ T*>(inputX);
    __gm__ T* outVGm = reinterpret_cast<__gm__ T*>(outputValues);
    __gm__ int64_t* outIGm = reinterpret_cast<__gm__ int64_t*>(outputIndices);

    int32_t blockIdx = static_cast<int32_t>(AscendC::GetBlockIdx());
    int32_t needCore = td.needCoreNum;
    int64_t numSlices = (blockIdx < needCore - 1) ? td.perCoreSliceNum : td.lastCoreSliceNum;
    int64_t firstSlice = static_cast<int64_t>(blockIdx) * td.perCoreSliceNum;
    if (td.totalSliceNum == 1) { firstSlice = 0; }

    int64_t outputSizePerSlice = (td.k >= td.sliceSize) ? td.sliceSize : static_cast<int64_t>(td.k);

    __gm__ uint8_t* ws = reinterpret_cast<__gm__ uint8_t*>(workspace);
    int64_t maxMSN = td.maxMergeSortN;
    int64_t perCoreWsVStride = KernelAlignUp(maxMSN * sizeof(T), WS_ALIGN);
    int64_t perCoreWsIStride = KernelAlignUp(maxMSN * sizeof(int64_t), WS_ALIGN);

    __gm__ T* wsV = nullptr;
    __gm__ int64_t* wsI = nullptr;
    if (maxMSN > UB_SORT_MAX && needCore > 1) {
        int64_t coreOff = static_cast<int64_t>(blockIdx) * (perCoreWsVStride + perCoreWsIStride);
        wsV = reinterpret_cast<__gm__ T*>(ws + WS_SORT_OFFSET + coreOff);
        wsI = reinterpret_cast<__gm__ int64_t*>(ws + WS_SORT_OFFSET + coreOff + perCoreWsVStride);
    } else {
        wsV = reinterpret_cast<__gm__ T*>(ws + WS_SORT_OFFSET);
        wsI = reinterpret_cast<__gm__ int64_t*>(ws + WS_SORT_OFFSET + perCoreWsVStride);
    }

    LocalMemAllocator<Hardware::UB> ubAlloc;
    LocalTensor<int64_t> sliceOffsets = ubAlloc.Alloc<int64_t>(AlignAllocN(MAX_SLICES, sizeof(int64_t)));
    __ubuf__ int64_t* soPtr = (__ubuf__ int64_t*)sliceOffsets.GetPhyAddr();

    if (td.k >= td.sliceSize) {
        ProcessFullSlice<T, Largest, Sorted, IsLargeSlice>(
            inGm, outVGm, outIGm, ws, wsV, wsI, maxMSN,
            numSlices, firstSlice, outputSizePerSlice, td, ubAlloc, soPtr);
        return;
    }

    if (td.totalSliceNum == 1 && td.sliceSize > MB_THRESHOLD
        && td.needCoreNum > 1
        && static_cast<int64_t>(td.k) < td.sliceSize / td.needCoreNum) {
        ComputeSliceOffsets(1, 0, td, soPtr);
        AscendC::DataSyncBarrier<AscendC::MemDsbT::UB>();

        ProcessMultiBlock<T, Largest, Sorted, IsLargeSlice>(
            inGm, outVGm, outIGm, workspace, blockIdx, needCore, td, ubAlloc, soPtr);
        return;
    }

    if (td.sliceSize <= SMALL_SLICE_THRESHOLD) {
        ProcessSmall<T, Largest>(
            inGm, outVGm, outIGm,
            numSlices, firstSlice, outputSizePerSlice, td, ubAlloc, soPtr);
        return;
    }

    if (td.k == 1) {
        ProcessK1<T, Largest, IsLargeSlice>(
            inGm, outVGm, outIGm,
            numSlices, firstSlice, outputSizePerSlice, td, ubAlloc, soPtr);
        return;
    }

    ProcessRadix<T, Largest, Sorted>(
        inGm, outVGm, outIGm, wsV, wsI, maxMSN,
        numSlices, firstSlice, outputSizePerSlice, td, ubAlloc, soPtr);
}

}  // namespace NsGeneralTopk
#endif  // GENERAL_TOPK_SIMT_H