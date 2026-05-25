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
 * \file general_topk_select.h
 * \brief Selection algorithms — fast paths for k=1, k<=32, and radix-based k-th element selection + gather
 *
 * This file contains 6 selection-related functions:
 *   1. BitonicSort32Lane   — Warp-shuffle bitonic sort for sliceSize <= 32 (32-bit packed key+idx)
 *   2. BitonicSort64Slice  — UB-based bitonic sort for sliceSize <= 32 (64-bit key, requires UB buffers)
 *   3. SelectTop1Slice32   — k=1 warp reduction for 32-bit SortType (packed key+idx, shfl_down reduce)
 *   4. SelectTop1Slice64   — k=1 warp reduction for 64-bit SortType (dual shfl_down for key+idx)
 *   5. RadixSelectOneSlice — Radix-based k-th element selection (iterative radix bin counting)
 *   6. GatherOneSlice      — Two-pass gather of top-k elements after k-th value is known
 *
 * All functions are __simt_callee__ (callable from __simt_vf__ context).
 * Sort direction is controlled by the `Largest` template parameter.
 */

#ifndef GENERAL_TOPK_SELECT_H
#define GENERAL_TOPK_SELECT_H

#include "general_topk_base.h"

/*!
 * BitonicSort32Lane — Warp-shuffle bitonic sort for sliceSize <= 32, 32-bit SortType
 *
 * \tparam T        Input value type (must have sizeof(SortType) <= 4)
 * \tparam Largest  true = descending output (largest first), false = ascending (smallest first)
 *
 * \param myPair    Packed uint64_t: (SortType key << 32) | uint32_t index.
 *                  Each lane packs its key and index into a single 64-bit value for efficient shfl.
 * \param laneId    Lane ID within the warp (0..31)
 * \param sliceSize Number of valid elements in the slice (<= 32)
 * \param isSentinel [out] Set to true if this lane holds a sentinel (laneId >= sliceSize)
 *
 * \returns         Sorted packed pair for this lane after bitonic sort completes
 *
 * Algorithm: Classic bitonic merge sort within a single warp (32 lanes).
 *   - 5 stages (sz=2,4,8,16,32), each with sub-stages (st=sz/2..1)
 *   - Total: 25 shfl_xor operations, NO barriers (warp shuffle is synchronous)
 *   - Non-power-of-2: lanes >= sliceSize are initialized with sentinel values
 *     (Largest→0, !Largest→~0ull) so they sort to the end
 *
 * Packing: Key occupies upper 32 bits, index occupies lower 32 bits.
 *   This enables single shfl_xor to exchange both key and index simultaneously.
 *   Comparison uses the full 64-bit packed value (upper 32 bits = key, so key comparison
 *   is implicit; lower 32 bits = index, used for tie-breaking).
 *
 * Precondition: myPair must be pre-packed by caller:
 *   - Valid lanes: (Convert(inputX[base + laneId * stride]) << 32) | laneId
 *   - Sentinel lanes: Largest ? 0 : ~0ull
 *
 * Postcondition: Each lane receives its final sorted position.
 *   - Valid positions [0..sliceSize-1] hold the sorted elements
 *   - Caller unpacks: index = myPair & 0xFFFFFFFF, key = myPair >> 32
 *
 * Usage notes:
 *   - Only valid for sliceSize <= 32 (single warp)
 *   - Only valid for sizeof(SortType) <= 4 (float, half, int32_t, etc.)
 *   - For int64_t or other 64-bit types, use BitonicSort64Slice instead
 *   - No UB buffers needed — everything happens in register + shfl
 *   - Called by GeneralTopkSmallKernel and SelectTop1Slice32's pre-sort step
 *   - The sort direction in the bitonic network is always ascending on packed uint64_t;
 *     Largest mode then reverses output positions when writing to GM
 */
template <typename T, bool Largest>
__simt_callee__ inline uint64_t BitonicSort32Lane(
    uint64_t myPair, uint32_t laneId, int64_t sliceSize, bool& isSentinel)
{
    constexpr uint32_t kWarpSize = 32;
    isSentinel = (static_cast<int64_t>(laneId) >= sliceSize);
    for (uint32_t st = 2; st <= kWarpSize; st <<= 1) {
        for (uint32_t ss = st >> 1; ss > 0; ss >>= 1) {
            uint32_t partner = laneId ^ ss;
            uint64_t other = asc_shfl_xor(myPair, static_cast<int32_t>(ss));
            uint32_t block = laneId / st;
            bool asc = (block % 2 == 0);
            bool sw;
            if (asc) { sw = (laneId < partner) ? (myPair > other) : (myPair < other); }
            else     { sw = (laneId < partner) ? (myPair < other) : (myPair > other); }
            if (sw) myPair = other;
        }
    }
    return myPair;
}

/*!
 * BitonicSort64Slice — UB-based bitonic sort for sliceSize <= 32, 64-bit SortType
 *
 * \tparam T        Input value type (sizeof(SortType) > 4, e.g., int64_t)
 * \tparam Largest  Sort direction
 *
 * \param sliceSize  Number of valid elements (<= 32)
 * \param laneId     Lane ID within warp (0..31)
 * \param tid        Thread ID (for broader context, though this function uses laneId primarily)
 * \param inputX     GM source buffer
 * \param base       Base offset into inputX for this slice
 * \param sliceStride Stride between consecutive source elements
 * \param sortKeys    UB buffer int64_t[32], holding SortType keys (cast to int64_t for UB storage)
 * \param gatherCounter UB buffer int32_t[32], holding indices (reused as sort index buffer)
 *
 * Algorithm: Bitonic merge sort within a single warp, but using UB as intermediate
 *   storage because 64-bit keys cannot be packed into a single shfl operand.
 *   - 5 stages (sz=2..32), each substage requires asc_syncthreads() after UB writes
 *   - Total: 25 substages × 1 barrier = 25 barriers
 *   - More expensive than BitonicSort32Lane (25 barriers vs 0), but necessary for 64-bit keys
 *
 * Key storage: SortType (uint64_t for int64_t input) is stored as int64_t in UB.
 *   Comparison is done via static_cast<uint64_t> to preserve unsigned ordering semantics.
 *
 * Precondition: sortKeys and gatherCounter are UB buffers of at least 32 elements each,
 *   allocated with AlignAllocN(32, sizeof(...)).
 *
 * Postcondition: sortKeys[0..sliceSize-1] contains sorted keys,
 *   gatherCounter[0..sliceSize-1] contains corresponding indices.
 *   Caller reads these UB values to write sorted output to GM.
 *
 * Usage notes:
 *   - Only valid for sliceSize <= 32 (single warp)
 *   - Only used for 64-bit SortType (int64_t input)
 *   - Requires 2 UB buffers: sortKeys (int64_t[32]) and gatherCounter (int32_t[32])
 *   - 25 barriers is relatively expensive; for sliceSize=32 this is acceptable,
 *     but for larger slices use ParallelBitonicSortUB or merge sort instead
 *   - Called by GeneralTopkSmallKernel when sizeof(SortType) > 4
 *   - gatherCounter buffer is shared with the output index buffer (dual purpose)
 */
template <typename T, bool Largest>
__simt_callee__ inline void BitonicSort64Slice(
    int64_t sliceSize, uint32_t laneId, uint32_t tid,
    __gm__ T* inputX, int64_t base, int64_t sliceStride,
    __ubuf__ int64_t* sortKeys, __ubuf__ int32_t* gatherCounter)
{
    constexpr uint32_t kWarpSize = 32;
    using SortType = typename TopKTypeTrait<T>::SortType;

    if (static_cast<int64_t>(laneId) < sliceSize) {
        SortType sk = TopKTypeTrait<T>::Convert(inputX[base + laneId * sliceStride]);
        sortKeys[laneId]      = static_cast<int64_t>(sk);
        gatherCounter[laneId]  = static_cast<int32_t>(laneId);
    } else {
        sortKeys[laneId]      = Largest ? 0 : ~static_cast<int64_t>(0);
        gatherCounter[laneId]  = 0;
    }
    asc_syncthreads();

    for (uint32_t st = 2; st <= kWarpSize; st <<= 1) {
        for (uint32_t ss = st >> 1; ss > 0; ss >>= 1) {
            uint32_t partner = laneId ^ ss;
            uint64_t myKey   = static_cast<uint64_t>(sortKeys[laneId]);
            uint64_t otherKey = static_cast<uint64_t>(sortKeys[partner]);
            uint32_t block = laneId / st;
            bool asc = (block % 2 == 0);
            bool sw;
            if (asc) { sw = (laneId < partner) ? (myKey > otherKey) : (myKey < otherKey); }
            else     { sw = (laneId < partner) ? (myKey < otherKey) : (myKey > otherKey); }
            if (sw) { sortKeys[laneId] = static_cast<int64_t>(otherKey); gatherCounter[laneId] = gatherCounter[partner]; }
            else if (myKey == otherKey && gatherCounter[laneId] > gatherCounter[partner]) { gatherCounter[laneId] = gatherCounter[partner]; }
            asc_syncthreads();
        }
    }
}

/*!
 * SelectTop1Slice32 — k=1 warp reduction for 32-bit SortType (packed key+idx shuffle reduce)
 *
 * \tparam T        Input value type (sizeof(SortType) <= 4)
 * \tparam Largest  true = find maximum, false = find minimum
 *
 * \param sliceSize     Number of elements in the slice
 * \param base          Base offset into inputX for this slice
 * \param sliceStride   Stride between consecutive source elements
 * \param inputX        GM source buffer
 * \param outputValues  GM output buffer for the single result value (1 element per slice)
 * \param outputIndices GM output buffer for the single result index (1 element per slice)
 * \param histogram     UB buffer uint32_t[8+264], dual purpose:
 *                      - [0..7]: warp result keys (8 warps × 1 key each)
 *                      - Also reused by other kernels; must be at least HIST_BUF_N elements
 * \param gatherCounter UB buffer int32_t[256], dual purpose:
 *                      - [0..7]: warp result indices (8 warps × 1 index each)
 *                      - Also reused by other kernels; must be at least 256 elements
 * \param tid           Thread ID
 * \param nt            Number of threads (256)
 *
 * Algorithm: Three-phase warp reduction
 *   Phase 1 (per-thread reduce): Each thread scans its assigned elements (tid, tid+nt, tid+2*nt, ...)
 *     and finds the local best (key + index).  O(sliceSize/nt) comparisons per thread.
 *   Phase 2 (warp reduce): Pack key+idx into uint64_t, use asc_shfl_down for 5-step
 *     warp reduction (offsets 16,8,4,2,1).  Lane 0 of each warp writes winner to UB.
 *   Phase 3 (cross-warp merge): Thread 0 scans 8 warp results (8 iterations) and writes
 *     the global winner to GM.  This serial scan is cheap (8 iterations vs 256 for
 *     a full sequential scan).
 *
 * Precondition: histogram and gatherCounter are pre-allocated UB buffers.
 * Postcondition: outputValues[0] and outputIndices[0] contain the top-1 result.
 *
 * Usage notes:
 *   - Only valid for sizeof(SortType) <= 4 (key fits in 32 bits for packing)
 *   - histogram buffer is shared with radix histogram; must be HIST_BUF_N (264) elements
 *     to avoid UB allocator conflicts (bump allocator, no Free)
 *   - gatherCounter buffer must be at least 256 elements (for K1Kernel cross-warp merge)
 *   - For int64_t input (64-bit SortType), use SelectTop1Slice64 instead
 *   - Called by GeneralTopkK1Kernel when sizeof(SortType) <= 4 && !IsLargeSlice
 */
template <typename T, bool Largest>
__simt_callee__ inline void SelectTop1Slice32(
    int64_t sliceSize, int64_t base, int64_t sliceStride,
    __gm__ T* inputX, __gm__ T* outputValues, __gm__ int64_t* outputIndices,
    __ubuf__ uint32_t* histogram, __ubuf__ int32_t* gatherCounter,
    uint32_t tid, uint32_t nt)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    constexpr uint32_t kWarpSize = 32;
    uint32_t warpId = tid / kWarpSize;
    uint32_t laneId = tid % kWarpSize;

    SortType localKey = Largest ? 0 : ~SortType(0);
    int64_t  localIdx = 0;
    for (int64_t i = static_cast<int64_t>(tid); i < sliceSize; i += static_cast<int64_t>(nt)) {
        SortType sk = TopKTypeTrait<T>::Convert(inputX[base + i * sliceStride]);
        if constexpr (Largest) {
            if (sk > localKey) { localKey = sk; localIdx = i; }
            else if (sk == localKey && i < localIdx) { localIdx = i; }
        } else {
            if (sk < localKey) { localKey = sk; localIdx = i; }
            else if (sk == localKey && i < localIdx) { localIdx = i; }
        }
    }

    uint64_t packed = (static_cast<uint64_t>(localKey) << 32) | (static_cast<uint64_t>(localIdx) & 0xFFFFFFFFu);
    for (uint32_t off = kWarpSize / 2; off > 0; off >>= 1) {
        uint64_t other = asc_shfl_down(packed, off);
        uint32_t otherKey = static_cast<uint32_t>(other >> 32);
        uint32_t curKey  = static_cast<uint32_t>(packed >> 32);
        if constexpr (Largest) {
            if (otherKey > curKey) { packed = other; }
            else if (otherKey == curKey && static_cast<uint32_t>(other & 0xFFFFFFFFu) < static_cast<uint32_t>(packed & 0xFFFFFFFFu)) { packed = other; }
        } else {
            if (otherKey < curKey) { packed = other; }
            else if (otherKey == curKey && static_cast<uint32_t>(other & 0xFFFFFFFFu) < static_cast<uint32_t>(packed & 0xFFFFFFFFu)) { packed = other; }
        }
    }
    if (laneId == 0) {
        gatherCounter[warpId] = static_cast<int32_t>(packed & 0xFFFFFFFFu);
        histogram[warpId]    = static_cast<uint32_t>(packed >> 32);
    }
    asc_syncthreads();

    if (tid == 0) {
        SortType bestKey = Largest ? 0 : ~SortType(0);
        uint32_t bestIdx = 0;
        for (uint32_t w = 0, nw = nt / kWarpSize; w < nw; w++) {
            SortType wk = static_cast<SortType>(histogram[w]);
            uint32_t wi = static_cast<uint32_t>(gatherCounter[w]);
            if constexpr (Largest) { if (wk > bestKey) { bestKey = wk; bestIdx = wi; } }
            else                   { if (wk < bestKey) { bestKey = wk; bestIdx = wi; } }
        }
        outputValues[0]  = inputX[base + static_cast<int64_t>(bestIdx) * sliceStride];
        outputIndices[0] = bestIdx;
    }
    asc_syncthreads();
}

/*!
 * SelectTop1Slice64 — k=1 warp reduction for 64-bit SortType (dual shfl_down for key + index)
 *
 * \tparam T        Input value type (sizeof(SortType) > 4, e.g., int64_t)
 * \tparam Largest  true = find maximum, false = find minimum
 *
 * \param sliceSize     Number of elements in the slice
 * \param base          Base offset into inputX for this slice
 * \param sliceStride   Stride between consecutive source elements
 * \param inputX        GM source buffer
 * \param outputValues  GM output buffer for the single result value
 * \param outputIndices GM output buffer for the single result index
 * \param sortKeys      UB buffer int64_t[8+256], dual purpose:
 *                      - [0..7]: warp result keys (8 warps)
 *                      - Must be at least AlignAllocN(256, sizeof(int64_t)) elements
 * \param gatherCounter UB buffer int32_t[256], dual purpose:
 *                      - [0..7]: warp result indices (8 warps)
 *                      - Must be at least 256 elements
 * \param tid           Thread ID
 * \param nt            Number of threads (256)
 *
 * Algorithm: Three-phase warp reduction, similar to SelectTop1Slice32 but with
 *   dual shfl_down for 64-bit keys (since key cannot be packed with index into
 *   a single shfl operand).
 *   Phase 1: Per-thread local reduce (same as 32-bit version)
 *   Phase 2: Dual asc_shfl_down — one for int64_t key, one for int64_t index.
 *     5 steps (offsets 16,8,4,2,1).  Tie-breaking: when keys equal, prefer smaller index.
 *     Lane 0 writes warp winner to UB.
 *   Phase 3: Thread 0 scans 8 warp results from UB (8 iterations).
 *
 * Precondition: sortKeys and gatherCounter are pre-allocated UB buffers.
 * Postcondition: outputValues[0] and outputIndices[0] contain the top-1 result.
 *
 * Usage notes:
 *   - Used for int64_t input type (64-bit SortType)
 *   - Also used for float/half/int32_t when IsLargeSlice=true (fallback for large slices
 *     where the 32-bit packed approach might have precision concerns — though in practice
 *     32-bit packing is always safe for sizeof(SortType)<=4)
 *   - sortKeys buffer is shared with SmallKernel's sort buffer; must be at least
 *     AlignAllocN(256, sizeof(int64_t)) to avoid allocator conflicts
 *   - Called by GeneralTopkK1Kernel when sizeof(SortType) > 4 || IsLargeSlice
 */
template <typename T, bool Largest>
__simt_callee__ inline void SelectTop1Slice64(
    int64_t sliceSize, int64_t base, int64_t sliceStride,
    __gm__ T* inputX, __gm__ T* outputValues, __gm__ int64_t* outputIndices,
    __ubuf__ int64_t* sortKeys, __ubuf__ int32_t* gatherCounter,
    uint32_t tid, uint32_t nt)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    constexpr uint32_t kWarpSize = 32;
    uint32_t warpId = tid / kWarpSize;
    uint32_t laneId = tid % kWarpSize;

    SortType localKey = Largest ? 0 : ~SortType(0);
    int64_t  localIdx = 0;
    for (int64_t i = static_cast<int64_t>(tid); i < sliceSize; i += static_cast<int64_t>(nt)) {
        SortType sk = TopKTypeTrait<T>::Convert(inputX[base + i * sliceStride]);
        if constexpr (Largest) {
            if (sk > localKey) { localKey = sk; localIdx = i; }
            else if (sk == localKey && i < localIdx) { localIdx = i; }
        } else {
            if (sk < localKey) { localKey = sk; localIdx = i; }
            else if (sk == localKey && i < localIdx) { localIdx = i; }
        }
    }

    uint64_t myKeyU = static_cast<uint64_t>(localKey);
    int64_t  myIdx64 = localIdx;
    for (uint32_t off = kWarpSize / 2; off > 0; off >>= 1) {
        uint64_t otherKeyU = asc_shfl_down(myKeyU, off);
        int64_t  otherIdx64 = asc_shfl_down(myIdx64, off);
        bool pickOther;
        if constexpr (Largest) {
            if (otherKeyU > myKeyU) { pickOther = true; }
            else if (otherKeyU == myKeyU && otherIdx64 < myIdx64) { pickOther = true; }
            else { pickOther = false; }
        } else {
            if (otherKeyU < myKeyU) { pickOther = true; }
            else if (otherKeyU == myKeyU && otherIdx64 < myIdx64) { pickOther = true; }
            else { pickOther = false; }
        }
        if (pickOther) { myKeyU = otherKeyU; myIdx64 = otherIdx64; }
    }
    if (laneId == 0) {
        sortKeys[warpId]      = static_cast<int64_t>(myKeyU);
        gatherCounter[warpId]  = static_cast<int32_t>(myIdx64);
    }
    asc_syncthreads();

    if (tid == 0) {
        SortType bestKey = Largest ? 0 : ~SortType(0);
        int64_t  bestIdx = 0;
        uint32_t nw = nt / kWarpSize;
        for (uint32_t w = 0; w < nw; w++) {
            SortType wk = static_cast<SortType>(sortKeys[w]);
            int64_t  wi = static_cast<int64_t>(gatherCounter[w]);
            if constexpr (Largest) {
                if (wk > bestKey) { bestKey = wk; bestIdx = wi; }
                else if (wk == bestKey && wi < bestIdx) { bestIdx = wi; }
            } else {
                if (wk < bestKey) { bestKey = wk; bestIdx = wi; }
                else if (wk == bestKey && wi < bestIdx) { bestIdx = wi; }
            }
        }
        outputValues[0]  = inputX[base + bestIdx * sliceStride];
        outputIndices[0] = bestIdx;
    }
    asc_syncthreads();
}

/*!
 * RadixSelectOneSlice — Iterative radix-based k-th element selection for one slice
 *
 * \tparam T        Input value type
 *
 * \param sliceSize     Number of elements in the slice
 * \param base          Base offset into inputX for this slice
 * \param sliceStride   Stride between consecutive source elements
 * \param remK          Rank of the desired element:
 *                      - Largest: remK = sliceSize - k + 1 (k-th largest = (sliceSize-k+1)-th smallest in SortType)
 *                      - !Largest: remK = k (k-th smallest)
 * \param tid           Thread ID
 * \param nt            Number of threads
 * \param inputX        GM source buffer
 * \param histogram     UB buffer uint32_t[HIST_BUF_N=264], dual purpose:
 *                      - [0..255]: radix bin counts
 *                      - [256..263]: state storage (desired, remK, desired_hi for 64-bit)
 *
 * \returns             The SortType value of the k-th element
 *
 * Algorithm: Iterative 8-bit radix selection, processing from most significant bits to LSB.
 *   For each 8-bit group (bitPos from kSortBits-8 down to 0):
 *     1. Clear histogram bins [0..255] (all 256 threads)
 *     2. Count: threads scan their assigned elements, atomic_add to bins for elements
 *        matching the current desired prefix (mask bits)
 *     3. Warp-grouped prefix sum: 8 warps each compute intra-group inclusive prefix sum
 *        via 5-step asc_shfl_up (offsets 1,2,4,8,16).  Lane 31 writes group total.
 *     4. Thread 0 scans 8 group totals (8 iterations) to find target group,
 *        then scans 32 bins within target group (32 iterations) to find exact bin.
 *        Total: 8+32 = 40 iterations (vs 256 for naive scan).
 *     5. Update desired (OR the bin index into bitPos) and remK (subtract prefix count).
 *     6. Update mask (OR the 8-bit mask for this position).
 *
 * Complexity: O(sizeof(SortType)) iterations (4 for 32-bit, 8 for 64-bit),
 *   each iteration: O(sliceSize/nt) counting work + O(40) prefix sum.
 *
 * Precondition: histogram must be HIST_BUF_N (264) elements, allocated with AlignAllocN.
 * Postcondition: Returns the SortType value of the k-th element; histogram is modified.
 *
 * Usage notes:
 *   - Called by GeneralTopkRadixKernel and MultiBlock path (via PerCoreRadixGatherKernel)
 *   - histogram buffer is reused across iterations within one slice, and across slices
 *     in the batch loop (bump allocator, no Free)
 *   - remK semantics differ for Largest vs !Largest (see parameter description)
 *   - For Largest, the k-th largest in original domain maps to (sliceSize-k+1)-th smallest
 *     in SortType domain, because TopKTypeTrait::Convert flips the sign bit
 *   - The returned kthVal is in SortType domain; caller uses it directly with Convert for comparison
 *   - State storage uses histogram[256..263] which overlaps with the padding area of HIST_BUF_N
 */
template <typename T>
__simt_callee__ inline typename TopKTypeTrait<T>::SortType RadixSelectOneSlice(
    int64_t sliceSize, int64_t base, int64_t sliceStride,
    uint64_t remK, uint32_t tid, uint32_t nt,
    __gm__ T* inputX, __ubuf__ uint32_t* histogram)
{
    using SortType = typename TopKTypeTrait<T>::SortType;
    constexpr uint32_t kSortBits = static_cast<uint32_t>(sizeof(SortType) * 8);
    constexpr uint32_t kBinMask  = TOPK_RADIX_BINS - 1;
    constexpr uint32_t kStateOff = TOPK_RADIX_BINS;

    SortType desired = 0, mask = 0;

    for (uint32_t bitPos = kSortBits - TOPK_RADIX_BITS; ; bitPos -= TOPK_RADIX_BITS) {
        for (uint32_t i = tid; i < TOPK_RADIX_BINS; i += nt) histogram[i] = 0;
        asc_syncthreads();

        for (int64_t i = static_cast<int64_t>(tid); i < sliceSize; i += static_cast<int64_t>(nt)) {
            SortType sv = TopKTypeTrait<T>::Convert(inputX[base + i * sliceStride]);
            if ((sv & mask) == (desired & mask)) {
                asc_atomic_add(&histogram[(sv >> bitPos) & kBinMask], 1u);
            }
        }
        asc_syncthreads();

        constexpr uint32_t kWarpSz = 32;
        constexpr uint32_t kNumGroups = TOPK_RADIX_BINS / kWarpSz;
        uint32_t warpId = tid / kWarpSz;
        uint32_t laneId = tid % kWarpSz;

        uint32_t cnt = histogram[warpId * kWarpSz + laneId];
        uint32_t incl = cnt;
        incl += asc_shfl_up(incl, 1);
        incl += asc_shfl_up(incl, 2);
        incl += asc_shfl_up(incl, 4);
        incl += asc_shfl_up(incl, 8);
        incl += asc_shfl_up(incl, 16);
        if (laneId == kWarpSz - 1) {
            histogram[kStateOff + warpId] = incl;
        }
        asc_syncthreads();

        if (tid == 0) {
            uint64_t interPrefix = 0;
            uint32_t targetGroup = kNumGroups;
            for (uint32_t g = 0; g < kNumGroups; g++) {
                uint64_t gTotal = histogram[kStateOff + g];
                if (remK <= interPrefix + gTotal) {
                    targetGroup = g;
                    break;
                }
                interPrefix += gTotal;
            }
            if (targetGroup < kNumGroups) {
                uint64_t localPrefix = 0;
                for (uint32_t b = 0; b < kWarpSz; b++) {
                    uint32_t binCnt = histogram[targetGroup * kWarpSz + b];
                    if (remK <= interPrefix + localPrefix + binCnt) {
                        desired |= static_cast<SortType>((targetGroup * kWarpSz + b)) << bitPos;
                        remK -= static_cast<uint64_t>(interPrefix + localPrefix);
                        break;
                    }
                    localPrefix += binCnt;
                }
            }
            histogram[kStateOff]     = static_cast<uint32_t>(desired);
            histogram[kStateOff + 1] = static_cast<uint32_t>(remK);
            if constexpr (sizeof(SortType) > 4) {
                histogram[kStateOff + 2] = static_cast<uint32_t>(desired >> 32);
            }
        }
        asc_syncthreads();

        desired  = histogram[kStateOff];
        remK     = histogram[kStateOff + 1];
        if constexpr (sizeof(SortType) > 4) {
            desired |= static_cast<SortType>(histogram[kStateOff + 2]) << 32;
        }
        mask |= static_cast<SortType>(kBinMask) << bitPos;
        if (bitPos == 0) break;
    }
    return desired;
}

/*!
 * GatherOneSlice — Two-pass gather of top-k elements after k-th value is known
 *
 * \tparam T        Input value type
 * \tparam Largest  Sort direction (determines "better" comparison: > for Largest, < for !Largest)
 *
 * \param sliceSize     Number of elements in the slice
 * \param base          Base offset into inputX for this slice
 * \param sliceStride   Stride between consecutive source elements
 * \param k             Number of elements to gather (top-k)
 * \param kthVal        The k-th SortType value (returned by RadixSelectOneSlice)
 * \param inputX        GM source buffer
 * \param outputValues  GM output buffer of T[k] for gathered values
 * \param outputIndices GM output buffer of int64_t[k] for gathered indices
 * \param gatherCounter UB buffer int32_t[EQUAL_CNT_N aligned], atomic counter for Pass 1
 * \param equalCounter  UB buffer int32_t[EQUAL_CNT_N], atomic counter for Pass 2
 * \param tid           Thread ID
 * \param nt            Number of threads
 *
 * Algorithm: Two-pass atomic collection
 *   Pass 1 (better-than-threshold): All threads scan their assigned elements.
 *     For each element whose SortType value is "better" than kthVal
 *     (Largest: sv > kthVal; !Largest: sv < kthVal), atomically claim a position
 *     via asc_atomic_add(gatherCounter, 1).  If pos < k, write value and index to GM.
 *     This collects all elements strictly better than the threshold.
 *   Pass 2 (equal-to-threshold): Read gatherCounter to get `collected` count.
 *     Compute `needed = k - collected`.  If needed > 0, all threads scan again
 *     for elements equal to kthVal, atomically claim via asc_atomic_add(equalCounter, 1).
 *     If pos < needed, write to GM at position collected + pos.
 *     This fills remaining slots with equal-valued elements until k slots are filled.
 *
 * Precondition:
 *   - kthVal is the exact k-th SortType value from RadixSelectOneSlice
 *   - gatherCounter and equalCounter are pre-allocated UB buffers (at least EQUAL_CNT_N elements)
 *   - outputValues and outputIndices are pre-allocated GM buffers of at least k elements
 *
 * Postcondition:
 *   - outputValues[0..k-1] and outputIndices[0..k-1] contain the gathered top-k elements
 *     (unordered — sorting is a separate step if Sorted=true)
 *   - If k > sliceSize, only sliceSize elements are written (remaining positions are undefined)
 *
 * Usage notes:
 *   - gatherCounter and equalCounter are atomic counters in UB; must be initialized to 0
 *     (this function does the init: gatherCounter[0]=0, equalCounter[0]=0 on tid==0)
 *   - The output is NOT sorted; caller must invoke SortSliceParallel if Sorted=true
 *   - asc_atomic_add returns the OLD value (pre-increment), so pos is 0-based
 *   - The `if (pos < k)` / `if (pos < needed)` guards prevent overflow when more
 *     better/equal elements exist than needed slots
 *   - Called by GeneralTopkRadixKernel after RadixSelectOneSlice
 */
template <typename T, bool Largest>
__simt_callee__ inline void GatherOneSlice(
    int64_t sliceSize, int64_t base, int64_t sliceStride,
    int32_t k, typename TopKTypeTrait<T>::SortType kthVal,
    __gm__ T* inputX, __gm__ T* outputValues, __gm__ int64_t* outputIndices,
    __ubuf__ int32_t* gatherCounter, __ubuf__ int32_t* equalCounter,
    uint32_t tid, uint32_t nt)
{
    using SortType = typename TopKTypeTrait<T>::SortType;

    if (tid == 0) { gatherCounter[0] = 0; equalCounter[0] = 0; }
    asc_syncthreads();

    for (int64_t i = static_cast<int64_t>(tid); i < sliceSize; i += static_cast<int64_t>(nt)) {
        SortType sv = TopKTypeTrait<T>::Convert(inputX[base + i * sliceStride]);
        bool better;
        if constexpr (Largest) { better = (sv > kthVal); }
        else                   { better = (sv < kthVal); }
        if (better) {
            int32_t pos = asc_atomic_add(gatherCounter, 1);
            if (pos < k) { outputValues[pos] = inputX[base + i * sliceStride]; outputIndices[pos] = i; }
        }
    }
    asc_syncthreads();

    int32_t collected = gatherCounter[0];
    int32_t needed = k - collected;
    asc_syncthreads();

    if (needed > 0) {
        for (int64_t i = static_cast<int64_t>(tid); i < sliceSize; i += static_cast<int64_t>(nt)) {
            SortType sv = TopKTypeTrait<T>::Convert(inputX[base + i * sliceStride]);
            if (sv == kthVal) {
                int32_t pos = asc_atomic_add(equalCounter, 1);
                if (pos < needed) {
                    outputValues[collected + pos] = inputX[base + i * sliceStride];
                    outputIndices[collected + pos] = i;
                }
            }
        }
        asc_syncthreads();
    }
}

#endif  // GENERAL_TOPK_SELECT_H