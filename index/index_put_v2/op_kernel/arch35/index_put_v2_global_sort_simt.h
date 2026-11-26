/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_PUT_V2_GLOBAL_SORT_SIMT_H
#define INDEX_PUT_V2_GLOBAL_SORT_SIMT_H
#include <type_traits>
#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/asc_simt.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "index_put_v2_tiling_data.h"

namespace IndexPutV2 {
using namespace AscendC;
constexpr uint32_t SIMT_MAX_DIMS = 8;
constexpr uint64_t SIMT_EDGE_META_SLOT_BYTES = 128;
constexpr uint64_t SIMT_EDGE_META_SLOT_ELEMENTS = SIMT_EDGE_META_SLOT_BYTES / sizeof(int64_t);
constexpr int64_t SIMT_INVALID_KEY = -1;
constexpr uint32_t SIMT_LAYOUT_ARRAY_COUNT = 5;
constexpr uint32_t SIMT_LAYOUT_SELF_STRIDE_OFFSET = SIMT_MAX_DIMS;
constexpr uint32_t SIMT_LAYOUT_VALUE_STRIDE_OFFSET = 2 * SIMT_MAX_DIMS;
constexpr uint32_t SIMT_LAYOUT_DIV_MAGIC_OFFSET = 3 * SIMT_MAX_DIMS;
constexpr uint32_t SIMT_LAYOUT_DIV_SHIFT_OFFSET = 4 * SIMT_MAX_DIMS;
constexpr uint32_t SIMT_LAYOUT_UB_BYTES = SIMT_LAYOUT_ARRAY_COUNT * SIMT_MAX_DIMS * sizeof(int64_t);
constexpr uint32_t GLOBAL_SORT_PHASE3_THREADS = 1024;

// Shared with SIMD: only FP16/BF16 need wider accumulation and boundary partials.
template <typename T>
using GlobalSortAccumType = std::conditional_t<std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value,
                                               float, T>;

template <typename T>
__simt_callee__ inline GlobalSortAccumType<T> GlobalSortSimtToAccum(T value)
{
    if constexpr (std::is_same<T, half>::value)
        return __half2float(value);
    else if constexpr (std::is_same<T, bfloat16_t>::value)
        return __bfloat162float(value);
    else
        return value;
}

template <typename T>
__simt_callee__ inline T GlobalSortSimtFromAccum(GlobalSortAccumType<T> value)
{
    if constexpr (std::is_same<T, half>::value)
        return __float2half(value);
    else if constexpr (std::is_same<T, bfloat16_t>::value)
        return __float2bfloat16(value);
    else
        return static_cast<T>(value);
}

template <typename T>
__simt_callee__ inline GlobalSortAccumType<T> GlobalSortSimtCombine(GlobalSortAccumType<T> left,
                                                                    GlobalSortAccumType<T> right)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    if constexpr (std::is_same<T, bool>::value) {
        return left || right;
    } else if constexpr (std::is_integral<T>::value) {
        // Match SIMD's native-width wraparound without signed overflow or out-of-range signed casts.
        using UnsignedT = std::make_unsigned_t<T>;
        const UnsignedT bits = static_cast<UnsignedT>(left) + static_cast<UnsignedT>(right);
        return __builtin_bit_cast(T, bits);
    } else {
        return left + right;
    }
}

__simt_callee__ inline void GlobalSortSimtOffsets(int64_t sliceLinearOffset, uint32_t sliceDimCount,
                                                  __ubuf__ const int64_t* sliceLayout, int64_t& selfSliceOffsetElements,
                                                  int64_t& valueSliceOffsetElements)
{
    // Layout: int64 shape/self strides/value strides, then uint64 division magic/shift arrays.
    // Nonempty slices have positive sizes and offsets within INT64_MAX, as checked by host tiling.
    const auto* axisDivMagic = reinterpret_cast<__ubuf__ const uint64_t*>(sliceLayout + SIMT_LAYOUT_DIV_MAGIC_OFFSET);
    const auto* axisDivShift = reinterpret_cast<__ubuf__ const uint64_t*>(sliceLayout + SIMT_LAYOUT_DIV_SHIFT_OFFSET);
    selfSliceOffsetElements = 0;
    valueSliceOffsetElements = 0;
    if (sliceDimCount == 0)
        return;
    // Decode inner axes only. The outermost coordinate is the remaining offset, without division.
    uint64_t remainingSliceOffset = static_cast<uint64_t>(sliceLinearOffset);
    for (uint32_t dimIndex = sliceDimCount; dimIndex-- > 1;) {
        const uint64_t axisSize = static_cast<uint64_t>(sliceLayout[dimIndex]);
        const uint64_t quotient = Simt::UintDiv(remainingSliceOffset, axisDivMagic[dimIndex], axisDivShift[dimIndex]);
        const int64_t dimCoordinate = static_cast<int64_t>(remainingSliceOffset - quotient * axisSize);
        remainingSliceOffset = quotient;
        selfSliceOffsetElements += dimCoordinate * sliceLayout[SIMT_LAYOUT_SELF_STRIDE_OFFSET + dimIndex];
        valueSliceOffsetElements += dimCoordinate * sliceLayout[SIMT_LAYOUT_VALUE_STRIDE_OFFSET + dimIndex];
    }
    // A single effective axis uses this direct strided address calculation for the whole slice.
    selfSliceOffsetElements += static_cast<int64_t>(remainingSliceOffset) * sliceLayout[SIMT_LAYOUT_SELF_STRIDE_OFFSET];
    valueSliceOffsetElements += static_cast<int64_t>(remainingSliceOffset) *
                                sliceLayout[SIMT_LAYOUT_VALUE_STRIDE_OFFSET];
}

template <typename T, typename KeyT, typename PermT, bool ACCUMULATE>
__simt_vf__ __aicore__ __launch_bounds__(GLOBAL_SORT_PHASE3_THREADS) inline void GlobalSortSimtLocalRuns(
    int64_t sortedRowBegin, int64_t sortedRowEnd, int64_t updateCount, int64_t sliceElementCount,
    int64_t indexedValueStride, uint32_t sliceDimCount, uint32_t rowPartitionId, uint32_t rowPartitionCount,
    uint64_t edgeSlotStrideElements, uint64_t sliceDivMagic, uint64_t sliceDivShift,
    __ubuf__ const int64_t* sliceLayout, __gm__ const KeyT* sortedKeysGm, __gm__ const PermT* originalUpdateRowsGm,
    __gm__ const T* valuesGm, __gm__ T* outputGm, __gm__ int64_t* edgeKeyMetaGm,
    __gm__ GlobalSortAccumType<T>* edgePartialSumsGm)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    if (updateCount == 1) {
        // Process binds this single key to Phase 1 output; the original update row is always zero.
        const int64_t outputSliceBaseOffset = sortedKeysGm[0];
        if (outputSliceBaseOffset < 0)
            return;
        for (uint64_t sliceLinearOffset = threadIdx.x; sliceLinearOffset < static_cast<uint64_t>(sliceElementCount);
             sliceLinearOffset += blockDim.x) {
            int64_t selfSliceOffsetElements, valueSliceOffsetElements;
            GlobalSortSimtOffsets(static_cast<int64_t>(sliceLinearOffset), sliceDimCount, sliceLayout,
                                  selfSliceOffsetElements, valueSliceOffsetElements);
            if constexpr (ACCUMULATE) {
                // Preserve the floating-point evaluation order, including its initial zero addition.
                GlobalSortAccumType<T> updateSum = 0;
                updateSum = GlobalSortSimtCombine<T>(updateSum,
                                                     GlobalSortSimtToAccum(valuesGm[valueSliceOffsetElements]));
                updateSum = GlobalSortSimtCombine<T>(
                    updateSum, GlobalSortSimtToAccum(outputGm[outputSliceBaseOffset + selfSliceOffsetElements]));
                outputGm[outputSliceBaseOffset + selfSliceOffsetElements] = GlobalSortSimtFromAccum<T>(updateSum);
            } else {
                outputGm[outputSliceBaseOffset + selfSliceOffsetElements] = valuesGm[valueSliceOffsetElements];
            }
        }
        return;
    }
    // This block owns sorted positions [sortedRowBegin, sortedRowEnd).
    // Keys are output slice base offsets in elements; permutation entries are original update rows.
    const int64_t partitionFirstKey = sortedKeysGm[sortedRowBegin];
    const int64_t partitionLastKey = sortedKeysGm[sortedRowEnd - 1];
    const bool partitionContinuesFromPrevious = sortedRowBegin > 0 && partitionFirstKey >= 0 &&
                                                sortedKeysGm[sortedRowBegin - 1] == partitionFirstKey;
    const bool partitionContinuesToNext = sortedRowEnd < updateCount && partitionLastKey >= 0 &&
                                          sortedKeysGm[sortedRowEnd] == partitionLastKey;
    if constexpr (ACCUMULATE) {
        if (rowPartitionCount > 1 && threadIdx.x == 0) {
            // One metadata writer; a run spanning this whole partition uses REAR only, as in SIMD.
            edgeKeyMetaGm[uint64_t(2 * rowPartitionId) *
                          SIMT_EDGE_META_SLOT_ELEMENTS] = partitionContinuesFromPrevious &&
                                                                  !(partitionContinuesToNext &&
                                                                    partitionFirstKey == partitionLastKey) ?
                                                              partitionFirstKey :
                                                              SIMT_INVALID_KEY;
            edgeKeyMetaGm[uint64_t(2 * rowPartitionId + 1) * SIMT_EDGE_META_SLOT_ELEMENTS] = partitionContinuesToNext ?
                                                                                                 partitionLastKey :
                                                                                                 SIMT_INVALID_KEY;
        }
    }
    // Flatten (partition-local sorted row, slice element); only each run's first row does work.
    const uint64_t partitionTaskCount = uint64_t(sortedRowEnd - sortedRowBegin) * sliceElementCount;
    for (uint64_t taskIndex = threadIdx.x; taskIndex < partitionTaskCount; taskIndex += blockDim.x) {
        const uint64_t partitionRowOffset = Simt::UintDiv(taskIndex, sliceDivMagic, sliceDivShift);
        const int64_t runBegin = sortedRowBegin + partitionRowOffset;
        const int64_t sliceLinearOffset = taskIndex - partitionRowOffset * sliceElementCount;
        const int64_t outputSliceBaseOffset = sortedKeysGm[runBegin];
        if (outputSliceBaseOffset < 0 ||
            (runBegin > sortedRowBegin && sortedKeysGm[runBegin - 1] == outputSliceBaseOffset))
            continue;
        const bool runContinuesFromPrevious = runBegin == sortedRowBegin && partitionContinuesFromPrevious;
        int64_t selfSliceOffsetElements, valueSliceOffsetElements;
        GlobalSortSimtOffsets(sliceLinearOffset, sliceDimCount, sliceLayout, selfSliceOffsetElements,
                              valueSliceOffsetElements);
        if constexpr (!ACCUMULATE) {
            if (!runContinuesFromPrevious)
                outputGm[outputSliceBaseOffset + selfSliceOffsetElements] = valuesGm
                    [int64_t(originalUpdateRowsGm[runBegin]) * indexedValueStride + valueSliceOffsetElements];
        } else {
            GlobalSortAccumType<T> updateSum = 0;
            int64_t runEnd = runBegin;
            do {
                updateSum = GlobalSortSimtCombine<T>(
                    updateSum,
                    GlobalSortSimtToAccum(valuesGm[int64_t(originalUpdateRowsGm[runEnd]) * indexedValueStride +
                                                   valueSliceOffsetElements]));
                ++runEnd;
            } while (runEnd < sortedRowEnd && sortedKeysGm[runEnd] == outputSliceBaseOffset);
            const bool runContinuesToNext = runEnd == sortedRowEnd && partitionContinuesToNext;
            if (runContinuesFromPrevious || runContinuesToNext) {
                // FRONT is even, REAR is odd; a run continuing both ways occupies REAR only.
                const uint64_t edgeSlotIndex = uint64_t(2 * rowPartitionId) + (runContinuesToNext ? 1 : 0);
                edgePartialSumsGm[edgeSlotIndex * edgeSlotStrideElements + sliceLinearOffset] = updateSum;
            } else {
                updateSum = GlobalSortSimtCombine<T>(
                    updateSum, GlobalSortSimtToAccum(outputGm[outputSliceBaseOffset + selfSliceOffsetElements]));
                outputGm[outputSliceBaseOffset + selfSliceOffsetElements] = GlobalSortSimtFromAccum<T>(updateSum);
            }
        }
    }
}

template <typename T, typename KeyT>
__simt_vf__ __aicore__ __launch_bounds__(GLOBAL_SORT_PHASE3_THREADS) inline void GlobalSortSimtMerge(
    int64_t sortedRowBegin, int64_t sortedRowEnd, int64_t updateCount, int64_t sliceElementCount,
    uint32_t sliceDimCount, uint32_t rowPartitionId, uint32_t rowPartitionCount, uint64_t edgeSlotStrideElements,
    __ubuf__ const int64_t* sliceLayout, __gm__ const KeyT* sortedKeysGm, __gm__ T* outputGm,
    __gm__ const int64_t* edgeKeyMetaGm, __gm__ const GlobalSortAccumType<T>* edgePartialSumsGm)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    const int64_t outputSliceBaseOffset = sortedKeysGm[sortedRowEnd - 1];
    if (outputSliceBaseOffset < 0 || sortedRowEnd == updateCount ||
        sortedKeysGm[sortedRowEnd] != outputSliceBaseOffset ||
        (sortedRowBegin && sortedKeysGm[sortedRowBegin - 1] == outputSliceBaseOffset))
        return;
    for (int64_t sliceLinearOffset = threadIdx.x; sliceLinearOffset < sliceElementCount;
         sliceLinearOffset += blockDim.x) {
        GlobalSortAccumType<T> updateSum = 0;
        for (uint32_t mergePartitionId = rowPartitionId; mergePartitionId < rowPartitionCount; ++mergePartitionId) {
            // Try REAR first; a matching FRONT is the terminal partial for this run.
            uint64_t edgeSlotIndex = uint64_t(2 * mergePartitionId + 1);
            if (edgeKeyMetaGm[edgeSlotIndex * SIMT_EDGE_META_SLOT_ELEMENTS] != outputSliceBaseOffset) {
                --edgeSlotIndex;
                if (edgeKeyMetaGm[edgeSlotIndex * SIMT_EDGE_META_SLOT_ELEMENTS] != outputSliceBaseOffset)
                    break;
            }
            updateSum = GlobalSortSimtCombine<T>(
                updateSum, edgePartialSumsGm[edgeSlotIndex * edgeSlotStrideElements + sliceLinearOffset]);
            if ((edgeSlotIndex & 1) == 0)
                break;
        }
        int64_t selfSliceOffsetElements, valueSliceOffsetElements;
        GlobalSortSimtOffsets(sliceLinearOffset, sliceDimCount, sliceLayout, selfSliceOffsetElements,
                              valueSliceOffsetElements);
        updateSum = GlobalSortSimtCombine<T>(
            updateSum, GlobalSortSimtToAccum(outputGm[outputSliceBaseOffset + selfSliceOffsetElements]));
        outputGm[outputSliceBaseOffset + selfSliceOffsetElements] = GlobalSortSimtFromAccum<T>(updateSum);
    }
}

template <typename T, typename KeyT, typename PermT, bool ACCUMULATE>
__aicore__ inline void GlobalSortSimtProcess(TPipe& pipe, GM_ADDR valuesGm, GM_ADDR outputGm, GM_ADDR workspace,
                                             const IndexPutV2GlobalSortTilingData& tilingData)
{
    TBuf<QuePosition::VECCALC> sliceLayoutBuf;
    pipe.InitBuffer(sliceLayoutBuf, SIMT_LAYOUT_UB_BYTES);
    auto sliceLayout = sliceLayoutBuf.Get<int64_t>();
    // Preserve all magic bits through a uint64 view of the same parameter buffer.
    auto sliceDivParams = sliceLayoutBuf.Get<uint64_t>();
    auto* sliceLayoutUbPtr = reinterpret_cast<__ubuf__ const int64_t*>(sliceLayout.GetPhyAddr());
    // A single key is already ordered and remains in wsLinear when SortLib is bypassed.
    const uint64_t keysWorkspaceOffset = tilingData.m == 1 ? tilingData.wsLinear : tilingData.wsSorted;
    auto* sortedKeysGm = reinterpret_cast<__gm__ const KeyT*>(workspace + keysWorkspaceOffset);
    auto* originalUpdateRowsGm = reinterpret_cast<__gm__ const PermT*>(workspace + tilingData.wsPerm);
    auto* edgeKeyMetaGm = reinterpret_cast<__gm__ int64_t*>(workspace + tilingData.wsEdgeMeta);
    auto* edgePartialSumsGm = reinterpret_cast<__gm__ GlobalSortAccumType<T>*>(workspace + tilingData.wsEdgeSum);
    auto* outputGmPtr = reinterpret_cast<__gm__ T*>(outputGm);
    // Current plan: block ID equals row partition ID; tilingData.rows is the active Phase 3 count.
    // tilingData.m counts updates, tilingData.a counts logical elements in one update slice.
    const uint32_t rowPartitionId = GetBlockIdx();
    const int64_t sortedRowBegin = rowPartitionId < tilingData.rows ?
                                       int64_t(rowPartitionId) * tilingData.rowBlockFactor :
                                       0;
    const int64_t sortedRowEnd = rowPartitionId < tilingData.rows ?
                                     sortedRowBegin + (rowPartitionId + 1 == tilingData.rows ?
                                                           tilingData.rowTailBlockFactor :
                                                           tilingData.rowBlockFactor) :
                                     0;
    uint32_t effectiveSliceDims = 0;
    if (rowPartitionId < tilingData.rows) {
        // Compact the local layout only; logical column numbers and tilingData remain unchanged.
        for (uint32_t dimIndex = 0; dimIndex < tilingData.sliceDims; ++dimIndex) {
            int64_t axisSize = tilingData.sliceSize[dimIndex];
            if (axisSize == 1)
                continue;
            const int64_t selfStride = tilingData.sliceSelfStride[dimIndex];
            const int64_t valueStride = tilingData.sliceValueStride[dimIndex];
            if (effectiveSliceDims > 0) {
                const uint32_t outerAxis = effectiveSliceDims - 1;
                const int64_t outerSize = sliceLayout.GetValue(outerAxis);
                // Host guarantees positive sizes and nonnegative strides; check each product before merging.
                const int64_t maxMergeFactor = INT64_MAX / axisSize;
                if (outerSize <= maxMergeFactor && selfStride <= maxMergeFactor && valueStride <= maxMergeFactor &&
                    sliceLayout.GetValue(SIMT_LAYOUT_SELF_STRIDE_OFFSET + outerAxis) == axisSize * selfStride &&
                    sliceLayout.GetValue(SIMT_LAYOUT_VALUE_STRIDE_OFFSET + outerAxis) == axisSize * valueStride) {
                    axisSize *= outerSize;
                    --effectiveSliceDims;
                }
            }
            sliceLayout.SetValue(effectiveSliceDims, axisSize);
            sliceLayout.SetValue(SIMT_LAYOUT_SELF_STRIDE_OFFSET + effectiveSliceDims, selfStride);
            sliceLayout.SetValue(SIMT_LAYOUT_VALUE_STRIDE_OFFSET + effectiveSliceDims, valueStride);
            ++effectiveSliceDims;
        }
        // Only inner axes require magic/shift; rank 0/1 needs no per-axis division parameters.
        for (uint32_t dimIndex = 1; dimIndex < effectiveSliceDims; ++dimIndex) {
            uint64_t axisDivMagic = 0, axisDivShift = 0;
            GetUintDivMagicAndShift(axisDivMagic, axisDivShift, static_cast<uint64_t>(sliceLayout.GetValue(dimIndex)));
            sliceDivParams.SetValue(SIMT_LAYOUT_DIV_MAGIC_OFFSET + dimIndex, axisDivMagic);
            sliceDivParams.SetValue(SIMT_LAYOUT_DIV_SHIFT_OFFSET + dimIndex, axisDivShift);
        }
        DataSyncBarrier<MemDsbT::UB>();
        uint64_t sliceDivMagic = 0, sliceDivShift = 0;
        if (tilingData.m > 1)
            GetUintDivMagicAndShift(sliceDivMagic, sliceDivShift, static_cast<uint64_t>(tilingData.a));
        asc_vf_call<GlobalSortSimtLocalRuns<T, KeyT, PermT, ACCUMULATE>>(
            dim3(GLOBAL_SORT_PHASE3_THREADS), sortedRowBegin, sortedRowEnd, tilingData.m, tilingData.a,
            tilingData.indexedValueStride, effectiveSliceDims, rowPartitionId, tilingData.rows,
            tilingData.edgeSlotPitch / sizeof(GlobalSortAccumType<T>), sliceDivMagic, sliceDivShift, sliceLayoutUbPtr,
            sortedKeysGm, originalUpdateRowsGm, reinterpret_cast<__gm__ const T*>(valuesGm), outputGmPtr, edgeKeyMetaGm,
            edgePartialSumsGm);
    }
    if constexpr (ACCUMULATE) {
        if (tilingData.rows > 1) {
            // Every launched block participates, including blocks used only by Phase 1/SortLib.
            SyncAll();
            if (rowPartitionId < tilingData.rows)
                asc_vf_call<GlobalSortSimtMerge<T, KeyT>>(
                    dim3(GLOBAL_SORT_PHASE3_THREADS), sortedRowBegin, sortedRowEnd, tilingData.m, tilingData.a,
                    effectiveSliceDims, rowPartitionId, tilingData.rows,
                    tilingData.edgeSlotPitch / sizeof(GlobalSortAccumType<T>), sliceLayoutUbPtr, sortedKeysGm,
                    outputGmPtr, edgeKeyMetaGm, edgePartialSumsGm);
        }
    }
}
} // namespace IndexPutV2
#endif
