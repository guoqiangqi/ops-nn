/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_PUT_V2_GLOBAL_SORT_H
#define INDEX_PUT_V2_GLOBAL_SORT_H
#include <type_traits>
#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "simt_api/asc_simt.h"
#include "../../sort_lib/arch35/sort_lib.h"
#include "index_put_v2_tiling_data.h"
#include "index_put_v2_global_sort_simt.h"
namespace IndexPutV2 {
using namespace AscendC;
constexpr uint32_t GLOBAL_SORT_MAX_DIMS = 8;
constexpr uint32_t INT32_BYTES = sizeof(int32_t);
constexpr uint32_t GLOBAL_SORT_THREADS = 1024;
constexpr uint32_t UB_ALIGNMENT_BYTES = 32;
constexpr uint64_t EDGE_META_SLOT_BYTES = 128;
constexpr uint64_t EDGE_META_SLOT_ELEMENTS = EDGE_META_SLOT_BYTES / sizeof(int64_t);
constexpr int64_t INVALID_KEY = -1;
constexpr uint32_t GLOBAL_SORT_PHASE3_SIMT = 1;
constexpr uint32_t GLOBAL_SORT_TILING_ABI_BYTES = 504;
constexpr uint32_t GLOBAL_SORT_VECTOR_BYTES = 256;
constexpr uint32_t VALUE_BUFFER_DEPTH = 2;
constexpr int64_t KEY_CACHE_UNSET = -1;
constexpr uint32_t INDEX_BASES_BYTES = GLOBAL_SORT_MAX_DIMS * sizeof(uint64_t);
constexpr uint32_t INDEX_SIZES_BYTES = GLOBAL_SORT_MAX_DIMS * sizeof(int64_t);
constexpr uint32_t INDEX_STRIDES_BYTES = GLOBAL_SORT_MAX_DIMS * sizeof(int64_t);
static_assert(sizeof(IndexPutV2GlobalSortTilingData) == GLOBAL_SORT_TILING_ABI_BYTES,
              "global sort tiling ABI must remain 504 bytes");
constexpr Reg::CastTrait GLOBAL_SORT_TO_FLOAT = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                 Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr Reg::CastTrait GLOBAL_SORT_FROM_FLOAT = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                   Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename IndexT, typename KeyT>
__simt_vf__ __aicore__ __launch_bounds__(GLOBAL_SORT_THREADS) inline void GlobalSortKeys(
    int64_t updateCount, uint32_t indexedDimCount, __ubuf__ const uint64_t* indexBaseAddresses,
    __ubuf__ const int64_t* indexedDimSizes, __ubuf__ const int64_t* indexedSelfStrides, __gm__ KeyT* linearKeysGm)
{
    for (int64_t sourceUpdateRow = int64_t(blockIdx.x) * GLOBAL_SORT_THREADS + threadIdx.x;
         sourceUpdateRow < updateCount; sourceUpdateRow += int64_t(gridDim.x) * GLOBAL_SORT_THREADS) {
        int64_t outputSliceBaseOffset = 0;
        for (uint32_t dimIndex = 0; dimIndex < indexedDimCount; ++dimIndex) {
            const int64_t rawIndex = reinterpret_cast<__gm__ const IndexT*>(
                indexBaseAddresses[dimIndex])[sourceUpdateRow];
            if (rawIndex < -indexedDimSizes[dimIndex] || rawIndex >= indexedDimSizes[dimIndex]) {
                // Bounds reporting belongs to IndexCheck; never form an illegal GM address.
                outputSliceBaseOffset = INVALID_KEY;
                break;
            }
            outputSliceBaseOffset += (rawIndex < 0 ? rawIndex + indexedDimSizes[dimIndex] : rawIndex) *
                                     indexedSelfStrides[dimIndex];
        }
        linearKeysGm[sourceUpdateRow] = static_cast<KeyT>(outputSliceBaseOffset);
    }
}

// SIMD lanes are slice columns. Each lane adds updates strictly in sorted-position order.
template <typename AccumT, typename V>
__aicore__ inline void GlobalSortAdd(LocalTensor<AccumT> sumLocal, LocalTensor<V> valueLocal, uint32_t elementCount)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    auto* sumUbPtr = reinterpret_cast<__ubuf__ AccumT*>(sumLocal.GetPhyAddr());
    auto* valueUbPtr = reinterpret_cast<__ubuf__ V*>(valueLocal.GetPhyAddr());
    constexpr uint32_t vectorLanes = GLOBAL_SORT_VECTOR_BYTES / sizeof(AccumT);
    const uint16_t vectorIterationCount = (elementCount + vectorLanes - 1) / vectorLanes;
    __VEC_SCOPE__
    {
        Reg::RegTensor<AccumT> sumReg, valueAccumReg;
        Reg::RegTensor<V> valueReg;
        Reg::MaskReg mask;
        uint32_t remainingElements = elementCount;
        for (uint16_t vectorIteration = 0; vectorIteration < vectorIterationCount; ++vectorIteration) {
            mask = Reg::UpdateMask<AccumT>(remainingElements);
            auto sumAddress = Reg::CreateAddrReg<AccumT>(vectorIteration, vectorLanes);
            auto valueAddress = Reg::CreateAddrReg<V>(vectorIteration, vectorLanes);
            Reg::LoadAlign(sumReg, sumUbPtr, sumAddress);
            if constexpr (std::is_same<V, AccumT>::value) {
                Reg::LoadAlign(valueAccumReg, valueUbPtr, valueAddress);
            } else {
                Reg::LoadAlign<V, Reg::LoadDist::DIST_UNPACK_B16>(valueReg, valueUbPtr, valueAddress);
                Reg::Cast<AccumT, V, GLOBAL_SORT_TO_FLOAT>(valueAccumReg, valueReg, mask);
            }
            if constexpr (std::is_same<AccumT, bool>::value) {
                Reg::Or(sumReg, sumReg, valueAccumReg, mask);
            } else {
                Reg::Add(sumReg, sumReg, valueAccumReg, mask);
            }
            Reg::StoreAlign(sumUbPtr, sumReg, sumAddress, mask);
        }
    }
}

template <typename T, typename AccumT>
__aicore__ inline void GlobalSortConvert(LocalTensor<T> resultLocal, LocalTensor<AccumT> sumLocal,
                                         uint32_t elementCount)
{
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
    auto* sumUbPtr = reinterpret_cast<__ubuf__ AccumT*>(sumLocal.GetPhyAddr());
    auto* resultUbPtr = reinterpret_cast<__ubuf__ T*>(resultLocal.GetPhyAddr());
    constexpr uint32_t vectorLanes = GLOBAL_SORT_VECTOR_BYTES / sizeof(AccumT);
    const uint16_t vectorIterationCount = (elementCount + vectorLanes - 1) / vectorLanes;
    __VEC_SCOPE__
    {
        Reg::RegTensor<AccumT> sumReg;
        Reg::RegTensor<T> resultReg;
        Reg::MaskReg mask;
        uint32_t remainingElements = elementCount;
        for (uint16_t vectorIteration = 0; vectorIteration < vectorIterationCount; ++vectorIteration) {
            mask = Reg::UpdateMask<AccumT>(remainingElements);
            auto sumAddress = Reg::CreateAddrReg<AccumT>(vectorIteration, vectorLanes);
            auto resultAddress = Reg::CreateAddrReg<T>(vectorIteration, vectorLanes);
            Reg::LoadAlign(sumReg, sumUbPtr, sumAddress);
            if constexpr (std::is_same<T, AccumT>::value) {
                Reg::StoreAlign(resultUbPtr, sumReg, resultAddress, mask);
            } else {
                Reg::Cast<T, AccumT, GLOBAL_SORT_FROM_FLOAT>(resultReg, sumReg, mask);
                Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(resultUbPtr, resultReg, resultAddress, mask);
            }
        }
    }
}

template <typename T, typename KeyT, typename PermT, bool ACCUMULATE>
class GlobalSortSimd {
    using AccumT = GlobalSortAccumType<T>;

public:
    __aicore__ inline GlobalSortSimd(TPipe& pipe, GM_ADDR values, GM_ADDR output, GM_ADDR workspace,
                                     const IndexPutV2GlobalSortTilingData& tilingData)
        : tilingData_(tilingData), updateCount_(tilingData.m), rowPartitionCount_(tilingData.rows)
    {
        blockId_ = GetBlockIdx();
        rowPartitionId_ = blockId_ / tilingData.cols;
        columnPartitionId_ = blockId_ % tilingData.cols;
        if (rowPartitionId_ >= rowPartitionCount_)
            return; // Idle launch blocks still participate in the caller's SyncAll().
        sortedRowBegin_ = int64_t(rowPartitionId_) * tilingData.rowBlockFactor;
        sortedRowEnd_ = sortedRowBegin_ + (rowPartitionId_ + 1 == rowPartitionCount_ ? tilingData.rowTailBlockFactor :
                                                                                       tilingData.rowBlockFactor);
        sliceBeginOffset_ = int64_t(columnPartitionId_) * tilingData.colBlockFactor;
        sliceEndOffset_ = sliceBeginOffset_ + (columnPartitionId_ + 1 == tilingData.cols ?
                                                   tilingData.colTailBlockFactor :
                                                   tilingData.colBlockFactor);
        sortedKeysGm_.SetGlobalBuffer(reinterpret_cast<__gm__ KeyT*>(workspace + tilingData.wsSorted));
        originalUpdateRowsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ PermT*>(workspace + tilingData.wsPerm));
        valuesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(values));
        outputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(output));
        edgeKeyMetaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(workspace + tilingData.wsEdgeMeta));
        edgePartialSumsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ AccumT*>(workspace + tilingData.wsEdgeSum));
        pipe.InitBuffer(sortedKeyBuf_, AlignUbBytes(tilingData.indicesFactor * sizeof(KeyT)));
        pipe.InitBuffer(originalUpdateRowBuf_, AlignUbBytes(tilingData.indicesFactor * sizeof(PermT)));
        pipe.InitBuffer(valueScratchBuf_, AlignUbBytes(tilingData.ubFactor * sizeof(T)));
        sortedKeysLocal_ = sortedKeyBuf_.Get<KeyT>();
        originalUpdateRowsLocal_ = originalUpdateRowBuf_.Get<PermT>();
        valueScratchLocal_ = valueScratchBuf_.Get<T>();
        if constexpr (ACCUMULATE) {
            pipe.InitBuffer(valuePrefetchBuf_, AlignUbBytes(tilingData.ubFactor * sizeof(T)));
            pipe.InitBuffer(sumBuf_, AlignUbBytes(tilingData.ubFactor * sizeof(AccumT)));
            valuePrefetchLocal_ = valuePrefetchBuf_.Get<T>();
            sumLocal_ = sumBuf_.Get<AccumT>();
            for (uint32_t slot = 0; slot < VALUE_BUFFER_DEPTH; ++slot) {
                valueReadyEvents_[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
                valueReadEvents_[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
            }
        }
    }

    __aicore__ inline ~GlobalSortSimd()
    {
        if constexpr (ACCUMULATE) {
            if (rowPartitionId_ < rowPartitionCount_) {
                // AccumulateRunTile drains both slots before returning; no event is still signalled.
                for (uint32_t slot = 0; slot < VALUE_BUFFER_DEPTH; ++slot) {
                    GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(valueReadyEvents_[slot]);
                    GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(valueReadEvents_[slot]);
                }
            }
        }
    }

    __aicore__ inline void ProcessLocalRuns()
    {
        if (rowPartitionId_ >= rowPartitionCount_)
            return;
        if constexpr (ACCUMULATE) {
            if (rowPartitionCount_ > 1 && columnPartitionId_ == 0) {
                // Each partition owns FRONT (2 * id) and REAR (2 * id + 1) slots.
                // Clear both: a slot with no boundary run must not retain an old workspace key.
                PublishEdgeKey(2 * rowPartitionId_, INVALID_KEY);
                PublishEdgeKey(2 * rowPartitionId_ + 1, INVALID_KEY);
            }
        }
        // Keys just outside this sorted-row partition detect cross-partition runs.
        const int64_t previousPartitionLastKey = sortedRowBegin_ ? sortedKeysGm_.GetValue(sortedRowBegin_ - 1) :
                                                                   INVALID_KEY;
        const int64_t nextPartitionFirstKey = sortedRowEnd_ < updateCount_ ? sortedKeysGm_.GetValue(sortedRowEnd_) :
                                                                             INVALID_KEY;
        int64_t runBegin = sortedRowBegin_;
        while (runBegin < sortedRowEnd_) {
            const int64_t outputSliceBaseOffset = LoadCachedSortedKey(runBegin);
            int64_t runEnd = runBegin + 1;
            while (runEnd < sortedRowEnd_ && LoadCachedSortedKey(runEnd) == outputSliceBaseOffset)
                ++runEnd;
            if (outputSliceBaseOffset >= 0) {
                const bool continuesFromPreviousPartition = runBegin == sortedRowBegin_ &&
                                                            previousPartitionLastKey == outputSliceBaseOffset;
                const bool continuesToNextPartition = runEnd == sortedRowEnd_ &&
                                                      nextPartitionFirstKey == outputSliceBaseOffset;
                if constexpr (ACCUMULATE) {
                    if (columnPartitionId_ == 0 && (continuesFromPreviousPartition || continuesToNextPartition))
                        PublishEdgeKey(2 * rowPartitionId_ + (continuesToNextPartition ? 1 : 0),
                                       outputSliceBaseOffset); // A run spanning this whole partition uses REAR only.
                }
                for (int64_t sliceTileOffset = sliceBeginOffset_; sliceTileOffset < sliceEndOffset_;) {
                    const int64_t remainingSliceElements = sliceEndOffset_ - sliceTileOffset;
                    const uint32_t tileElementCount = tilingData_.ubFactor < remainingSliceElements ?
                                                          tilingData_.ubFactor :
                                                          remainingSliceElements;
                    if constexpr (ACCUMULATE) {
                        AccumulateRunTile(runBegin, runEnd, outputSliceBaseOffset, sliceTileOffset, tileElementCount,
                                          continuesFromPreviousPartition, continuesToNextPartition);
                    } else if (!continuesFromPreviousPartition) {
                        // Stable FIRST winner: permutation entries refer to original update rows.
                        const int64_t sourceUpdateRow = originalUpdateRowsGm_.GetValue(runBegin);
                        // Replace: GM values -> scratch UB -> GM output, with no vector computation.
                        if (valueVectorReadPending_) {
                            const event_t vectorToCopyInEvent = static_cast<event_t>(
                                GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
                            SetFlag<HardEvent::V_MTE2>(vectorToCopyInEvent);
                            WaitFlag<HardEvent::V_MTE2>(vectorToCopyInEvent);
                            valueVectorReadPending_ = false;
                        }
                        if (valueCopyOutPending_) {
                            const event_t copyOutToCopyInEvent = static_cast<event_t>(
                                GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                            SetFlag<HardEvent::MTE3_MTE2>(copyOutToCopyInEvent);
                            WaitFlag<HardEvent::MTE3_MTE2>(copyOutToCopyInEvent);
                            valueCopyOutPending_ = false;
                        }
                        CopyIn(valueScratchLocal_,
                               valuesGm_[sourceUpdateRow * tilingData_.indexedValueStride + sliceTileOffset],
                               tileElementCount);
                        const event_t copyInToCopyOutEvent = static_cast<event_t>(
                            GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
                        SetFlag<HardEvent::MTE2_MTE3>(copyInToCopyOutEvent);
                        WaitFlag<HardEvent::MTE2_MTE3>(copyInToCopyOutEvent);
                        CopyOut(outputGm_[outputSliceBaseOffset + sliceTileOffset], valueScratchLocal_,
                                tileElementCount);
                        valueCopyOutPending_ = true;
                    }
                    sliceTileOffset += tileElementCount;
                }
            }
            runBegin = runEnd;
        }
    }

    __aicore__ inline void MergeBoundaryRuns()
    {
        const uint64_t edgeSlotStrideElements = tilingData_.edgeSlotPitch / sizeof(AccumT);
        // Precondition: the caller ran SyncAll(), completing local-run DMA/vector accesses.
        valueVectorReadPending_ = valueCopyOutPending_ = sumCopyOutPending_ = false;
        if (rowPartitionId_ >= rowPartitionCount_)
            return;
        const int64_t outputSliceBaseOffset = sortedKeysGm_.GetValue(sortedRowEnd_ - 1);
        if (outputSliceBaseOffset < 0 || sortedRowEnd_ == updateCount_ ||
            sortedKeysGm_.GetValue(sortedRowEnd_) != outputSliceBaseOffset ||
            (sortedRowBegin_ && sortedKeysGm_.GetValue(sortedRowBegin_ - 1) == outputSliceBaseOffset))
            return;
        for (int64_t sliceTileOffset = sliceBeginOffset_; sliceTileOffset < sliceEndOffset_;) {
            const int64_t remainingSliceElements = sliceEndOffset_ - sliceTileOffset;
            const uint32_t tileElementCount = tilingData_.ubFactor < remainingSliceElements ? tilingData_.ubFactor :
                                                                                              remainingSliceElements;
            // MTE3 may still be reading the previous FP32 final result from the sum buffer.
            if (sumCopyOutPending_) {
                const event_t copyOutToVectorEvent = static_cast<event_t>(
                    GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
                SetFlag<HardEvent::MTE3_V>(copyOutToVectorEvent);
                WaitFlag<HardEvent::MTE3_V>(copyOutToVectorEvent);
                sumCopyOutPending_ = false;
            }
            Duplicate(sumLocal_.template ReinterpretCast<uint16_t>(), uint16_t(0),
                      (tileElementCount * sizeof(AccumT) + sizeof(uint16_t) - 1) / sizeof(uint16_t));
            for (uint32_t mergePartitionId = rowPartitionId_; mergePartitionId < rowPartitionCount_;
                 ++mergePartitionId) {
                // REAR means this run continues to the next partition, including a whole-partition run.
                // A matching FRONT is the terminal partial; another REAR key is unrelated.
                uint64_t edgeSlotIndex = 2ULL * mergePartitionId + 1;
                if (edgeKeyMetaGm_.GetValue(edgeSlotIndex * EDGE_META_SLOT_ELEMENTS) != outputSliceBaseOffset) {
                    --edgeSlotIndex;
                    if (edgeKeyMetaGm_.GetValue(edgeSlotIndex * EDGE_META_SLOT_ELEMENTS) != outputSliceBaseOffset)
                        break;
                }
                // Reuse the exact T-sized value buffer; FP16/BF16 need smaller FP32 partial tiles.
                const uint32_t partialTileCapacityElements = AlignUbBytes(tilingData_.ubFactor * sizeof(T)) /
                                                             sizeof(AccumT);
                auto partialSumsLocal = valueScratchBuf_.Get<AccumT>();
                for (uint32_t partialTileOffset = 0; partialTileOffset < tileElementCount;
                     partialTileOffset += partialTileCapacityElements) {
                    const uint32_t remainingPartialElements = tileElementCount - partialTileOffset;
                    const uint32_t partialTileElementCount = partialTileCapacityElements < remainingPartialElements ?
                                                                 partialTileCapacityElements :
                                                                 remainingPartialElements;
                    // The accumulation-typed partial view shares storage with the T-typed value scratch.
                    if (valueVectorReadPending_) {
                        const event_t vectorToCopyInEvent = static_cast<event_t>(
                            GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
                        SetFlag<HardEvent::V_MTE2>(vectorToCopyInEvent);
                        WaitFlag<HardEvent::V_MTE2>(vectorToCopyInEvent);
                        valueVectorReadPending_ = false;
                    }
                    if (valueCopyOutPending_) {
                        const event_t copyOutToCopyInEvent = static_cast<event_t>(
                            GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
                        SetFlag<HardEvent::MTE3_MTE2>(copyOutToCopyInEvent);
                        WaitFlag<HardEvent::MTE3_MTE2>(copyOutToCopyInEvent);
                        valueCopyOutPending_ = false;
                    }
                    CopyIn(partialSumsLocal,
                           edgePartialSumsGm_[edgeSlotIndex * edgeSlotStrideElements + sliceTileOffset +
                                              partialTileOffset],
                           partialTileElementCount);
                    const event_t copyInToVectorEvent = static_cast<event_t>(
                        GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
                    SetFlag<HardEvent::MTE2_V>(copyInToVectorEvent);
                    WaitFlag<HardEvent::MTE2_V>(copyInToVectorEvent);
                    GlobalSortAdd(sumLocal_[partialTileOffset], partialSumsLocal, partialTileElementCount);
                    valueVectorReadPending_ = true;
                }
                if ((edgeSlotIndex & 1) == 0)
                    break;
            }
            AddSelfAndStoreTile(outputSliceBaseOffset, sliceTileOffset, tileElementCount);
            sliceTileOffset += tileElementCount;
        }
    }

    __aicore__ inline void WaitForPendingStores()
    {
        // Only outstanding stores need completion at kernel exit; no final cross-core barrier.
        if (valueCopyOutPending_ || sumCopyOutPending_) {
            const event_t copyOutToScalarEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
            SetFlag<HardEvent::MTE3_S>(copyOutToScalarEvent);
            WaitFlag<HardEvent::MTE3_S>(copyOutToScalarEvent);
        }
    }

private:
    __aicore__ inline uint32_t AlignUbBytes(uint32_t byteCount)
    {
        return (byteCount + UB_ALIGNMENT_BYTES - 1) / UB_ALIGNMENT_BYTES * UB_ALIGNMENT_BYTES;
    }
    // Transfer-only helpers: callers explicitly wait for producers and buffer readers.
    template <typename V>
    __aicore__ inline void CopyIn(LocalTensor<V> dst, GlobalTensor<V> src, uint32_t tileElementCount)
    {
        DataCopyExtParams copy{1, uint32_t(tileElementCount * sizeof(V)), 0, 0, 0};
        DataCopyPadExtParams<V> pad{false, 0, 0, 0};
        DataCopyPad(dst, src, copy, pad);
    }
    template <typename V>
    __aicore__ inline void CopyOut(GlobalTensor<V> dst, LocalTensor<V> src, uint32_t tileElementCount)
    {
        DataCopyExtParams copy{1, uint32_t(tileElementCount * sizeof(V)), 0, 0, 0};
        DataCopyPad(dst, src, copy);
    }
    __aicore__ inline int64_t LoadCachedSortedKey(int64_t sortedRow)
    {
        // The initial [-1, -1) cache is empty; the first lookup loads a key tile and updates the range.
        if (sortedRow < cachedKeyBegin_ || sortedRow >= cachedKeyEnd_) {
            const int64_t remainingSortedRows = sortedRowEnd_ - sortedRow;
            const uint32_t cachedKeyCount = tilingData_.indicesFactor < remainingSortedRows ?
                                                tilingData_.indicesFactor :
                                                remainingSortedRows;
            CopyIn(sortedKeysLocal_, sortedKeysGm_[sortedRow], cachedKeyCount);
            const event_t copyInToScalarEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(copyInToScalarEvent);
            WaitFlag<HardEvent::MTE2_S>(copyInToScalarEvent);
            cachedKeyBegin_ = sortedRow;
            cachedKeyEnd_ = sortedRow + cachedKeyCount;
        }
        return sortedKeysLocal_.GetValue(sortedRow - cachedKeyBegin_);
    }
    __aicore__ inline void PublishEdgeKey(uint64_t edgeSlotIndex, int64_t outputSliceBaseOffset)
    {
        edgeKeyMetaGm_.SetValue(edgeSlotIndex * EDGE_META_SLOT_ELEMENTS, outputSliceBaseOffset);
        // Flush the scalar-written metadata cache line to GM for the merge phase.
        DataCacheCleanAndInvalid<int64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(
            edgeKeyMetaGm_[edgeSlotIndex * EDGE_META_SLOT_ELEMENTS]);
    }
    // SIMD admission guarantees contiguous, matching self/value slices: column offset is direct.
    // Add old self once, after update reduction: FP32 uses the final writer's atomic store.
    __aicore__ inline void AddSelfAndStoreTile(int64_t outputSliceBaseOffset, int64_t sliceTileOffset,
                                               uint32_t tileElementCount)
    {
        if constexpr (ACCUMULATE && std::is_same<T, float>::value) {
            // Both complete local runs and merged boundary runs arrive with the full FP32 update sum.
            const event_t vectorToCopyOutEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(vectorToCopyOutEvent);
            WaitFlag<HardEvent::V_MTE3>(vectorToCopyOutEvent);
            SetAtomicAdd<float>();
            CopyOut(outputGm_[outputSliceBaseOffset + sliceTileOffset], sumLocal_, tileElementCount);
            SetAtomicNone(); // Subsequent boundary-partial stores must use ordinary writes.
            // Existing MTE3_V waits protect sum reuse; WaitForPendingStores protects kernel exit.
            sumCopyOutPending_ = true;
            return;
        }
        // Wait for readers before reusing the value scratch buffer for this GM load.
        if (valueVectorReadPending_) {
            const event_t vectorToCopyInEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(vectorToCopyInEvent);
            WaitFlag<HardEvent::V_MTE2>(vectorToCopyInEvent);
            valueVectorReadPending_ = false;
        }
        if (valueCopyOutPending_) {
            const event_t copyOutToCopyInEvent = static_cast<event_t>(
                GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(copyOutToCopyInEvent);
            WaitFlag<HardEvent::MTE3_MTE2>(copyOutToCopyInEvent);
            valueCopyOutPending_ = false;
        }
        CopyIn(valueScratchLocal_, outputGm_[outputSliceBaseOffset + sliceTileOffset], tileElementCount);
        const event_t copyInToVectorEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(copyInToVectorEvent);
        WaitFlag<HardEvent::MTE2_V>(copyInToVectorEvent);
        GlobalSortAdd(sumLocal_, valueScratchLocal_, tileElementCount); // Add old self exactly once.
        GlobalSortConvert(valueScratchLocal_, sumLocal_, tileElementCount);
        valueVectorReadPending_ = false;
        const event_t vectorToCopyOutEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(vectorToCopyOutEvent);
        WaitFlag<HardEvent::V_MTE3>(vectorToCopyOutEvent);
        CopyOut(outputGm_[outputSliceBaseOffset + sliceTileOffset], valueScratchLocal_, tileElementCount);
        valueCopyOutPending_ = true;
    }
    __aicore__ inline void AccumulateRunTile(int64_t runBegin, int64_t runEnd, int64_t outputSliceBaseOffset,
                                             int64_t sliceTileOffset, uint32_t tileElementCount,
                                             bool continuesFromPreviousPartition, bool continuesToNextPartition)
    {
        // MTE3 may still be reading the previous boundary partial from the sum buffer.
        if (sumCopyOutPending_) {
            const event_t copyOutToVectorEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
            SetFlag<HardEvent::MTE3_V>(copyOutToVectorEvent);
            WaitFlag<HardEvent::MTE3_V>(copyOutToVectorEvent);
            sumCopyOutPending_ = false;
        }
        Duplicate(sumLocal_.template ReinterpretCast<uint16_t>(), uint16_t(0),
                  (tileElementCount * sizeof(AccumT) + sizeof(uint16_t) - 1) / sizeof(uint16_t));
        // Slot 0 also serves old-self/output/merge accesses outside this pipeline.
        if (valueVectorReadPending_) {
            const event_t vectorToCopyInEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
            SetFlag<HardEvent::V_MTE2>(vectorToCopyInEvent);
            WaitFlag<HardEvent::V_MTE2>(vectorToCopyInEvent);
            valueVectorReadPending_ = false;
        }
        if (valueCopyOutPending_) {
            const event_t copyOutToCopyInEvent = static_cast<event_t>(
                GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
            SetFlag<HardEvent::MTE3_MTE2>(copyOutToCopyInEvent);
            WaitFlag<HardEvent::MTE3_MTE2>(copyOutToCopyInEvent);
            valueCopyOutPending_ = false;
        }
        for (int64_t permTileBegin = runBegin; permTileBegin < runEnd;) {
            const int64_t remainingRunRows = runEnd - permTileBegin;
            const uint32_t permTileCount = tilingData_.indicesFactor < remainingRunRows ? tilingData_.indicesFactor :
                                                                                          remainingRunRows;
            CopyIn(originalUpdateRowsLocal_, originalUpdateRowsGm_[permTileBegin], permTileCount);
            const event_t copyInToScalarEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(copyInToScalarEvent);
            WaitFlag<HardEvent::MTE2_S>(copyInToScalarEvent);
            bool slotReadPending[VALUE_BUFFER_DEPTH] = {false, false};
            const int64_t firstUpdateRow = originalUpdateRowsLocal_.GetValue(0);
            CopyIn(valueScratchLocal_, valuesGm_[firstUpdateRow * tilingData_.indexedValueStride + sliceTileOffset],
                   tileElementCount);
            SetFlag<HardEvent::MTE2_V>(valueReadyEvents_[0]);
            for (uint32_t permTileIndex = 0; permTileIndex < permTileCount; ++permTileIndex) {
                const uint32_t slot = permTileIndex % VALUE_BUFFER_DEPTH;
                WaitFlag<HardEvent::MTE2_V>(valueReadyEvents_[slot]);
                // Prefetch the next row into the other slot before issuing this row's vector addition.
                if (permTileIndex + 1 < permTileCount) {
                    const uint32_t nextSlot = (slot + 1) % VALUE_BUFFER_DEPTH;
                    if (slotReadPending[nextSlot]) {
                        WaitFlag<HardEvent::V_MTE2>(valueReadEvents_[nextSlot]);
                        slotReadPending[nextSlot] = false;
                    }
                    const int64_t nextUpdateRow = originalUpdateRowsLocal_.GetValue(permTileIndex + 1);
                    auto nextValuesLocal = nextSlot == 0 ? valueScratchLocal_ : valuePrefetchLocal_;
                    CopyIn(nextValuesLocal, valuesGm_[nextUpdateRow * tilingData_.indexedValueStride + sliceTileOffset],
                           tileElementCount);
                    SetFlag<HardEvent::MTE2_V>(valueReadyEvents_[nextSlot]);
                }
                auto currentValuesLocal = slot == 0 ? valueScratchLocal_ : valuePrefetchLocal_;
                GlobalSortAdd(sumLocal_, currentValuesLocal, tileElementCount);
                SetFlag<HardEvent::V_MTE2>(valueReadEvents_[slot]);
                slotReadPending[slot] = true;
            }
            // Drain both read events before reusing slot 0 for the next perm tile or final old-self load.
            for (uint32_t slot = 0; slot < VALUE_BUFFER_DEPTH; ++slot) {
                if (slotReadPending[slot])
                    WaitFlag<HardEvent::V_MTE2>(valueReadEvents_[slot]);
            }
            permTileBegin += permTileCount;
        }
        if (!continuesFromPreviousPartition && !continuesToNextPartition) {
            AddSelfAndStoreTile(outputSliceBaseOffset, sliceTileOffset, tileElementCount);
        } else {
            const event_t vectorToCopyOutEvent = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
            SetFlag<HardEvent::V_MTE3>(vectorToCopyOutEvent);
            WaitFlag<HardEvent::V_MTE3>(vectorToCopyOutEvent);
            const uint64_t edgeSlotStrideElements = tilingData_.edgeSlotPitch / sizeof(AccumT);
            const uint64_t edgeSlotIndex = 2ULL * rowPartitionId_ + (continuesToNextPartition ? 1 : 0);
            CopyOut(edgePartialSumsGm_[edgeSlotIndex * edgeSlotStrideElements + sliceTileOffset], sumLocal_,
                    tileElementCount);
            sumCopyOutPending_ = true;
        }
    }
    const IndexPutV2GlobalSortTilingData& tilingData_;
    const int64_t updateCount_;        // tilingData.m: number of update tuples, not output rows.
    const uint32_t rowPartitionCount_; // tilingData.rows: Phase 3 partitions, not launch BlockDim.
    // valueScratchBuf_ holds a T-typed update, old self or final result; merge reuses it as AccumT.
    // sumBuf_ holds AccumT updates/partials; old self is added only at final writeback.
    // Accumulate uses two value slots and one persistent AccumT sum; replace only uses valueScratchBuf_.
    TBuf<QuePosition::VECCALC> sortedKeyBuf_, originalUpdateRowBuf_, valueScratchBuf_, valuePrefetchBuf_, sumBuf_;
    LocalTensor<KeyT> sortedKeysLocal_;
    LocalTensor<PermT> originalUpdateRowsLocal_;
    LocalTensor<T> valueScratchLocal_, valuePrefetchLocal_;
    LocalTensor<AccumT> sumLocal_;
    GlobalTensor<KeyT> sortedKeysGm_;
    GlobalTensor<PermT> originalUpdateRowsGm_;
    GlobalTensor<T> valuesGm_, outputGm_;
    GlobalTensor<int64_t> edgeKeyMetaGm_;
    GlobalTensor<AccumT> edgePartialSumsGm_;
    uint32_t blockId_, rowPartitionId_, columnPartitionId_;
    // Sorted rows use [begin, end); slice offsets and counts are measured in elements.
    int64_t sortedRowBegin_, sortedRowEnd_, sliceBeginOffset_, sliceEndOffset_;
    event_t valueReadyEvents_[VALUE_BUFFER_DEPTH], valueReadEvents_[VALUE_BUFFER_DEPTH];
    int64_t cachedKeyBegin_ = KEY_CACHE_UNSET, cachedKeyEnd_ = KEY_CACHE_UNSET;
    bool valueVectorReadPending_ = false, valueCopyOutPending_ = false, sumCopyOutPending_ = false;
};

template <typename T, typename IndexT, typename KeyT, typename PermT, bool ACCUMULATE>
__aicore__ inline void GlobalSortProcess(GM_ADDR values, GM_ADDR indices, GM_ADDR output, GM_ADDR workspace,
                                         const IndexPutV2GlobalSortTilingData& tilingData)
{
    // The caller binds output to self storage; an empty update is an in-place no-op.
    if (!tilingData.m || !tilingData.a)
        return;
    TPipe pipe;
    TBuf<QuePosition::VECCALC> indexBasesBuf, indexedSizesBuf, indexedStridesBuf;
    pipe.InitBuffer(indexBasesBuf, INDEX_BASES_BYTES);
    pipe.InitBuffer(indexedSizesBuf, INDEX_SIZES_BYTES);
    pipe.InitBuffer(indexedStridesBuf, INDEX_STRIDES_BYTES);
    auto indexBaseAddresses = indexBasesBuf.Get<uint64_t>();
    auto indexedDimSizes = indexedSizesBuf.Get<int64_t>();
    auto indexedSelfStrides = indexedStridesBuf.Get<int64_t>();
    ListTensorDesc indexTensorList(reinterpret_cast<__gm__ void*>(indices));
    for (uint32_t dimIndex = 0; dimIndex < tilingData.indexedDims; ++dimIndex) {
        indexBaseAddresses.SetValue(dimIndex, reinterpret_cast<uint64_t>(indexTensorList.GetDataPtr<IndexT>(dimIndex)));
        indexedDimSizes.SetValue(dimIndex, tilingData.indexedSize[dimIndex]);
        indexedSelfStrides.SetValue(dimIndex, tilingData.indexedSelfStride[dimIndex]);
    }
    DataSyncBarrier<MemDsbT::UB>();
    auto* linearKeysGm = reinterpret_cast<__gm__ KeyT*>(workspace + tilingData.wsLinear);
    asc_vf_call<GlobalSortKeys<IndexT, KeyT>>(dim3(GLOBAL_SORT_THREADS), tilingData.m, tilingData.indexedDims,
                                              reinterpret_cast<__ubuf__ uint64_t*>(indexBaseAddresses.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ int64_t*>(indexedDimSizes.GetPhyAddr()),
                                              reinterpret_cast<__ubuf__ int64_t*>(indexedSelfStrides.GetPhyAddr()),
                                              linearKeysGm);
    // Ascend950 default SyncAll includes PIPE_ALL: no additional V_S/MTE3_S is required.
    SyncAll();
    pipe.Reset();
    if (tilingData.m == 1) {
        // The only key needs no sorting; SIMT updates the slice without permutation or run reduction.
        GlobalSortSimtProcess<T, KeyT, PermT, ACCUMULATE>(pipe, values, output, workspace, tilingData);
        return;
    }
    SortLib::SortParams sortParams{};
    sortParams.totalElements = tilingData.m;
    sortParams.numTileData = tilingData.numTileData;
    sortParams.tileCount = tilingData.tileCount;
    sortParams.activeCores = tilingData.activeCores;
    sortParams.tmpUbSize = tilingData.tmpUbSize;
    sortParams.isSingleCore = tilingData.isSingleCore;
    using CountT = std::conditional_t<sizeof(PermT) == INT32_BYTES, uint32_t, int64_t>;
    if (!tilingData.isSingleCore || GetBlockIdx() == 0)
        SortLib::SortInvoke<KeyT, PermT, CountT, false>(&pipe, linearKeysGm,
                                                        reinterpret_cast<__gm__ KeyT*>(workspace + tilingData.wsSorted),
                                                        reinterpret_cast<__gm__ PermT*>(workspace + tilingData.wsPerm),
                                                        reinterpret_cast<__gm__ char*>(workspace), sortParams);
    SyncAll();
    pipe.Reset();
    if (tilingData.phase3Mode == GLOBAL_SORT_PHASE3_SIMT) {
        GlobalSortSimtProcess<T, KeyT, PermT, ACCUMULATE>(pipe, values, output, workspace, tilingData);
        return;
    }
    GlobalSortSimd<T, KeyT, PermT, ACCUMULATE> simdKernel(pipe, values, output, workspace, tilingData);
    simdKernel.ProcessLocalRuns();
    if constexpr (ACCUMULATE) {
        if (tilingData.rows > 1) {
            SyncAll();
            simdKernel.MergeBoundaryRuns();
        }
    }
    simdKernel.WaitForPendingStores();
}

template <typename T, typename IndexT, bool ACCUMULATE>
__aicore__ inline void GlobalSortDispatch(GM_ADDR values, GM_ADDR indices, GM_ADDR output, GM_ADDR workspace,
                                          const IndexPutV2GlobalSortTilingData& tilingData)
{
    if (tilingData.keyBytes == INT32_BYTES && tilingData.permBytes == INT32_BYTES)
        GlobalSortProcess<T, IndexT, int32_t, int32_t, ACCUMULATE>(values, indices, output, workspace, tilingData);
    else if (tilingData.keyBytes == INT32_BYTES)
        GlobalSortProcess<T, IndexT, int32_t, int64_t, ACCUMULATE>(values, indices, output, workspace, tilingData);
    else if (tilingData.permBytes == INT32_BYTES)
        GlobalSortProcess<T, IndexT, int64_t, int32_t, ACCUMULATE>(values, indices, output, workspace, tilingData);
    else
        GlobalSortProcess<T, IndexT, int64_t, int64_t, ACCUMULATE>(values, indices, output, workspace, tilingData);
}
} // namespace IndexPutV2
#endif
