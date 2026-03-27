/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
 /**
 * \file scatter_elements_with_sorted.h
 * \brief ScatterElementsWithSorted kernel class (arch35)
 *
 * Core algorithm for each (outer, inner) pair:
 * 1. Copy data row along axis into UB
 * 2. Copy sorted_indices row along axis into UB
 * 3. Copy sorted_updates row along axis into UB
 * 4. Scalar traverse sorted_indices, group consecutive equal indices
 * 5. For each group, reduce updates and apply to data at the index position
 * 6. Copy modified data row back to GM output
 *
 * Iteration 3: float/half/int32/int64/bfloat16/int16/int8/uint8 + all reduction modes + any axis + indices int32/int64
 * bfloat16 reduction: convert to float for scalar arithmetic, then convert back
 * int16/int8/uint8 reduction: convert to int32 for scalar arithmetic, then convert back
 *
 * For innerSize > 1: copy the full contiguous block (axisSize * innerSize elements)
 * and access strided within UB, to avoid DMA min-block-length constraints.
 */
#ifndef SCATTER_ELEMENTS_WITH_SORTED_ARCH35_H
#define SCATTER_ELEMENTS_WITH_SORTED_ARCH35_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "scatter_elements_with_sorted_tiling_data.h"
#include "scatter_elements_with_sorted_tiling_key.h"

namespace NsScatterElemSorted {

using namespace AscendC;

constexpr int32_t ALIGN_BYTES = 32;

// ============================================================================
// Compute type mapping for scalar arithmetic on AscendC.
// On AscendC, only float, int32_t, and int64_t support scalar arithmetic (+, *, <, >).
// half, bfloat16_t, int16_t, int8_t, uint8_t must be converted.
// Note: AscendC does not allow float<->unsigned integer casts.
//       uint8_t uses int32_t as compute type (via signed cast).
//       bfloat16_t uses float as compute type (via int32_t bit manipulation).
// ============================================================================
template <typename T>
struct ComputeTypeOf { using type = float; };  // default: use float

template <>
struct ComputeTypeOf<float> { using type = float; };

template <>
struct ComputeTypeOf<int32_t> { using type = int32_t; };

template <>
struct ComputeTypeOf<int64_t> { using type = int64_t; };

// int16_t maps to int32_t: mul reduction 32767*32767 > 2^24 exceeds float precise integer range
template <>
struct ComputeTypeOf<int16_t> { using type = int32_t; };

// int8_t maps to int32_t: mul reduction 127^4 > 2^24 exceeds float precise integer range
template <>
struct ComputeTypeOf<int8_t> { using type = int32_t; };

// uint8_t maps to int32_t to avoid float<->unsigned cast restriction
template <>
struct ComputeTypeOf<uint8_t> { using type = int32_t; };

template <typename T>
using ComputeType = typename ComputeTypeOf<T>::type;

// ============================================================================
// Type conversion helpers for scalar arithmetic.
// bfloat16_t cannot be directly static_cast to/from float on bisheng compiler.
// uint8_t cannot be directly static_cast to/from float (unsigned<->float not allowed).
// ============================================================================

// Generic: use static_cast (works for float, int32_t, int64_t, half, int16_t, int8_t)
template <typename T>
static __aicore__ inline ComputeType<T> ToCompute(T val)
{
    return static_cast<ComputeType<T>>(val);
}

template <typename T>
static __aicore__ inline T FromCompute(ComputeType<T> val)
{
    return static_cast<T>(val);
}

// bfloat16_t specializations: convert through int32_t bit representation
// bfloat16 is the upper 16 bits of float32
template <>
__aicore__ inline float ToCompute<bfloat16_t>(bfloat16_t val)
{
    // Read bfloat16 as int16, shift to upper bits of int32, reinterpret as float
    int16_t ibits = *reinterpret_cast<int16_t*>(&val);
    int32_t fbits = static_cast<int32_t>(ibits) << 16;
    return *reinterpret_cast<float*>(&fbits);
}

template <>
__aicore__ inline bfloat16_t FromCompute<bfloat16_t>(float val)
{
    int32_t fbits = *reinterpret_cast<int32_t*>(&val);
    int16_t ibits = static_cast<int16_t>(fbits >> 16);
    bfloat16_t result;
    *reinterpret_cast<int16_t*>(&result) = ibits;
    return result;
}

// int16_t specializations: go through int32_t for precise integer arithmetic
template <>
__aicore__ inline int32_t ToCompute<int16_t>(int16_t val)
{
    return static_cast<int32_t>(val);
}

template <>
__aicore__ inline int16_t FromCompute<int16_t>(int32_t val)
{
    return static_cast<int16_t>(val);
}

// int8_t specializations: go through int32_t for precise integer arithmetic
template <>
__aicore__ inline int32_t ToCompute<int8_t>(int8_t val)
{
    return static_cast<int32_t>(val);
}

template <>
__aicore__ inline int8_t FromCompute<int8_t>(int32_t val)
{
    return static_cast<int8_t>(val);
}

// uint8_t specializations: go through int32_t (no float involved)
template <>
__aicore__ inline int32_t ToCompute<uint8_t>(uint8_t val)
{
    return static_cast<int32_t>(val);
}

template <>
__aicore__ inline uint8_t FromCompute<uint8_t>(int32_t val)
{
    return static_cast<uint8_t>(val);
}

// Round up to a multiple of ALIGN_BYTES
static __aicore__ inline int64_t AlignUp32(int64_t bytes)
{
    return (bytes + ALIGN_BYTES - 1) / ALIGN_BYTES * ALIGN_BYTES;
}

template <typename T>
class ScatterElementsWithSorted {
public:
    __aicore__ inline ScatterElementsWithSorted() {}

    __aicore__ inline void Init(GM_ADDR data, GM_ADDR sortedIndices,
                                GM_ADDR sortedUpdates, GM_ADDR output,
                                const ScatterElementsWithSortedTilingData* tilingData);
    __aicore__ inline void Process();

private:
    // innerSize == 1 path: simple contiguous row processing
    __aicore__ inline void ProcessOneRowSimple(int64_t outerIdx);
    __aicore__ inline void CopyDataInSimple(int64_t outerIdx);
    __aicore__ inline void CopyIndicesInSimple(int64_t outerIdx);
    __aicore__ inline void CopyUpdatesInSimple(int64_t outerIdx);
    __aicore__ inline void ScatterComputeSimple();
    __aicore__ inline void CopyDataOutSimple(int64_t outerIdx);

    // Mode 2: data segmented along axis (for UB overflow when data row > UB)
    __aicore__ inline void ProcessOneRowSegmented(int64_t outerIdx);

    // innerSize > 1 path: copy full axis*inner block, process strided in UB
    __aicore__ inline void ProcessOuterWithInner(int64_t outerIdx);
    __aicore__ inline void CopyDataBlockIn(int64_t outerIdx);
    __aicore__ inline void CopyIndicesBlockIn(int64_t outerIdx);
    __aicore__ inline void CopyUpdatesBlockIn(int64_t outerIdx);
    __aicore__ inline void ScatterComputeStrided();
    __aicore__ inline void CopyDataBlockOut(int64_t outerIdx);

    // Reduction helpers
    __aicore__ inline T ReduceGroupSimple(int64_t groupStart, int64_t groupLen);
    __aicore__ inline T ReduceGroupStrided(int64_t groupStart, int64_t groupLen, int64_t innerIdx);
    __aicore__ inline T ApplyReduction(T origVal, T reducedVal);
    // ApplyReductionCT: apply reduction entirely in ComputeType to avoid intermediate rounding
    __aicore__ inline ComputeType<T> ApplyReductionCT(ComputeType<T> orig, ComputeType<T> reduced);

    // Helper: read index value at position i in UB
    __aicore__ inline int32_t ReadIndex(int64_t i);
    __aicore__ inline int32_t ReadIndexStrided(int64_t i, int64_t innerIdx);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, 2> dataInQueue_;
    TQue<QuePosition::VECIN, 1> indicesInQueue_;
    TQue<QuePosition::VECIN, 1> updatesInQueue_;
    TQue<QuePosition::VECOUT, 2> dataOutQueue_;

    GlobalTensor<T> dataGm_;
    GlobalTensor<uint8_t> indicesGm_;
    GlobalTensor<T> updatesGm_;
    GlobalTensor<T> outputGm_;

    // Cached tiling data
    int64_t outerSize_;
    int64_t axisDataSize_;
    int64_t axisIdxSize_;
    int64_t innerSize_;
    int64_t coreOuterStart_;
    int64_t coreOuterLen_;
    int64_t innerTileSize_;
    int64_t idxBatchSize_;
    int64_t dataSegSize_;
    int32_t reductionMode_;
    int32_t dataTypeSize_;
    int32_t indicesTypeSize_;

    // Current UB tensors for compute phase
    LocalTensor<T> dataLocal_;
    LocalTensor<uint8_t> indicesLocal_;
    LocalTensor<T> updatesLocal_;
};

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::Init(
    GM_ADDR data, GM_ADDR sortedIndices, GM_ADDR sortedUpdates, GM_ADDR output,
    const ScatterElementsWithSortedTilingData* tilingData)
{
    // Cache tiling parameters
    outerSize_ = tilingData->outerSize;
    axisDataSize_ = tilingData->axisDataSize;
    axisIdxSize_ = tilingData->axisIdxSize;
    innerSize_ = tilingData->innerSize;
    coreOuterLen_ = tilingData->coreOuterLen;
    innerTileSize_ = tilingData->innerTileSize;
    idxBatchSize_ = tilingData->idxBatchSize;
    dataSegSize_ = tilingData->dataSegSize;
    reductionMode_ = tilingData->reductionMode;
    dataTypeSize_ = tilingData->dataTypeSize;
    indicesTypeSize_ = tilingData->indicesTypeSize;

    // Compute this core's outer range using block index
    int64_t blockIdx = AscendC::GetBlockIdx();
    coreOuterStart_ = blockIdx * coreOuterLen_;
    // Clamp to actual outerSize
    if (coreOuterStart_ >= outerSize_) {
        coreOuterLen_ = 0;
    } else if (coreOuterStart_ + coreOuterLen_ > outerSize_) {
        coreOuterLen_ = outerSize_ - coreOuterStart_;
    }

    // Set up GM tensors
    int64_t totalDataElems = outerSize_ * axisDataSize_ * innerSize_;
    int64_t totalIdxBytes = outerSize_ * axisIdxSize_ * innerSize_ * indicesTypeSize_;
    int64_t totalUpdatesElems = outerSize_ * axisIdxSize_ * innerSize_;

    dataGm_.SetGlobalBuffer((__gm__ T*)data, totalDataElems);
    indicesGm_.SetGlobalBuffer((__gm__ uint8_t*)sortedIndices, totalIdxBytes);
    updatesGm_.SetGlobalBuffer((__gm__ T*)sortedUpdates, totalUpdatesElems);
    outputGm_.SetGlobalBuffer((__gm__ T*)output, totalDataElems);

    // Calculate UB buffer sizes (aligned to 32 bytes)
    int64_t dataBytes, indicesBytes, updatesBytes;
    if (dataSegSize_ > 0) {
        // Mode 2: data segmented along axis
        dataBytes = AlignUp32(dataSegSize_ * dataTypeSize_);
        int64_t idxElems = idxBatchSize_;
        indicesBytes = AlignUp32(idxElems * indicesTypeSize_);
        updatesBytes = AlignUp32(idxElems * dataTypeSize_);
    } else if (innerSize_ == 1) {
        // Simple path: one axis row
        dataBytes = AlignUp32(axisDataSize_ * dataTypeSize_);
        int64_t idxElems = (idxBatchSize_ > 0) ? idxBatchSize_ : axisIdxSize_;
        indicesBytes = AlignUp32(idxElems * indicesTypeSize_);
        updatesBytes = AlignUp32(idxElems * dataTypeSize_);
    } else {
        // Strided path: full axisSize * innerSize block
        dataBytes = AlignUp32(axisDataSize_ * innerSize_ * dataTypeSize_);
        int64_t idxElems = (idxBatchSize_ > 0) ? idxBatchSize_ : axisIdxSize_;
        indicesBytes = AlignUp32(idxElems * innerSize_ * indicesTypeSize_);
        updatesBytes = AlignUp32(idxElems * innerSize_ * dataTypeSize_);
    }

    // Initialize pipe buffers (data queues use depth=2 for double buffering)
    pipe_.InitBuffer(dataInQueue_, 2, dataBytes);
    pipe_.InitBuffer(indicesInQueue_, 1, indicesBytes);
    pipe_.InitBuffer(updatesInQueue_, 1, updatesBytes);
    pipe_.InitBuffer(dataOutQueue_, 2, dataBytes);
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::Process()
{
    // Empty tensor guard: nothing to do if dimensions are zero
    if (coreOuterLen_ <= 0 || axisDataSize_ <= 0 || innerSize_ <= 0) {
        return;
    }

    // For non-batched simple/strided paths, use double-buffer pipeline:
    //   CopyIn(row N+1) overlaps with CopyOut(row N)
    // Batched and segmented paths fall back to sequential processing
    // because they reuse data queues multiple times within a single row.
    bool useSimplePipeline = (dataSegSize_ <= 0) && (innerSize_ == 1) && (idxBatchSize_ <= 0);
    bool useStridedPipeline = (dataSegSize_ <= 0) && (innerSize_ > 1) && (idxBatchSize_ <= 0);

    if (useSimplePipeline) {
        // Double-buffer pipeline for non-batched simple path
        // Stage 0: Prefetch first row
        int64_t outerIdx0 = coreOuterStart_;
        CopyDataInSimple(outerIdx0);
        CopyIndicesInSimple(outerIdx0);
        CopyUpdatesInSimple(outerIdx0);

        for (int64_t o = 0; o < coreOuterLen_; o++) {
            int64_t outerIdx = coreOuterStart_ + o;
            // Compute current row (data already in queue from prefetch or previous iteration)
            ScatterComputeSimple();

            // Pipeline: start CopyIn for next row before CopyOut of current row
            if (o + 1 < coreOuterLen_) {
                int64_t nextOuterIdx = coreOuterStart_ + o + 1;
                CopyDataInSimple(nextOuterIdx);
                CopyIndicesInSimple(nextOuterIdx);
                CopyUpdatesInSimple(nextOuterIdx);
            }

            // CopyOut current row (overlaps with next row's CopyIn DMA)
            CopyDataOutSimple(outerIdx);
        }
    } else if (useStridedPipeline) {
        // Double-buffer pipeline for non-batched strided path
        int64_t outerIdx0 = coreOuterStart_;
        CopyDataBlockIn(outerIdx0);
        CopyIndicesBlockIn(outerIdx0);
        CopyUpdatesBlockIn(outerIdx0);

        for (int64_t o = 0; o < coreOuterLen_; o++) {
            int64_t outerIdx = coreOuterStart_ + o;
            ScatterComputeStrided();

            if (o + 1 < coreOuterLen_) {
                int64_t nextOuterIdx = coreOuterStart_ + o + 1;
                CopyDataBlockIn(nextOuterIdx);
                CopyIndicesBlockIn(nextOuterIdx);
                CopyUpdatesBlockIn(nextOuterIdx);
            }

            CopyDataBlockOut(outerIdx);
        }
    } else {
        // Sequential processing for batched and segmented paths
        for (int64_t o = 0; o < coreOuterLen_; o++) {
            int64_t outerIdx = coreOuterStart_ + o;
            if (dataSegSize_ > 0) {
                ProcessOneRowSegmented(outerIdx);
            } else if (innerSize_ == 1) {
                ProcessOneRowSimple(outerIdx);
            } else {
                ProcessOuterWithInner(outerIdx);
            }
        }
    }
}

// ============================================================================
// Simple path: innerSize == 1 (contiguous row, no stride)
// ============================================================================

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::ProcessOneRowSimple(int64_t outerIdx)
{
    if (idxBatchSize_ <= 0) {
        // No batching: original path
        CopyDataInSimple(outerIdx);
        CopyIndicesInSimple(outerIdx);
        CopyUpdatesInSimple(outerIdx);
        ScatterComputeSimple();
        CopyDataOutSimple(outerIdx);
    } else {
        // Batched path: data stays in UB, indices/updates processed in batches.
        // To avoid precision loss for float16/bfloat16 when same-index groups span
        // batch boundaries, we carry partial group reductions in ComputeType (float)
        // across batches, only rounding to T when the group is fully complete.
        using CT = ComputeType<T>;
        CopyDataInSimple(outerIdx);
        dataLocal_ = dataInQueue_.DeQue<T>();
        LocalTensor<T> dataOutLocal = dataOutQueue_.AllocTensor<T>();
        int64_t dataAlignCount = AlignUp32(axisDataSize_ * dataTypeSize_) / dataTypeSize_;
        AscendC::DataCopy(dataOutLocal, dataLocal_, dataAlignCount);
        dataInQueue_.FreeTensor(dataLocal_);

        // State for carrying partial group reductions across batch boundaries
        bool hasPending = false;
        int32_t pendingIdx = 0;
        CT pendingResult = static_cast<CT>(0);
        int64_t pendingGroupLen = 0;

        // Process indices/updates in batches
        int64_t idxOffset = 0;
        while (idxOffset < axisIdxSize_) {
            int64_t batchLen = idxBatchSize_;
            if (idxOffset + batchLen > axisIdxSize_) {
                batchLen = axisIdxSize_ - idxOffset;
            }

            // Copy batch of indices
            LocalTensor<uint8_t> batchIdxLocal = indicesInQueue_.AllocTensor<uint8_t>();
            int64_t idxGmByteOffset = (outerIdx * axisIdxSize_ + idxOffset) * indicesTypeSize_;
            AscendC::DataCopyParams idxParams;
            idxParams.blockCount = 1;
            idxParams.blockLen = static_cast<uint32_t>(batchLen * indicesTypeSize_);
            idxParams.srcStride = 0;
            idxParams.dstStride = 0;
            AscendC::DataCopyPad(batchIdxLocal, indicesGm_[idxGmByteOffset], idxParams, {false, 0, 0, 0});
            indicesInQueue_.EnQue(batchIdxLocal);

            // Copy batch of updates
            LocalTensor<T> batchUpdLocal = updatesInQueue_.AllocTensor<T>();
            int64_t updGmOffset = outerIdx * axisIdxSize_ + idxOffset;
            AscendC::DataCopyParams updParams;
            updParams.blockCount = 1;
            updParams.blockLen = static_cast<uint32_t>(batchLen * dataTypeSize_);
            updParams.srcStride = 0;
            updParams.dstStride = 0;
            AscendC::DataCopyPad(batchUpdLocal, updatesGm_[updGmOffset], updParams, {false, 0, 0, 0});
            updatesInQueue_.EnQue(batchUpdLocal);

            // Process this batch
            indicesLocal_ = indicesInQueue_.DeQue<uint8_t>();
            updatesLocal_ = updatesInQueue_.DeQue<T>();

            int64_t i = 0;

            // If there is a pending partial group from previous batch, check if
            // the first index in this batch continues the same group.
            if (hasPending && batchLen > 0) {
                int32_t firstIdx = ReadIndex(0);
                if (firstIdx == pendingIdx) {
                    // Continue accumulating the pending group
                    while (i < batchLen && ReadIndex(i) == pendingIdx) {
                        CT val = ToCompute<T>(updatesLocal_.GetValue(i));
                        if (reductionMode_ == 0) {
                            // none: take last element
                            pendingResult = val;
                        } else if (reductionMode_ == 1) {
                            pendingResult = pendingResult + val;
                        } else if (reductionMode_ == 2) {
                            pendingResult = pendingResult * val;
                        } else if (reductionMode_ == 3) {
                            if (val < pendingResult) pendingResult = val;
                        } else if (reductionMode_ == 4) {
                            if (val > pendingResult) pendingResult = val;
                        }
                        pendingGroupLen++;
                        i++;
                    }
                    // If we consumed all of this batch and the group might continue,
                    // keep pending state for the next batch
                    if (i >= batchLen && (idxOffset + batchLen < axisIdxSize_)) {
                        // Group might continue in next batch; keep pending
                    } else {
                        // Group is complete (next index differs or this is last batch)
                        T origVal = dataOutLocal.GetValue(pendingIdx);
                        dataOutLocal.SetValue(pendingIdx,
                            FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), pendingResult)));
                        hasPending = false;
                    }
                } else {
                    // First index differs; finalize pending group
                    T origVal = dataOutLocal.GetValue(pendingIdx);
                    dataOutLocal.SetValue(pendingIdx,
                        FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), pendingResult)));
                    hasPending = false;
                }
            }

            // Process remaining complete groups in this batch
            while (i < batchLen) {
                int32_t currentIdx = ReadIndex(i);
                int64_t groupStart = i;
                CT groupResult = ToCompute<T>(updatesLocal_.GetValue(i));
                i++;

                while (i < batchLen && ReadIndex(i) == currentIdx) {
                    CT val = ToCompute<T>(updatesLocal_.GetValue(i));
                    if (reductionMode_ == 0) {
                        groupResult = val;
                    } else if (reductionMode_ == 1) {
                        groupResult = groupResult + val;
                    } else if (reductionMode_ == 2) {
                        groupResult = groupResult * val;
                    } else if (reductionMode_ == 3) {
                        if (val < groupResult) groupResult = val;
                    } else if (reductionMode_ == 4) {
                        if (val > groupResult) groupResult = val;
                    }
                    i++;
                }
                int64_t groupLen = i - groupStart;

                // If group ends at batch boundary and more batches remain, defer
                if (i >= batchLen && (idxOffset + batchLen < axisIdxSize_)) {
                    // Group might continue in next batch; save as pending
                    hasPending = true;
                    pendingIdx = currentIdx;
                    pendingResult = groupResult;
                    pendingGroupLen = groupLen;
                } else {
                    // Group is complete; apply reduction
                    T origVal = dataOutLocal.GetValue(currentIdx);
                    dataOutLocal.SetValue(currentIdx,
                        FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), groupResult)));
                }
            }

            indicesInQueue_.FreeTensor(indicesLocal_);
            updatesInQueue_.FreeTensor(updatesLocal_);
            idxOffset += batchLen;
        }

        // Flush any remaining pending group (last batch)
        if (hasPending) {
            T origVal = dataOutLocal.GetValue(pendingIdx);
            dataOutLocal.SetValue(pendingIdx,
                FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), pendingResult)));
            hasPending = false;
        }

        dataOutQueue_.EnQue(dataOutLocal);
        CopyDataOutSimple(outerIdx);
    }
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::CopyDataInSimple(int64_t outerIdx)
{
    LocalTensor<T> dataLocal = dataInQueue_.AllocTensor<T>();
    int64_t gmOffset = outerIdx * axisDataSize_;
    int64_t totalBytes = axisDataSize_ * dataTypeSize_;

    // DMA blockLen is uint32_t but hardware may limit to 65535 bytes per block.
    // Split into multiple blocks if needed.
    constexpr int64_t MAX_BLOCK_LEN = 65504;  // 65535 rounded down to 32-byte alignment
    int64_t byteOffset = 0;
    while (byteOffset < totalBytes) {
        int64_t chunkBytes = totalBytes - byteOffset;
        if (chunkBytes > MAX_BLOCK_LEN) chunkBytes = MAX_BLOCK_LEN;
        int64_t elemOffset = byteOffset / dataTypeSize_;
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(chunkBytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopyPad(dataLocal[elemOffset], dataGm_[gmOffset + elemOffset], copyParams, {false, 0, 0, 0});
        byteOffset += chunkBytes;
    }
    dataInQueue_.EnQue(dataLocal);
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::CopyIndicesInSimple(int64_t outerIdx)
{
    LocalTensor<uint8_t> indicesLocal = indicesInQueue_.AllocTensor<uint8_t>();
    int64_t gmByteOffset = outerIdx * axisIdxSize_ * indicesTypeSize_;
    int64_t totalBytes = axisIdxSize_ * indicesTypeSize_;

    constexpr int64_t MAX_BLOCK_LEN = 65504;
    int64_t byteOffset = 0;
    while (byteOffset < totalBytes) {
        int64_t chunkBytes = totalBytes - byteOffset;
        if (chunkBytes > MAX_BLOCK_LEN) chunkBytes = MAX_BLOCK_LEN;
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(chunkBytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopyPad(indicesLocal[byteOffset], indicesGm_[gmByteOffset + byteOffset], copyParams, {false, 0, 0, 0});
        byteOffset += chunkBytes;
    }
    indicesInQueue_.EnQue(indicesLocal);
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::CopyUpdatesInSimple(int64_t outerIdx)
{
    LocalTensor<T> updatesLocal = updatesInQueue_.AllocTensor<T>();
    int64_t gmOffset = outerIdx * axisIdxSize_;
    int64_t totalBytes = axisIdxSize_ * dataTypeSize_;

    constexpr int64_t MAX_BLOCK_LEN = 65504;
    int64_t byteOffset = 0;
    while (byteOffset < totalBytes) {
        int64_t chunkBytes = totalBytes - byteOffset;
        if (chunkBytes > MAX_BLOCK_LEN) chunkBytes = MAX_BLOCK_LEN;
        int64_t elemOffset = byteOffset / dataTypeSize_;
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(chunkBytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopyPad(updatesLocal[elemOffset], updatesGm_[gmOffset + elemOffset], copyParams, {false, 0, 0, 0});
        byteOffset += chunkBytes;
    }
    updatesInQueue_.EnQue(updatesLocal);
}

template <typename T>
__aicore__ inline int32_t ScatterElementsWithSorted<T>::ReadIndex(int64_t i)
{
    if (indicesTypeSize_ == 4) {
        LocalTensor<int32_t> indicesAsInt32 = indicesLocal_.ReinterpretCast<int32_t>();
        return indicesAsInt32.GetValue(i);
    } else {
        LocalTensor<int64_t> indicesAsInt64 = indicesLocal_.ReinterpretCast<int64_t>();
        return static_cast<int32_t>(indicesAsInt64.GetValue(i));
    }
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::ScatterComputeSimple()
{
    using CT = ComputeType<T>;
    dataLocal_ = dataInQueue_.DeQue<T>();
    indicesLocal_ = indicesInQueue_.DeQue<uint8_t>();
    updatesLocal_ = updatesInQueue_.DeQue<T>();

    LocalTensor<T> dataOutLocal = dataOutQueue_.AllocTensor<T>();
    // Copy data to output using vectorized DataCopy
    int64_t dataAlignCount = AlignUp32(axisDataSize_ * dataTypeSize_) / dataTypeSize_;
    AscendC::DataCopy(dataOutLocal, dataLocal_, dataAlignCount);

    // Traverse sorted indices, group and reduce.
    // Compute entirely in ComputeType to avoid intermediate rounding
    // (critical for mul/max/min with float16/bfloat16).
    int64_t i = 0;
    while (i < axisIdxSize_) {
        int32_t currentIdx = ReadIndex(i);
        int64_t groupStart = i;
        i++;
        while (i < axisIdxSize_) {
            if (ReadIndex(i) != currentIdx) break;
            i++;
        }
        int64_t groupLen = i - groupStart;

        // Group reduction in ComputeType (no truncation to T)
        CT groupResult = ToCompute<T>(updatesLocal_.GetValue(groupStart));
        if (reductionMode_ == 0) {
            groupResult = ToCompute<T>(updatesLocal_.GetValue(groupStart + groupLen - 1));
        } else {
            for (int64_t j = 1; j < groupLen; j++) {
                CT val = ToCompute<T>(updatesLocal_.GetValue(groupStart + j));
                if (reductionMode_ == 1) {
                    groupResult = groupResult + val;
                } else if (reductionMode_ == 2) {
                    groupResult = groupResult * val;
                } else if (reductionMode_ == 3) {
                    if (val < groupResult) groupResult = val;
                } else if (reductionMode_ == 4) {
                    if (val > groupResult) groupResult = val;
                }
            }
        }

        // Apply reduction with orig in ComputeType, then convert to T
        T origVal = dataOutLocal.GetValue(currentIdx);
        dataOutLocal.SetValue(currentIdx,
            FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), groupResult)));
    }

    dataOutQueue_.EnQue(dataOutLocal);
    dataInQueue_.FreeTensor(dataLocal_);
    indicesInQueue_.FreeTensor(indicesLocal_);
    updatesInQueue_.FreeTensor(updatesLocal_);
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::CopyDataOutSimple(int64_t outerIdx)
{
    LocalTensor<T> dataOutLocal = dataOutQueue_.DeQue<T>();
    int64_t gmOffset = outerIdx * axisDataSize_;
    int64_t totalBytes = axisDataSize_ * dataTypeSize_;

    constexpr int64_t MAX_BLOCK_LEN = 65504;
    int64_t byteOffset = 0;
    while (byteOffset < totalBytes) {
        int64_t chunkBytes = totalBytes - byteOffset;
        if (chunkBytes > MAX_BLOCK_LEN) chunkBytes = MAX_BLOCK_LEN;
        int64_t elemOffset = byteOffset / dataTypeSize_;
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(chunkBytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopyPad(outputGm_[gmOffset + elemOffset], dataOutLocal[elemOffset], copyParams);
        byteOffset += chunkBytes;
    }
    dataOutQueue_.FreeTensor(dataOutLocal);
}

template <typename T>
__aicore__ inline T ScatterElementsWithSorted<T>::ReduceGroupSimple(
    int64_t groupStart, int64_t groupLen)
{
    using CT = ComputeType<T>;
    CT result = ToCompute<T>(updatesLocal_.GetValue(groupStart));

    if (reductionMode_ == 0) {
        result = ToCompute<T>(updatesLocal_.GetValue(groupStart + groupLen - 1));
    } else if (reductionMode_ == 1) {
        for (int64_t j = 1; j < groupLen; j++) {
            CT val = ToCompute<T>(updatesLocal_.GetValue(groupStart + j));
            result = result + val;
        }
    } else if (reductionMode_ == 2) {
        for (int64_t j = 1; j < groupLen; j++) {
            CT val = ToCompute<T>(updatesLocal_.GetValue(groupStart + j));
            result = result * val;
        }
    } else if (reductionMode_ == 3) {
        for (int64_t j = 1; j < groupLen; j++) {
            CT val = ToCompute<T>(updatesLocal_.GetValue(groupStart + j));
            if (val < result) result = val;
        }
    } else if (reductionMode_ == 4) {
        for (int64_t j = 1; j < groupLen; j++) {
            CT val = ToCompute<T>(updatesLocal_.GetValue(groupStart + j));
            if (val > result) result = val;
        }
    }

    return FromCompute<T>(result);
}

// ============================================================================
// Strided path: innerSize > 1
// Copy full axisSize * innerSize block, then process each inner strided in UB.
// ============================================================================

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::ProcessOuterWithInner(int64_t outerIdx)
{
    if (idxBatchSize_ <= 0) {
        // No batching: original path
        CopyDataBlockIn(outerIdx);
        CopyIndicesBlockIn(outerIdx);
        CopyUpdatesBlockIn(outerIdx);
        ScatterComputeStrided();
        CopyDataBlockOut(outerIdx);
    } else {
        // Batched path: data stays in UB, indices/updates processed in batches.
        // For float16/bfloat16 precision: reductions are performed in ComputeType (float).
        // Cross-batch group continuity is handled per inner position; since innerSize
        // can be large and kernel cannot dynamically allocate, we process each inner
        // independently through all batches to carry pending group state.
        using CT = ComputeType<T>;
        CopyDataBlockIn(outerIdx);
        dataLocal_ = dataInQueue_.DeQue<T>();
        LocalTensor<T> dataOutLocal = dataOutQueue_.AllocTensor<T>();
        int64_t totalDataElems = axisDataSize_ * innerSize_;
        int64_t dataAlignCount = AlignUp32(totalDataElems * dataTypeSize_) / dataTypeSize_;
        AscendC::DataCopy(dataOutLocal, dataLocal_, dataAlignCount);
        dataInQueue_.FreeTensor(dataLocal_);

        for (int64_t inner = 0; inner < innerSize_; inner++) {
            bool hasPending = false;
            int32_t pendingIdx = 0;
            CT pendingResult = static_cast<CT>(0);

            int64_t idxOffset = 0;
            while (idxOffset < axisIdxSize_) {
                int64_t batchLen = idxBatchSize_;
                if (idxOffset + batchLen > axisIdxSize_) {
                    batchLen = axisIdxSize_ - idxOffset;
                }

                // Copy batch of indices (strided block)
                LocalTensor<uint8_t> batchIdxLocal = indicesInQueue_.AllocTensor<uint8_t>();
                int64_t idxGmByteOffset = (outerIdx * axisIdxSize_ * innerSize_ + idxOffset * innerSize_) * indicesTypeSize_;
                int64_t idxTotalBytes = batchLen * innerSize_ * indicesTypeSize_;
                AscendC::DataCopyParams idxParams;
                idxParams.blockCount = 1;
                idxParams.blockLen = static_cast<uint32_t>(idxTotalBytes);
                idxParams.srcStride = 0;
                idxParams.dstStride = 0;
                AscendC::DataCopyPad(batchIdxLocal, indicesGm_[idxGmByteOffset], idxParams, {false, 0, 0, 0});
                indicesInQueue_.EnQue(batchIdxLocal);

                // Copy batch of updates (strided block)
                LocalTensor<T> batchUpdLocal = updatesInQueue_.AllocTensor<T>();
                int64_t updGmOffset = outerIdx * axisIdxSize_ * innerSize_ + idxOffset * innerSize_;
                int64_t updTotalBytes = batchLen * innerSize_ * dataTypeSize_;
                AscendC::DataCopyParams updParams;
                updParams.blockCount = 1;
                updParams.blockLen = static_cast<uint32_t>(updTotalBytes);
                updParams.srcStride = 0;
                updParams.dstStride = 0;
                AscendC::DataCopyPad(batchUpdLocal, updatesGm_[updGmOffset], updParams, {false, 0, 0, 0});
                updatesInQueue_.EnQue(batchUpdLocal);

                indicesLocal_ = indicesInQueue_.DeQue<uint8_t>();
                updatesLocal_ = updatesInQueue_.DeQue<T>();

                int64_t i = 0;

                // Handle pending group from previous batch
                if (hasPending && batchLen > 0) {
                    int64_t pos0 = 0 * innerSize_ + inner;
                    int32_t firstIdx;
                    if (indicesTypeSize_ == 4) {
                        LocalTensor<int32_t> idxI32 = indicesLocal_.ReinterpretCast<int32_t>();
                        firstIdx = idxI32.GetValue(pos0);
                    } else {
                        LocalTensor<int64_t> idxI64 = indicesLocal_.ReinterpretCast<int64_t>();
                        firstIdx = static_cast<int32_t>(idxI64.GetValue(pos0));
                    }
                    if (firstIdx == pendingIdx) {
                        while (i < batchLen) {
                            int64_t pos = i * innerSize_ + inner;
                            int32_t curIdx;
                            if (indicesTypeSize_ == 4) {
                                LocalTensor<int32_t> idxI32 = indicesLocal_.ReinterpretCast<int32_t>();
                                curIdx = idxI32.GetValue(pos);
                            } else {
                                LocalTensor<int64_t> idxI64 = indicesLocal_.ReinterpretCast<int64_t>();
                                curIdx = static_cast<int32_t>(idxI64.GetValue(pos));
                            }
                            if (curIdx != pendingIdx) break;
                            CT val = ToCompute<T>(updatesLocal_.GetValue(pos));
                            if (reductionMode_ == 0) {
                                pendingResult = val;
                            } else if (reductionMode_ == 1) {
                                pendingResult = pendingResult + val;
                            } else if (reductionMode_ == 2) {
                                pendingResult = pendingResult * val;
                            } else if (reductionMode_ == 3) {
                                if (val < pendingResult) pendingResult = val;
                            } else if (reductionMode_ == 4) {
                                if (val > pendingResult) pendingResult = val;
                            }
                            i++;
                        }
                        if (i >= batchLen && (idxOffset + batchLen < axisIdxSize_)) {
                            // Group may continue in next batch
                        } else {
                            int64_t outPos = pendingIdx * innerSize_ + inner;
                            T origVal = dataOutLocal.GetValue(outPos);
                            dataOutLocal.SetValue(outPos,
                                FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), pendingResult)));
                            hasPending = false;
                        }
                    } else {
                        int64_t outPos = pendingIdx * innerSize_ + inner;
                        T origVal = dataOutLocal.GetValue(outPos);
                        dataOutLocal.SetValue(outPos,
                            FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), pendingResult)));
                        hasPending = false;
                    }
                }

                // Process remaining groups
                while (i < batchLen) {
                    int64_t pos = i * innerSize_ + inner;
                    int32_t currentIdx;
                    if (indicesTypeSize_ == 4) {
                        LocalTensor<int32_t> idxI32 = indicesLocal_.ReinterpretCast<int32_t>();
                        currentIdx = idxI32.GetValue(pos);
                    } else {
                        LocalTensor<int64_t> idxI64 = indicesLocal_.ReinterpretCast<int64_t>();
                        currentIdx = static_cast<int32_t>(idxI64.GetValue(pos));
                    }
                    CT groupResult = ToCompute<T>(updatesLocal_.GetValue(pos));
                    i++;

                    while (i < batchLen) {
                        int64_t nextPos = i * innerSize_ + inner;
                        int32_t nextIdx;
                        if (indicesTypeSize_ == 4) {
                            LocalTensor<int32_t> idxI32 = indicesLocal_.ReinterpretCast<int32_t>();
                            nextIdx = idxI32.GetValue(nextPos);
                        } else {
                            LocalTensor<int64_t> idxI64 = indicesLocal_.ReinterpretCast<int64_t>();
                            nextIdx = static_cast<int32_t>(idxI64.GetValue(nextPos));
                        }
                        if (nextIdx != currentIdx) break;
                        CT val = ToCompute<T>(updatesLocal_.GetValue(nextPos));
                        if (reductionMode_ == 0) {
                            groupResult = val;
                        } else if (reductionMode_ == 1) {
                            groupResult = groupResult + val;
                        } else if (reductionMode_ == 2) {
                            groupResult = groupResult * val;
                        } else if (reductionMode_ == 3) {
                            if (val < groupResult) groupResult = val;
                        } else if (reductionMode_ == 4) {
                            if (val > groupResult) groupResult = val;
                        }
                        i++;
                    }

                    if (i >= batchLen && (idxOffset + batchLen < axisIdxSize_)) {
                        hasPending = true;
                        pendingIdx = currentIdx;
                        pendingResult = groupResult;
                    } else {
                        int64_t outPos = currentIdx * innerSize_ + inner;
                        T origVal = dataOutLocal.GetValue(outPos);
                        dataOutLocal.SetValue(outPos,
                            FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), groupResult)));
                    }
                }

                indicesInQueue_.FreeTensor(indicesLocal_);
                updatesInQueue_.FreeTensor(updatesLocal_);
                idxOffset += batchLen;
            }

            // Flush pending group for this inner position
            if (hasPending) {
                int64_t outPos = pendingIdx * innerSize_ + inner;
                T origVal = dataOutLocal.GetValue(outPos);
                dataOutLocal.SetValue(outPos,
                    FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), pendingResult)));
                hasPending = false;
            }
        }

        dataOutQueue_.EnQue(dataOutLocal);
        CopyDataBlockOut(outerIdx);
    }
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::CopyDataBlockIn(int64_t outerIdx)
{
    LocalTensor<T> dataLocal = dataInQueue_.AllocTensor<T>();
    int64_t gmOffset = outerIdx * axisDataSize_ * innerSize_;
    int64_t totalBytes = axisDataSize_ * innerSize_ * dataTypeSize_;

    constexpr int64_t MAX_BLOCK_LEN = 65504;
    int64_t byteOffset = 0;
    while (byteOffset < totalBytes) {
        int64_t chunkBytes = totalBytes - byteOffset;
        if (chunkBytes > MAX_BLOCK_LEN) chunkBytes = MAX_BLOCK_LEN;
        int64_t elemOffset = byteOffset / dataTypeSize_;
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(chunkBytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopyPad(dataLocal[elemOffset], dataGm_[gmOffset + elemOffset], copyParams, {false, 0, 0, 0});
        byteOffset += chunkBytes;
    }
    dataInQueue_.EnQue(dataLocal);
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::CopyIndicesBlockIn(int64_t outerIdx)
{
    LocalTensor<uint8_t> indicesLocal = indicesInQueue_.AllocTensor<uint8_t>();
    int64_t gmByteOffset = outerIdx * axisIdxSize_ * innerSize_ * indicesTypeSize_;
    int64_t totalBytes = axisIdxSize_ * innerSize_ * indicesTypeSize_;

    constexpr int64_t MAX_BLOCK_LEN = 65504;
    int64_t byteOffset = 0;
    while (byteOffset < totalBytes) {
        int64_t chunkBytes = totalBytes - byteOffset;
        if (chunkBytes > MAX_BLOCK_LEN) chunkBytes = MAX_BLOCK_LEN;
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(chunkBytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopyPad(indicesLocal[byteOffset], indicesGm_[gmByteOffset + byteOffset], copyParams, {false, 0, 0, 0});
        byteOffset += chunkBytes;
    }
    indicesInQueue_.EnQue(indicesLocal);
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::CopyUpdatesBlockIn(int64_t outerIdx)
{
    LocalTensor<T> updatesLocal = updatesInQueue_.AllocTensor<T>();
    int64_t gmOffset = outerIdx * axisIdxSize_ * innerSize_;
    int64_t totalBytes = axisIdxSize_ * innerSize_ * dataTypeSize_;

    constexpr int64_t MAX_BLOCK_LEN = 65504;
    int64_t byteOffset = 0;
    while (byteOffset < totalBytes) {
        int64_t chunkBytes = totalBytes - byteOffset;
        if (chunkBytes > MAX_BLOCK_LEN) chunkBytes = MAX_BLOCK_LEN;
        int64_t elemOffset = byteOffset / dataTypeSize_;
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(chunkBytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopyPad(updatesLocal[elemOffset], updatesGm_[gmOffset + elemOffset], copyParams, {false, 0, 0, 0});
        byteOffset += chunkBytes;
    }
    updatesInQueue_.EnQue(updatesLocal);
}

template <typename T>
__aicore__ inline int32_t ScatterElementsWithSorted<T>::ReadIndexStrided(
    int64_t i, int64_t innerIdx)
{
    // In the strided block, indices are laid out as:
    // indices[axisPos, innerPos] at position axisPos * innerSize + innerPos
    int64_t pos = i * innerSize_ + innerIdx;
    if (indicesTypeSize_ == 4) {
        LocalTensor<int32_t> indicesAsInt32 = indicesLocal_.ReinterpretCast<int32_t>();
        return indicesAsInt32.GetValue(pos);
    } else {
        LocalTensor<int64_t> indicesAsInt64 = indicesLocal_.ReinterpretCast<int64_t>();
        return static_cast<int32_t>(indicesAsInt64.GetValue(pos));
    }
}

template <typename T>
__aicore__ inline T ScatterElementsWithSorted<T>::ReduceGroupStrided(
    int64_t groupStart, int64_t groupLen, int64_t innerIdx)
{
    using CT = ComputeType<T>;
    int64_t pos0 = groupStart * innerSize_ + innerIdx;
    CT result = ToCompute<T>(updatesLocal_.GetValue(pos0));

    if (reductionMode_ == 0) {
        int64_t posLast = (groupStart + groupLen - 1) * innerSize_ + innerIdx;
        result = ToCompute<T>(updatesLocal_.GetValue(posLast));
    } else if (reductionMode_ == 1) {
        for (int64_t j = 1; j < groupLen; j++) {
            int64_t pos = (groupStart + j) * innerSize_ + innerIdx;
            CT val = ToCompute<T>(updatesLocal_.GetValue(pos));
            result = result + val;
        }
    } else if (reductionMode_ == 2) {
        for (int64_t j = 1; j < groupLen; j++) {
            int64_t pos = (groupStart + j) * innerSize_ + innerIdx;
            CT val = ToCompute<T>(updatesLocal_.GetValue(pos));
            result = result * val;
        }
    } else if (reductionMode_ == 3) {
        for (int64_t j = 1; j < groupLen; j++) {
            int64_t pos = (groupStart + j) * innerSize_ + innerIdx;
            CT val = ToCompute<T>(updatesLocal_.GetValue(pos));
            if (val < result) result = val;
        }
    } else if (reductionMode_ == 4) {
        for (int64_t j = 1; j < groupLen; j++) {
            int64_t pos = (groupStart + j) * innerSize_ + innerIdx;
            CT val = ToCompute<T>(updatesLocal_.GetValue(pos));
            if (val > result) result = val;
        }
    }

    return FromCompute<T>(result);
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::ScatterComputeStrided()
{
    using CT = ComputeType<T>;
    dataLocal_ = dataInQueue_.DeQue<T>();
    indicesLocal_ = indicesInQueue_.DeQue<uint8_t>();
    updatesLocal_ = updatesInQueue_.DeQue<T>();

    // Allocate output buffer and copy entire data block to it
    LocalTensor<T> dataOutLocal = dataOutQueue_.AllocTensor<T>();
    int64_t totalDataElems = axisDataSize_ * innerSize_;
    int64_t dataAlignCount = AlignUp32(totalDataElems * dataTypeSize_) / dataTypeSize_;
    AscendC::DataCopy(dataOutLocal, dataLocal_, dataAlignCount);

    // Process each inner position independently.
    // Compute entirely in ComputeType to avoid intermediate rounding.
    for (int64_t inner = 0; inner < innerSize_; inner++) {
        int64_t i = 0;
        while (i < axisIdxSize_) {
            int32_t currentIdx = ReadIndexStrided(i, inner);
            int64_t groupStart = i;
            i++;
            while (i < axisIdxSize_) {
                if (ReadIndexStrided(i, inner) != currentIdx) break;
                i++;
            }
            int64_t groupLen = i - groupStart;

            // Group reduction in ComputeType (no truncation to T)
            int64_t pos0 = groupStart * innerSize_ + inner;
            CT groupResult = ToCompute<T>(updatesLocal_.GetValue(pos0));
            if (reductionMode_ == 0) {
                int64_t posLast = (groupStart + groupLen - 1) * innerSize_ + inner;
                groupResult = ToCompute<T>(updatesLocal_.GetValue(posLast));
            } else {
                for (int64_t j = 1; j < groupLen; j++) {
                    int64_t pos = (groupStart + j) * innerSize_ + inner;
                    CT val = ToCompute<T>(updatesLocal_.GetValue(pos));
                    if (reductionMode_ == 1) {
                        groupResult = groupResult + val;
                    } else if (reductionMode_ == 2) {
                        groupResult = groupResult * val;
                    } else if (reductionMode_ == 3) {
                        if (val < groupResult) groupResult = val;
                    } else if (reductionMode_ == 4) {
                        if (val > groupResult) groupResult = val;
                    }
                }
            }

            // Apply reduction with orig in ComputeType, then convert to T
            int64_t outPos = currentIdx * innerSize_ + inner;
            T origVal = dataOutLocal.GetValue(outPos);
            dataOutLocal.SetValue(outPos,
                FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), groupResult)));
        }
    }

    dataOutQueue_.EnQue(dataOutLocal);
    dataInQueue_.FreeTensor(dataLocal_);
    indicesInQueue_.FreeTensor(indicesLocal_);
    updatesInQueue_.FreeTensor(updatesLocal_);
}

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::CopyDataBlockOut(int64_t outerIdx)
{
    LocalTensor<T> dataOutLocal = dataOutQueue_.DeQue<T>();
    int64_t gmOffset = outerIdx * axisDataSize_ * innerSize_;
    int64_t totalBytes = axisDataSize_ * innerSize_ * dataTypeSize_;

    constexpr int64_t MAX_BLOCK_LEN = 65504;
    int64_t byteOffset = 0;
    while (byteOffset < totalBytes) {
        int64_t chunkBytes = totalBytes - byteOffset;
        if (chunkBytes > MAX_BLOCK_LEN) chunkBytes = MAX_BLOCK_LEN;
        int64_t elemOffset = byteOffset / dataTypeSize_;
        AscendC::DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(chunkBytes);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        AscendC::DataCopyPad(outputGm_[gmOffset + elemOffset], dataOutLocal[elemOffset], copyParams);
        byteOffset += chunkBytes;
    }
    dataOutQueue_.FreeTensor(dataOutLocal);
}

// ============================================================================
// Mode 2: Data segmented along axis (data row too large for UB)
// Algorithm:
//   1. Copy data to output segment by segment (GM -> UB -> GM)
//   2. Process indices/updates in batches:
//      For each batch, load indices+updates into UB
//      For each index in batch, load the target data element from GM output,
//      apply reduction, write back to GM output
// Since indices are sorted, we process them sequentially.
// ============================================================================

template <typename T>
__aicore__ inline void ScatterElementsWithSorted<T>::ProcessOneRowSegmented(int64_t outerIdx)
{
    using CT = ComputeType<T>;
    int64_t gmDataBase = outerIdx * axisDataSize_;

    // Step 1: Copy data to output segment by segment
    int64_t segOffset = 0;
    while (segOffset < axisDataSize_) {
        int64_t segLen = dataSegSize_;
        if (segOffset + segLen > axisDataSize_) segLen = axisDataSize_ - segOffset;

        LocalTensor<T> segIn = dataInQueue_.AllocTensor<T>();
        AscendC::DataCopyParams cpIn;
        cpIn.blockCount = 1;
        cpIn.blockLen = static_cast<uint32_t>(segLen * dataTypeSize_);
        cpIn.srcStride = 0;
        cpIn.dstStride = 0;
        AscendC::DataCopyPad(segIn, dataGm_[gmDataBase + segOffset], cpIn, {false, 0, 0, 0});
        dataInQueue_.EnQue(segIn);

        LocalTensor<T> segInDeq = dataInQueue_.DeQue<T>();
        LocalTensor<T> segOut = dataOutQueue_.AllocTensor<T>();
        int64_t segAlignCount = AlignUp32(segLen * dataTypeSize_) / dataTypeSize_;
        AscendC::DataCopy(segOut, segInDeq, segAlignCount);
        dataInQueue_.FreeTensor(segInDeq);
        dataOutQueue_.EnQue(segOut);

        LocalTensor<T> segOutDeq = dataOutQueue_.DeQue<T>();
        AscendC::DataCopyParams cpOut;
        cpOut.blockCount = 1;
        cpOut.blockLen = static_cast<uint32_t>(segLen * dataTypeSize_);
        cpOut.srcStride = 0;
        cpOut.dstStride = 0;
        AscendC::DataCopyPad(outputGm_[gmDataBase + segOffset], segOutDeq, cpOut);
        dataOutQueue_.FreeTensor(segOutDeq);

        segOffset += segLen;
    }

    // Barrier to ensure all Step 1 GM writes are visible before Step 2 reads from GM.
    // Without this, Step 2's DataCopyPad from GM output may read stale data.
    AscendC::PipeBarrier<PIPE_ALL>();

    // Step 2: Segment-based scatter. For each data segment, load it from GM output,
    // scan sorted indices for entries pointing into this segment, apply reductions,
    // then write the segment back. Since indices are sorted by value, we track
    // our position in the indices array across segments.
    int64_t idxPos = 0;  // current position in the full indices array
    int64_t gmIdxBase = outerIdx * axisIdxSize_;

    segOffset = 0;
    while (segOffset < axisDataSize_) {
        int64_t segLen = dataSegSize_;
        if (segOffset + segLen > axisDataSize_) segLen = axisDataSize_ - segOffset;
        int64_t segEnd = segOffset + segLen;

        // Load this data segment from GM output into UB
        LocalTensor<T> segData = dataInQueue_.AllocTensor<T>();
        AscendC::DataCopyParams segCp;
        segCp.blockCount = 1;
        segCp.blockLen = static_cast<uint32_t>(segLen * dataTypeSize_);
        segCp.srcStride = 0;
        segCp.dstStride = 0;
        AscendC::DataCopyPad(segData, outputGm_[gmDataBase + segOffset], segCp, {false, 0, 0, 0});
        dataInQueue_.EnQue(segData);
        LocalTensor<T> segDataDeq = dataInQueue_.DeQue<T>();

        // Process indices that point into [segOffset, segEnd) in batches.
        // Track pending group state across batch boundaries to avoid intermediate
        // rounding when a group of identical indices spans two batches.
        bool segModified = false;
        int64_t savedIdxPos = idxPos;

        bool hasPending = false;
        int32_t pendingIdx = 0;
        CT pendingResult = static_cast<CT>(0);
        int64_t pendingGroupLen = 0;

        while (idxPos < axisIdxSize_) {
            // Load a batch of indices starting at idxPos
            int64_t batchStart = idxPos;
            int64_t batchLen = idxBatchSize_;
            if (batchStart + batchLen > axisIdxSize_) batchLen = axisIdxSize_ - batchStart;

            LocalTensor<uint8_t> batchIdx = indicesInQueue_.AllocTensor<uint8_t>();
            AscendC::DataCopyParams idxCp;
            idxCp.blockCount = 1;
            idxCp.blockLen = static_cast<uint32_t>(batchLen * indicesTypeSize_);
            idxCp.srcStride = 0;
            idxCp.dstStride = 0;
            int64_t idxGmByte = (gmIdxBase + batchStart) * indicesTypeSize_;
            AscendC::DataCopyPad(batchIdx, indicesGm_[idxGmByte], idxCp, {false, 0, 0, 0});
            indicesInQueue_.EnQue(batchIdx);

            LocalTensor<T> batchUpd = updatesInQueue_.AllocTensor<T>();
            AscendC::DataCopyParams updCp;
            updCp.blockCount = 1;
            updCp.blockLen = static_cast<uint32_t>(batchLen * dataTypeSize_);
            updCp.srcStride = 0;
            updCp.dstStride = 0;
            AscendC::DataCopyPad(batchUpd, updatesGm_[gmIdxBase + batchStart], updCp, {false, 0, 0, 0});
            updatesInQueue_.EnQue(batchUpd);

            indicesLocal_ = indicesInQueue_.DeQue<uint8_t>();
            updatesLocal_ = updatesInQueue_.DeQue<T>();

            // Scan this batch for indices in [segOffset, segEnd)
            int64_t localI = idxPos - batchStart;  // position within batch
            bool batchDone = false;

            // Handle pending group continuation from previous batch
            if (hasPending && localI < batchLen) {
                int32_t firstIdx = ReadIndex(localI);
                if (firstIdx >= segEnd) {
                    // Pending group ends (next index past segment)
                    if (pendingIdx >= segOffset) {
                        T origVal = segDataDeq.GetValue(pendingIdx - segOffset);
                        segDataDeq.SetValue(pendingIdx - segOffset,
                            FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), pendingResult)));
                        segModified = true;
                    }
                    hasPending = false;
                    batchDone = true;
                } else if (firstIdx == pendingIdx) {
                    // Continue accumulating the pending group
                    while (localI < batchLen && ReadIndex(localI) == pendingIdx) {
                        CT val = ToCompute<T>(updatesLocal_.GetValue(localI));
                        if (reductionMode_ == 0) {
                            pendingResult = val;
                        } else if (reductionMode_ == 1) {
                            pendingResult = pendingResult + val;
                        } else if (reductionMode_ == 2) {
                            pendingResult = pendingResult * val;
                        } else if (reductionMode_ == 3) {
                            if (val < pendingResult) pendingResult = val;
                        } else if (reductionMode_ == 4) {
                            if (val > pendingResult) pendingResult = val;
                        }
                        pendingGroupLen++;
                        localI++;
                    }
                    idxPos = batchStart + localI;
                    // Check if group continues into next batch
                    if (localI >= batchLen && (batchStart + batchLen < axisIdxSize_)) {
                        // Might continue; keep pending
                    } else {
                        // Group complete
                        if (pendingIdx >= segOffset) {
                            T origVal = segDataDeq.GetValue(pendingIdx - segOffset);
                            segDataDeq.SetValue(pendingIdx - segOffset,
                                FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), pendingResult)));
                            segModified = true;
                        }
                        hasPending = false;
                    }
                } else {
                    // Different index; finalize pending group
                    if (pendingIdx >= segOffset) {
                        T origVal = segDataDeq.GetValue(pendingIdx - segOffset);
                        segDataDeq.SetValue(pendingIdx - segOffset,
                            FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), pendingResult)));
                        segModified = true;
                    }
                    hasPending = false;
                }
            }

            // Process remaining groups in this batch
            while (!batchDone && localI < batchLen) {
                int32_t currentIdx = ReadIndex(localI);
                if (currentIdx >= segEnd) {
                    // Past this segment; stop and don't advance idxPos
                    batchDone = true;
                    break;
                }
                // Group consecutive same indices
                int64_t groupStart = localI;
                CT groupResult = ToCompute<T>(updatesLocal_.GetValue(localI));
                localI++;
                while (localI < batchLen) {
                    if (ReadIndex(localI) != currentIdx) break;
                    CT val = ToCompute<T>(updatesLocal_.GetValue(localI));
                    if (reductionMode_ == 0) {
                        groupResult = val;
                    } else if (reductionMode_ == 1) {
                        groupResult = groupResult + val;
                    } else if (reductionMode_ == 2) {
                        groupResult = groupResult * val;
                    } else if (reductionMode_ == 3) {
                        if (val < groupResult) groupResult = val;
                    } else if (reductionMode_ == 4) {
                        if (val > groupResult) groupResult = val;
                    }
                    localI++;
                }
                int64_t groupLen = localI - groupStart;
                idxPos = batchStart + localI;

                // Check if group might continue into next batch
                if (localI >= batchLen && (batchStart + batchLen < axisIdxSize_)) {
                    // Group might continue; save as pending
                    hasPending = true;
                    pendingIdx = currentIdx;
                    pendingResult = groupResult;
                    pendingGroupLen = groupLen;
                } else {
                    // Group is complete; apply reduction
                    if (currentIdx >= segOffset) {
                        T origVal = segDataDeq.GetValue(currentIdx - segOffset);
                        segDataDeq.SetValue(currentIdx - segOffset,
                            FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), groupResult)));
                        segModified = true;
                    }
                }
            }

            indicesInQueue_.FreeTensor(indicesLocal_);
            updatesInQueue_.FreeTensor(updatesLocal_);

            if (batchDone) break;
            if (localI >= batchLen) {
                idxPos = batchStart + batchLen;
            }
        }

        // Flush any remaining pending group for this segment
        if (hasPending) {
            if (pendingIdx >= segOffset && pendingIdx < segEnd) {
                T origVal = segDataDeq.GetValue(pendingIdx - segOffset);
                segDataDeq.SetValue(pendingIdx - segOffset,
                    FromCompute<T>(ApplyReductionCT(ToCompute<T>(origVal), pendingResult)));
                segModified = true;
            }
            hasPending = false;
        }

        // Write modified segment back to GM output
        LocalTensor<T> segOut = dataOutQueue_.AllocTensor<T>();
        int64_t segAlignCount = AlignUp32(segLen * dataTypeSize_) / dataTypeSize_;
        AscendC::DataCopy(segOut, segDataDeq, segAlignCount);
        dataInQueue_.FreeTensor(segDataDeq);
        dataOutQueue_.EnQue(segOut);

        LocalTensor<T> segOutDeq = dataOutQueue_.DeQue<T>();
        AscendC::DataCopyPad(outputGm_[gmDataBase + segOffset], segOutDeq, segCp);
        dataOutQueue_.FreeTensor(segOutDeq);

        segOffset += segLen;
    }
}

// ============================================================================
// Common: ApplyReduction
// ============================================================================

template <typename T>
__aicore__ inline T ScatterElementsWithSorted<T>::ApplyReduction(
    T origVal, T reducedVal)
{
    using CT = ComputeType<T>;
    CT orig = ToCompute<T>(origVal);
    CT reduced = ToCompute<T>(reducedVal);

    CT out;
    if (reductionMode_ == 0) {
        out = reduced;
    } else if (reductionMode_ == 1) {
        out = orig + reduced;
    } else if (reductionMode_ == 2) {
        out = orig * reduced;
    } else if (reductionMode_ == 3) {
        out = (reduced < orig) ? reduced : orig;
    } else if (reductionMode_ == 4) {
        out = (reduced > orig) ? reduced : orig;
    } else {
        out = reduced;
    }
    return FromCompute<T>(out);
}

// ApplyReductionCT: apply reduction entirely in ComputeType to avoid
// intermediate rounding (used by batched path for float16/bfloat16 precision).
template <typename T>
__aicore__ inline ComputeType<T> ScatterElementsWithSorted<T>::ApplyReductionCT(
    ComputeType<T> orig, ComputeType<T> reduced)
{
    using CT = ComputeType<T>;
    CT out;
    if (reductionMode_ == 0) {
        out = reduced;
    } else if (reductionMode_ == 1) {
        out = orig + reduced;
    } else if (reductionMode_ == 2) {
        out = orig * reduced;
    } else if (reductionMode_ == 3) {
        out = (reduced < orig) ? reduced : orig;
    } else if (reductionMode_ == 4) {
        out = (reduced > orig) ? reduced : orig;
    } else {
        out = reduced;
    }
    return out;
}

} // namespace NsScatterElemSorted

#endif // SCATTER_ELEMENTS_WITH_SORTED_ARCH35_H
