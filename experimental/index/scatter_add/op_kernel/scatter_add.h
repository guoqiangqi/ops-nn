/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file scatter_add.h
 * \brief ScatterAdd kernel for Atlas A2/910B, aligned with torch.scatter_add semantics.
 */

#ifndef __SCATTER_ADD_H__
#define __SCATTER_ADD_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "scatter_add_tiling_data.h"
#include "scatter_add_tiling_key.h"

namespace NsScatterAdd {
using namespace AscendC;

constexpr uint64_t BLOCK_BYTES = 32;
constexpr uint64_t INDEX_TILE_NUM = 1024;
constexpr uint64_t MAX_RANK = 8;
constexpr uint32_t MODE_ATOMIC_BATCH = 1;
constexpr uint32_t MODE_GENERIC = 3;
constexpr uint32_t MODE_LAST_DIM_CACHE = 4;
constexpr uint32_t MODE_LAST_DIM_BLOCK_ATOMIC = 5;
constexpr uint64_t MAX_LAST_DIM_BLOCK_ATOMIC_BLOCKS = 128;

template <typename T, typename INDEX_T>
class ScatterAdd {
public:
    __aicore__ inline ScatterAdd() {}
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR out,
                                const ScatterAddTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline uint64_t CeilDiv(uint64_t a, uint64_t b);
    __aicore__ inline uint64_t AlignUp(uint64_t value, uint64_t align);
    __aicore__ inline void PipeMte2ToS();
    __aicore__ inline void PipeMte2ToV();
    __aicore__ inline void PipeMte2ToMte3();
    __aicore__ inline void PipeVToMte3();
    __aicore__ inline void PipeVToMte2();
    __aicore__ inline void PipeMte3ToMte2();
    __aicore__ inline void PipeMte3ToS();
    __aicore__ inline void PipeSToMte3();
    __aicore__ inline void CopyInIndices(uint64_t start, uint64_t count);
    __aicore__ inline void CopyInIndicesTo(LocalTensor<INDEX_T> dst, uint64_t start, uint64_t count);
    __aicore__ inline int64_t GetIndexValue(uint64_t localOffset);
    __aicore__ inline int64_t GetIndexValueFrom(LocalTensor<INDEX_T> indicesLocal, uint64_t localOffset);
    __aicore__ inline void CopyInData(LocalTensor<T> dst, GlobalTensor<T> src, uint64_t count);
    __aicore__ inline void CopyOutData(GlobalTensor<T> dst, LocalTensor<T> src, uint64_t count);
    __aicore__ inline void CopyInUpdateBatch(LocalTensor<T> dst, uint64_t updateStart, uint64_t rowCount,
                                             uint64_t rowStrideElems);
    __aicore__ inline void AtomicAddUpdateSlice(uint64_t row, uint64_t updateIdx);
    __aicore__ inline void AtomicAddUpdateSliceFromLocal(uint64_t row, LocalTensor<T> updateLocal, uint64_t localOffset);
    __aicore__ inline void ProcessAtomicByIndices();
    __aicore__ inline void ProcessAtomicBatchByIndices();
    __aicore__ inline void ProcessAtomicBatchDoubleBuffer(uint64_t idxStart, uint64_t idxEnd, uint64_t batchRows,
                                                          uint64_t rowStrideElems);
    __aicore__ inline void ProcessGeneric();
    __aicore__ inline void ProcessGenericInnerSliceFastPath();
    __aicore__ inline void ProcessLastDimCache();
    __aicore__ inline void ProcessLastDimBlockAtomic();
    __aicore__ inline bool IsSrcSameAsIndexShape();
    __aicore__ inline bool IsLinearOffsetFastPath(bool srcSameAsIndexShape);
    __aicore__ inline bool IsInnerSliceFastPath(bool linearOffsetFastPath);
    __aicore__ inline bool IsLastDimCacheFastPath(bool linearOffsetFastPath);
    __aicore__ inline void CopyInSrcTile(LocalTensor<T> dst, uint64_t start, uint64_t count);
    __aicore__ inline void GetOffsetsWithIndex(uint64_t linearIdx, int64_t indexValue, uint64_t& varOffset,
                                               uint64_t& srcOffset);
    __aicore__ inline void GetLinearFastOffsets(uint64_t linearIdx, int64_t indexValue, uint64_t& varOffset);
    __aicore__ inline void AtomicAddOne(uint64_t dstOffset, LocalTensor<T> valueLocal);
    __aicore__ inline void GetOffsets(uint64_t linearIdx, uint64_t& varOffset, uint64_t& srcOffset);

private:
    GlobalTensor<T> varGm_;
    GlobalTensor<INDEX_T> indicesGm_;
    GlobalTensor<T> updatesGm_;

    TPipe pipe_;
    TBuf<TPosition::VECCALC> varBuf_;
    TBuf<TPosition::VECCALC> updateBuf_;
    TBuf<TPosition::VECCALC> indicesBuf_;

    const ScatterAddTilingData* tilingData_{nullptr};
    uint64_t varRows_{0};
    uint64_t sliceSize_{0};
    uint64_t indicesNum_{0};
    uint64_t varNum_{0};
    uint64_t tileElems_{0};
    uint64_t tileElemsAligned_{0};
    uint64_t cacheElems_{0};
    uint64_t cacheElemsAligned_{0};
    uint32_t coreId_{0};
    uint32_t coreNum_{1};
    uint64_t elemsPerBlock_{1};
    uint32_t mode_{MODE_ATOMIC_BATCH};
    uint32_t bufferNum_{1};
};

template <typename T, typename INDEX_T>
__aicore__ inline uint64_t ScatterAdd<T, INDEX_T>::CeilDiv(uint64_t a, uint64_t b)
{
    if (b == 0) {
        return 0;
    }
    return (a + b - 1) / b;
}

template <typename T, typename INDEX_T>
__aicore__ inline uint64_t ScatterAdd<T, INDEX_T>::AlignUp(uint64_t value, uint64_t align)
{
    if (align == 0) {
        return value;
    }
    return CeilDiv(value, align) * align;
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR out,
                                                    const ScatterAddTilingData* tilingData)
{
    (void)out;
    varGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(var));
    indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ INDEX_T*>(indices));
    updatesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(updates));
    tilingData_ = tilingData;
    varRows_ = tilingData->varRows;
    sliceSize_ = tilingData->sliceSize;
    indicesNum_ = tilingData->indicesNum;
    varNum_ = tilingData->varNum;
    tileElems_ = tilingData->tileElems;
    cacheElems_ = tilingData->cacheElems;

    coreId_ = GetBlockIdx();
    coreNum_ = static_cast<uint32_t>(tilingData->usedCoreNum);
    if (coreNum_ == 0) {
        coreNum_ = 1;
    }
    elemsPerBlock_ = BLOCK_BYTES / sizeof(T);
    if (elemsPerBlock_ == 0) {
        elemsPerBlock_ = 1;
    }
    if (tileElems_ == 0) {
        tileElems_ = elemsPerBlock_;
    }
    tileElemsAligned_ = AlignUp(tileElems_, elemsPerBlock_);
    cacheElemsAligned_ = AlignUp(cacheElems_ == 0 ? tileElems_ : cacheElems_, elemsPerBlock_);
    mode_ = tilingData->mode;
    bufferNum_ = tilingData->bufferNum == 0 ? 1 : tilingData->bufferNum;
    if (bufferNum_ > 2) {
        bufferNum_ = 2;
    }
    if (mode_ == MODE_GENERIC) {
        pipe_.InitBuffer(varBuf_, elemsPerBlock_ * sizeof(T));
        pipe_.InitBuffer(updateBuf_, tileElemsAligned_ * sizeof(T));
        pipe_.InitBuffer(indicesBuf_, tileElemsAligned_ * sizeof(INDEX_T));
        return;
    }
    if (mode_ == MODE_LAST_DIM_CACHE || mode_ == MODE_LAST_DIM_BLOCK_ATOMIC) {
        pipe_.InitBuffer(varBuf_, cacheElemsAligned_ * sizeof(T));
        pipe_.InitBuffer(updateBuf_, tileElemsAligned_ * sizeof(T));
        pipe_.InitBuffer(indicesBuf_, tileElemsAligned_ * sizeof(INDEX_T));
        return;
    }
    pipe_.InitBuffer(varBuf_, cacheElemsAligned_ * bufferNum_ * sizeof(T));
    pipe_.InitBuffer(updateBuf_, tileElemsAligned_ * sizeof(T));
    pipe_.InitBuffer(indicesBuf_, INDEX_TILE_NUM * bufferNum_ * sizeof(INDEX_T));
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::PipeMte2ToS()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventId);
    WaitFlag<HardEvent::MTE2_S>(eventId);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::PipeMte2ToV()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventId);
    WaitFlag<HardEvent::MTE2_V>(eventId);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::PipeMte2ToMte3()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
    SetFlag<HardEvent::MTE2_MTE3>(eventId);
    WaitFlag<HardEvent::MTE2_MTE3>(eventId);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::PipeVToMte3()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::PipeVToMte2()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventId);
    WaitFlag<HardEvent::V_MTE2>(eventId);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::PipeMte3ToMte2()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
    SetFlag<HardEvent::MTE3_MTE2>(eventId);
    WaitFlag<HardEvent::MTE3_MTE2>(eventId);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::PipeMte3ToS()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_S));
    SetFlag<HardEvent::MTE3_S>(eventId);
    WaitFlag<HardEvent::MTE3_S>(eventId);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::PipeSToMte3()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
    SetFlag<HardEvent::S_MTE3>(eventId);
    WaitFlag<HardEvent::S_MTE3>(eventId);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::CopyInIndices(uint64_t start, uint64_t count)
{
    LocalTensor<INDEX_T> indicesLocal = indicesBuf_.Get<INDEX_T>();
    CopyInIndicesTo(indicesLocal, start, count);
    PipeMte2ToS();
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::CopyInIndicesTo(LocalTensor<INDEX_T> dst, uint64_t start,
                                                               uint64_t count)
{
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(INDEX_T)), 0, 0, 0};
    DataCopyPadExtParams<INDEX_T> padParams{true, 0, 0, 0};
    DataCopyPad(dst, indicesGm_[start], copyParams, padParams);
}

template <typename T, typename INDEX_T>
__aicore__ inline int64_t ScatterAdd<T, INDEX_T>::GetIndexValue(uint64_t localOffset)
{
    LocalTensor<INDEX_T> indicesLocal = indicesBuf_.Get<INDEX_T>();
    return GetIndexValueFrom(indicesLocal, localOffset);
}

template <typename T, typename INDEX_T>
__aicore__ inline int64_t ScatterAdd<T, INDEX_T>::GetIndexValueFrom(LocalTensor<INDEX_T> indicesLocal,
                                                                    uint64_t localOffset)
{
    return static_cast<int64_t>(indicesLocal(localOffset));
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::CopyInData(LocalTensor<T> dst, GlobalTensor<T> src, uint64_t count)
{
    if (count % elemsPerBlock_ == 0) {
        DataCopy(dst, src, static_cast<uint32_t>(count));
        return;
    }
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
    DataCopyPad(dst, src, copyParams, padParams);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::CopyOutData(GlobalTensor<T> dst, LocalTensor<T> src, uint64_t count)
{
    if (count % elemsPerBlock_ == 0) {
        DataCopy(dst, src, static_cast<uint32_t>(count));
        return;
    }
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(T)), 0, 0, 0};
    DataCopyPad(dst, src, copyParams);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::CopyInUpdateBatch(
    LocalTensor<T> dst, uint64_t updateStart, uint64_t rowCount, uint64_t rowStrideElems)
{
    if (rowCount == 0) {
        return;
    }
    if (rowStrideElems == sliceSize_) {
        CopyInData(dst, updatesGm_[updateStart * sliceSize_], rowCount * sliceSize_);
        return;
    }

    const uint64_t rowBytes = sliceSize_ * sizeof(T);
    const uint64_t rowStrideBytes = rowStrideElems * sizeof(T);
    DataCopyExtParams copyParams{
        static_cast<uint16_t>(rowCount), static_cast<uint32_t>(rowBytes), 0,
        static_cast<uint32_t>((rowStrideBytes - rowBytes) / BLOCK_BYTES), 0};
    DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
    DataCopyPad(dst, updatesGm_[updateStart * sliceSize_], copyParams, padParams);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::AtomicAddUpdateSlice(uint64_t row, uint64_t updateIdx)
{
    LocalTensor<T> updateLocal = updateBuf_.Get<T>();
    uint64_t rowOffset = row * sliceSize_;
    uint64_t updateOffset = updateIdx * sliceSize_;

    for (uint64_t col = 0; col < sliceSize_; col += tileElems_) {
        uint64_t curElems = tileElems_;
        if (col + curElems > sliceSize_) {
            curElems = sliceSize_ - col;
        }
        PipeMte3ToMte2();
        CopyInData(updateLocal, updatesGm_[updateOffset + col], curElems);
        PipeMte2ToMte3();
        CopyOutData(varGm_[rowOffset + col], updateLocal, curElems);
    }
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::AtomicAddUpdateSliceFromLocal(
    uint64_t row, LocalTensor<T> updateLocal, uint64_t localOffset)
{
    uint64_t rowOffset = row * sliceSize_;
    for (uint64_t col = 0; col < sliceSize_; col += tileElems_) {
        uint64_t curElems = tileElems_;
        if (col + curElems > sliceSize_) {
            curElems = sliceSize_ - col;
        }
        CopyOutData(varGm_[rowOffset + col], updateLocal[localOffset + col], curElems);
    }
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::ProcessAtomicByIndices()
{
    uint64_t indicesPerCore = CeilDiv(indicesNum_, static_cast<uint64_t>(coreNum_));
    uint64_t idxStart = static_cast<uint64_t>(coreId_) * indicesPerCore;
    uint64_t idxEnd = idxStart + indicesPerCore;
    if (idxEnd > indicesNum_) {
        idxEnd = indicesNum_;
    }

    SetAtomicAdd<T>();
    for (uint64_t idxBase = idxStart; idxBase < idxEnd; idxBase += INDEX_TILE_NUM) {
        uint64_t curIndices = INDEX_TILE_NUM;
        if (idxBase + curIndices > idxEnd) {
            curIndices = idxEnd - idxBase;
        }
        CopyInIndices(idxBase, curIndices);

        for (uint64_t localIdx = 0; localIdx < curIndices; ++localIdx) {
            int64_t indexValue = GetIndexValue(localIdx);
            AtomicAddUpdateSlice(static_cast<uint64_t>(indexValue), idxBase + localIdx);
        }
    }
    SetAtomicNone();
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::ProcessAtomicBatchByIndices()
{
    uint64_t indicesPerCore = CeilDiv(indicesNum_, static_cast<uint64_t>(coreNum_));
    uint64_t idxStart = static_cast<uint64_t>(coreId_) * indicesPerCore;
    uint64_t idxEnd = idxStart + indicesPerCore;
    if (idxEnd > indicesNum_) {
        idxEnd = indicesNum_;
    }

    const uint64_t rowStrideElems = AlignUp(sliceSize_, elemsPerBlock_);
    uint64_t batchRows = cacheElems_ / rowStrideElems;
    if (batchRows == 0) {
        ProcessAtomicByIndices();
        return;
    }
    if (batchRows > INDEX_TILE_NUM) {
        batchRows = INDEX_TILE_NUM;
    }
    if (bufferNum_ > 1 && idxStart < idxEnd) {
        ProcessAtomicBatchDoubleBuffer(idxStart, idxEnd, batchRows, rowStrideElems);
        return;
    }

    LocalTensor<T> updateBatchLocal = varBuf_.Get<T>();
    SetAtomicAdd<T>();
    for (uint64_t idxBase = idxStart; idxBase < idxEnd; idxBase += batchRows) {
        uint64_t curRows = batchRows;
        if (idxBase + curRows > idxEnd) {
            curRows = idxEnd - idxBase;
        }
        PipeMte3ToMte2();
        CopyInIndices(idxBase, curRows);
        CopyInUpdateBatch(updateBatchLocal, idxBase, curRows, rowStrideElems);
        PipeMte2ToMte3();

        for (uint64_t localIdx = 0; localIdx < curRows; ++localIdx) {
            int64_t indexValue = GetIndexValue(localIdx);
            AtomicAddUpdateSliceFromLocal(
                static_cast<uint64_t>(indexValue), updateBatchLocal, localIdx * rowStrideElems);
        }
    }
    SetAtomicNone();
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::ProcessAtomicBatchDoubleBuffer(
    uint64_t idxStart, uint64_t idxEnd, uint64_t batchRows, uint64_t rowStrideElems)
{
    LocalTensor<T> updateBatchBase = varBuf_.Get<T>();
    LocalTensor<INDEX_T> indicesBase = indicesBuf_.Get<INDEX_T>();
    uint64_t idxBase = idxStart;
    uint64_t curRows = batchRows;
    if (idxBase + curRows > idxEnd) {
        curRows = idxEnd - idxBase;
    }
    uint32_t bufId = 0;
    bool bufferUsed[2] = {true, false};

    CopyInIndicesTo(indicesBase, idxBase, curRows);
    CopyInUpdateBatch(updateBatchBase, idxBase, curRows, rowStrideElems);
    PipeMte2ToS();
    PipeMte2ToMte3();

    SetAtomicAdd<T>();
    while (idxBase < idxEnd) {
        uint64_t nextIdxBase = idxBase + curRows;
        uint64_t nextRows = batchRows;
        bool hasNext = nextIdxBase < idxEnd;
        uint32_t nextBufId = 1 - bufId;
        if (hasNext) {
            if (nextIdxBase + nextRows > idxEnd) {
                nextRows = idxEnd - nextIdxBase;
            }
            if (bufferUsed[nextBufId]) {
                PipeMte3ToMte2();
            }
            CopyInIndicesTo(indicesBase[nextBufId * INDEX_TILE_NUM], nextIdxBase, nextRows);
            CopyInUpdateBatch(updateBatchBase[nextBufId * cacheElemsAligned_], nextIdxBase, nextRows, rowStrideElems);
            bufferUsed[nextBufId] = true;
        }

        LocalTensor<INDEX_T> curIndicesLocal = indicesBase[bufId * INDEX_TILE_NUM];
        LocalTensor<T> curUpdateLocal = updateBatchBase[bufId * cacheElemsAligned_];
        for (uint64_t localIdx = 0; localIdx < curRows; ++localIdx) {
            int64_t indexValue = GetIndexValueFrom(curIndicesLocal, localIdx);
            AtomicAddUpdateSliceFromLocal(
                static_cast<uint64_t>(indexValue), curUpdateLocal, localIdx * rowStrideElems);
        }

        if (!hasNext) {
            break;
        }
        PipeMte2ToS();
        PipeMte2ToMte3();
        idxBase = nextIdxBase;
        curRows = nextRows;
        bufId = nextBufId;
    }
    SetAtomicNone();
}

template <typename T, typename INDEX_T>
__aicore__ inline bool ScatterAdd<T, INDEX_T>::IsSrcSameAsIndexShape()
{
    for (uint64_t axis = 0; axis < MAX_RANK; ++axis) {
        if (axis >= tilingData_->rank) {
            break;
        }
        if (tilingData_->srcStride[axis] != tilingData_->indexStride[axis]) {
            return false;
        }
    }
    return true;
}

template <typename T, typename INDEX_T>
__aicore__ inline bool ScatterAdd<T, INDEX_T>::IsLinearOffsetFastPath(bool srcSameAsIndexShape)
{
    if (!srcSameAsIndexShape || tilingData_->rank == 0 || tilingData_->dim >= tilingData_->rank) {
        return false;
    }
    for (uint64_t axis = 0; axis < MAX_RANK; ++axis) {
        if (axis >= tilingData_->rank) {
            break;
        }
        if (axis != tilingData_->dim && tilingData_->indexShape[axis] != tilingData_->varShape[axis]) {
            return false;
        }
    }
    return tilingData_->varStride[tilingData_->dim] == tilingData_->indexStride[tilingData_->dim] &&
           tilingData_->indexShape[tilingData_->dim] != 0;
}

template <typename T, typename INDEX_T>
__aicore__ inline bool ScatterAdd<T, INDEX_T>::IsInnerSliceFastPath(bool linearOffsetFastPath)
{
    if (!linearOffsetFastPath || tilingData_->dim >= tilingData_->rank) {
        return false;
    }
    const uint64_t innerSize = tilingData_->indexStride[tilingData_->dim];
    return innerSize >= elemsPerBlock_ && innerSize <= tileElems_ && innerSize != 0;
}

template <typename T, typename INDEX_T>
__aicore__ inline bool ScatterAdd<T, INDEX_T>::IsLastDimCacheFastPath(bool linearOffsetFastPath)
{
    if (!linearOffsetFastPath || tilingData_->dim >= tilingData_->rank) {
        return false;
    }
    if (tilingData_->indexStride[tilingData_->dim] != 1 || tilingData_->varStride[tilingData_->dim] != 1) {
        return false;
    }
    return tilingData_->varShape[tilingData_->dim] != 0 && tilingData_->indexShape[tilingData_->dim] != 0;
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::CopyInSrcTile(LocalTensor<T> dst, uint64_t start, uint64_t count)
{
    CopyInData(dst, updatesGm_[start], count);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::GetOffsetsWithIndex(uint64_t linearIdx, int64_t indexValue,
                                                                   uint64_t& varOffset, uint64_t& srcOffset)
{
    uint64_t tmp = linearIdx;
    varOffset = 0;
    srcOffset = 0;
    for (uint64_t axis = 0; axis < MAX_RANK; ++axis) {
        if (axis >= tilingData_->rank) {
            break;
        }
        uint64_t coord = 0;
        if (tilingData_->indexStride[axis] != 0) {
            coord = tmp / tilingData_->indexStride[axis];
            tmp -= coord * tilingData_->indexStride[axis];
        }
        if (axis == tilingData_->dim) {
            if (indexValue < 0) {
                indexValue += static_cast<int64_t>(tilingData_->varShape[axis]);
            }
            varOffset += static_cast<uint64_t>(indexValue) * tilingData_->varStride[axis];
        } else {
            varOffset += coord * tilingData_->varStride[axis];
        }
        srcOffset += coord * tilingData_->srcStride[axis];
    }
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::GetLinearFastOffsets(uint64_t linearIdx, int64_t indexValue,
                                                                    uint64_t& varOffset)
{
    const uint64_t dim = tilingData_->dim;
    const uint64_t innerSize = tilingData_->indexStride[dim];
    const uint64_t indexDimSize = tilingData_->indexShape[dim];
    const uint64_t dimLinear = linearIdx / innerSize;
    const uint64_t coordDim = dimLinear % indexDimSize;
    (void)coordDim;
    if (indexValue < 0) {
        indexValue += static_cast<int64_t>(tilingData_->varShape[dim]);
    }
    const uint64_t outer = dimLinear / indexDimSize;
    const uint64_t innerOffset = linearIdx - dimLinear * innerSize;
    varOffset = outer * tilingData_->varShape[dim] * innerSize +
                static_cast<uint64_t>(indexValue) * innerSize + innerOffset;
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::AtomicAddOne(uint64_t dstOffset, LocalTensor<T> valueLocal)
{
    const uint64_t blockBase = dstOffset / elemsPerBlock_ * elemsPerBlock_;
    const uint64_t blockLane = dstOffset - blockBase;
    LocalTensor<T> atomicLocal = varBuf_.Get<T>();
    Duplicate(atomicLocal, static_cast<T>(0), elemsPerBlock_);
    PipeVToMte3();
    atomicLocal.SetValue(blockLane, valueLocal.GetValue(0));
    CopyOutData(varGm_[blockBase], atomicLocal, elemsPerBlock_);
    PipeMte3ToS();
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::GetOffsets(uint64_t linearIdx, uint64_t& varOffset,
                                                          uint64_t& srcOffset)
{
    int64_t indexValue = static_cast<int64_t>(indicesGm_.GetValue(linearIdx));
    GetOffsetsWithIndex(linearIdx, indexValue, varOffset, srcOffset);
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::ProcessGenericInnerSliceFastPath()
{
    const uint64_t innerSize = tilingData_->indexStride[tilingData_->dim];
    const uint64_t sliceGroups = tilingData_->indicesNum / innerSize;
    uint64_t groupsPerCore = CeilDiv(sliceGroups, static_cast<uint64_t>(coreNum_));
    uint64_t groupStart = static_cast<uint64_t>(coreId_) * groupsPerCore;
    uint64_t groupEnd = groupStart + groupsPerCore;
    if (groupEnd > sliceGroups) {
        groupEnd = sliceGroups;
    }
    if (groupStart >= groupEnd) {
        return;
    }

    LocalTensor<INDEX_T> indicesLocal = indicesBuf_.Get<INDEX_T>();
    LocalTensor<T> srcLocal = updateBuf_.Get<T>();

    SetAtomicAdd<T>();
    bool needMte3ToMte2 = false;
    for (uint64_t groupIdx = groupStart; groupIdx < groupEnd; ++groupIdx) {
        const uint64_t linearBase = groupIdx * innerSize;
        if (needMte3ToMte2) {
            PipeMte3ToMte2();
        }
        CopyInIndicesTo(indicesLocal, linearBase, innerSize);
        CopyInSrcTile(srcLocal, linearBase, innerSize);
        PipeMte2ToS();
        PipeMte2ToMte3();

        const int64_t firstIndexValue = GetIndexValueFrom(indicesLocal, 0);
        bool sameIndex = true;
        for (uint64_t innerIdx = 1; innerIdx < innerSize; ++innerIdx) {
            if (GetIndexValueFrom(indicesLocal, innerIdx) != firstIndexValue) {
                sameIndex = false;
                break;
            }
        }

        if (sameIndex) {
            uint64_t varOffset = 0;
            GetLinearFastOffsets(linearBase, firstIndexValue, varOffset);
            CopyOutData(varGm_[varOffset], srcLocal, innerSize);
            PipeMte3ToS();
        } else {
            for (uint64_t innerIdx = 0; innerIdx < innerSize; ++innerIdx) {
                const uint64_t linearIdx = linearBase + innerIdx;
                const int64_t indexValue = GetIndexValueFrom(indicesLocal, innerIdx);
                uint64_t varOffset = 0;
                GetLinearFastOffsets(linearIdx, indexValue, varOffset);
                AtomicAddOne(varOffset, srcLocal[innerIdx]);
            }
        }
        needMte3ToMte2 = true;
    }
    SetAtomicNone();
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::ProcessGeneric()
{
    if (tilingData_->varNum == 0 || tilingData_->indicesNum == 0) {
        return;
    }

    uint64_t indicesPerCore = CeilDiv(tilingData_->indicesNum, static_cast<uint64_t>(coreNum_));
    uint64_t idxStart = static_cast<uint64_t>(coreId_) * indicesPerCore;
    uint64_t idxEnd = idxStart + indicesPerCore;
    if (idxEnd > tilingData_->indicesNum) {
        idxEnd = tilingData_->indicesNum;
    }
    if (idxStart >= idxEnd) {
        return;
    }

    const bool srcSameAsIndexShape = IsSrcSameAsIndexShape();
    const bool linearOffsetFastPath = IsLinearOffsetFastPath(srcSameAsIndexShape);
    if (IsInnerSliceFastPath(linearOffsetFastPath)) {
        ProcessGenericInnerSliceFastPath();
        return;
    }
    LocalTensor<INDEX_T> indicesLocal = indicesBuf_.Get<INDEX_T>();
    LocalTensor<T> srcLocal = updateBuf_.Get<T>();

    SetAtomicAdd<T>();
    bool needMte3ToMte2 = false;
    for (uint64_t idxBase = idxStart; idxBase < idxEnd; idxBase += tileElems_) {
        uint64_t curCount = tileElems_;
        if (idxBase + curCount > idxEnd) {
            curCount = idxEnd - idxBase;
        }
        if (needMte3ToMte2) {
            PipeMte3ToMte2();
        }
        CopyInIndicesTo(indicesLocal, idxBase, curCount);
        if (srcSameAsIndexShape) {
            CopyInSrcTile(srcLocal, idxBase, curCount);
        }
        PipeMte2ToS();
        if (srcSameAsIndexShape) {
            PipeMte2ToMte3();
        }

        for (uint64_t localIdx = 0; localIdx < curCount; ++localIdx) {
            const uint64_t linearIdx = idxBase + localIdx;
            const int64_t indexValue = GetIndexValueFrom(indicesLocal, localIdx);
            uint64_t varOffset = 0;
            uint64_t srcOffset = 0;
            if (linearOffsetFastPath) {
                GetLinearFastOffsets(linearIdx, indexValue, varOffset);
            } else {
                GetOffsetsWithIndex(linearIdx, indexValue, varOffset, srcOffset);
            }
            if (srcSameAsIndexShape) {
                AtomicAddOne(varOffset, srcLocal[localIdx]);
            } else {
                if (needMte3ToMte2) {
                    PipeMte3ToMte2();
                }
                CopyInData(srcLocal, updatesGm_[srcOffset], 1);
                PipeMte2ToMte3();
                AtomicAddOne(varOffset, srcLocal);
            }
            needMte3ToMte2 = true;
        }
    }
    SetAtomicNone();
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::ProcessLastDimCache()
{
    if (tilingData_->varNum == 0 || tilingData_->indicesNum == 0 || tilingData_->dim >= tilingData_->rank) {
        return;
    }

    const uint64_t varDimSize = tilingData_->varShape[tilingData_->dim];
    const uint64_t indexDimSize = tilingData_->indexShape[tilingData_->dim];
    if (varDimSize == 0 || indexDimSize == 0 || cacheElemsAligned_ < varDimSize) {
        return;
    }

    const uint64_t groupCount = tilingData_->indicesNum / indexDimSize;
    uint64_t groupsPerCore = CeilDiv(groupCount, static_cast<uint64_t>(coreNum_));
    uint64_t groupStart = static_cast<uint64_t>(coreId_) * groupsPerCore;
    uint64_t groupEnd = groupStart + groupsPerCore;
    if (groupEnd > groupCount) {
        groupEnd = groupCount;
    }
    if (groupStart >= groupEnd) {
        return;
    }

    LocalTensor<T> rowCache = varBuf_.Get<T>();
    LocalTensor<T> srcLocal = updateBuf_.Get<T>();
    LocalTensor<INDEX_T> indicesLocal = indicesBuf_.Get<INDEX_T>();

    bool needMte3ToMte2 = false;
    bool atomicEnabled = false;
    for (uint64_t group = groupStart; group < groupEnd; ++group) {
        if (needMte3ToMte2) {
            PipeMte3ToMte2();
            needMte3ToMte2 = false;
        }
        const uint64_t varBase = group * varDimSize;
        const uint64_t firstBlockBase = varBase / elemsPerBlock_ * elemsPerBlock_;
        const uint64_t cacheLead = varBase - firstBlockBase;
        const bool fullRowAligned = cacheLead == 0 && varDimSize % elemsPerBlock_ == 0;

        if (fullRowAligned) {
            if (atomicEnabled) {
                SetAtomicNone();
                atomicEnabled = false;
            }
            CopyInData(rowCache, varGm_[varBase], varDimSize);
            PipeMte2ToS();
        } else {
            for (uint64_t cacheIdx = 0; cacheIdx < cacheElemsAligned_; ++cacheIdx) {
                rowCache.SetValue(cacheIdx, static_cast<T>(0));
            }
        }

        const uint64_t indexBase = group * indexDimSize;
        for (uint64_t dimBase = 0; dimBase < indexDimSize; dimBase += tileElems_) {
            uint64_t curCount = tileElems_;
            if (dimBase + curCount > indexDimSize) {
                curCount = indexDimSize - dimBase;
            }
            if (needMte3ToMte2) {
                PipeMte3ToMte2();
                needMte3ToMte2 = false;
            }
            CopyInIndicesTo(indicesLocal, indexBase + dimBase, curCount);
            CopyInSrcTile(srcLocal, indexBase + dimBase, curCount);
            PipeMte2ToS();

            for (uint64_t localIdx = 0; localIdx < curCount; ++localIdx) {
                int64_t indexValue = GetIndexValueFrom(indicesLocal, localIdx);
                if (indexValue < 0) {
                    indexValue += static_cast<int64_t>(varDimSize);
                }
                const uint64_t cacheOffset = cacheLead + static_cast<uint64_t>(indexValue);
                const T oldValue = rowCache.GetValue(cacheOffset);
                rowCache.SetValue(cacheOffset, oldValue + srcLocal.GetValue(localIdx));
            }
        }
        const uint64_t varEnd = varBase + varDimSize;
        const uint64_t copyElems = AlignUp(cacheLead + varDimSize, elemsPerBlock_);
        (void)varEnd;
        if (!fullRowAligned && !atomicEnabled) {
            SetAtomicAdd<T>();
            atomicEnabled = true;
        }
        PipeSToMte3();
        CopyOutData(varGm_[firstBlockBase], rowCache, copyElems);
        needMte3ToMte2 = true;
    }
    if (atomicEnabled) {
        SetAtomicNone();
    }
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::ProcessLastDimBlockAtomic()
{
    if constexpr (!IsSameType<T, half>::value) {
        return;
    } else {
        if (tilingData_->varNum == 0 || tilingData_->indicesNum == 0 || tilingData_->dim >= tilingData_->rank) {
            return;
        }

        const uint64_t varDimSize = tilingData_->varShape[tilingData_->dim];
        const uint64_t indexDimSize = tilingData_->indexShape[tilingData_->dim];
        if (varDimSize == 0 || indexDimSize == 0 || cacheElemsAligned_ < varDimSize) {
            return;
        }

        const uint64_t groupCount = tilingData_->indicesNum / indexDimSize;
        uint64_t groupsPerCore = CeilDiv(groupCount, static_cast<uint64_t>(coreNum_));
        uint64_t groupStart = static_cast<uint64_t>(coreId_) * groupsPerCore;
        uint64_t groupEnd = groupStart + groupsPerCore;
        if (groupEnd > groupCount) {
            groupEnd = groupCount;
        }
        if (groupStart >= groupEnd) {
            return;
        }

        LocalTensor<T> blockCache = varBuf_.Get<T>();
        LocalTensor<T> srcLocal = updateBuf_.Get<T>();
        LocalTensor<INDEX_T> indicesLocal = indicesBuf_.Get<INDEX_T>();
        uint64_t blockMasks[MAX_LAST_DIM_BLOCK_ATOMIC_BLOCKS];

        SetAtomicAdd<T>();
        for (uint64_t group = groupStart; group < groupEnd; ++group) {
            const uint64_t varBase = group * varDimSize;
            const uint64_t firstBlockBase = varBase / elemsPerBlock_ * elemsPerBlock_;
            const uint64_t cacheLead = varBase - firstBlockBase;
            const uint64_t blockCount = AlignUp(cacheLead + varDimSize, elemsPerBlock_) / elemsPerBlock_;
            if (blockCount > MAX_LAST_DIM_BLOCK_ATOMIC_BLOCKS) {
                SetAtomicNone();
                return;
            }
            for (uint64_t blockIdx = 0; blockIdx < blockCount; ++blockIdx) {
                blockMasks[blockIdx] = 0;
            }

            Duplicate(blockCache, static_cast<T>(0), blockCount * elemsPerBlock_);
            PipeVToMte3();

            const uint64_t indexBase = group * indexDimSize;
            for (uint64_t dimBase = 0; dimBase < indexDimSize; dimBase += tileElems_) {
                uint64_t curCount = tileElems_;
                if (dimBase + curCount > indexDimSize) {
                    curCount = indexDimSize - dimBase;
                }
                CopyInIndicesTo(indicesLocal, indexBase + dimBase, curCount);
                CopyInSrcTile(srcLocal, indexBase + dimBase, curCount);
                PipeMte2ToS();

                for (uint64_t localIdx = 0; localIdx < curCount; ++localIdx) {
                    int64_t indexValue = GetIndexValueFrom(indicesLocal, localIdx);
                    if (indexValue < 0) {
                        indexValue += static_cast<int64_t>(varDimSize);
                    }
                    const uint64_t cacheOffset = cacheLead + static_cast<uint64_t>(indexValue);
                    const uint64_t blockIdx = cacheOffset / elemsPerBlock_;
                    const uint64_t blockLane = cacheOffset - blockIdx * elemsPerBlock_;
                    const uint64_t laneMask = 1ULL << blockLane;
                    const uint64_t blockOffset = blockIdx * elemsPerBlock_;

                    if ((blockMasks[blockIdx] & laneMask) != 0) {
                        PipeSToMte3();
                        CopyOutData(varGm_[firstBlockBase + blockOffset], blockCache[blockOffset], elemsPerBlock_);
                        PipeMte3ToS();
                        Duplicate(blockCache[blockOffset], static_cast<T>(0), elemsPerBlock_);
                        PipeVToMte3();
                        blockMasks[blockIdx] = 0;
                    }

                    blockCache.SetValue(blockOffset + blockLane, srcLocal.GetValue(localIdx));
                    blockMasks[blockIdx] |= laneMask;
                }
            }

            for (uint64_t blockIdx = 0; blockIdx < blockCount; ++blockIdx) {
                if (blockMasks[blockIdx] == 0) {
                    continue;
                }
                const uint64_t blockOffset = blockIdx * elemsPerBlock_;
                PipeSToMte3();
                CopyOutData(varGm_[firstBlockBase + blockOffset], blockCache[blockOffset], elemsPerBlock_);
                PipeMte3ToS();
            }
        }
        SetAtomicNone();
    }
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::Process()
{
    if (mode_ == MODE_LAST_DIM_BLOCK_ATOMIC) {
        ProcessLastDimBlockAtomic();
        return;
    }
    if (mode_ == MODE_LAST_DIM_CACHE) {
        ProcessLastDimCache();
        return;
    }
    if (mode_ == MODE_GENERIC) {
        ProcessGeneric();
        return;
    }
    if (varNum_ == 0 || varRows_ == 0 || sliceSize_ == 0) {
        return;
    }
    if (mode_ == MODE_ATOMIC_BATCH) {
        ProcessAtomicBatchByIndices();
    }
}

}  // namespace NsScatterAdd

#endif  // __SCATTER_ADD_H__
