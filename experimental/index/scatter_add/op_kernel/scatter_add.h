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
 * \brief ScatterAdd kernel for Atlas A2, aligned with legacy TBE ScatterAdd semantics.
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
constexpr uint32_t MODE_ROW_PARTITION = 0;
constexpr uint32_t MODE_ATOMIC_BATCH = 1;
constexpr uint32_t MODE_ROW_CACHE = 2;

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
    __aicore__ inline void CopyInIndices(uint64_t start, uint64_t count);
    __aicore__ inline void CopyInIndicesTo(LocalTensor<INDEX_T> dst, uint64_t start, uint64_t count);
    __aicore__ inline int64_t GetIndexValue(uint64_t localOffset);
    __aicore__ inline int64_t GetIndexValueFrom(LocalTensor<INDEX_T> indicesLocal, uint64_t localOffset);
    __aicore__ inline void CopyInData(LocalTensor<T> dst, GlobalTensor<T> src, uint64_t count);
    __aicore__ inline void CopyOutData(GlobalTensor<T> dst, LocalTensor<T> src, uint64_t count);
    __aicore__ inline void CopyInUpdateBatch(LocalTensor<T> dst, uint64_t updateStart, uint64_t rowCount,
                                             uint64_t rowStrideElems);
    __aicore__ inline void AddUpdateSlice(uint64_t row, uint64_t updateIdx);
    __aicore__ inline void AtomicAddUpdateSlice(uint64_t row, uint64_t updateIdx);
    __aicore__ inline void AtomicAddUpdateSliceFromLocal(uint64_t row, LocalTensor<T> updateLocal, uint64_t localOffset);
    __aicore__ inline void ProcessRowPartition();
    __aicore__ inline void ProcessAtomicByIndices();
    __aicore__ inline void ProcessAtomicBatchByIndices();
    __aicore__ inline void ProcessAtomicBatchDoubleBuffer(uint64_t idxStart, uint64_t idxEnd, uint64_t batchRows,
                                                          uint64_t rowStrideElems);
    __aicore__ inline void ProcessRowCache();

private:
    GlobalTensor<T> varGm_;
    GlobalTensor<INDEX_T> indicesGm_;
    GlobalTensor<T> updatesGm_;

    TPipe pipe_;
    TBuf<TPosition::VECCALC> varBuf_;
    TBuf<TPosition::VECCALC> updateBuf_;
    TBuf<TPosition::VECCALC> indicesBuf_;

    uint64_t varRows_{0};
    uint64_t sliceSize_{0};
    uint64_t indicesNum_{0};
    uint64_t varNum_{0};
    uint64_t tileElems_{0};
    uint64_t tileElemsAligned_{0};
    uint64_t cacheElems_{0};
    uint64_t cacheElemsAligned_{0};
    uint64_t elemsPerBlock_{0};
    uint32_t coreId_{0};
    uint32_t coreNum_{1};
    uint32_t mode_{MODE_ROW_PARTITION};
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
    varGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(var));
    indicesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ INDEX_T*>(indices));
    updatesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(updates));
    (void)out;

    varRows_ = tilingData->varRows;
    sliceSize_ = tilingData->sliceSize;
    indicesNum_ = tilingData->indicesNum;
    varNum_ = tilingData->varNum;
    tileElems_ = tilingData->tileElems;
    cacheElems_ = tilingData->cacheElems;
    elemsPerBlock_ = BLOCK_BYTES / sizeof(T);
    if (elemsPerBlock_ == 0) {
        elemsPerBlock_ = 1;
    }
    if (tileElems_ == 0) {
        tileElems_ = elemsPerBlock_;
    }
    tileElemsAligned_ = AlignUp(tileElems_, elemsPerBlock_);
    cacheElemsAligned_ = AlignUp(cacheElems_ == 0 ? tileElems_ : cacheElems_, elemsPerBlock_);

    coreId_ = GetBlockIdx();
    coreNum_ = static_cast<uint32_t>(tilingData->usedCoreNum);
    if (coreNum_ == 0) {
        coreNum_ = 1;
    }
    mode_ = tilingData->mode;
    bufferNum_ = tilingData->bufferNum == 0 ? 1 : tilingData->bufferNum;
    if (bufferNum_ > 2) {
        bufferNum_ = 2;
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
__aicore__ inline void ScatterAdd<T, INDEX_T>::AddUpdateSlice(uint64_t row, uint64_t updateIdx)
{
    LocalTensor<T> varLocal = varBuf_.Get<T>();
    LocalTensor<T> updateLocal = updateBuf_.Get<T>();
    uint64_t rowOffset = row * sliceSize_;
    uint64_t updateOffset = updateIdx * sliceSize_;

    for (uint64_t col = 0; col < sliceSize_; col += tileElems_) {
        uint64_t curElems = tileElems_;
        if (col + curElems > sliceSize_) {
            curElems = sliceSize_ - col;
        }
        CopyInData(varLocal, varGm_[rowOffset + col], curElems);
        CopyInData(updateLocal, updatesGm_[updateOffset + col], curElems);
        PipeMte2ToV();
        Add(varLocal, varLocal, updateLocal, static_cast<uint32_t>(curElems));
        PipeVToMte3();
        CopyOutData(varGm_[rowOffset + col], varLocal, curElems);
        PipeMte3ToS();
    }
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
__aicore__ inline void ScatterAdd<T, INDEX_T>::ProcessRowPartition()
{
    uint64_t rowsPerCore = CeilDiv(varRows_, static_cast<uint64_t>(coreNum_));
    uint64_t rowStart = static_cast<uint64_t>(coreId_) * rowsPerCore;
    uint64_t rowEnd = rowStart + rowsPerCore;
    if (rowEnd > varRows_) {
        rowEnd = varRows_;
    }

    for (uint64_t idxBase = 0; idxBase < indicesNum_; idxBase += INDEX_TILE_NUM) {
        uint64_t curIndices = INDEX_TILE_NUM;
        if (idxBase + curIndices > indicesNum_) {
            curIndices = indicesNum_ - idxBase;
        }
        CopyInIndices(idxBase, curIndices);

        for (uint64_t localIdx = 0; localIdx < curIndices; ++localIdx) {
            int64_t indexValue = GetIndexValue(localIdx);
            if (indexValue >= static_cast<int64_t>(rowStart) && indexValue < static_cast<int64_t>(rowEnd)) {
                AddUpdateSlice(static_cast<uint64_t>(indexValue), idxBase + localIdx);
            }
        }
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
__aicore__ inline void ScatterAdd<T, INDEX_T>::ProcessRowCache()
{
    uint64_t rowsPerCore = CeilDiv(varRows_, static_cast<uint64_t>(coreNum_));
    uint64_t rowStart = static_cast<uint64_t>(coreId_) * rowsPerCore;
    uint64_t rowEnd = rowStart + rowsPerCore;
    if (rowEnd > varRows_) {
        rowEnd = varRows_;
    }
    if (rowStart >= rowEnd) {
        return;
    }

    LocalTensor<T> varLocal = varBuf_.Get<T>();
    LocalTensor<T> updateLocal = updateBuf_.Get<T>();
    uint64_t cacheElems = (rowEnd - rowStart) * sliceSize_;
    uint64_t cacheGmOffset = rowStart * sliceSize_;
    CopyInData(varLocal, varGm_[cacheGmOffset], cacheElems);
    PipeMte2ToV();

    for (uint64_t idxBase = 0; idxBase < indicesNum_; idxBase += INDEX_TILE_NUM) {
        uint64_t curIndices = INDEX_TILE_NUM;
        if (idxBase + curIndices > indicesNum_) {
            curIndices = indicesNum_ - idxBase;
        }
        CopyInIndices(idxBase, curIndices);

        for (uint64_t localIdx = 0; localIdx < curIndices; ++localIdx) {
            int64_t indexValue = GetIndexValue(localIdx);
            if (indexValue >= static_cast<int64_t>(rowStart) && indexValue < static_cast<int64_t>(rowEnd)) {
                uint64_t cacheOffset = (static_cast<uint64_t>(indexValue) - rowStart) * sliceSize_;
                uint64_t updateOffset = (idxBase + localIdx) * sliceSize_;
                for (uint64_t col = 0; col < sliceSize_; col += tileElems_) {
                    uint64_t curElems = tileElems_;
                    if (col + curElems > sliceSize_) {
                        curElems = sliceSize_ - col;
                    }
                    CopyInData(updateLocal, updatesGm_[updateOffset + col], curElems);
                    PipeMte2ToV();
                    Add(varLocal[cacheOffset + col], varLocal[cacheOffset + col], updateLocal,
                        static_cast<uint32_t>(curElems));
                    PipeVToMte2();
                }
            }
        }
    }

    PipeVToMte3();
    CopyOutData(varGm_[cacheGmOffset], varLocal, cacheElems);
    PipeMte3ToS();
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::Process()
{
    if (varNum_ == 0 || varRows_ == 0 || sliceSize_ == 0) {
        return;
    }

    if (mode_ == MODE_ROW_CACHE) {
        ProcessRowCache();
        return;
    }
    if (mode_ == MODE_ATOMIC_BATCH) {
        ProcessAtomicBatchByIndices();
        return;
    }
    ProcessRowPartition();
}

}  // namespace NsScatterAdd

#endif  // __SCATTER_ADD_H__
