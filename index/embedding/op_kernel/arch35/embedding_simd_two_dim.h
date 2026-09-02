/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file embedding_simd_two_dim.h
 * \brief SIMD two-dim kernel template for Embedding operator (contiguous).
 *        Scenario: x is 2D [gatherDimSize, innerSize], indices is 1D [gatherSize],
 *        y is 2D [gatherSize, innerSize]. Equivalent to gather(axis=0).
 */
#ifndef EMBEDDING_SIMD_TWO_DIM_H
#define EMBEDDING_SIMD_TWO_DIM_H

#include "embedding_simd_base.h"

namespace Embedding {

template <typename INDICES_T>
class EmbeddingSimdTwoDim : public EmbeddingSimdBase<INDICES_T> {
public:
    __aicore__ inline EmbeddingSimdTwoDim(TPipe* pipe) { this->pipe_ = pipe; };
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR y, const EmbeddingTilingDataSimdTwoDim* tilingData);
    __aicore__ inline INDICES_T GetIndex(int64_t idx, int64_t endIdx);
    __aicore__ inline void NoSplitColProcess(int64_t colsAlign);
    __aicore__ inline void SplitColProcess(int64_t colsAlign);
    __aicore__ inline void Process();

private:
    struct RowCache {
        int64_t idx[3];
        int32_t offset[3];
    };

    __aicore__ inline void InitRowCache(RowCache& cache);
    __aicore__ inline void CacheShift(RowCache& cache, int64_t xIndex, int32_t backOffset);
    __aicore__ inline int32_t FindCacheOffset(const RowCache& cache, int64_t xIndex) const;
    __aicore__ inline void CopyRowFromCache(LocalTensor<int8_t>& xLocal, int64_t rowOffset, int32_t backStep);
    __aicore__ inline void CopyRowFromGm(LocalTensor<int8_t>& xLocal, int64_t rowOffset, int64_t xIndex,
                                         int64_t offset);
    __aicore__ inline void FillRowZero(LocalTensor<int8_t>& xLocal, int64_t rowOffset);
    __aicore__ inline void ProcessRowBlock(LocalTensor<int8_t>& xLocal, int64_t colsAlign, int64_t rows,
                                           int64_t rowBase, int64_t indiceEndIdx);
    __aicore__ inline void ProcessSplitRow(LocalTensor<int8_t>& xLocal, int64_t cols, int64_t j, INDICES_T index,
                                           int64_t xIndex);

    const EmbeddingTilingDataSimdTwoDim* tilingData_ = nullptr;
};

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR y,
                                                            const EmbeddingTilingDataSimdTwoDim* tilingData)
{
    tilingData_ = tilingData;
    this->InitBaseBuffer(this->pipe_, tilingData_->maxElement, tilingData_->dtypeSize, tilingData_->indiceFactor, x,
                         indices, y);
    this->indicesOffsetBase_ = 0;
}

template <typename INDICES_T>
__aicore__ inline INDICES_T EmbeddingSimdTwoDim<INDICES_T>::GetIndex(int64_t idx, int64_t endIdx)
{
    if (idx >= this->indicesOffsetBase_ + this->curIndexSize_) {
        int64_t copyLen = (endIdx - idx) > tilingData_->indiceFactor ? tilingData_->indiceFactor : endIdx - idx;
        this->indicesOffsetBase_ = idx;
        this->curIndexSize_ = copyLen;
        LocalTensor<INDICES_T> tmpLocal = this->indexBuf_.template Get<INDICES_T>();
        this->CopyInContiguous(tmpLocal, this->indicesGm_, this->indicesOffsetBase_, 1, copyLen);

        event_t eventIdMTE2toS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
    }
    LocalTensor<INDICES_T> indexLocal = this->indexBuf_.template Get<INDICES_T>();
    return indexLocal.GetValue(idx - this->indicesOffsetBase_);
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::InitRowCache(RowCache& cache)
{
    cache.idx[0] = -1;
    cache.idx[1] = -1;
    cache.idx[2] = -1;
    cache.offset[0] = 0;
    cache.offset[1] = 0;
    cache.offset[2] = 0;
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::CacheShift(RowCache& cache, int64_t xIndex, int32_t backOffset)
{
    cache.idx[2] = cache.idx[1];
    cache.idx[1] = cache.idx[0];
    cache.idx[0] = xIndex;
    cache.offset[2] = cache.offset[1];
    cache.offset[1] = cache.offset[0];
    cache.offset[0] = backOffset;
}

template <typename INDICES_T>
__aicore__ inline int32_t EmbeddingSimdTwoDim<INDICES_T>::FindCacheOffset(const RowCache& cache, int64_t xIndex) const
{
    if (xIndex == cache.idx[0]) {
        return cache.offset[0];
    }
    if (xIndex == cache.idx[1]) {
        return cache.offset[1];
    }
    return cache.offset[2];
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::CopyRowFromCache(LocalTensor<int8_t>& xLocal, int64_t rowOffset,
                                                                        int32_t backStep)
{
    event_t eventIdMTE2toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMTE2toV);
    WaitFlag<HardEvent::MTE2_V>(eventIdMTE2toV);
    Copy(xLocal[rowOffset], xLocal[backStep], tilingData_->innerSize * tilingData_->dtypeSize);
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::CopyRowFromGm(LocalTensor<int8_t>& xLocal, int64_t rowOffset,
                                                                     int64_t xIndex, int64_t offset)
{
    this->CopyInContiguous(xLocal[rowOffset], this->xGm_, offset, 1, tilingData_->innerSize * tilingData_->dtypeSize);
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::FillRowZero(LocalTensor<int8_t>& xLocal, int64_t rowOffset)
{
    Duplicate<int8_t>(xLocal[rowOffset], 0, tilingData_->innerSize * tilingData_->dtypeSize);
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::ProcessRowBlock(LocalTensor<int8_t>& xLocal, int64_t colsAlign,
                                                                       int64_t rows, int64_t rowBase,
                                                                       int64_t indiceEndIdx)
{
    RowCache cache;
    InitRowCache(cache);
    for (int64_t j = 0; j < rows; j++) {
        int64_t yIdx = rowBase + j;

        INDICES_T index = GetIndex(yIdx, indiceEndIdx);
        int64_t xIndex = static_cast<int64_t>(index) * tilingData_->innerSize;
        int64_t offset = xIndex * tilingData_->dtypeSize;
        if (unlikely(index >= 0 && index < tilingData_->gatherDimSize)) {
            if (unlikely(xIndex == cache.idx[0] || xIndex == cache.idx[1] || xIndex == cache.idx[2])) {
                CopyRowFromCache(xLocal, j * colsAlign, FindCacheOffset(cache, xIndex));
            } else {
                CopyRowFromGm(xLocal, j * colsAlign, xIndex, offset);
                CacheShift(cache, xIndex, static_cast<int32_t>(j * colsAlign));
            }
        } else {
            FillRowZero(xLocal, j * colsAlign);
        }
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::NoSplitColProcess(int64_t colsAlign)
{
    int64_t yStart = 0;
    int64_t yEnd = 0;
    this->GetYStartYEnd(yStart, yEnd, tilingData_->blockFactor, tilingData_->tailBlockFactor);
    int64_t currentCoreElements = yEnd - yStart;
    int64_t onceMaxRows = this->CalcOnceMaxRows(colsAlign, tilingData_->maxElement, tilingData_->dtypeSize);
    int64_t loopNum = this->CalcLoopNum(currentCoreElements, onceMaxRows);

    for (int64_t i = 0; i < loopNum; i++) {
        int64_t rows = this->CalcLoopRows(i, loopNum, currentCoreElements, onceMaxRows);
        LocalTensor<int8_t> xLocal = this->inQueue_.template AllocTensor<int8_t>();
        this->SyncMte3ToV();
        ProcessRowBlock(xLocal, colsAlign, rows, yStart + i * onceMaxRows, yEnd);
        this->inQueue_.template EnQue<int8_t>(xLocal);
        int64_t yOffset = (yStart + i * onceMaxRows) * tilingData_->innerSize * tilingData_->dtypeSize;
        this->CopyOut(yOffset, static_cast<uint32_t>(rows),
                      static_cast<uint32_t>(tilingData_->innerSize * tilingData_->dtypeSize));
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::ProcessSplitRow(LocalTensor<int8_t>& xLocal, int64_t cols,
                                                                       int64_t j, INDICES_T index, int64_t xIndex)
{
    int64_t offset = (xIndex + j * tilingData_->maxElement) * tilingData_->dtypeSize;
    if (likely(index >= 0 && index < tilingData_->gatherDimSize)) {
        this->CopyInContiguous(xLocal[0], this->xGm_, offset, 1, cols * tilingData_->dtypeSize);
    } else {
        this->SyncMte3ToV();
        Duplicate<int8_t>(xLocal[0], 0, cols * tilingData_->dtypeSize);
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::SplitColProcess(int64_t colsAlign)
{
    int64_t yStart = 0;
    int64_t yEnd = 0;
    this->GetYStartYEnd(yStart, yEnd, tilingData_->blockFactor, tilingData_->tailBlockFactor);
    int64_t indiceEndIdx = yEnd;
    int64_t loopSize = this->CalcLoopNum(tilingData_->innerSize, tilingData_->maxElement);
    for (int64_t i = yStart; i < yEnd; i++) {
        INDICES_T index = GetIndex(i, indiceEndIdx);
        int64_t xIndex = static_cast<int64_t>(index) * tilingData_->innerSize;
        int64_t yIndex = i * tilingData_->innerSize;
        for (int64_t j = 0; j < loopSize; j++) {
            int64_t cols = (j == loopSize - 1) ? (tilingData_->innerSize - j * tilingData_->maxElement) :
                                                 tilingData_->maxElement;
            LocalTensor<int8_t> xLocal = this->inQueue_.template AllocTensor<int8_t>();
            ProcessSplitRow(xLocal, cols, j, index, xIndex);
            this->inQueue_.template EnQue<int8_t>(xLocal);
            int64_t yOffset = (yIndex + j * tilingData_->maxElement) * tilingData_->dtypeSize;
            this->CopyOut(yOffset, 1, static_cast<uint32_t>(cols * tilingData_->dtypeSize));
        }
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdTwoDim<INDICES_T>::Process()
{
    if (static_cast<int32_t>(GetBlockIdx()) >= tilingData_->needCoreNum) {
        return;
    }
    if (tilingData_->gatherSize == 0 || tilingData_->innerSize == 0) {
        return;
    }
    int64_t colsAlign = this->GetColsAlign(tilingData_->innerSize, tilingData_->dtypeSize);

    if (colsAlign <= tilingData_->maxElement * tilingData_->dtypeSize) {
        NoSplitColProcess(colsAlign);
    } else {
        SplitColProcess(colsAlign);
    }
}
} // namespace Embedding
#endif // EMBEDDING_SIMD_TWO_DIM_H
