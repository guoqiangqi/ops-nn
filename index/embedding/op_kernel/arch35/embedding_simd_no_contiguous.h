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
 * \file embedding_simd_no_contiguous.h
 * \brief SIMD kernel template for Embedding operator with non-contiguous x/indices.
 *        Scenario: x and indices are both 2D with arbitrary strides.
 *        y = indices.shape + [innerSize], y is contiguous.
 */
#ifndef EMBEDDING_SIMD_NO_CONTIGUOUS_H
#define EMBEDDING_SIMD_NO_CONTIGUOUS_H

#include "embedding_simd_base.h"

namespace Embedding {

template <typename INDICES_T>
class EmbeddingSimdNoContiguous : public EmbeddingSimdBase<INDICES_T> {
public:
    __aicore__ inline EmbeddingSimdNoContiguous(TPipe* pipe) { this->pipe_ = pipe; };
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR y,
                                const EmbeddingNoContiguousSimdTilingData* tilingData);
    __aicore__ inline INDICES_T GetIndex(int64_t gatherIdx, int64_t endIdx);
    __aicore__ inline void NoSplitColProcess(int64_t colsAlign);
    __aicore__ inline void SplitColProcess(int64_t colsAlign);
    __aicore__ inline void Process();

private:
    __aicore__ inline bool IsIndicesLinear() const;
    __aicore__ inline bool IsIndicesRowContiguous() const;
    __aicore__ inline void LoadIndicesLinear(LocalTensor<INDICES_T>& tmpLocal, int64_t copyLen);
    __aicore__ inline void LoadIndicesByRow(LocalTensor<INDICES_T>& tmpLocal, int64_t gatherIdx, int64_t copyLen);
    __aicore__ inline void LoadIndicesByElement(LocalTensor<INDICES_T>& tmpLocal, int64_t gatherIdx, int64_t copyLen);
    __aicore__ inline void CopyRowData(LocalTensor<int8_t>& xLocal, int64_t rowOffset, int64_t xBaseOffset);
    __aicore__ inline void FillRowZero(LocalTensor<int8_t>& xLocal, int64_t rowOffset);
    __aicore__ inline void ProcessRowBlock(LocalTensor<int8_t>& xLocal, int64_t colsAlign, int64_t rows,
                                           int64_t rowBase, int64_t indiceEndIdx);
    __aicore__ inline void ProcessSplitRow(LocalTensor<int8_t>& xLocal, int64_t cols, int64_t j, INDICES_T index,
                                           int64_t xBaseOffset);

    const EmbeddingNoContiguousSimdTilingData* tilingData_ = nullptr;
};

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR y,
                                                                  const EmbeddingNoContiguousSimdTilingData* tilingData)
{
    tilingData_ = tilingData;
    this->InitBaseBuffer(this->pipe_, tilingData_->maxElement, tilingData_->dtypeSize, tilingData_->indiceFactor, x,
                         indices, y);
}

template <typename INDICES_T>
__aicore__ inline bool EmbeddingSimdNoContiguous<INDICES_T>::IsIndicesLinear() const
{
    return tilingData_->indicesDim0Stride == tilingData_->indicesDim1Size && tilingData_->indicesDim1Stride == 1;
}

template <typename INDICES_T>
__aicore__ inline bool EmbeddingSimdNoContiguous<INDICES_T>::IsIndicesRowContiguous() const
{
    return tilingData_->indicesDim1Stride == 1;
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::LoadIndicesLinear(LocalTensor<INDICES_T>& tmpLocal,
                                                                               int64_t copyLen)
{
    this->CopyInContiguous(tmpLocal, this->indicesGm_, this->indicesOffsetBase_, 1, copyLen);
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::LoadIndicesByRow(LocalTensor<INDICES_T>& tmpLocal,
                                                                              int64_t gatherIdx, int64_t copyLen)
{
    int64_t dim0Idx = gatherIdx / tilingData_->indicesDim1Size;
    int64_t dim1Idx = gatherIdx - dim0Idx * tilingData_->indicesDim1Size;
    int64_t startOffset = dim0Idx * tilingData_->indicesDim0Stride + dim1Idx;
    int64_t remainingInRow = tilingData_->indicesDim1Size - dim1Idx;
    int64_t firstRowLen = copyLen > remainingInRow ? remainingInRow : copyLen;
    this->CopyInContiguous(tmpLocal, this->indicesGm_, startOffset, 1, firstRowLen);
    int64_t copied = firstRowLen;
    int64_t curDim0 = dim0Idx + 1;
    while (copied < copyLen) {
        int64_t chunk = copyLen - copied > tilingData_->indicesDim1Size ? tilingData_->indicesDim1Size :
                                                                          copyLen - copied;
        this->CopyInContiguous(tmpLocal[copied], this->indicesGm_, curDim0 * tilingData_->indicesDim0Stride, 1, chunk);
        copied += chunk;
        curDim0++;
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::LoadIndicesByElement(LocalTensor<INDICES_T>& tmpLocal,
                                                                                  int64_t gatherIdx, int64_t copyLen)
{
    for (int64_t i = 0; i < copyLen; i++) {
        int64_t dim0Idx = (gatherIdx + i) / tilingData_->indicesDim1Size;
        int64_t dim1Idx = (gatherIdx + i) - dim0Idx * tilingData_->indicesDim1Size;
        int64_t indicesIdx = dim0Idx * tilingData_->indicesDim0Stride + dim1Idx * tilingData_->indicesDim1Stride;
        tmpLocal.SetValue(i, this->indicesGm_.GetValue(indicesIdx));
    }
}

template <typename INDICES_T>
__aicore__ inline INDICES_T EmbeddingSimdNoContiguous<INDICES_T>::GetIndex(int64_t gatherIdx, int64_t endIdx)
{
    if (this->indicesOffsetBase_ < 0 || gatherIdx >= this->indicesOffsetBase_ + this->curIndexSize_) {
        int64_t copyLen = (endIdx - gatherIdx) > tilingData_->indiceFactor ? tilingData_->indiceFactor :
                                                                             endIdx - gatherIdx;
        this->indicesOffsetBase_ = gatherIdx;
        this->curIndexSize_ = copyLen;
        LocalTensor<INDICES_T> tmpLocal = this->indexBuf_.template Get<INDICES_T>();
        if (IsIndicesLinear()) {
            LoadIndicesLinear(tmpLocal, copyLen);
        } else if (IsIndicesRowContiguous()) {
            LoadIndicesByRow(tmpLocal, gatherIdx, copyLen);
        } else {
            LoadIndicesByElement(tmpLocal, gatherIdx, copyLen);
        }
        event_t eventIdMTE2toS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
    }
    LocalTensor<INDICES_T> indexLocal = this->indexBuf_.template Get<INDICES_T>();
    return indexLocal.GetValue(gatherIdx - this->indicesOffsetBase_);
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::CopyRowData(LocalTensor<int8_t>& xLocal, int64_t rowOffset,
                                                                         int64_t xBaseOffset)
{
    if (tilingData_->xDim1Stride == 1) {
        this->CopyInContiguous(xLocal[rowOffset], this->xGm_, xBaseOffset, 1,
                               tilingData_->innerSize * tilingData_->dtypeSize);
    } else {
        this->template CopyInNoContiguous<int8_t>(xLocal[rowOffset], this->xGm_, xBaseOffset, tilingData_->innerSize,
                                                  tilingData_->dtypeSize,
                                                  (tilingData_->xDim1Stride - 1) * tilingData_->dtypeSize);
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::FillRowZero(LocalTensor<int8_t>& xLocal, int64_t rowOffset)
{
    Duplicate<int8_t>(xLocal[rowOffset], 0, tilingData_->innerSize * tilingData_->dtypeSize);
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::ProcessRowBlock(LocalTensor<int8_t>& xLocal,
                                                                             int64_t colsAlign, int64_t rows,
                                                                             int64_t rowBase, int64_t indiceEndIdx)
{
    for (int64_t j = 0; j < rows; j++) {
        int64_t gatherIdx = rowBase + j;
        INDICES_T index = GetIndex(gatherIdx, indiceEndIdx);
        int64_t xBaseOffset = static_cast<int64_t>(index) * tilingData_->xDim0Stride * tilingData_->dtypeSize;
        if (likely(index >= 0 && index < tilingData_->gatherDimSize)) {
            CopyRowData(xLocal, j * colsAlign, xBaseOffset);
        } else {
            FillRowZero(xLocal, j * colsAlign);
        }
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::NoSplitColProcess(int64_t colsAlign)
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
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::ProcessSplitRow(LocalTensor<int8_t>& xLocal, int64_t cols,
                                                                             int64_t j, INDICES_T index,
                                                                             int64_t xBaseOffset)
{
    if (likely(index >= 0 && index < tilingData_->gatherDimSize)) {
        if (tilingData_->xDim1Stride == 1) {
            int64_t offset = xBaseOffset + j * tilingData_->maxElement * tilingData_->dtypeSize;
            this->CopyInContiguous(xLocal[0], this->xGm_, offset, 1, cols * tilingData_->dtypeSize);
        } else {
            int64_t elemOffset = xBaseOffset +
                                 j * tilingData_->maxElement * tilingData_->xDim1Stride * tilingData_->dtypeSize;
            this->template CopyInNoContiguous<int8_t>(xLocal[0], this->xGm_, elemOffset, cols, tilingData_->dtypeSize,
                                                      (tilingData_->xDim1Stride - 1) * tilingData_->dtypeSize);
        }
    } else {
        this->SyncMte3ToV();
        Duplicate<int8_t>(xLocal[0], 0, cols * tilingData_->dtypeSize);
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::SplitColProcess(int64_t colsAlign)
{
    int64_t yStart = 0;
    int64_t yEnd = 0;
    this->GetYStartYEnd(yStart, yEnd, tilingData_->blockFactor, tilingData_->tailBlockFactor);
    int64_t loopSize = this->CalcLoopNum(tilingData_->innerSize, tilingData_->maxElement);
    int64_t indiceEndIdx = yEnd;
    for (int64_t i = yStart; i < yEnd; i++) {
        INDICES_T index = GetIndex(i, indiceEndIdx);
        int64_t xBaseOffset = static_cast<int64_t>(index) * tilingData_->xDim0Stride * tilingData_->dtypeSize;
        int64_t yIndex = i * tilingData_->innerSize;
        for (int64_t j = 0; j < loopSize; j++) {
            int64_t cols = (j == loopSize - 1) ? (tilingData_->innerSize - j * tilingData_->maxElement) :
                                                 tilingData_->maxElement;
            LocalTensor<int8_t> xLocal = this->inQueue_.template AllocTensor<int8_t>();
            ProcessSplitRow(xLocal, cols, j, index, xBaseOffset);
            this->inQueue_.template EnQue<int8_t>(xLocal);
            int64_t yOffset = (yIndex + j * tilingData_->maxElement) * tilingData_->dtypeSize;
            this->CopyOut(yOffset, 1, static_cast<uint32_t>(cols * tilingData_->dtypeSize));
        }
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::Process()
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
#endif // EMBEDDING_SIMD_NO_CONTIGUOUS_H
