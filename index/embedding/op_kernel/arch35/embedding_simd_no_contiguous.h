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
 * \file embedding_simd_no_contiguous.h
 * \brief SIMD kernel template for Embedding operator with non-contiguous x/indices.
 *        Scenario: x and indices are both 2D with arbitrary strides.
 *        y = indices.shape + [innerSize], y is contiguous.
 */
#ifndef EMBEDDING_SIMD_NO_CONTIGUOUS_H
#define EMBEDDING_SIMD_NO_CONTIGUOUS_H

#ifndef K_MAX_SHAPE_DIM
#define K_MAX_SHAPE_DIM 0
#endif

#if ASC_DEVKIT_MAJOR >= 9
#include "basic_api/kernel_vec_intf.h"
#else
#include "kernel_operator.h"
#endif
#include "op_kernel/platform_util.h"

namespace Embedding {
using namespace AscendC;

constexpr int32_t BUFFER_NUM_SIMD_NO_CONTIGUOUS = 2;

template <typename INDICES_T, typename OFFSET_T>
class EmbeddingSimdNoContiguous {
public:
    __aicore__ inline EmbeddingSimdNoContiguous(TPipe* pipe) : pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR y,
                                const EmbeddingNoContiguousSimdTilingData* tilingData);
    __aicore__ inline void Process();
    template <typename T>
    __aicore__ inline void CopyInContiguous(LocalTensor<T> xLocal, GlobalTensor<T> xGm, int64_t offset, uint32_t nBurst,
                                            uint32_t copyLen);
    template <typename T>
    __aicore__ inline void CopyInNoContiguous(LocalTensor<T> dstTensor, GlobalTensor<T>& srcTensor, int64_t offset,
                                              uint32_t dataCount, uint32_t dataLen, uint32_t srcStride);
    __aicore__ inline INDICES_T GetIndex(int64_t gatherIdx, int64_t endIdx);
    __aicore__ inline void CopyOut(int64_t offset, uint32_t nBurst, uint32_t copyLen);
    __aicore__ inline void NoSplitColProcess(int64_t colsAlign);
    __aicore__ inline void SplitColProcess(int64_t colsAlign);

private:
    GlobalTensor<int8_t> xGm_;
    GlobalTensor<INDICES_T> indicesGm_;
    GlobalTensor<int8_t> yGm_;
    TPipe* pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM_SIMD_NO_CONTIGUOUS> inQueue_;
    TBuf<QuePosition::VECCALC> indexBuf_;
    const EmbeddingNoContiguousSimdTilingData* tilingData_;

    int64_t indicesOffsetBase_ = -1;
    int64_t curIndexSize_ = 0;
};

template <typename INDICES_T, typename OFFSET_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T, OFFSET_T>::Init(
    GM_ADDR x, GM_ADDR indices, GM_ADDR y, const EmbeddingNoContiguousSimdTilingData* tilingData)
{
    tilingData_ = tilingData;

    xGm_.SetGlobalBuffer((__gm__ int8_t*)x);
    indicesGm_.SetGlobalBuffer((__gm__ INDICES_T*)indices);
    yGm_.SetGlobalBuffer((__gm__ int8_t*)y);
    pipe_->InitBuffer(inQueue_, BUFFER_NUM_SIMD_NO_CONTIGUOUS, tilingData_->maxElement * tilingData_->dtypeSize);
    pipe_->InitBuffer(indexBuf_, tilingData_->indiceFactor * sizeof(INDICES_T));
}

template <typename INDICES_T, typename OFFSET_T>
template <typename T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T, OFFSET_T>::CopyInContiguous(LocalTensor<T> xLocal,
                                                                                        GlobalTensor<T> xGm,
                                                                                        int64_t offset, uint32_t nBurst,
                                                                                        uint32_t copyLen)
{
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(xLocal, xGm[offset], dataCoptExtParams, dataCopyPadExtParams);
}

template <typename INDICES_T, typename OFFSET_T>
template <typename T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T, OFFSET_T>::CopyInNoContiguous(
    LocalTensor<T> dstTensor, GlobalTensor<T>& srcTensor, int64_t offset, uint32_t dataCount, uint32_t dataLen,
    uint32_t srcStride)
{
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = dataCount;
    dataCoptExtParams.blockLen = dataLen * sizeof(T);
    dataCoptExtParams.srcStride = srcStride * sizeof(T);
    dataCoptExtParams.dstStride = 0;
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;
    DataCopyPad<T, PaddingMode::Compact>(dstTensor, srcTensor[offset], dataCoptExtParams, dataCopyPadExtParams);
}

template <typename INDICES_T, typename OFFSET_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T, OFFSET_T>::CopyOut(int64_t offset, uint32_t nBurst,
                                                                               uint32_t copyLen)
{
    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen;
    dataCoptExtParams.srcStride = 0;
    dataCoptExtParams.dstStride = 0;
    LocalTensor<int8_t> yLocal = inQueue_.DeQue<int8_t>();
    event_t eventIdVtoMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
    WaitFlag<HardEvent::V_MTE3>(eventIdVtoMTE3);
    DataCopyPad(yGm_[offset], yLocal, dataCoptExtParams);
    inQueue_.FreeTensor(yLocal);
}

template <typename INDICES_T, typename OFFSET_T>
__aicore__ inline INDICES_T EmbeddingSimdNoContiguous<INDICES_T, OFFSET_T>::GetIndex(int64_t gatherIdx, int64_t endIdx)
{
    if (indicesOffsetBase_ < 0 || gatherIdx >= indicesOffsetBase_ + curIndexSize_) {
        int64_t copyLen = (endIdx - gatherIdx) > tilingData_->indiceFactor ? tilingData_->indiceFactor :
                                                                             endIdx - gatherIdx;
        indicesOffsetBase_ = gatherIdx;
        curIndexSize_ = copyLen;
        LocalTensor<INDICES_T> tmpLocal = indexBuf_.Get<INDICES_T>();
        if (tilingData_->indicesDim0Stride == tilingData_->indicesDim1Size && tilingData_->indicesDim1Stride == 1) {
            CopyInContiguous(tmpLocal, indicesGm_, indicesOffsetBase_, 1, copyLen);
        } else if (tilingData_->indicesDim1Stride == 1) {
            int64_t dim0Idx = gatherIdx / tilingData_->indicesDim1Size;
            int64_t dim1Idx = gatherIdx - dim0Idx * tilingData_->indicesDim1Size;
            int64_t startOffset = dim0Idx * tilingData_->indicesDim0Stride + dim1Idx;
            int64_t remainingInRow = tilingData_->indicesDim1Size - dim1Idx;
            int64_t firstRowLen = copyLen > remainingInRow ? remainingInRow : copyLen;
            CopyInContiguous(tmpLocal, indicesGm_, startOffset, 1, firstRowLen);
            int64_t copied = firstRowLen;
            int64_t curDim0 = dim0Idx + 1;
            while (copied < copyLen) {
                int64_t chunk = copyLen - copied > tilingData_->indicesDim1Size ? tilingData_->indicesDim1Size :
                                                                                  copyLen - copied;
                CopyInContiguous(tmpLocal[copied], indicesGm_, curDim0 * tilingData_->indicesDim0Stride, 1, chunk);
                copied += chunk;
                curDim0++;
            }
        } else {
            for (int64_t i = 0; i < copyLen; i++) {
                int64_t dim0Idx = (gatherIdx + i) / tilingData_->indicesDim1Size;
                int64_t dim1Idx = (gatherIdx + i) - dim0Idx * tilingData_->indicesDim1Size;
                int64_t indicesIdx = dim0Idx * tilingData_->indicesDim0Stride +
                                     dim1Idx * tilingData_->indicesDim1Stride;
                tmpLocal.SetValue(i, indicesGm_.GetValue(indicesIdx));
            }
        }
        event_t eventIdMTE2toS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMTE2toS);
    }
    LocalTensor<INDICES_T> indexLocal = indexBuf_.Get<INDICES_T>();
    return indexLocal.GetValue(gatherIdx - indicesOffsetBase_);
}

template <typename INDICES_T, typename OFFSET_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T, OFFSET_T>::NoSplitColProcess(int64_t colsAlign)
{
    int64_t yStart = 0;
    int64_t yEnd = 0;
    if (GetBlockIdx() < tilingData_->tailBlockFactor) {
        yStart = (tilingData_->blockFactor + 1) * GetBlockIdx();
        yEnd = yStart + tilingData_->blockFactor + 1;
    } else {
        yStart = tilingData_->blockFactor * GetBlockIdx() + tilingData_->tailBlockFactor;
        yEnd = yStart + tilingData_->blockFactor;
    }
    int64_t currentCoreElements = yEnd - yStart;
    int64_t onceMaxRows = tilingData_->maxElement * tilingData_->dtypeSize / colsAlign;
    int64_t loopNum = (currentCoreElements + onceMaxRows - 1) / onceMaxRows;

    int64_t indiceEndIdx = yEnd;
    for (int64_t i = 0; i < loopNum; i++) {
        int64_t rows = (i == loopNum - 1) ? (currentCoreElements - i * onceMaxRows) : onceMaxRows;
        int64_t cols = tilingData_->innerSize;
        LocalTensor<int8_t> xLocal = inQueue_.AllocTensor<int8_t>();
        event_t eventIdMTE3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
        for (int64_t j = 0; j < rows; j++) {
            int64_t gatherIdx = yStart + i * onceMaxRows + j;
            INDICES_T index = GetIndex(gatherIdx, indiceEndIdx);
            OFFSET_T xBaseOffset = static_cast<OFFSET_T>(index) * static_cast<OFFSET_T>(tilingData_->xDim0Stride) *
                                   static_cast<OFFSET_T>(tilingData_->dtypeSize);
            if (likely(index >= 0 && index < tilingData_->gatherDimSize)) {
                if (tilingData_->xDim1Stride == 1) {
                    CopyInContiguous(xLocal[j * colsAlign], xGm_, static_cast<int64_t>(xBaseOffset), 1,
                                     tilingData_->innerSize * tilingData_->dtypeSize);
                } else {
                    CopyInNoContiguous<int8_t>(xLocal[j * colsAlign], xGm_, static_cast<int64_t>(xBaseOffset),
                                               tilingData_->innerSize, tilingData_->dtypeSize,
                                               (tilingData_->xDim1Stride - 1) * tilingData_->dtypeSize);
                }
            } else {
                Duplicate<int8_t>(xLocal[j * colsAlign], 0, tilingData_->innerSize * tilingData_->dtypeSize);
            }
        }
        inQueue_.EnQue<int8_t>(xLocal);
        OFFSET_T yOffset = static_cast<OFFSET_T>(yStart + i * onceMaxRows) *
                           static_cast<OFFSET_T>(tilingData_->innerSize) *
                           static_cast<OFFSET_T>(tilingData_->dtypeSize);
        CopyOut(static_cast<int64_t>(yOffset), rows, cols * tilingData_->dtypeSize);
    }
}

template <typename INDICES_T, typename OFFSET_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T, OFFSET_T>::SplitColProcess(int64_t colsAlign)
{
    int64_t yStart = 0;
    int64_t yEnd = 0;
    if (GetBlockIdx() < tilingData_->tailBlockFactor) {
        yStart = (tilingData_->blockFactor + 1) * GetBlockIdx();
        yEnd = yStart + tilingData_->blockFactor + 1;
    } else {
        yStart = tilingData_->blockFactor * GetBlockIdx() + tilingData_->tailBlockFactor;
        yEnd = yStart + tilingData_->blockFactor;
    }
    int64_t loopSize = (tilingData_->innerSize + tilingData_->maxElement - 1) / tilingData_->maxElement;
    int64_t indiceEndIdx = yEnd;
    for (int64_t i = yStart; i < yEnd; i++) {
        INDICES_T index = GetIndex(i, indiceEndIdx);
        OFFSET_T xBaseOffset = static_cast<OFFSET_T>(index) * static_cast<OFFSET_T>(tilingData_->xDim0Stride) *
                               static_cast<OFFSET_T>(tilingData_->dtypeSize);
        int64_t yIndex = i * tilingData_->innerSize;
        for (int64_t j = 0; j < loopSize; j++) {
            int64_t cols = (j == loopSize - 1) ? (tilingData_->innerSize - j * tilingData_->maxElement) :
                                                 tilingData_->maxElement;
            LocalTensor<int8_t> xLocal = inQueue_.AllocTensor<int8_t>();
            if (likely(index >= 0 && index < tilingData_->gatherDimSize)) {
                if (tilingData_->xDim1Stride == 1) {
                    OFFSET_T offset = xBaseOffset + static_cast<OFFSET_T>(j) *
                                                        static_cast<OFFSET_T>(tilingData_->maxElement) *
                                                        static_cast<OFFSET_T>(tilingData_->dtypeSize);
                    CopyInContiguous(xLocal[0], xGm_, static_cast<int64_t>(offset), 1, cols * tilingData_->dtypeSize);
                } else {
                    OFFSET_T elemOffset = xBaseOffset + static_cast<OFFSET_T>(j) *
                                                            static_cast<OFFSET_T>(tilingData_->maxElement) *
                                                            static_cast<OFFSET_T>(tilingData_->xDim1Stride) *
                                                            static_cast<OFFSET_T>(tilingData_->dtypeSize);
                    CopyInNoContiguous<int8_t>(xLocal[0], xGm_, static_cast<int64_t>(elemOffset), cols,
                                               tilingData_->dtypeSize,
                                               (tilingData_->xDim1Stride - 1) * tilingData_->dtypeSize);
                }
            } else {
                event_t eventIdMTE3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
                SetFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
                WaitFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
                Duplicate<int8_t>(xLocal[0], 0, cols * tilingData_->dtypeSize);
            }
            inQueue_.EnQue<int8_t>(xLocal);
            OFFSET_T yOffset = static_cast<OFFSET_T>(yIndex + j * tilingData_->maxElement) *
                               static_cast<OFFSET_T>(tilingData_->dtypeSize);
            CopyOut(static_cast<int64_t>(yOffset), 1, cols * tilingData_->dtypeSize);
        }
    }
}

template <typename INDICES_T, typename OFFSET_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T, OFFSET_T>::Process()
{
    if (static_cast<int32_t>(GetBlockIdx()) >= tilingData_->needCoreNum) {
        return;
    }
    int64_t ubBlockSize = static_cast<int64_t>(Ops::Base::GetUbBlockSize());
    int64_t colsAlign = (tilingData_->innerSize * tilingData_->dtypeSize + ubBlockSize - 1) / ubBlockSize * ubBlockSize;

    if (colsAlign <= tilingData_->maxElement * tilingData_->dtypeSize) {
        NoSplitColProcess(colsAlign);
    } else {
        SplitColProcess(colsAlign);
    }
}
} // namespace Embedding
#endif // EMBEDDING_SIMD_NO_CONTIGUOUS_H
