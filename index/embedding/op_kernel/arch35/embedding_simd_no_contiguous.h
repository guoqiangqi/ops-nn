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

template <typename INDICES_T>
class EmbeddingSimdNoContiguous {
public:
    __aicore__ inline EmbeddingSimdNoContiguous(TPipe* pipe) : pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR indices, GM_ADDR y,
                                const EmbeddingNoContiguousSimdTilingData* tilingData);
    __aicore__ inline void Process();
    template <typename T>
    __aicore__ inline void CopyInContiguous(LocalTensor<T> xLocal, GlobalTensor<T> xGm, int64_t offset, uint32_t nBurst,
                                            uint32_t copyLen);
    __aicore__ inline INDICES_T GetIndex(int64_t yIdx);
    __aicore__ inline void CopyOut(int64_t offset, uint32_t nBurst, uint32_t copyLen);
    __aicore__ inline void NoSplitColProcess(int64_t colsAlign);
    __aicore__ inline void SplitColProcess(int64_t colsAlign);

private:
    GlobalTensor<int8_t> xGm_;
    GlobalTensor<INDICES_T> indicesGm_;
    GlobalTensor<int8_t> yGm_;
    TPipe* pipe_;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, BUFFER_NUM_SIMD_NO_CONTIGUOUS> inQueue_;
    const EmbeddingNoContiguousSimdTilingData* tilingData_;
};

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::Init(GM_ADDR x, GM_ADDR indices, GM_ADDR y,
                                                                  const EmbeddingNoContiguousSimdTilingData* tilingData)
{
    tilingData_ = tilingData;

    xGm_.SetGlobalBuffer((__gm__ int8_t*)x);
    indicesGm_.SetGlobalBuffer((__gm__ INDICES_T*)indices);
    yGm_.SetGlobalBuffer((__gm__ int8_t*)y);
    pipe_->InitBuffer(inQueue_, BUFFER_NUM_SIMD_NO_CONTIGUOUS, tilingData_->maxElement * tilingData_->dtypeSize);
}

template <typename INDICES_T>
template <typename T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::CopyInContiguous(LocalTensor<T> xLocal,
                                                                              GlobalTensor<T> xGm, int64_t offset,
                                                                              uint32_t nBurst, uint32_t copyLen)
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

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::CopyOut(int64_t offset, uint32_t nBurst, uint32_t copyLen)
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

template <typename INDICES_T>
__aicore__ inline INDICES_T EmbeddingSimdNoContiguous<INDICES_T>::GetIndex(int64_t gatherIdx)
{
    int64_t dim0Idx = gatherIdx / tilingData_->indicesDim1Size;
    int64_t dim1Idx = gatherIdx - dim0Idx * tilingData_->indicesDim1Size;
    int64_t indicesIdx = dim0Idx * tilingData_->indicesDim0Stride + dim1Idx * tilingData_->indicesDim1Stride;
    return indicesGm_.GetValue(indicesIdx);
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::NoSplitColProcess(int64_t colsAlign)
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

    for (int64_t i = 0; i < loopNum; i++) {
        int64_t rows = (i == loopNum - 1) ? (currentCoreElements - i * onceMaxRows) : onceMaxRows;
        int64_t cols = tilingData_->innerSize;
        LocalTensor<int8_t> xLocal = inQueue_.AllocTensor<int8_t>();
        event_t eventIdMTE3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
        WaitFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
        for (int64_t j = 0; j < rows; j++) {
            int64_t gatherIdx = yStart + i * onceMaxRows + j;
            INDICES_T index = GetIndex(gatherIdx);
            int64_t xBaseOffset = static_cast<int64_t>(index) * tilingData_->xDim0Stride * tilingData_->dtypeSize;
            if (likely(index >= 0 && index < tilingData_->gatherDimSize)) {
                if (tilingData_->xDim1Stride == 1) {
                    CopyInContiguous(xLocal[j * colsAlign], xGm_, xBaseOffset, 1,
                                     tilingData_->innerSize * tilingData_->dtypeSize);
                } else {
                    for (int64_t k = 0; k < tilingData_->innerSize; k++) {
                        int64_t elemOffset = xBaseOffset + k * tilingData_->xDim1Stride * tilingData_->dtypeSize;
                        for (int32_t b = 0; b < tilingData_->dtypeSize; b++) {
                            int8_t val = xGm_.GetValue(elemOffset + b);
                            xLocal.SetValue(j * colsAlign + k * tilingData_->dtypeSize + b, val);
                        }
                    }
                }
            } else {
                Duplicate<int8_t>(xLocal[j * colsAlign], 0, tilingData_->innerSize * tilingData_->dtypeSize);
            }
        }
        inQueue_.EnQue<int8_t>(xLocal);
        int64_t yOffset = (yStart + i * onceMaxRows) * tilingData_->innerSize * tilingData_->dtypeSize;
        CopyOut(yOffset, rows, cols * tilingData_->dtypeSize);
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::SplitColProcess(int64_t colsAlign)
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
    for (int64_t i = yStart; i < yEnd; i++) {
        INDICES_T index = GetIndex(i);
        int64_t xBaseOffset = static_cast<int64_t>(index) * tilingData_->xDim0Stride * tilingData_->dtypeSize;
        int64_t yIndex = i * tilingData_->innerSize;
        for (int64_t j = 0; j < loopSize; j++) {
            int64_t cols = (j == loopSize - 1) ? (tilingData_->innerSize - j * tilingData_->maxElement) :
                                                 tilingData_->maxElement;
            LocalTensor<int8_t> xLocal = inQueue_.AllocTensor<int8_t>();
            if (likely(index >= 0 && index < tilingData_->gatherDimSize)) {
                if (tilingData_->xDim1Stride == 1) {
                    int64_t offset = xBaseOffset + j * tilingData_->maxElement * tilingData_->dtypeSize;
                    CopyInContiguous(xLocal[0], xGm_, offset, 1, cols * tilingData_->dtypeSize);
                } else {
                    for (int64_t k = 0; k < cols; k++) {
                        int64_t elemOffset = xBaseOffset + (j * tilingData_->maxElement + k) *
                                                               tilingData_->xDim1Stride * tilingData_->dtypeSize;
                        for (int32_t b = 0; b < tilingData_->dtypeSize; b++) {
                            int8_t val = xGm_.GetValue(elemOffset + b);
                            xLocal.SetValue(k * tilingData_->dtypeSize + b, val);
                        }
                    }
                }
            } else {
                event_t eventIdMTE3toV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
                SetFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
                WaitFlag<HardEvent::MTE3_V>(eventIdMTE3toV);
                Duplicate<int8_t>(xLocal[0], 0, cols * tilingData_->dtypeSize);
            }
            inQueue_.EnQue<int8_t>(xLocal);
            int64_t yOffset = (yIndex + j * tilingData_->maxElement) * tilingData_->dtypeSize;
            CopyOut(yOffset, 1, cols * tilingData_->dtypeSize);
        }
    }
}

template <typename INDICES_T>
__aicore__ inline void EmbeddingSimdNoContiguous<INDICES_T>::Process()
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
