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
    __aicore__ inline void PipeVToMte3();
    __aicore__ inline void PipeMte3ToS();
    __aicore__ inline void CopyInIndices(uint64_t start, uint64_t count);
    __aicore__ inline int64_t GetIndexValue(uint64_t localOffset);
    __aicore__ inline void AddUpdateSlice(uint64_t row, uint64_t updateIdx);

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
    uint64_t elemsPerBlock_{0};
    uint32_t coreId_{0};
    uint32_t coreNum_{1};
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
    elemsPerBlock_ = BLOCK_BYTES / sizeof(T);
    if (elemsPerBlock_ == 0) {
        elemsPerBlock_ = 1;
    }
    if (tileElems_ == 0) {
        tileElems_ = elemsPerBlock_;
    }
    tileElemsAligned_ = AlignUp(tileElems_, elemsPerBlock_);

    coreId_ = GetBlockIdx();
    coreNum_ = static_cast<uint32_t>(tilingData->usedCoreNum);
    if (coreNum_ == 0) {
        coreNum_ = 1;
    }

    pipe_.InitBuffer(varBuf_, tileElemsAligned_ * sizeof(T));
    pipe_.InitBuffer(updateBuf_, tileElemsAligned_ * sizeof(T));
    pipe_.InitBuffer(indicesBuf_, INDEX_TILE_NUM * sizeof(INDEX_T));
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
__aicore__ inline void ScatterAdd<T, INDEX_T>::PipeVToMte3()
{
    event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventId);
    WaitFlag<HardEvent::V_MTE3>(eventId);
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
    DataCopyExtParams copyParams{1, static_cast<uint32_t>(count * sizeof(INDEX_T)), 0, 0, 0};
    DataCopyPadExtParams<INDEX_T> padParams{true, 0, 0, 0};
    DataCopyPad(indicesLocal, indicesGm_[start], copyParams, padParams);
    PipeMte2ToS();
}

template <typename T, typename INDEX_T>
__aicore__ inline int64_t ScatterAdd<T, INDEX_T>::GetIndexValue(uint64_t localOffset)
{
    LocalTensor<INDEX_T> indicesLocal = indicesBuf_.Get<INDEX_T>();
    return static_cast<int64_t>(indicesLocal.GetValue(localOffset));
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
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(curElems * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{true, 0, 0, 0};
        DataCopyPad(varLocal, varGm_[rowOffset + col], copyParams, padParams);
        DataCopyPad(updateLocal, updatesGm_[updateOffset + col], copyParams, padParams);
        PipeMte2ToV();
        Add(varLocal, varLocal, updateLocal, static_cast<uint32_t>(curElems));
        PipeVToMte3();
        DataCopyPad(varGm_[rowOffset + col], varLocal, copyParams);
        PipeMte3ToS();
    }
}

template <typename T, typename INDEX_T>
__aicore__ inline void ScatterAdd<T, INDEX_T>::Process()
{
    if (varNum_ == 0 || varRows_ == 0 || sliceSize_ == 0) {
        return;
    }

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

}  // namespace NsScatterAdd

#endif  // __SCATTER_ADD_H__
