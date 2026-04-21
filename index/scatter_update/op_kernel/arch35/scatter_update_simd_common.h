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
 * \file scatter_update_common.h
 * \brief scatter_update
 */
#ifndef ASCENDC_SCATTER_UPDATE_SIMD_COMMON_H_
#define ASCENDC_SCATTER_UPDATE_SIMD_COMMON_H_

#include "kernel_operator.h"
#include "../inc/platform.h"

namespace ScatterUpdate {
using namespace AscendC;

constexpr uint64_t UB_AGLIN_VALUE_32 = 32;
constexpr int64_t DB_BUFFER = 2;

template<typename T, typename U, bool updatesIsScalar>
class ScatterUpdateSimdCommon {
public:
    __aicore__ inline ScatterUpdateSimdCommon(const ScatterUpdateTilingData& tilingData, TPipe& pipe) :
        tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void InitBase(GM_ADDR var, GM_ADDR indices, GM_ADDR updates);
    __aicore__ inline void CopyInIndices(int64_t offset, int64_t dataLen);
    __aicore__ inline void CopyInUpdates(int64_t offset, uint32_t rowLen, uint32_t colLen);
    __aicore__ inline void CopyOutUpdates(int64_t offset, int64_t dataLen, LocalTensor<T> updatesLocal);

    __aicore__ inline void SyncStoV() {
        event_t eventIdSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSToV);
        WaitFlag<HardEvent::S_V>(eventIdSToV);
    }

protected:
    int32_t blockIdx_ {0};
    int64_t updateStart_ {0};
    // mode
    static constexpr int32_t BLOCK_NUM = UB_AGLIN_VALUE_32 / sizeof(T);
    bool needSplitCol_ {true};
    int64_t colOffset_ = 0;
    int64_t colTotalOffset_ = 0;
    uint64_t indicesUbFactor_;
    uint64_t updateUbSize_;
    uint64_t processRowPerUb_;
    uint64_t rowLoopByUb_;
    uint64_t processRowTail_;
    uint64_t processColNum_;
    uint64_t processColPerUb_;
    uint64_t colLoopByUb_;
    uint64_t processColTail_;

    AscendC::GlobalTensor<T> varRefGm_;
    AscendC::GlobalTensor<U> indicesGm_;
    AscendC::GlobalTensor<T> updatesGm_;

    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, DB_BUFFER> updateInQueue_;
    TPipe& pipe_;
    const ScatterUpdateTilingData& tilingData_;
    TQue<QuePosition::VECIN, DB_BUFFER> indicesInQueue_;
};

template<typename T, typename U, bool updatesIsScalar>
__aicore__ inline void ScatterUpdateSimdCommon<T, U, updatesIsScalar>::InitBase(GM_ADDR var, GM_ADDR indices, GM_ADDR updates) {
    blockIdx_ = GetBlockIdx();
    colOffset_ = blockIdx_ % tilingData_.colTileNum;
    bool isColNorm = colOffset_ < tilingData_.colFormerNum;
    needSplitCol_ = isColNorm ? tilingData_.normNeedSplitRow : tilingData_.tailNeedSplitRow;
    int64_t rowOffset = blockIdx_ / tilingData_.colTileNum;
    // todo：updateStart_的计算需要根据不同核来改
    if (rowOffset < tilingData_.rowFormerNum && colOffset_ < tilingData_.colFormerNum) {
        updateStart_ = (tilingData_.rowBase + 1) * rowOffset * tilingData_.colTotal + (tilingData_.colBase + 1) * colOffset_;
        indicesUbFactor_ = tilingData_.indicesUbFactor[0];
        updateUbSize_ = tilingData_.updateUbSize[0];
        colTotalOffset_ = (tilingData_.colBase + 1) * colOffset_;
        processRowPerUb_ = tilingData_.processRowPerUb[0];
        rowLoopByUb_ = tilingData_.rowLoopByUb[0];
        processRowTail_ = tilingData_.processRowTail[0];
        processColNum_ = tilingData_.colBase + 1;
        processColPerUb_ = tilingData_.processColPerUb[0];
        colLoopByUb_ = tilingData_.colLoopByUb[0];
        processColTail_ = tilingData_.processColTail[0];
    } else if (rowOffset < tilingData_.rowFormerNum && colOffset_ >= tilingData_.colFormerNum) {
        updateStart_ = (tilingData_.rowBase + 1) * rowOffset * tilingData_.colTotal + tilingData_.colFormerNum + tilingData_.colBase * colOffset_;
        indicesUbFactor_ = tilingData_.indicesUbFactor[1];
        updateUbSize_ = tilingData_.updateUbSize[1];
        colTotalOffset_ = tilingData_.colFormerNum + tilingData_.colBase * colOffset_;
        processRowPerUb_ = tilingData_.processRowPerUb[1];
        rowLoopByUb_ = tilingData_.rowLoopByUb[1];
        processRowTail_ = tilingData_.processRowTail[1];
        processColNum_ = tilingData_.colBase;
        processColPerUb_ = tilingData_.processColPerUb[1];
        colLoopByUb_ = tilingData_.colLoopByUb[1];
        processColTail_ = tilingData_.processColTail[1];
    } else if (rowOffset >= tilingData_.rowFormerNum && colOffset_ < tilingData_.colFormerNum) {
        updateStart_ = (tilingData_.rowBase * rowOffset + tilingData_.rowFormerNum) * tilingData_.colTotal + (tilingData_.colBase + 1) * colOffset_;
        indicesUbFactor_ = tilingData_.indicesUbFactor[2];
        updateUbSize_ = tilingData_.updateUbSize[2];
        colTotalOffset_ = (tilingData_.colBase + 1) * colOffset_;
        processRowPerUb_ = tilingData_.processRowPerUb[2];
        rowLoopByUb_ = tilingData_.rowLoopByUb[2];
        processRowTail_ = tilingData_.processRowTail[2];
        processColNum_ = tilingData_.colBase + 1;
        processColPerUb_ = tilingData_.processColPerUb[2];
        colLoopByUb_ = tilingData_.colLoopByUb[2];
        processColTail_ = tilingData_.processColTail[2];
    } else if (rowOffset >= tilingData_.rowFormerNum && colOffset_ >= tilingData_.colFormerNum) {
        updateStart_ = (tilingData_.rowBase * rowOffset + tilingData_.rowFormerNum) * tilingData_.colTotal + tilingData_.colFormerNum + tilingData_.colBase * colOffset_;
        indicesUbFactor_ = tilingData_.indicesUbFactor[3];
        updateUbSize_ = tilingData_.updateUbSize[3];
        colTotalOffset_ = tilingData_.colFormerNum + tilingData_.colBase * colOffset_;
        processRowPerUb_ = tilingData_.processRowPerUb[3];
        rowLoopByUb_ = tilingData_.rowLoopByUb[3];
        processRowTail_ = tilingData_.processRowTail[3];
        processColNum_ = tilingData_.colBase;
        processColPerUb_ = tilingData_.processColPerUb[3];
        colLoopByUb_ = tilingData_.colLoopByUb[3];
        processColTail_ = tilingData_.processColTail[3];
    }
    

    pipe_.InitBuffer(indicesInQueue_, DB_BUFFER, indicesUbFactor_ * sizeof(U));
    pipe_.InitBuffer(updateInQueue_, DB_BUFFER,  updateUbSize_);

    varRefGm_.SetGlobalBuffer((__gm__ T *)(var));
    int64_t indicesGmOffset = rowOffset < tilingData_.rowFormerNum ? ((tilingData_.rowBase + 1) * rowOffset) : (tilingData_.rowBase * rowOffset + tilingData_.rowFormerNum);
    indicesGm_.SetGlobalBuffer((__gm__ U *)(indices) + indicesGmOffset);
    if constexpr (updatesIsScalar) {
        updatesGm_.SetGlobalBuffer((__gm__ T *)(updates));
    } else {
        updatesGm_.SetGlobalBuffer((__gm__ T *)(updates) + updateStart_);
    }
}

template<typename T, typename U, bool updatesIsScalar>
__aicore__ inline void ScatterUpdateSimdCommon<T, U, updatesIsScalar>::CopyInIndices(int64_t offset, int64_t dataLen)
{
    LocalTensor<U> indicesLocal = indicesInQueue_.AllocTensor<U>();
    DataCopyExtParams inParams = { 1, static_cast<uint32_t>(dataLen * sizeof(U)), 0, 0, 0 };
    DataCopyPadExtParams<U> padParams = { false, 0, 0, 0 };
    DataCopyPad(indicesLocal, indicesGm_[offset], inParams, padParams);
    indicesInQueue_.EnQue(indicesLocal);
}

template<typename T, typename U, bool updatesIsScalar>
__aicore__ inline void ScatterUpdateSimdCommon<T, U, updatesIsScalar>::CopyInUpdates(int64_t offset, uint32_t rowLen, uint32_t colLen)
{
    if constexpr (updatesIsScalar) {
        T updatesValue = updatesGm_.GetValue(0);
        // todo:下面这个同步是updatesValue这个标量和vector之间的，因为vector使用的update
        SyncStoV();
        LocalTensor<T> updatesLocal = updateInQueue_.AllocTensor<T>();
        Duplicate(updatesLocal, updatesValue, updateUbSize_/sizeof(T));
        updateInQueue_.EnQue(updatesLocal);
    } else {
        LocalTensor<T> updatesInLocal = updateInQueue_.AllocTensor<T>();
        DataCopyExtParams inParams{
        static_cast<uint16_t>(rowLen),
        static_cast<uint32_t>(colLen * sizeof(T)),
        static_cast<uint32_t>((tilingData_.colTotal - colLen) * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
        };
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(updatesInLocal, updatesGm_[offset], inParams, padParams);
        updateInQueue_.EnQue(updatesInLocal);
    }
}

template<typename T, typename U, bool updatesIsScalar>
__aicore__ inline void ScatterUpdateSimdCommon<T, U, updatesIsScalar>::CopyOutUpdates(int64_t offset, int64_t dataLen, LocalTensor<T> updatesLocal)
{
    DataCopyExtParams outParams = { 1, static_cast<uint32_t>(dataLen * sizeof(T)), 0, 0, 0 };
    DataCopyPad(varRefGm_[offset], updatesLocal, outParams);
}
}  // namespace ScatterUpdate
#endif