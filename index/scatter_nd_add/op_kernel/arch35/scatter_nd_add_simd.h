/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
 
/*!
 * \file scatter_nd_add_deterministic.h
 * \brief deterministic kernel of scatter_nd_add
 */

#ifndef SCATTER_ND_ADD_SIMD_H
#define SCATTER_ND_ADD_SIMD_H

#include "scatter_nd_add_common.h"
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"

namespace ScatterNdAdd {
using namespace AscendC;

template <typename T, typename U, typename CAST_T, uint32_t castType>
class ScatterNdAddSimd : public ScatterNdAddBase<T, U, CAST_T, castType>
{
public:
    __aicore__ inline ScatterNdAddSimd(const ScatterNdAddRegBaseTilingData& tilingData, TPipe& pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void ProcessSplitAfter();
    __aicore__ inline void ProcessSplitIndices();
    __aicore__ inline void ProcessSplitIndicesSingleCol();
    __aicore__ inline void CopyInAndOutSingleCol(
        LocalTensor<U> outOffsetLocal, int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void ComputeSortInOutSingleCol(
    int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyOutSingleCol(LocalTensor<T> outLocal, int64_t outOffset, int64_t colLen);
    __aicore__ inline void SingleColAdd(LocalTensor<T> updateSumLocal, int64_t colLen)
    __aicore__ inline void Process();

private:
    AscendC::GlobalTensor<T> varGm_;
    AscendC::GlobalTensor<U> indicesGm_;
    AscendC::GlobalTensor<T> updatesGm_;
    AscendC::GlobalTensor<T> yGm_;

    TPipe& pipe_;
    const ScatterNdAddRegBaseTilingData& tilingData_;

    int64_t curCoreIndexCount_{0};
    uint64_t strideList[MAX_RANK_COUNT];
};

template <typename T, typename U, typename CAST_T, uint32_t castType>
__aicore__ inline void ScatterNdAddSimd<T, U, CAST_T, castType>::Init(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace)
{
    varGm_.SetGlobalBuffer((__gm__ T*)(var));
    indicesGm_.SetGlobalBuffer((__gm__ U*)(indices));
    updatesGm_.SetGlobalBuffer((__gm__ T*)(updates));
    yGm_.SetGlobalBuffer((__gm__ T*)(y));

    this->eachCoreAfterAxisCount_ = tilingData_.eachCoreAfterAxisCount;
    this->indexRankSize_ = tilingData_.indexRankSize;
    this->eachCoreIndexCount_ = tilingData_.eachCoreIndexCount;
    this->indicesFactor_ = tilingData_.indicesFactor;
    this->afterAxis_ = tilingData_.afterAxis;
    this->afterAxisFactor_ = tilingData_.afterAxisFactor;
    this->InitBaseBuffer(pipe_, tilingData_.indicesFactor, indices, updates, y, tilingData_.singleCol);

    curCoreIndexCount_ =
        (GetBlockIdx() != (tilingData_.usedCoreNumBefore - 1) ? tilingData_.eachCoreIndexCount :
                                                                tilingData_.tailCoreIndexCount);
}

template <typename T, typename U, typename CAST_T, uint32_t castType>
__aicore__ inline void ScatterNdAddSimd<T, U, CAST_T, castType>::ProcessSplitAfter()
{
    if (GetBlockIdx() >= tilingData_.usedCoreNumBefore) {
        return;
    }
    int64_t rowMainDataLen = tilingData_.indicesFactor;
    int64_t rowTailDataLen = tilingData_.indiceTailNum;
    int64_t rowLoopNum = tilingData_.indicesLoopSize;
    int64_t colLoopNum = (GetBlockIdx() == tilingData_.usedCoreNumBefore - 1) ? tilingData_.tailUpdateLoopSize
                                                                              : tilingData_.updateLoopSize;
    int64_t colMainDataLen = tilingData_.afterAxisFactor;
    int64_t colTailDataLen = (GetBlockIdx() == tilingData_.usedCoreNumBefore - 1) ? tilingData_.tailUpdateAxisNum
                                                                                  : tilingData_.updateTailNum;
    for (int64_t rowIdx = 0; rowIdx < rowLoopNum; rowIdx++) {
        int64_t rowDataLen = (rowIdx == rowLoopNum - 1) ? rowTailDataLen : rowMainDataLen;
        this->CopyIndiceInSplitAfter(rowIdx, rowDataLen);
        LocalTensor<U> outOfstLocal = this->outOfstBuf_.template Get<U>();
        if (this->maxScore_ > SORT_HIST_THRESHOLD) {
            this->SortIndices(outOfstLocal, rowDataLen);
            for (int64_t colIdx = 0; colIdx < colLoopNum; colIdx++) {
                int64_t colDataLen = (colIdx == colLoopNum - 1) ? colTailDataLen : colMainDataLen;
                this->CopyUpdatesInSplitAfter(rowIdx, colIdx, rowDataLen, colDataLen);
                event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
                SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                this->ComputeUpdateSum(rowDataLen, colDataLen);
                this->ComputeOutSplitAfter(colIdx, rowDataLen, colDataLen);
            }
            LocalTensor<int32_t> uniqueIdCountLocal = this->uniqueIdCountQue_.template DeQue<int32_t>();
            LocalTensor<uint32_t> updatesOriginIdexLocal = this->updatesOriginIdexQue_.template DeQue<uint32_t>();
            LocalTensor<U> updateSumIdxLocal = this->updateSumIdxQue_.template DeQue<U>();
            this->updatesOriginIdexQue_.template FreeTensor(updatesOriginIdexLocal);
            this->updateSumIdxQue_.template FreeTensor(updateSumIdxLocal);
            this->uniqueIdCountQue_.template FreeTensor(uniqueIdCountLocal);
        } else {
            for (int64_t colIdx = 0; colIdx < colLoopNum; colIdx++) {
                int64_t colDataLen = (colIdx == colLoopNum - 1) ? colTailDataLen : colMainDataLen;
                this->CopyUpdatesInSplitAfter(rowIdx, colIdx, rowDataLen, colDataLen);
                LocalTensor<T> updatesLocal = this->dataQueue_.template DeQue<T>();
                event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
                SetFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
                WaitFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
                this->CopyOutSplitAfter(outOfstLocal, updatesLocal, rowIdx, rowDataLen, colDataLen);
                this->dataQueue_.template FreeTensor(updatesLocal);
            }
        }
    }
}

template <typename T, typename U, typename CAST_T, uint32_t castType>
__aicore__ inline void ScatterNdAddSimd<T, U, CAST_T, castType>::ProcessSplitIndices()
{
    if (GetBlockIdx() >= tilingData_.usedCoreNumBefore) {
        return;
    }

    int64_t colLoopNum = tilingData_.updateLoopSize;
    int64_t colMainDataLen = tilingData_.afterAxisFactor;
    int64_t colTailDataLen = tilingData_.updateTailNum;
    int64_t rowLoopNum = ops::CeilDiv(curCoreIndexCount_, tilingData_.indicesFactor);
    int64_t rowMainDataLen = tilingData_.indicesFactor;
    int64_t rowTailDataLen = curCoreIndexCount_ - tilingData_.indicesFactor * (rowLoopNum - 1);

    for (int64_t rowIdx = 0; rowIdx < rowLoopNum; rowIdx++) {
        int64_t rowDataLen = (rowIdx == rowLoopNum - 1) ? rowTailDataLen : rowMainDataLen;
        this->CopyIndiceInSplitIndices(rowIdx, rowDataLen);
        LocalTensor<U> outOfstLocal = this->outOfstBuf_.template Get<U>();
        if (this->maxScore_ > SORT_HIST_THRESHOLD) {
            this->SortIndices(outOfstLocal, rowDataLen);
            for (int64_t colIdx = 0; colIdx < colLoopNum; colIdx++) {
                int64_t colDataLen = (colIdx == colLoopNum - 1) ? colTailDataLen : colMainDataLen;
                this->CopyUpdatesInSplitIndices(rowIdx, colIdx, rowDataLen, colDataLen);
                // 累加相同索引的updates
                event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
                SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
                this->ComputeUpdateSum(rowDataLen, colDataLen);
                this->ComputeOutSplitIndices(colIdx, rowDataLen, colDataLen);
            }

            //本次行数处理完成,释放资源
            LocalTensor<int32_t> uniqueIdCountLocal = this->uniqueIdCountQue_.template DeQue<int32_t>();
            LocalTensor<uint32_t> updatesOriginIdexLocal = this->updatesOriginIdexQue_.template DeQue<uint32_t>();
            LocalTensor<U> updateSumIdxLocal = this->updateSumIdxQue_.template DeQue<U>();
            this->uniqueIdCountQue_.template FreeTensor(uniqueIdCountLocal);
            this->updatesOriginIdexQue_.template FreeTensor(updatesOriginIdexLocal);
            this->updateSumIdxQue_.template FreeTensor(updateSumIdxLocal);
        } else {
            for (int64_t colIdx = 0; colIdx < colLoopNum; colIdx++) {
                int64_t colDataLen = (colIdx == colLoopNum - 1) ? colTailDataLen : colMainDataLen;
                this->CopyUpdatesInSplitIndices(rowIdx, colIdx, rowDataLen, colDataLen);
                LocalTensor<T> updatesLocal = this->dataQueue_.template DeQue<T>();
                event_t eventIdMte2ToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_MTE3));
                SetFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
                WaitFlag<HardEvent::MTE2_MTE3>(eventIdMte2ToMte3);
                this->CopyOutSplitIndices(outOfstLocal, updatesLocal, rowDataLen, colDataLen, colIdx);
                this->dataQueue_.template FreeTensor(updatesLocal); 
            }
        }
    }
}

template <typename T, typename U, typename CAST_T, uint32_t castType>
__aicore__ inline void ScatterNdAddSimd<T, U, CAST_T, castType>::SingleColAdd(LocalTensor<T> updateSumLocal, int64_t colLen) {
    LocalTensor<T> updatesLocal = dataQueue_.DeQue<T>();
    __local_mem__ selRegType* updatesAddr = (__local_mem__ selRegType*)updatesLocal.GetPhyAddr();
    __local_mem__ selRegType* updateSumAddr = (__local_mem__ selRegType*)updateSumLocal.GetPhyAddr();
    uint32_t vfLen = platform::GetVRegSize() / sizeof(selRegType);
    int32_t loopSize = (colLen + vfLen - 1) / vfLen;
    int32_t idLocation = 0;
    int64_t colLenAlignSize = ops::CeilAlign(colLen * sizeof(selRegType), UB_AGLIN_VALUE) / sizeof(selRegType);
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<selRegType> sumReg;
        AscendC::MicroAPI::RegTensor<selRegType> updateReg;
        uint32_t maskLen = static_cast<uint32_t>(colLen);
        for (uint16_t j = 0; j < static_cast<uint16_t>(loopSize); j++) {
            //TODO: 补齐需要cast场景
            maskReg = AscendC::MicroAPI::UpdateMask<selRegType>(maskLen);
            AscendC::MicroAPI::Duplicate(sumReg, (selRegType)0, zeroMask);
            AscendC::MicroAPI::DataCopy(sumReg, updateSumAddr + j * vfLen)
            AscendC::MicroAPI::DataCopy(updateReg, updatesAddr + j * vfLen)
            AscendC::MicroAPI::Add(sumReg, sumReg, updateReg, maskReg)
            auto updateSumAddrOfst = updateSumAddr + j * vfLen;
            AscendC::MicroAPI::DataCopy(updateSumAddrOfst, sumReg, maskReg);
        }
    }
}

template <typename T, typename U, typename CAST_T, uint32_t castType>
__aicore__ inline void ScatterNdAddSimd<T, U, CAST_T, castType>::CopyOutSingleCol(LocalTensor<T> outLocal, int64_t outOffset, int64_t colLen)
{
    if constexpr (IsSameType<T, bool>::value) {
        SetAtomicMax<int8_t>();
        CopyOut<bool>(yGm_[outOfset], outLocal, colLen);
        SetAtomicNone();
    } else {
        SetAtomicAdd<T>();
        CopyOut<T>(yGm_[outOfset], outLocal, colLen);
        SetAtomicNone();
    }
}

template <typename T, typename U, typename CAST_T, uint32_t castType>
__aicore__ inline void ScatterNdAddSimd<T, U, CAST_T, castType>::ComputeSortInOutSingleCol(
    int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen)
{
    //TODO: rowIdx 改为indicesOffset， splitAfter和SplitBefore通用 colIdx 同理
    int64_t indicesOffset = GetBlockIdx() * eachCoreIndexCount_ + rowIdx * indicesFactor_;
    event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
    SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
    WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);

    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    LocalTensor<int32_t> uniqueIdCountLocal = uniqueIdCountQue_.DeQue<int32_t>();
    LocalTensor<uint32_t> updatesOriginIdexLocal = updatesOriginIdexQue_.DeQue<uint32_t>();
    LocalTensor<U> ofstLocal = updateSumIdxQue_.DeQue<U>();
    int32_t idLocation = 0;
    for (int32_t i = 0; i < uniqueIdNum_; i++) {
        LocalTensor<T> updateSumLocal = updateSumQue_.AllocTensor<T>();
        int64_t updatesOffset = rowOfset + colIdx * afterAxisFactor_;
        AscendC::Duplicate<T>(updateSumLocal, 0, colLen);
        int32_t idRepeatTimes = uniqueIdCountLocal(i);
        for (int32_t k = 0; k < idRepeatTimes; k++) {
            int64_t rowOffset = indicesOffset * tilingData_.afterAxis;
            // 兼容splitAfter
            int64_t curOffset = updatesOffset + updatesOriginIdexLocal(idLocation) * tilingData_.afterAxis;
            CopyInUpdates(updatesOffset, 1, colLen);
            SingleColAdd(updateSumLocal, colLen);
            idLocation += 1;
        }
        updateSumQue_.EnQue(updateSumLocal);
        int64_t outOffset = ofstLocal(i) * afterAxis_  + colIdx * afterAxisFactor_;
        LocalTensor<T> outLocal = updateSumQue_.DeQue();
        CopyOutSingleCol(outLocal, outOffset, colLen);
        updateSumQue_.FreeTensor(outLocal);
    }
    updatesOriginIdexQue_.EnQue(updatesOriginIdexLocal);
    uniqueIdCountQue_.EnQue(uniqueIdCountLocal);
    updateSumIdxQue_.EnQue(ofstLocal);
}

template <typename T, typename U, typename CAST_T, uint32_t castType>
__aicore__ inline void ScatterNdAddSimd<T, U, CAST_T, castType>::CopyInAndOutSingleCol(LocalTensor<U> outOffsetLocal, int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen)
{
    for (int32_t i = 0; i < rowLen; i++) {
        int64_t indicesOfset = rowIdx * indicesFactor_ + i;
        int64_t updateOffset = indicesOfset * afterAxis_ + colIdx * afterAxisFactor_;
        CopyInUpdates(updatesOffset, 1, colLen);
        LocalTensor<T> dataLocal = dataQueue_.Deque();
        int64_t outOffset = outOffsetLocal(i) * afterAxis_ + colIdx * afterAxisFactor_;
        CopyOutSingleCol(dataLocal, outOffset, colLen);
        dataQueue_.FreeTensor(dataLocal);
    }
}

template <typename T, typename U, typename CAST_T, uint32_t castType>
__aicore__ inline void ScatterNdAddSimd<T, U, CAST_T, castType>::ProcessSplitIndicesSingleCol()
{
    if (GetBlockIdx() >= tilingData_.usedCoreNumBefore) {
        return;
    }

    int64_t colLoopNum = tilingData_.updateLoopSize;
    int64_t colMainDataLen = tilingData_.afterAxisFactor;
    int64_t colTailDataLen = tilingData_.updateTailNum;
    int64_t rowLoopNum = ops::CeilDiv(curCoreIndexCount_, tilingData_.indicesFactor);
    int64_t rowMainDataLen = tilingData_.indicesFactor;
    int64_t rowTailDataLen = curCoreIndexCount_ - tilingData_.indicesFactor * (rowLoopNum - 1);

    for (int64_t rowIdx = 0; rowIdx < rowLoopNum; rowIdx++) {
        int64_t rowDataLen = (rowIdx == rowLoopNum - 1) ? rowTailDataLen : rowMainDataLen;
        this->CopyIndiceInSplitIndices(rowIdx, rowDataLen);
        LocalTensor<U> outOfstLocal = this->outOfstBuf_.template Get<U>();
        if (this->maxScore_ > SORT_HIST_THRESHOLD) {
            this->SortIndices(outOfstLocal, rowDataLen);
            for (int64_t colIdx = 0; colIdx < colLoopNum; colIdx++) {
                int64_t colLen = (colIdx == colLoopNum - 1) ? colTailDataLen : colMainDataLen;
                ComputeSortInOutSingleCol(rowIdx, colIdx, rowLen, colLen);
            }
            LocalTensor<int32_t> uniqueIdCountLocal = this->uniqueIdCountQue_.template DeQue<int32_t>();
            LocalTensor<uint32_t> updatesOriginIdexLocal = this->updatesOriginIdexQue_.template DeQue<uint32_t>();
            LocalTensor<U> updateSumIdxLocal = this->updateSumIdxQue_.template DeQue<U>();
            this->uniqueIdCountQue_.template FreeTensor(uniqueIdCountLocal);
            this->updatesOriginIdexQue_.template FreeTensor(updatesOriginIdexLocal);
            this->updateSumIdxQue_.template FreeTensor(updateSumIdxLocal);
        } else {
            for (int64_t colIdx = 0; colIdx < colLoopNum; colIdx++) {
                int64_t colDataLen = (colIdx == colLoopNum - 1) ? colTailDataLen : colMainDataLen;
                CopyInAndOutSingleCol(outOfstLocal, rowIdx, colIdx, rowLen, colLen)
            }
        }
    }
}

template <typename T, typename U, typename CAST_T, uint32_t castType>
__aicore__ inline void ScatterNdAddSimd<T, U, CAST_T, castType>::Process()
{
    LocalTensor<U> strideLocal = this->strideBuf_.template Get<U>();
    for (int32_t i = 0; i < MAX_RANK_COUNT; i++) {
        strideLocal(i) = tilingData_.strideList[i];
    }

    if (tilingData_.isSplitAfterAxis == 1) {
        ProcessSplitAfter();
    } else {
        if (tilingData_.singleCol) {
            ProcessSplitIndicesSingleCol();
        } else {
            ProcessSplitIndices();
        }
    }
}
} // namespace ScatterNdAdd
#endif // SCATTER_ND_ADD_SIMD_H