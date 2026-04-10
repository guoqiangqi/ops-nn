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
 * \file scatter_nd_simd.h
 * \brief simd kernel of scatter_nd_update
 */

#ifndef SCATTER_ND_UPDATE_SIMD_H
#define SCATTER_ND_UPDATE_SIMD_H

#include "scatter_nd_update_common.h"
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "op_kernel/math_util.h"

namespace ScatterNdUpdate {
using namespace AscendC;

template <typename T, typename U>
class ScatterNdUpdateSimd : public ScatterNdUpdateBase<T, U> {
public:
    __aicore__ inline ScatterNdUpdateSimd(const ScatterNdUpdateRegBaseTilingData& tilingData, TPipe& pipe) :
        tilingData_(tilingData), pipe_(pipe) {};
    __aicore__ inline void Init(GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace);
    __aicore__ inline void CopyIndiceInSplitIndices(int64_t rowIdx, int64_t rowLen);
    __aicore__ inline void CopyUpdatesInSplitIndices(int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen);
    __aicore__ inline void CopyOutSplitIndices(int64_t rowLen, int64_t colLen, int64_t colIdx);
    __aicore__ inline void CopyOutSplitIndicesWithSort(int64_t rowLen, int64_t colLen, int64_t colIdx);
    __aicore__ inline void ProcessSplitAfter();
    __aicore__ inline void ProcessSplitIndices();
    __aicore__ inline void Process();

private:
    AscendC::GlobalTensor<T> varGm_;
    AscendC::GlobalTensor<U> indicesGm_;
    AscendC::GlobalTensor<T> updatesGm_;
    AscendC::GlobalTensor<T> yGm_;

    TPipe& pipe_;
    const ScatterNdUpdateRegBaseTilingData& tilingData_;

    int64_t curCoreIndexCount_{0};
    uint64_t strideList[MAX_RANK_COUNT];
};

template <typename T, typename U>
__aicore__ inline void ScatterNdUpdateSimd<T, U>::Init(
    GM_ADDR var, GM_ADDR indices, GM_ADDR updates, GM_ADDR y, GM_ADDR workspace)
{
    printf("ScatterNdUpdateSimd: Init started, blockIdx=%d\n", GetBlockIdx());
    varGm_.SetGlobalBuffer((__gm__ T *)(var));
    indicesGm_.SetGlobalBuffer((__gm__ U *)(indices));
    updatesGm_.SetGlobalBuffer((__gm__ T *)(updates));
    yGm_.SetGlobalBuffer((__gm__ T *)(y));
    
    this->indicesFactor_ = tilingData_.indicesFactor;
    this->afterAxis_ = tilingData_.afterAxis;
    this->afterAxisFactor_ = tilingData_.afterAxisFactor;
    this->indexRankSize_ = tilingData_.indexRankSize;
    this->eachCoreAfterAxisCount_ = tilingData_.eachCoreAfterAxisCount;
    this->varInAxis_ = tilingData_.outputStorageShapeSize;
    printf("ScatterNdUpdateSimd: Init parameters - indicesFactor=%d, afterAxis=%d, afterAxisFactor=%d, indexRankSize=%d, eachCoreAfterAxisCount=%d, varInAxis=%d\n", 
           tilingData_.indicesFactor, tilingData_.afterAxis, tilingData_.afterAxisFactor, tilingData_.indexRankSize, tilingData_.eachCoreAfterAxisCount, tilingData_.outputStorageShapeSize);
    this->InitBaseBuffer(pipe_, tilingData_.indicesFactor, indices, updates, y);

    curCoreIndexCount_ = (GetBlockIdx() != (tilingData_.usedCoreNumBefore - 1) ? tilingData_.eachCoreIndexCount :
                                                                                 tilingData_.tailCoreIndexCount);
    printf("ScatterNdUpdateSimd: Init completed, curCoreIndexCount=%d, usedCoreNumBefore=%d\n", curCoreIndexCount_, tilingData_.usedCoreNumBefore);
}

template <typename T, typename U>
__aicore__ inline void ScatterNdUpdateSimd<T, U>::ProcessSplitAfter()
{
    printf("ScatterNdUpdateSimd: ProcessSplitAfter started, blockIdx=%d, usedCoreNumBefore=%d\n", GetBlockIdx(), tilingData_.usedCoreNumBefore);
    if (GetBlockIdx() >= tilingData_.usedCoreNumBefore) {
        printf("ScatterNdUpdateSimd: blockIdx=%d >= usedCoreNumBefore=%d, returning\n", GetBlockIdx(), tilingData_.usedCoreNumBefore);
        return;
    }
     
    int64_t colLoopNum = (GetBlockIdx() == tilingData_.usedCoreNumBefore - 1) ? tilingData_.tailUpdateLoopSize
                                                                              : tilingData_.updateLoopSize;
    int64_t colMainDataLen = tilingData_.afterAxisFactor;
    int64_t colTailDataLen = (GetBlockIdx() == tilingData_.usedCoreNumBefore - 1) ? tilingData_.tailUpdateAxisNum
                                                                                  : tilingData_.updateTailNum;
    int64_t rowMainDataLen = tilingData_.indicesFactor;
    int64_t rowTailDataLen = tilingData_.indiceTailNum;
    int64_t rowLoopNum = tilingData_.indicesLoopSize;
    printf("ScatterNdUpdateSimd: ProcessSplitAfter parameters - colLoopNum=%d, colMainDataLen=%d, colTailDataLen=%d, rowMainDataLen=%d, rowTailDataLen=%d, rowLoopNum=%d\n", 
           colLoopNum, colMainDataLen, colTailDataLen, rowMainDataLen, rowTailDataLen, rowLoopNum);

    for (int64_t rowIdx = 0; rowIdx < rowLoopNum; rowIdx++) {
        int64_t rowDataLen = (rowIdx == rowLoopNum - 1) ? rowTailDataLen : rowMainDataLen;
        printf("ScatterNdUpdateSimd: Processing row %d, rowDataLen=%d\n", rowIdx, rowDataLen);
        this->CopyIndiceInSplitAfter(rowIdx, rowDataLen);
        printf("ScatterNdUpdateSimd: CopyIndiceInSplitAfter completed, maxScore=%f\n", this->maxScore_);
        if (this->maxScore_ > SORT_HIST_THRESHOLD) {
            printf("ScatterNdUpdateSimd: Using sort path, maxScore=%f > threshold=%f\n", this->maxScore_, SORT_HIST_THRESHOLD);
            LocalTensor<U> outOfstLocal = this->outOfstBuf_.template Get<U>();
            this->SortAndComputeUniqueIdx(outOfstLocal, rowDataLen);
            printf("ScatterNdUpdateSimd: SortAndComputeUniqueIdx completed, uniqueIdNum=%d\n", this->uniqueIdNum_);
            for (int64_t colIdx = 0; colIdx < colLoopNum; colIdx++) {
                int64_t colDataLen = (colIdx == colLoopNum - 1) ? colTailDataLen : colMainDataLen;
                printf("ScatterNdUpdateSimd: Processing column %d, colDataLen=%d\n", colIdx, colDataLen);
                this->CopyUpdatesInSplitAfter(rowIdx, colIdx, rowDataLen, colDataLen);
                this->CopyOutSplitAfterWithSort(this->uniqueIdNum_, colDataLen, colIdx);
            }
            LocalTensor<uint32_t> updatesOriginIdexLocal = this->updatesOriginIdexQue_.template DeQue<uint32_t>();
            LocalTensor<int32_t> uniqueIdCountLocal = this->uniqueIdCountQue_.template DeQue<int32_t>();
            this->uniqueIdCountQue_.FreeTensor(uniqueIdCountLocal);
            this->updatesOriginIdexQue_.FreeTensor(updatesOriginIdexLocal);
        } else {
            printf("ScatterNdUpdateSimd: Using unsort path, maxScore=%f <= threshold=%f\n", this->maxScore_, SORT_HIST_THRESHOLD);
            for (int64_t colIdx = 0; colIdx < colLoopNum; colIdx++) {
                int64_t colDataLen = (colIdx == colLoopNum - 1) ? colTailDataLen : colMainDataLen;
                printf("ScatterNdUpdateSimd: Processing column %d, colDataLen=%d\n", colIdx, colDataLen);
                this->CopyUpdatesInSplitAfter(rowIdx, colIdx, rowDataLen, colDataLen);
                this->CopyOutSplitAfter(rowDataLen, colDataLen, colIdx);
            }
        }
    }
    printf("ScatterNdUpdateSimd: ProcessSplitAfter completed\n");
}

template <typename T, typename U>
__aicore__ inline void ScatterNdUpdateSimd<T, U>::CopyIndiceInSplitIndices(int64_t rowIdx, int64_t rowLen)
{
    printf("ScatterNdUpdateSimd: CopyIndiceInSplitIndices started, rowIdx=%d, rowLen=%d\n", rowIdx, rowLen);
    LocalTensor<U> indicesLocal = this->indicesBuf_.template Get<U>();
    LocalTensor<U> outOfstLocal = this->outOfstBuf_.template Get<U>();
    LocalTensor<float> dstLocal = this->maxScoreBuf_.template Get<float>();

    int64_t rankSize = tilingData_.indexRankSize;
    int64_t indicesOfset = GetBlockIdx() * tilingData_.eachCoreIndexCount + rowIdx * tilingData_.indicesFactor;
    printf("ScatterNdUpdateSimd: CopyIndiceInSplitIndices parameters - rankSize=%d, indicesOfset=%d, eachCoreIndexCount=%d, indicesFactor=%d\n", 
           rankSize, indicesOfset, tilingData_.eachCoreIndexCount, tilingData_.indicesFactor);
    this->template CopyIn<U>(indicesLocal, indicesGm_[indicesOfset * rankSize], rowLen * rankSize);
    printf("ScatterNdUpdateSimd: CopyIn completed\n");
    event_t eventIdMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
    SetFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    WaitFlag<HardEvent::MTE2_V>(eventIdMte2ToV);
    printf("ScatterNdUpdateSimd: Event MTE2_V completed\n");
    this->ComputeOutOfset(indicesLocal, outOfstLocal, rowLen, rankSize);
    printf("ScatterNdUpdateSimd: ComputeOutOfset completed\n");
    if constexpr (IsSameType<U, int32_t>::value) {
        IndexStatisticInt32(outOfstLocal, dstLocal, this->maxScore_, rowLen, tilingData_.afterAxis);
        printf("ScatterNdUpdateSimd: IndexStatisticInt32 completed, maxScore=%f\n", this->maxScore_);
    } else {
        IndexStatisticInt64(outOfstLocal, dstLocal, this->maxScore_, rowLen, tilingData_.afterAxis);
        printf("ScatterNdUpdateSimd: IndexStatisticInt64 completed, maxScore=%f\n", this->maxScore_);
    }
    printf("ScatterNdUpdateSimd: CopyIndiceInSplitIndices completed\n");
}

template <typename T, typename U>
__aicore__ inline void ScatterNdUpdateSimd<T, U>::CopyUpdatesInSplitIndices(
    int64_t rowIdx, int64_t colIdx, int64_t rowLen, int64_t colLen)
{
    LocalTensor<T> updatesLocal = this->dataQueue_.template AllocTensor<T>();
    int64_t indicesOfset = GetBlockIdx() * tilingData_.eachCoreIndexCount + rowIdx * tilingData_.indicesFactor;
    DataCopyExtParams copyParams = {static_cast<uint16_t>(rowLen),
                                    static_cast<uint32_t>(colLen * sizeof(T)),
                                    static_cast<uint32_t>((tilingData_.afterAxis - colLen) * sizeof(T)),
                                    static_cast<uint32_t>(0),
                                    static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> updatePadParams = {false, 0, 0, 0};
    int64_t rowOfset = indicesOfset * tilingData_.afterAxis;
    int64_t updatesOfset = rowOfset + colIdx * tilingData_.afterAxisFactor;
    DataCopyPad(updatesLocal, updatesGm_[updatesOfset], copyParams, updatePadParams);
    this->dataQueue_.template EnQue(updatesLocal);
}

template <typename T, typename U>
__aicore__ inline void ScatterNdUpdateSimd<T, U>::CopyOutSplitIndices(
    int64_t rowLen, int64_t colLen, int64_t colIdx)
{
    LocalTensor<T> dataLocal = this->dataQueue_.template DeQue<T>();
    LocalTensor<U> outOfstLocal = this->outOfstBuf_.template Get<U>();
    int64_t colLenAlignSize = Ops::Base::CeilAlign(colLen * sizeof(T), UB_AGLIN_VALUE) / sizeof(T);
    int64_t varInAxis = tilingData_.outputStorageShapeSize;

    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    for (int64_t i = 0; i < rowLen; i++) {
        int64_t indicesValue = outOfstLocal(i);
        int64_t outOfset = indicesValue + colIdx * tilingData_.afterAxisFactor;
 	    if (indicesValue >= 0 && indicesValue < varInAxis) {
 	        this->template CopyOut<T>(yGm_[outOfset], dataLocal[i * colLenAlignSize], colLen);
 	    }
    }
    this->dataQueue_.FreeTensor(dataLocal);
}

template <typename T, typename U>
__aicore__ inline void ScatterNdUpdateSimd<T, U>::CopyOutSplitIndicesWithSort(
    int64_t rowLen, int64_t colLen, int64_t colIdx)
{
    LocalTensor<T> dataLocal = this->dataQueue_.template DeQue<T>();
    LocalTensor<U> sortIndicesLocal = this->sortIndicesQue_.template Get<U>();
    LocalTensor<U> shiftSortLocal = sortIndicesLocal[this->shiftOffset_];
    LocalTensor<uint32_t> updatesOriginIdexLocal = this->updatesOriginIdexQue_.template DeQue<uint32_t>();
    LocalTensor<int32_t> uniqueIdCountLocal = this->uniqueIdCountQue_.template DeQue<int32_t>();
    int64_t colLenAlignSize = Ops::Base::CeilAlign(colLen * sizeof(T), UB_AGLIN_VALUE) / sizeof(T);
    int64_t varInAxis = tilingData_.outputStorageShapeSize;

    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    for (int64_t i = 0; i < rowLen; i++) {
        int32_t uniqueIdx = uniqueIdCountLocal(i);
        int64_t inOfset = updatesOriginIdexLocal(uniqueIdx) * colLenAlignSize;
        int64_t outOfset = shiftSortLocal(uniqueIdx);
        outOfset += colIdx * tilingData_.afterAxisFactor;
        int64_t indicesValue = shiftSortLocal(uniqueIdx);
 	    if (indicesValue >= 0 && indicesValue < varInAxis) {
 	        this->template CopyOut<T>(yGm_[outOfset], dataLocal[inOfset], colLen);
 	    }
    }

    this->uniqueIdCountQue_.FreeTensor(uniqueIdCountLocal);
    this->updatesOriginIdexQue_.FreeTensor(updatesOriginIdexLocal);
    this->dataQueue_.FreeTensor(dataLocal);
}

template <typename T, typename U>
__aicore__ inline void ScatterNdUpdateSimd<T, U>::ProcessSplitIndices()
{
    printf("ScatterNdUpdateSimd: ProcessSplitIndices started, blockIdx=%d, usedCoreNumBefore=%d\n", GetBlockIdx(), tilingData_.usedCoreNumBefore);
    if (GetBlockIdx() >= tilingData_.usedCoreNumBefore) {
        printf("ScatterNdUpdateSimd: blockIdx=%d >= usedCoreNumBefore=%d, returning\n", GetBlockIdx(), tilingData_.usedCoreNumBefore);
        return;
    }
    int64_t rowLoopNum = Ops::Base::CeilDiv(curCoreIndexCount_, tilingData_.indicesFactor);
    int64_t rowMainDataLen = tilingData_.indicesFactor;
    int64_t rowTailDataLen = curCoreIndexCount_ - tilingData_.indicesFactor * (rowLoopNum - 1);
     
    int64_t colLoopNum = tilingData_.updateLoopSize;
    int64_t colMainDataLen = tilingData_.afterAxisFactor;
    int64_t colTailDataLen = tilingData_.updateTailNum;
    printf("ScatterNdUpdateSimd: ProcessSplitIndices parameters - rowLoopNum=%d, rowMainDataLen=%d, rowTailDataLen=%d, colLoopNum=%d, colMainDataLen=%d, colTailDataLen=%d\n", 
           rowLoopNum, rowMainDataLen, rowTailDataLen, colLoopNum, colMainDataLen, colTailDataLen);

    for (int64_t rowIdx = 0; rowIdx < rowLoopNum; rowIdx++) {
        int64_t rowDataLen = (rowIdx == rowLoopNum - 1) ? rowTailDataLen : rowMainDataLen;
        printf("ScatterNdUpdateSimd: Processing row %d, rowDataLen=%d\n", rowIdx, rowDataLen);
        CopyIndiceInSplitIndices(rowIdx, rowDataLen);
        printf("ScatterNdUpdateSimd: CopyIndiceInSplitIndices completed, maxScore=%f\n", this->maxScore_);
        if (this->maxScore_ > SORT_HIST_THRESHOLD) {
            printf("ScatterNdUpdateSimd: Using sort path, maxScore=%f > threshold=%f\n", this->maxScore_, SORT_HIST_THRESHOLD);
            LocalTensor<U> outOfstLocal = this->outOfstBuf_.template Get<U>();
            this->SortAndComputeUniqueIdx(outOfstLocal, rowDataLen);
            printf("ScatterNdUpdateSimd: SortAndComputeUniqueIdx completed, uniqueIdNum=%d\n", this->uniqueIdNum_);
            for (int64_t colIdx = 0; colIdx < colLoopNum; colIdx++) {
                int64_t colDataLen = (colIdx == colLoopNum - 1) ? colTailDataLen : colMainDataLen;
                printf("ScatterNdUpdateSimd: Processing column %d, colDataLen=%d\n", colIdx, colDataLen);
                CopyUpdatesInSplitIndices(rowIdx, colIdx, rowDataLen, colDataLen);
                CopyOutSplitIndicesWithSort(this->uniqueIdNum_, colDataLen, colIdx);
            }
        } else {
            printf("ScatterNdUpdateSimd: Using unsort path, maxScore=%f <= threshold=%f\n", this->maxScore_, SORT_HIST_THRESHOLD);
            for (int64_t colIdx = 0; colIdx < colLoopNum; colIdx++) {
                int64_t colDataLen = (colIdx == colLoopNum - 1) ? colTailDataLen : colMainDataLen;
                printf("ScatterNdUpdateSimd: Processing column %d, colDataLen=%d\n", colIdx, colDataLen);
                CopyUpdatesInSplitIndices(rowIdx, colIdx, rowDataLen, colDataLen);
                CopyOutSplitIndices(rowDataLen, colDataLen, colIdx);
            }
        }
    }
    printf("ScatterNdUpdateSimd: ProcessSplitIndices completed\n");
}

template <typename T, typename U>
__aicore__ inline void ScatterNdUpdateSimd<T, U>::Process()
{
    printf("ScatterNdUpdateSimd: Process started, blockIdx=%d, isSplitAfterAxis=%d\n", GetBlockIdx(), tilingData_.isSplitAfterAxis);
    LocalTensor<U> strideLocal = this->strideBuf_.template Get<U>();
    for (int32_t i = 0; i < MAX_RANK_COUNT; i++) {
        strideLocal(i) = tilingData_.strideList[i];
    }

    if (tilingData_.isSplitAfterAxis == 1) {
        printf("ScatterNdUpdateSimd: Calling ProcessSplitAfter\n");
        ProcessSplitAfter();
    } else {
        printf("ScatterNdUpdateSimd: Calling ProcessSplitIndices\n");
        ProcessSplitIndices();
    }
    printf("ScatterNdUpdateSimd: Process completed\n");
}
}  // namespace ScatterNdUpdate
#endif  // SCATTER_ND_ADD_SIMD_H