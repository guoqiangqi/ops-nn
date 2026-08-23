/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_APPLY_CAME_PART1_COMMON_H
#define OPS_NN_APPLY_CAME_PART1_COMMON_H

#include "kernel_operator.h"

namespace ApplyCamePart1 {
using namespace AscendC;

__aicore__ inline bool HasApplyCamePart1Tail(int64_t value, int64_t tileSize) { return value % tileSize != 0; }

__aicore__ inline void AddEpsApplyCamePart1(LocalTensor<float> values, float eps, int64_t mLoopIdx,
                                            int64_t mLoopNumCore, bool hasColumnTail, int64_t mTailCoreNum,
                                            int64_t mNormalCoreNum, int64_t curRepeatTimes)
{
    constexpr int64_t tileSize = 64;
    if (mLoopIdx == (mLoopNumCore - 1) && hasColumnTail) {
        const int64_t tailCount = (mTailCoreNum > 0) ? mTailCoreNum : mNormalCoreNum - (mLoopNumCore - 1) * tileSize;
        if (tailCount < 8) {
            event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
            SetFlag<HardEvent::V_S>(eventIdVToS);
            WaitFlag<HardEvent::V_S>(eventIdVToS);
            for (int64_t i = 0; i < curRepeatTimes; ++i) {
                const int64_t rowOffset = i * tileSize;
                for (int64_t j = 0; j < tailCount; ++j) {
                    values.SetValue(rowOffset + j, values.GetValue(rowOffset + j) + eps);
                }
            }
        } else {
            for (int64_t i = 0; i < curRepeatTimes; ++i) {
                Adds(values[i * tileSize], values[i * tileSize], eps, static_cast<uint16_t>(tailCount));
            }
        }
    } else {
        Adds(values, values, eps, curRepeatTimes * tileSize);
    }
}

__aicore__ inline void CompensatedAccumulateApplyCamePart1(LocalTensor<float> values, LocalTensor<float> accumulator,
                                                           LocalTensor<float> compensation, LocalTensor<float> work,
                                                           uint64_t count)
{
    Adds(work, accumulator, static_cast<float>(0), count);
    PipeBarrier<PIPE_V>();
    Sub(compensation, values, compensation, count);
    PipeBarrier<PIPE_V>();
    Add(accumulator, accumulator, compensation, count);
    PipeBarrier<PIPE_V>();
    Sub(work, accumulator, work, count);
    PipeBarrier<PIPE_V>();
    Sub(compensation, work, compensation, count);
}

template <typename Op>
__aicore__ inline void ProcessApplyCamePart1(Op& op, int64_t blockIdx, int64_t usedCoreNum, int64_t nCoreNum,
                                             int64_t mCoreNum, int64_t nLoopNormCore, int64_t nLoopTailCore,
                                             int64_t nTailCoreNum, int64_t mLoopNumCore, int64_t onceHandleNum)
{
    if (blockIdx >= usedCoreNum) {
        return;
    }

    if (((blockIdx / mCoreNum) + 1) != nCoreNum) {
        for (int64_t n = 0; n < nLoopNormCore; n++) {
            for (int64_t m = 0; m < mLoopNumCore; m++) {
                op.ProcessTile(n, m, onceHandleNum);
            }
        }
    } else {
        for (int64_t n = 0; n < nLoopTailCore - 1; n++) {
            for (int64_t m = 0; m < mLoopNumCore; m++) {
                op.ProcessTile(n, m, onceHandleNum);
            }
        }

        int64_t nTailCoreLastLoop = nTailCoreNum - (nLoopTailCore - 1) * onceHandleNum;
        for (int64_t m = 0; m < mLoopNumCore; m++) {
            op.ProcessTile(nLoopTailCore - 1, m, nTailCoreLastLoop);
        }
    }
}

template <typename T>
__aicore__ inline void CopyInApplyCamePart1Last(GlobalTensor<T>& gmGrad, LocalTensor<T> gradLocal, int64_t nLoopIdx,
                                                int64_t mLoopIdx, int64_t curRepeatTimes, int64_t mNormalCoreNum,
                                                int64_t mTailCoreNum, int64_t columnCount, int64_t onceHandleNum,
                                                int64_t onceAlignNum, int64_t maxBoundValue, bool unalignedBatch,
                                                int64_t inputBase, LocalTensor<T> scratch)
{
    (void)maxBoundValue;
    const int64_t tailNum = (mTailCoreNum > 0) ? mTailCoreNum : (mNormalCoreNum % onceHandleNum);
    const int64_t blockLength = tailNum * sizeof(T);
    const int64_t alignPadNum = (tailNum + onceAlignNum - 1) / onceAlignNum * onceAlignNum - tailNum;
    const int64_t baseOffset = inputBase + nLoopIdx * onceHandleNum * columnCount + mLoopIdx * onceHandleNum;
    Duplicate(gradLocal, static_cast<T>(0), curRepeatTimes * onceHandleNum);
    event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignPadNum), static_cast<T>(0)};
    if (unalignedBatch) {
        const int64_t alignElems = 32 / sizeof(T);
        const int64_t tileStart = baseOffset;
        const int64_t alignedStart = tileStart / alignElems * alignElems;
        const int64_t shift = tileStart - alignedStart;
        const int64_t tileElems = shift + (curRepeatTimes - 1) * columnCount + tailNum;
        const int64_t blockCount = (tileElems + alignElems - 1) / alignElems;
        for (int64_t block = 0; block < blockCount; ++block) {
            DataCopy(scratch[block * alignElems], gmGrad[alignedStart + block * alignElems], alignElems);
        }
        event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
        for (int64_t i = 0; i < curRepeatTimes; ++i) {
            const int64_t rowOffset = i * onceHandleNum;
            const int64_t scratchRow = shift + i * columnCount;
            for (int64_t j = 0; j < tailNum; ++j) {
                gradLocal.SetValue(rowOffset + j, scratch.GetValue(scratchRow + j));
            }
        }
        PipeBarrier<PIPE_ALL>();
        return;
    }
    for (int64_t i = 0; i < curRepeatTimes; i++) {
        const int64_t rowOffset = i * onceHandleNum;
        if (unalignedBatch) {
            const int64_t rowBase = baseOffset + i * columnCount;
            const int64_t alignElems = 32 / sizeof(T);
            const int64_t alignedBase = rowBase / alignElems * alignElems;
            const int64_t shift = rowBase - alignedBase;
            const int64_t copyElems = shift + tailNum;
            const int64_t copyBlockCount = (copyElems + alignElems - 1) / alignElems;
            for (int64_t block = 0; block < copyBlockCount; ++block) {
                DataCopy(scratch[block * alignElems], gmGrad[alignedBase + block * alignElems], alignElems);
            }
            event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
            WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
            for (int64_t j = 0; j < tailNum; ++j) {
                gradLocal.SetValue(rowOffset + j, scratch.GetValue(shift + j));
            }
            PipeBarrier<PIPE_ALL>();
        } else if (tailNum < onceAlignNum) {
            for (int64_t j = 0; j < tailNum; ++j) {
                gradLocal.SetValue(rowOffset + j, gmGrad.GetValue(baseOffset + i * columnCount + j));
            }
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(blockLength), 0, 0, 0};
            DataCopyPad(gradLocal[rowOffset], gmGrad[baseOffset + i * columnCount], copyParams, padParams);
        }
    }
}

template <typename T>
__aicore__ inline void CopyInApplyCamePart1Normal(GlobalTensor<T>& gmGrad, LocalTensor<T> gradLocal, int64_t nLoopIdx,
                                                  int64_t mLoopIdx, int64_t curRepeatTimes, int64_t mNormalCoreNum,
                                                  int64_t columnCount, int64_t onceHandleNum, int64_t maxBoundValue,
                                                  bool unalignedBatch, int64_t inputBase, LocalTensor<T> scratch)
{
    (void)mNormalCoreNum;
    const int64_t srcStride = (columnCount - onceHandleNum) * sizeof(T);
    const int64_t blockLength = onceHandleNum * sizeof(T);
    const int64_t baseOffset = inputBase + nLoopIdx * onceHandleNum * columnCount + mLoopIdx * onceHandleNum;
    if (unalignedBatch) {
        for (int64_t i = 0; i < curRepeatTimes; ++i) {
            const int64_t rowBase = baseOffset + i * columnCount;
            const int64_t alignElems = 32 / sizeof(T);
            const int64_t alignedBase = rowBase / alignElems * alignElems;
            const int64_t shift = rowBase - alignedBase;
            const int64_t copyElems = shift + onceHandleNum;
            const int64_t copyBlockCount = (copyElems + alignElems - 1) / alignElems;
            for (int64_t block = 0; block < copyBlockCount; ++block) {
                DataCopy(scratch[block * alignElems], gmGrad[alignedBase + block * alignElems], alignElems);
            }
            event_t eventIdMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
            SetFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
            WaitFlag<HardEvent::MTE2_S>(eventIdMte2ToS);
            for (int64_t j = 0; j < onceHandleNum; ++j) {
                gradLocal.SetValue(i * onceHandleNum + j, scratch.GetValue(shift + j));
            }
        }
        PipeBarrier<PIPE_ALL>();
    } else if (srcStride > maxBoundValue) {
        for (int64_t i = 0; i < curRepeatTimes; i++) {
            DataCopyParams copyParams{static_cast<uint16_t>(1), static_cast<uint16_t>(blockLength),
                                      static_cast<uint16_t>(0), static_cast<uint16_t>(0)};
            DataCopyPadParams padParams{false, 0, 0, 0};
            DataCopyPad(gradLocal[i * onceHandleNum], gmGrad[baseOffset + i * columnCount], copyParams, padParams);
        }
    } else {
        DataCopyParams copyParams{static_cast<uint16_t>(curRepeatTimes), static_cast<uint16_t>(blockLength),
                                  static_cast<uint16_t>(srcStride), static_cast<uint16_t>(0)};
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyPad(gradLocal, gmGrad[baseOffset], copyParams, padParams);
    }
}

__aicore__ inline void ComputeRApplyCamePart1(TQue<QuePosition::VECOUT, 1>& sumGradRQueue, int64_t curRepeatTimes,
                                              LocalTensor<float> accuComTmpUb, int64_t onceHandleNum)
{
    LocalTensor<float> sumGradRLocal = sumGradRQueue.AllocTensor<float>();
    int64_t activeWidth = onceHandleNum;
    const uint8_t repeatStride = static_cast<uint8_t>(onceHandleNum / 8);
    const BinaryRepeatParams repeatParams{1, 1, 1, repeatStride, repeatStride, repeatStride};
    while (activeWidth > 8) {
        const int64_t rightWidth = activeWidth / 2;
        PipeBarrier<PIPE_V>();
        Add(accuComTmpUb, accuComTmpUb, accuComTmpUb[rightWidth], static_cast<uint64_t>(rightWidth),
            static_cast<uint8_t>(curRepeatTimes), repeatParams);
        activeWidth = rightWidth;
    }
    PipeBarrier<PIPE_V>();
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    for (int64_t row = 0; row < curRepeatTimes; ++row) {
        const int64_t rowOffset = row * onceHandleNum;
        float left = accuComTmpUb.GetValue(rowOffset);
        float right = accuComTmpUb.GetValue(rowOffset + 4);
        accuComTmpUb.SetValue(rowOffset, left + right);
        left = accuComTmpUb.GetValue(rowOffset + 1);
        right = accuComTmpUb.GetValue(rowOffset + 5);
        accuComTmpUb.SetValue(rowOffset + 1, left + right);
        left = accuComTmpUb.GetValue(rowOffset + 2);
        right = accuComTmpUb.GetValue(rowOffset + 6);
        accuComTmpUb.SetValue(rowOffset + 2, left + right);
        left = accuComTmpUb.GetValue(rowOffset + 3);
        right = accuComTmpUb.GetValue(rowOffset + 7);
        accuComTmpUb.SetValue(rowOffset + 3, left + right);
        left = accuComTmpUb.GetValue(rowOffset);
        right = accuComTmpUb.GetValue(rowOffset + 2);
        accuComTmpUb.SetValue(rowOffset, left + right);
        left = accuComTmpUb.GetValue(rowOffset + 1);
        right = accuComTmpUb.GetValue(rowOffset + 3);
        accuComTmpUb.SetValue(rowOffset + 1, left + right);
        sumGradRLocal.SetValue(row, accuComTmpUb.GetValue(rowOffset) + accuComTmpUb.GetValue(rowOffset + 1));
    }
    PipeBarrier<PIPE_ALL>();
    sumGradRQueue.EnQue<float>(sumGradRLocal);
}

__aicore__ inline void CopyOutSumGradRWorkspaceApplyCamePart1(TQue<QuePosition::VECOUT, 1>& sumGradRQueue,
                                                              GlobalTensor<float>& workspaceSumGradR, int64_t nLoopIdx,
                                                              int64_t curRepeatTimes, int64_t mCoreNum,
                                                              int64_t nLoopNormCore, int64_t onceHandleNum)
{
    LocalTensor<float> sumGradRLocal = sumGradRQueue.DeQue<float>();
    if (curRepeatTimes < onceHandleNum) {
        event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventIdVToS);
        WaitFlag<HardEvent::V_S>(eventIdVToS);
        for (int64_t i = curRepeatTimes; i < onceHandleNum; ++i) {
            sumGradRLocal.SetValue(i, static_cast<float>(0));
        }
    }
    const int64_t nCoreIdx = GetBlockIdx() / mCoreNum;
    const int64_t mCoreIdx = GetBlockIdx() % mCoreNum;
    const int64_t partialIdx = (nCoreIdx * nLoopNormCore + nLoopIdx) * mCoreNum + mCoreIdx;
    DataCopy(workspaceSumGradR[partialIdx * onceHandleNum], sumGradRLocal, onceHandleNum);
    sumGradRQueue.FreeTensor(sumGradRLocal);
}

__aicore__ inline void ComputeCApplyCamePart1(TQue<QuePosition::VECOUT, 1>& sumGradCQueue, int64_t curRepeatTimes,
                                              LocalTensor<float> gradSqrtTmpUb, int64_t mCoreNum, int64_t nCoreNum,
                                              int64_t onceHandleNum)
{
    LocalTensor<float> sumGradCLocal = sumGradCQueue.AllocTensor<float>();
    if (((GetBlockIdx() / mCoreNum + 1) == nCoreNum) && (curRepeatTimes < onceHandleNum)) {
        PipeBarrier<PIPE_V>();
        Duplicate(gradSqrtTmpUb[onceHandleNum * curRepeatTimes], static_cast<float>(0),
                  (onceHandleNum - curRepeatTimes) * onceHandleNum);
    }
    for (int32_t i = 1; i < onceHandleNum; i *= 2) {
        PipeBarrier<PIPE_V>();
        Add(gradSqrtTmpUb[0], gradSqrtTmpUb[onceHandleNum * onceHandleNum / 2 / i], gradSqrtTmpUb[0],
            onceHandleNum * onceHandleNum / 2 / i);
    }
    PipeBarrier<PIPE_V>();
    Adds(sumGradCLocal, gradSqrtTmpUb, static_cast<float>(0), onceHandleNum);
    sumGradCQueue.EnQue<float>(sumGradCLocal);
}

__aicore__ inline void BinaryReduceRowsApplyCamePart1(LocalTensor<float> values, int64_t rowCount, int64_t rowWidth)
{
    int64_t activeRows = rowCount;
    while (activeRows > 1) {
        const int64_t rightRows = (activeRows + 1) / 2;
        const int64_t pairRows = activeRows - rightRows;
        if (pairRows > 0) {
            PipeBarrier<PIPE_ALL>();
            Add(values, values[rightRows * rowWidth], values, pairRows * rowWidth);
        }
        activeRows = rightRows;
    }
    PipeBarrier<PIPE_ALL>();
}

__aicore__ inline void CompensatedReduceApplyCamePart1(LocalTensor<float> output, LocalTensor<float> high,
                                                       LocalTensor<float> low, LocalTensor<float> sumTmp,
                                                       LocalTensor<float> recoveredTmp, uint64_t count)
{
    constexpr uint64_t kScalarTail = 8;
    const uint64_t alignedCount = (count + kScalarTail - 1) / kScalarTail * kScalarTail;
    uint64_t currentCount = alignedCount;
    while (currentCount > kScalarTail) {
        const uint64_t leftCount = ((currentCount + 2 * kScalarTail - 1) / (2 * kScalarTail)) * kScalarTail;
        const uint64_t pairCount = currentCount - leftCount;

        Add(sumTmp, high, high[leftCount], pairCount);
        PipeBarrier<PIPE_V>();
        Sub(recoveredTmp, sumTmp, high, pairCount);
        PipeBarrier<PIPE_V>();
        Sub(high[leftCount], high[leftCount], recoveredTmp, pairCount);
        Sub(recoveredTmp, sumTmp, recoveredTmp, pairCount);
        PipeBarrier<PIPE_V>();
        Sub(high, high, recoveredTmp, pairCount);
        PipeBarrier<PIPE_V>();
        Add(high, high, high[leftCount], pairCount);
        Add(low, low, low[leftCount], pairCount);
        PipeBarrier<PIPE_V>();
        Add(low, low, high, pairCount);
        Adds(high, sumTmp, static_cast<float>(0), pairCount);
        PipeBarrier<PIPE_V>();
        currentCount = leftCount;
    }

    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    while (currentCount > 1) {
        const uint64_t rightCount = (currentCount + 1) / 2;
        const uint64_t pairCount = currentCount - rightCount;
        for (uint64_t i = 0; i < pairCount; ++i) {
            const float left = high.GetValue(i);
            const float right = high.GetValue(rightCount + i);
            const float sum = left + right;
            const float split = sum - left;
            const float error = (left - (sum - split)) + (right - split);
            float lowSum = low.GetValue(i) + low.GetValue(rightCount + i);
            lowSum += error;
            high.SetValue(i, sum);
            low.SetValue(i, lowSum);
        }
        currentCount = rightCount;
    }
    Duplicate(output, high.GetValue(0), 1);
    Duplicate(output[kScalarTail], low.GetValue(0), 1);
    PipeBarrier<PIPE_V>();
}

__aicore__ inline void FinishApplyCamePart1Reduction(LocalTensor<float> sumGradRCLocal,
                                                     LocalTensor<float> sumGradCLocal, LocalTensor<float> mComTmpUb,
                                                     int64_t onceHandleNum)
{
    constexpr int64_t kScalarSlotSize = 8;
    LocalTensor<float> high = mComTmpUb;
    LocalTensor<float> low = mComTmpUb[onceHandleNum];
    LocalTensor<float> sumTmp = mComTmpUb[2 * onceHandleNum];
    LocalTensor<float> recoveredTmp = mComTmpUb[3 * onceHandleNum];
    Duplicate(sumGradRCLocal, static_cast<float>(0), 2 * kScalarSlotSize);
    Adds(high, sumGradCLocal, static_cast<float>(0), onceHandleNum);
    Duplicate(low, static_cast<float>(0), onceHandleNum);
    PipeBarrier<PIPE_V>();
    CompensatedReduceApplyCamePart1(sumGradRCLocal, high, low, sumTmp, recoveredTmp, onceHandleNum);
}

__aicore__ inline void InitApplyCamePart1OutputBuffers(
    GlobalTensor<float>& sumGradR, GlobalTensor<float>& sumGradC, GlobalTensor<float>& sumGradRC,
    GlobalTensor<float>& workspaceSumGradR, GlobalTensor<float>& workspaceSumGradRC,
    GlobalTensor<float>& workspaceSumGradRCLow, GlobalTensor<float>& workspaceSumGradC, GM_ADDR sumGradRAddr,
    GM_ADDR sumGradCAddr, GM_ADDR sumGradRCAddr, GM_ADDR workspaceAddr, int64_t mCoreNum, int64_t nLoopNormCore,
    int64_t usedCoreNum, int64_t nLoopTailCore, int64_t mLoopNumCore, int64_t rowTileSize)
{
    sumGradR.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumGradRAddr) +
                             GetBlockIdx() / mCoreNum * rowTileSize * nLoopNormCore);
    sumGradC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumGradCAddr));
    sumGradRC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumGradRCAddr));
    if (mCoreNum <= 0 || usedCoreNum <= 0) {
        return;
    }
    const int64_t nCoreNum = usedCoreNum / mCoreNum;
    const int64_t nLoopCount = (nCoreNum - 1) * nLoopNormCore + nLoopTailCore;
    constexpr int64_t kScalarSlotSize = 8;
    const int64_t rcPartialCount = nLoopCount * mCoreNum * mLoopNumCore;
    const int64_t rPartialCount = nLoopCount * mCoreNum;
    const int64_t rcOffsets = rcPartialCount * kScalarSlotSize + 128 - 1;
    const int64_t rcAlignedCount = rcOffsets / 128 * 128;
    const int64_t rOffsets = rPartialCount * rowTileSize + 128 - 1;
    const int64_t rAlignedCount = rOffsets / 128 * 128;
    workspaceSumGradRC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceAddr));
    workspaceSumGradRCLow.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceAddr) + rcAlignedCount);
    workspaceSumGradR.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceAddr) + 2 * rcAlignedCount);
    workspaceSumGradC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceAddr) + 2 * rcAlignedCount +
                                      rAlignedCount);
}

} // namespace ApplyCamePart1
#endif // OPS_NN_APPLY_CAME_PART1_COMMON_H
