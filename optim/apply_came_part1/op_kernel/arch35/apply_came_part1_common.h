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
        for (int64_t i = 0; i < curRepeatTimes; ++i) {
            Adds(values[i * tileSize], values[i * tileSize], eps, static_cast<uint16_t>(tailCount));
        }
    } else {
        Adds(values, values, eps, curRepeatTimes * tileSize);
    }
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
                                                int64_t onceAlignNum, int64_t maxBoundValue)
{
    (void)maxBoundValue;
    const int64_t tailNum = (mTailCoreNum > 0) ? mTailCoreNum : (mNormalCoreNum % onceHandleNum);
    const int64_t blockLength = tailNum * sizeof(T);
    const int64_t alignPadNum = (tailNum + onceAlignNum - 1) / onceAlignNum * onceAlignNum - tailNum;
    const int64_t baseOffset = nLoopIdx * onceHandleNum * columnCount + mLoopIdx * onceHandleNum;
    Duplicate(gradLocal, static_cast<T>(0), curRepeatTimes * onceHandleNum);
    event_t eventIdVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
    SetFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    WaitFlag<HardEvent::V_MTE2>(eventIdVToMte2);
    DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(alignPadNum), static_cast<T>(0)};
    for (int64_t i = 0; i < curRepeatTimes; i++) {
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(blockLength), 0, 0, 0};
        DataCopyPad(gradLocal[i * onceHandleNum], gmGrad[baseOffset + i * columnCount], copyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void CopyInApplyCamePart1Normal(GlobalTensor<T>& gmGrad, LocalTensor<T> gradLocal, int64_t nLoopIdx,
                                                  int64_t mLoopIdx, int64_t curRepeatTimes, int64_t mNormalCoreNum,
                                                  int64_t columnCount, int64_t onceHandleNum, int64_t maxBoundValue)
{
    (void)mNormalCoreNum;
    const int64_t srcStride = (columnCount - onceHandleNum) * sizeof(T);
    const int64_t blockLength = onceHandleNum * sizeof(T);
    const int64_t baseOffset = nLoopIdx * onceHandleNum * columnCount + mLoopIdx * onceHandleNum;
    if (srcStride > maxBoundValue) {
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
        DataCopyPad(gradLocal, gmGrad[nLoopIdx * onceHandleNum * columnCount + mLoopIdx * onceHandleNum], copyParams,
                    padParams);
    }
}

__aicore__ inline void ComputeRApplyCamePart1(TQue<QuePosition::VECOUT, 1>& sumGradRQueue, int64_t curRepeatTimes,
                                              LocalTensor<float> accuComTmpUb, int64_t onceHandleNum)
{
    LocalTensor<float> sumGradRLocal = sumGradRQueue.AllocTensor<float>();
    PipeBarrier<PIPE_V>();
    uint64_t maskOfRed = onceHandleNum;
    uint64_t repeatTimesOfRed = curRepeatTimes;
    uint8_t dstRepStrideOfRed = 1;
    uint8_t srcBlkStrideOfRed = 1;
    uint8_t srcRepStrideOfRed = 8;
    WholeReduceSum<float>(sumGradRLocal, accuComTmpUb, maskOfRed, repeatTimesOfRed, dstRepStrideOfRed,
                          srcBlkStrideOfRed, srcRepStrideOfRed);
    sumGradRQueue.EnQue<float>(sumGradRLocal);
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

__aicore__ inline void ReduceSumApplyCamePart1(LocalTensor<float> dst, LocalTensor<float> src, LocalTensor<float> work,
                                               int64_t count)
{
    PipeBarrier<PIPE_V>();
    ReduceSum(dst, src, work, count);
}

__aicore__ inline void ResetApplyCamePart1ReductionBuffers(LocalTensor<float> accuComTmpUb,
                                                           LocalTensor<float> mComTmpUb, int64_t curRepeatTimes,
                                                           int64_t onceHandleNum)
{
    PipeBarrier<PIPE_V>();
    Duplicate(accuComTmpUb, static_cast<float>(0), curRepeatTimes * onceHandleNum);
    Duplicate(mComTmpUb, static_cast<float>(0), onceHandleNum);
}

__aicore__ inline void FinishApplyCamePart1Reduction(LocalTensor<float> sumGradRCLocal,
                                                     LocalTensor<float> sumGradCLocal, LocalTensor<float> mComTmpUb,
                                                     int64_t onceHandleNum)
{
    PipeBarrier<PIPE_V>();
    ReduceSumApplyCamePart1(sumGradRCLocal, sumGradCLocal, mComTmpUb, onceHandleNum);
}

__aicore__ inline void InitApplyCamePart1OutputBuffers(
    GlobalTensor<float>& sumGradR, GlobalTensor<float>& sumGradC, GlobalTensor<float>& sumGradRC,
    GlobalTensor<float>& workspaceSumGradRC, GlobalTensor<float>& workspaceSumGradC, GM_ADDR sumGradRAddr,
    GM_ADDR sumGradCAddr, GM_ADDR sumGradRCAddr, GM_ADDR workspaceAddr, int64_t mCoreNum, int64_t nLoopNormCore,
    int64_t usedCoreNum, int64_t nLoopTailCore, int64_t mLoopNumCore, int64_t rowTileSize)
{
    sumGradR.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumGradRAddr) +
                             GetBlockIdx() / mCoreNum * rowTileSize * nLoopNormCore);
    sumGradC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumGradCAddr));
    sumGradRC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumGradRCAddr));
    workspaceSumGradRC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceAddr));

    const int64_t rcOffsets = ((usedCoreNum - 1) * nLoopNormCore + nLoopTailCore) * mLoopNumCore + 128 - 1;
    workspaceSumGradC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspaceAddr) + rcOffsets / 128 * 128);
}

__aicore__ inline void ClearApplyCamePart1Outputs(GM_ADDR sumGradRAddr, GM_ADDR sumGradCAddr, GM_ADDR sumGradRCAddr,
                                                  int64_t rowCount, int64_t columnCount)
{
    constexpr float kClearValue = 0.0F;
    GlobalTensor<float> sumGradR;
    GlobalTensor<float> sumGradC;
    GlobalTensor<float> sumGradRC;
    sumGradR.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumGradRAddr));
    sumGradC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumGradCAddr));
    sumGradRC.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumGradRCAddr));
    if ((GetBlockIdx() + 1) < GetBlockNum()) {
        InitOutput<float>(sumGradR[rowCount / GetBlockNum() * GetBlockIdx()], rowCount / GetBlockNum(), kClearValue);
    } else {
        InitOutput<float>(sumGradR[rowCount / GetBlockNum() * GetBlockIdx()],
                          rowCount - rowCount / GetBlockNum() * (GetBlockNum() - 1), kClearValue);
    }
    InitOutput<float>(sumGradC, columnCount, kClearValue);
    InitOutput<float>(sumGradRC, 1, kClearValue);
}
} // namespace ApplyCamePart1
#endif // OPS_NN_APPLY_CAME_PART1_COMMON_H
