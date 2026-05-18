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
 * \file group_norm_swish_hw1_b16.h
 * \brief
 */

#ifndef GROUP_NORM_SWISH_HW1_B16_H
#define GROUP_NORM_SWISH_HW1_B16_H

#include "group_norm_swish_base.h"

namespace GroupNormSwish {
using namespace AscendC;

template <typename T1, typename T2>
class GroupNormSwishHW1B16 : public GroupNormSwishBase<T1, T2>
{
public:
    __aicore__ inline GroupNormSwishHW1B16(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
        const GroupNormSwishTilingData* tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessPerCore(const int64_t groupNum);
    __aicore__ inline void ComputeOneLoop(const int64_t groupNum);
    __aicore__ inline void AccumulateXandX2OneLoop(const int64_t groupId);
    __aicore__ inline void ComputeOneLoopInner(
        const int64_t groupId, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal);
    __aicore__ inline void ComputeMultipleLoop(const int64_t groupNum);
    __aicore__ inline void ComputeMultipleLoopInner(const int64_t groupBegin, const int64_t groupEnd);
    __aicore__ inline void ComputeMeanAndRstd(const int64_t groupId);
    __aicore__ inline void ComputeMeanAndRstdInner(
        const int64_t groupId, const int64_t loopTimeBegin, const int64_t loopTimeEnd);
    __aicore__ inline void ComputeSumTwoPass(const int64_t num, const int64_t index);
    __aicore__ inline void ComputeGroupNormSwish(
        const int64_t gammaOffset, const float mean, const float rstd, const int64_t calcNum);
    static __simd_vf__ inline void SubSquareVf(
        __ubuf__ float* dstPtr, __ubuf__ float* srcPtr, const float mean, uint32_t calCount);
    __aicore__ inline void SubSquareTemplate(
        const LocalTensor<float>& dstLocal, const LocalTensor<float>& srcLocal, const float mean,
        const int64_t calcNum);
    static __simd_vf__ inline void GroupNormSwishActiveVf(
        __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean, const float rstd,
        const float scaleFactor, uint32_t calCount);
    static __simd_vf__ inline void GroupNormNoSwishVf(
        __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean, const float rstd,
        uint32_t calCount);
    __aicore__ inline void GroupNormSwishTemplate(
        const LocalTensor<float>& xLocal, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal,
        const float mean, const float rstd, const int64_t calcNum);
    static __simd_vf__ inline void SwishActiveInplaceVf(
        __ubuf__ float* xPtr, const float scaleFactor, uint32_t calCount);
    __aicore__ inline void SwishActiveInplaceTemplate(const LocalTensor<float>& xLocal, const int64_t calcNum);
    __aicore__ inline void ComputeEqual(const int64_t groupNum);
    __aicore__ inline void ComputeEqualMeanSameType();
    __aicore__ inline void ComputeEqualRstdSameType();
    __aicore__ inline void ComputeEqualYSameType(const int64_t groupNum);
    __aicore__ inline void ComputeEqualMeanDiffType();
    __aicore__ inline void ComputeEqualRstdDiffType();
    __aicore__ inline void ComputeEqualYDiffType(const int64_t groupNum);

private:
    int32_t loopDTimes = 0;
    int32_t loopDTail = 0;
    int32_t loopGTimes = 0;
    int32_t loopGTail = 0;
    int32_t loopETimes = 0;
    int32_t loopETail = 0;
    int32_t loopENum = 8192;
    int32_t outQueSize = 2048;
    int32_t meanBufSize = 512;
    static constexpr uint32_t oneRepeatSizeB32 = AscendC::GetVecLen() / sizeof(float);
};

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::Init(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
    const GroupNormSwishTilingData* tilingData, TPipe* pipeIn)
{
    if (tilingData->shapeC == tilingData->numGroups) {
        this->tiling = tilingData;
        this->blockIdx = GetBlockIdx();
        this->usedBlock = GetBlockNum();
        this->numRec = float(1.0) / float(this->tiling->numPerGroup);
        this->pipe = pipeIn;

        int64_t xGMOffset = this->blockIdx * this->tiling->groupPerCore;
        this->xGm.SetGlobalBuffer((__gm__ T1*)x + xGMOffset);
        this->gammaGm.SetGlobalBuffer((__gm__ T2*)gamma);
        this->betaGm.SetGlobalBuffer((__gm__ T2*)beta);
        this->yGm.SetGlobalBuffer((__gm__ T1*)y + xGMOffset);
        this->meanGm.SetGlobalBuffer((__gm__ T2*)mean + xGMOffset);
        this->rstdGm.SetGlobalBuffer((__gm__ T2*)rstd + xGMOffset);

        this->pipe->InitBuffer(this->inQueueX, 2, loopENum * sizeof(float));
        this->pipe->InitBuffer(this->x1Buf32, loopENum * sizeof(float));
        this->pipe->InitBuffer(this->x2Buf32, loopENum * sizeof(float));
        this->x1Ub32 = this->x1Buf32.template Get<float>();
        this->x2Ub32 = this->x2Buf32.template Get<float>();
    } else {
        GroupNormSwishBase<T1, T2>::InitGlobal(x, gamma, beta, y, mean, rstd, tilingData, pipeIn);
        outQueSize = 2048;
        // Init TQue
        this->pipe->InitBuffer(this->inQueueGamma, 1, this->tiling->numPerLoop * sizeof(float));
        this->pipe->InitBuffer(this->inQueueBeta, 1, this->tiling->numPerLoop * sizeof(float));
        this->pipe->InitBuffer(this->inQueueX, 1, this->tiling->numPerLoop * sizeof(T1));
        this->pipe->InitBuffer(this->outQueueY, 1, this->tiling->numPerLoop * sizeof(T1));
        this->pipe->InitBuffer(this->outQueueMean, 1, outQueSize * sizeof(float));
        this->pipe->InitBuffer(this->outQueueRstd, 1, outQueSize * sizeof(float));
        // Init TBuf
        this->pipe->InitBuffer(this->x1Buf32, this->tiling->numPerLoop * sizeof(float));
        this->pipe->InitBuffer(this->x2Buf32, this->tiling->numPerLoop * sizeof(float));
        this->pipe->InitBuffer(this->meanBuf32, meanBufSize * 2 * sizeof(float));
        this->pipe->InitBuffer(this->rstdBuf32, meanBufSize * 2 * sizeof(float));
        // Init LocalTensor
        this->x1Ub32 = this->x1Buf32.template Get<float>();
        this->x2Ub32 = this->x2Buf32.template Get<float>();
        this->meanUb = this->meanBuf32.template Get<float>();
        this->rstdUb = this->rstdBuf32.template Get<float>();
        this->meanOut = this->outQueueMean.template AllocTensor<float>();
        this->rstdOut = this->outQueueRstd.template AllocTensor<float>();
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::Process()
{
    if (this->blockIdx >= this->usedBlock) {
        return;
    } else if (this->blockIdx == this->usedBlock - 1) {
        ProcessPerCore(this->tiling->groupLastCore);
    } else {
        ProcessPerCore(this->tiling->groupPerCore);
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ProcessPerCore(const int64_t groupNum)
{
    if (this->tiling->shapeC == this->tiling->numGroups) {
        ComputeEqual(groupNum);
    } else if (this->tiling->shapeD <= this->tiling->numPerLoop && groupNum <= outQueSize) {
        ComputeOneLoop(groupNum);
        this->CastMeanAndRstd(groupNum);
        this->CopyOutMeanAndRstd(groupNum);
    } else {
        loopGTimes = this->CeilDiv(groupNum, outQueSize);
        loopGTail = this->CeilRem(groupNum, outQueSize);
        loopDTimes = this->CeilDiv(this->tiling->shapeD, this->tiling->numPerLoop);
        loopDTail = this->CeilRem(this->tiling->shapeD, this->tiling->numPerLoop);
        ComputeMultipleLoop(groupNum);
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeOneLoop(const int64_t groupNum)
{
    for (int64_t groupId = 0; groupId < groupNum; groupId++) {
        int64_t groupIdGlobal = (this->blockIdx * this->tiling->groupPerCore + groupId) % this->tiling->numGroups;
        this->CopyInGammaAndBeta(groupIdGlobal * this->tiling->shapeD, this->tiling->numPerLoop, this->tiling->shapeD);
        LocalTensor<float> gammaLocal = this->inQueueGamma.template DeQue<float>();
        LocalTensor<float> betaLocal = this->inQueueBeta.template DeQue<float>();
        if constexpr (!std::is_same_v<T2, float>) {
            this->CastGammaAndBeta(gammaLocal, betaLocal, this->tiling->numPerLoop);
        }
        this->CopyInX(groupId * this->tiling->numPerGroup, this->tiling->numPerGroup);
        AccumulateXandX2OneLoop(groupId);
        ComputeOneLoopInner(groupId, gammaLocal, betaLocal);
        this->inQueueGamma.template FreeTensor(gammaLocal);
        this->inQueueBeta.template FreeTensor(betaLocal);
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::AccumulateXandX2OneLoop(const int64_t groupId)
{
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    Cast(this->x1Ub32, xUb, RoundMode::CAST_NONE, this->tiling->numPerGroup);
    PipeBarrier<PIPE_V>();
    this->inQueueX.template FreeTensor(xUb);
    this->ReduceSumCustom(this->meanUb, this->x1Ub32, this->x2Ub32, this->tiling->numPerGroup);
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);

    float mean = this->meanUb(0) + this->meanUb(1);
    mean = mean / this->tiling->numPerGroup;
    SubSquareTemplate(this->x2Ub32, this->x1Ub32, mean, this->tiling->numPerGroup);
    this->ReduceSumCustom(this->rstdUb, this->x2Ub32, this->x2Ub32, this->tiling->numPerGroup);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeOneLoopInner(
    const int64_t groupId, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal)
{
    LocalTensor<T1> yUb = this->outQueueY.template AllocTensor<T1>();
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    float mean = this->meanUb(0) + this->meanUb(1);
    float rstd = this->rstdUb(0) + this->rstdUb(1);
    mean = mean / this->tiling->numPerGroup;
    rstd = rstd / this->tiling->numPerGroup;
    rstd = float(1.0) / sqrt(rstd + this->tiling->epsilon);
    this->meanOut.SetValue(groupId, mean);
    this->rstdOut.SetValue(groupId, rstd);

    GroupNormSwishTemplate(this->x1Ub32, gammaLocal, betaLocal, mean, rstd, this->tiling->shapeD);
    Cast(yUb, this->x1Ub32, this->GetRoundMode(), this->tiling->numPerGroup);
    PipeBarrier<PIPE_V>();
    this->outQueueY.template EnQue(yUb);
    this->CopyOutY(groupId * this->tiling->numPerGroup, this->tiling->numPerGroup);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeMultipleLoop(const int64_t groupNum)
{
    for (int64_t i = 0; i < loopGTimes - 1; i++) {
        ComputeMultipleLoopInner(i * outQueSize, (i + 1) * outQueSize);
        this->CastMeanAndRstd(outQueSize);
        this->CopyOutMeanAndRstdWithOffset(i * outQueSize, outQueSize);
    }
    ComputeMultipleLoopInner(groupNum - loopGTail, groupNum);
    this->CastMeanAndRstd(loopGTail);
    this->CopyOutMeanAndRstdWithOffset(groupNum - loopGTail, loopGTail);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeMultipleLoopInner(
    const int64_t groupBegin, const int64_t groupEnd)
{
    int64_t xOffset, gammaOffset;
    for (int64_t groupId = groupBegin; groupId < groupEnd; groupId++) {
        int64_t groupIdGlobal = (this->blockIdx * this->tiling->groupPerCore + groupId) % this->tiling->numGroups;
        int64_t channelIdGlobal = groupIdGlobal * this->tiling->shapeD;
        ComputeMeanAndRstd(groupId);
        float mean = this->sum[0];
        float rstd = this->sum[1];
        mean = mean / this->tiling->numPerGroup;
        rstd = float(1.0) / sqrt(rstd + this->tiling->epsilon);
        this->meanOut.SetValue(groupId - groupBegin, mean);
        this->rstdOut.SetValue(groupId - groupBegin, rstd);
        for (int64_t i = 0; i < loopDTimes - 1; i++) {
            xOffset = groupId * this->tiling->numPerGroup + i * this->tiling->numPerLoop;
            gammaOffset = channelIdGlobal + i * this->tiling->numPerLoop;
            this->CopyInX(xOffset, this->tiling->numPerLoop);
            ComputeGroupNormSwish(gammaOffset, mean, rstd, this->tiling->numPerLoop);
            this->CopyOutY(xOffset, this->tiling->numPerLoop);
        }
        xOffset = groupId * this->tiling->numPerGroup + (loopDTimes - 1) * this->tiling->numPerLoop;
        gammaOffset = channelIdGlobal + (loopDTimes - 1) * this->tiling->numPerLoop;
        this->CopyInX(xOffset, loopDTail);
        ComputeGroupNormSwish(gammaOffset, mean, rstd, loopDTail);
        this->CopyOutY(xOffset, loopDTail);
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeMeanAndRstd(const int64_t groupId)
{
    this->c[0] = 0;
    this->c[1] = 0;
    this->sum[0] = 0;
    this->sum[1] = 0;
    int64_t loopTimesInterGroup = this->CeilDiv(this->tiling->loopTimes, meanBufSize);
    int64_t loopTailInterGroup = this->CeilRem(this->tiling->loopTimes, meanBufSize);
    for (int64_t i = 0; i < loopTimesInterGroup - 1; i++) {
        ComputeMeanAndRstdInner(groupId, i * meanBufSize, (i + 1) * meanBufSize);
    }
    ComputeMeanAndRstdInner(groupId, this->tiling->loopTimes - loopTailInterGroup, this->tiling->loopTimes);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeMeanAndRstdInner(
    const int64_t groupId, const int64_t loopTimeBegin, const int64_t loopTimeEnd)
{
    for (int64_t i = loopTimeBegin; i < loopTimeEnd - 1; i++) {
        this->CopyInX(groupId * this->tiling->numPerGroup + i * this->tiling->numPerLoop, this->tiling->numPerLoop);
        ComputeSumTwoPass(this->tiling->numPerLoop, i - loopTimeBegin);
    }
    int64_t xOffset = groupId * this->tiling->numPerGroup + (loopTimeEnd - 1) * this->tiling->numPerLoop;
    if (loopTimeEnd == this->tiling->loopTimes) {
        this->CopyInX(xOffset, this->tiling->numTailLoop);
        ComputeSumTwoPass(this->tiling->numTailLoop, loopTimeEnd - 1 - loopTimeBegin);
    } else {
        this->CopyInX(xOffset, this->tiling->numPerLoop);
        ComputeSumTwoPass(this->tiling->numPerLoop, loopTimeEnd - 1 - loopTimeBegin);
    }
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    this->TwoPassSumMulLoop(loopTimeBegin, loopTimeEnd);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeSumTwoPass(const int64_t num, const int64_t index)
{
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    Cast(this->x1Ub32, xUb, RoundMode::CAST_NONE, num);
    PipeBarrier<PIPE_V>();
    this->inQueueX.template FreeTensor(xUb);
    // compute mean
    this->ReduceSumCustom(this->meanUb[index * 2], this->x1Ub32, this->x2Ub32, num);
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    float mean = this->meanUb(index * 2) + this->meanUb(index * 2 + 1);
    mean = mean / num;
    this->meanUb(index * 2) = mean;
    // two-pass
    SubSquareTemplate(this->x2Ub32, this->x1Ub32, mean, num);
    this->ReduceSumCustom(this->rstdUb[index * 2], this->x2Ub32, this->x2Ub32, num);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeGroupNormSwish(
    const int64_t gammaOffset, const float mean, const float rstd, const int64_t calcNum)
{
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    Cast(this->x1Ub32, xUb, RoundMode::CAST_NONE, calcNum);
    PipeBarrier<PIPE_V>();
    this->inQueueX.template FreeTensor(xUb);
    this->CopyInGammaAndBeta(gammaOffset, this->tiling->numPerLoop, calcNum);
    LocalTensor<float> gammaLocal = this->inQueueGamma.template DeQue<float>();
    LocalTensor<float> betaLocal = this->inQueueBeta.template DeQue<float>();
    if constexpr (!std::is_same_v<T2, float>) {
        this->CastGammaAndBeta(gammaLocal, betaLocal, this->tiling->numPerLoop);
    }
    GroupNormSwishTemplate(this->x1Ub32, gammaLocal, betaLocal, mean, rstd, calcNum);
    this->inQueueGamma.template FreeTensor(gammaLocal);
    this->inQueueBeta.template FreeTensor(betaLocal);
    LocalTensor<T1> yUb = this->outQueueY.template AllocTensor<T1>();
    Cast(yUb, this->x1Ub32, this->GetRoundMode(), calcNum);
    PipeBarrier<PIPE_V>();
    this->outQueueY.template EnQue(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::SubSquareTemplate(
    const LocalTensor<float>& dstLocal, const LocalTensor<float>& srcLocal, const float mean, const int64_t calcNum)
{
    __ubuf__ float* dstPtr = (__ubuf__ float*)dstLocal.GetPhyAddr();
    __ubuf__ float* srcPtr = (__ubuf__ float*)srcLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    SubSquareVf(dstPtr, srcPtr, mean, static_cast<uint32_t>(calcNum));
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::GroupNormSwishTemplate(
    const LocalTensor<float>& xLocal, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal,
    const float mean, const float rstd, const int64_t calcNum)
{
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr();
    __ubuf__ float* gammaPtr = (__ubuf__ float*)gammaLocal.GetPhyAddr();
    __ubuf__ float* betaPtr = (__ubuf__ float*)betaLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    if (this->tiling->activateSwish) {
        GroupNormSwishActiveVf(
            xPtr, gammaPtr, betaPtr, mean, rstd, -this->tiling->swishScale, static_cast<uint32_t>(calcNum));
    } else {
        GroupNormNoSwishVf(xPtr, gammaPtr, betaPtr, mean, rstd, static_cast<uint32_t>(calcNum));
    }
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::SwishActiveInplaceTemplate(
    const LocalTensor<float>& xLocal, const int64_t calcNum)
{
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    SwishActiveInplaceVf(xPtr, -this->tiling->swishScale, static_cast<uint32_t>(calcNum));
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeEqual(const int64_t groupNum)
{
    loopETimes = this->CeilDiv(groupNum, loopENum);
    loopETail = this->CeilRem(groupNum, loopENum);
    if constexpr (std::is_same_v<T2, float>) {
        ComputeEqualMeanDiffType();
        ComputeEqualRstdDiffType();
        ComputeEqualYDiffType(groupNum);
    } else {
        ComputeEqualMeanSameType();
        ComputeEqualRstdSameType();
        ComputeEqualYSameType(groupNum);
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeEqualMeanSameType()
{
    int64_t xOffset = 0;
    for (int64_t i = 0; i < loopETimes - 1; i++) {
        LocalTensor<T1> xUb = this->inQueueX.template AllocTensor<T1>();
        DataCopy(xUb, this->xGm[xOffset], loopENum);
        PipeBarrier<PIPE_ALL>();
        this->inQueueX.template EnQue(xUb);
        LocalTensor<T2> meanUb = this->inQueueX.template DeQue<T2>();
        DataCopy(this->meanGm[xOffset], meanUb, loopENum);
        PipeBarrier<PIPE_ALL>();
        this->inQueueX.template FreeTensor(meanUb);
        xOffset += loopENum;
    }
    LocalTensor<T1> xUb = this->inQueueX.template AllocTensor<T1>();
#if __CCE_AICORE__ == 220 or __CCE_AICORE__ == 310
    DataCopyPad(xUb, this->xGm[xOffset], {1, static_cast<uint16_t>(loopETail * sizeof(T1)), 0, 0}, {false, 0, 0, 0});
#else
    int64_t copyNumAlign = this->CeilDiv(loopETail, this->elementsPerBlockT1) * this->elementsPerBlockT1;
    DataCopy(xUb, this->xGm[xOffset], copyNumAlign);
#endif
    PipeBarrier<PIPE_ALL>();
    this->inQueueX.template EnQue(xUb);
    LocalTensor<T2> meanUb = this->inQueueX.template DeQue<T2>();
#if __CCE_AICORE__ == 220 or __CCE_AICORE__ == 310
    DataCopyPad(this->meanGm[xOffset], meanUb, {1, static_cast<uint16_t>(loopETail * sizeof(T1)), 0, 0});
#else
    this->CopyOutWithOutPadT1(this->meanGm[xOffset], meanUb, loopETail);
#endif
    PipeBarrier<PIPE_ALL>();
    this->inQueueX.template FreeTensor(meanUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeEqualMeanDiffType()
{
    int64_t xOffset = 0;
    for (int64_t i = 0; i < loopETimes - 1; i++) {
        LocalTensor<T1> xUb = this->inQueueX.template AllocTensor<T1>();
        DataCopy(xUb[loopENum], this->xGm[xOffset], loopENum);
        PipeBarrier<PIPE_ALL>();
        this->inQueueX.template EnQue(xUb);
        LocalTensor<float> meanUb = this->inQueueX.template DeQue<float>();
        LocalTensor<T1> meanUbFp16 = meanUb.template ReinterpretCast<T1>();
        Cast(meanUb, meanUbFp16[loopENum], RoundMode::CAST_NONE, loopENum);
        PipeBarrier<PIPE_ALL>();
        DataCopy(this->meanGm[xOffset], meanUb, loopENum);
        PipeBarrier<PIPE_ALL>();
        this->inQueueX.template FreeTensor(meanUb);
        xOffset += loopENum;
    }
    LocalTensor<T1> xUb = this->inQueueX.template AllocTensor<T1>();
#if __CCE_AICORE__ == 220 or __CCE_AICORE__ == 310
    DataCopyPad(
        xUb[loopENum], this->xGm[xOffset], {1, static_cast<uint16_t>(loopETail * sizeof(T1)), 0, 0}, {false, 0, 0, 0});
#else
    int64_t copyNumAlign = this->CeilDiv(loopETail, this->elementsPerBlockT1) * this->elementsPerBlockT1;
    DataCopy(xUb[loopENum], this->xGm[xOffset], copyNumAlign);
#endif
    PipeBarrier<PIPE_ALL>();
    this->inQueueX.template EnQue(xUb);
    LocalTensor<float> meanUb = this->inQueueX.template DeQue<float>();
    LocalTensor<T1> meanUbFp16 = meanUb.template ReinterpretCast<T1>();
    Cast(meanUb, meanUbFp16[loopENum], RoundMode::CAST_NONE, loopETail);
    PipeBarrier<PIPE_ALL>();
#if __CCE_AICORE__ == 220 or __CCE_AICORE__ == 310
    DataCopyPad(this->meanGm[xOffset], meanUb, {1, static_cast<uint16_t>(loopETail * sizeof(T2)), 0, 0});
#else
    this->CopyOutWithOutPadT2(this->meanGm[xOffset], meanUb, loopETail);
#endif
    PipeBarrier<PIPE_ALL>();
    this->inQueueX.template FreeTensor(meanUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeEqualRstdSameType()
{
    LocalTensor<float> rstdUb = this->inQueueX.template AllocTensor<float>();
    float rstd = float(1.0) / sqrt(this->tiling->epsilon);
    Duplicate(rstdUb, rstd, loopENum);
    LocalTensor<T2> rstdUbFp16 = rstdUb.template ReinterpretCast<T2>();
    Cast(rstdUbFp16, rstdUb, this->GetRoundMode(), loopENum);
    PipeBarrier<PIPE_ALL>();
    for (int64_t i = 0; i < loopETimes - 1; i++) {
        DataCopy(this->rstdGm[i * loopENum], rstdUbFp16, loopENum);
    }
#if __CCE_AICORE__ == 220 or __CCE_AICORE__ == 310
    DataCopyPad(
        this->rstdGm[(loopETimes - 1) * loopENum], rstdUbFp16,
        {1, static_cast<uint16_t>(loopETail * sizeof(T2)), 0, 0});
#else
    int64_t copyNumAlign = this->CeilDiv(loopETail, this->elementsPerBlockT2) * this->elementsPerBlockT2;
    DataCopy(this->rstdGm[(loopETimes - 1) * loopENum], rstdUbFp16, copyNumAlign);
#endif
    PipeBarrier<PIPE_ALL>();
    this->inQueueX.template FreeTensor(rstdUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeEqualRstdDiffType()
{
    LocalTensor<float> rstdUb = this->inQueueX.template AllocTensor<float>();
    float rstd = float(1.0) / sqrt(this->tiling->epsilon);
    Duplicate(rstdUb, rstd, loopENum);
    PipeBarrier<PIPE_ALL>();
    for (int64_t i = 0; i < loopETimes - 1; i++) {
        DataCopy(this->rstdGm[i * loopENum], rstdUb, loopENum);
    }
#if __CCE_AICORE__ == 220 or __CCE_AICORE__ == 310
    DataCopyPad(
        this->rstdGm[(loopETimes - 1) * loopENum], rstdUb, {1, static_cast<uint16_t>(loopETail * sizeof(T2)), 0, 0});
#else
    int64_t copyNumAlign = this->CeilDiv(loopETail, this->elementsPerBlockT2) * this->elementsPerBlockT2;
    DataCopy(this->rstdGm[(loopETimes - 1) * loopENum], rstdUb, copyNumAlign);
#endif
    PipeBarrier<PIPE_ALL>();
    this->inQueueX.template FreeTensor(rstdUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeEqualYSameType(const int64_t groupNum)
{
    int64_t groupIdGlobal = (this->blockIdx * this->tiling->groupPerCore) % this->tiling->numGroups;
    int64_t movingNum = this->GetMin(this->tiling->numGroups - groupIdGlobal, loopENum);
    int64_t movedNum = 0;
    while (movedNum < groupNum) {
        LocalTensor<T2> xUb = this->inQueueX.template AllocTensor<T2>();
#if __CCE_AICORE__ == 220 or __CCE_AICORE__ == 310
        DataCopyPad(
            xUb, this->betaGm[groupIdGlobal], {1, static_cast<uint16_t>(movingNum * sizeof(T2)), 0, 0},
            {false, 0, 0, 0});
#else
        int64_t copyNumAlign = this->CeilDiv(movingNum, this->elementsPerBlockT2) * this->elementsPerBlockT2;
        DataCopy(xUb, this->betaGm[groupIdGlobal], copyNumAlign);
#endif
        PipeBarrier<PIPE_ALL>();
        if (this->tiling->activateSwish) {
            Cast(this->x1Ub32, xUb, RoundMode::CAST_NONE, movingNum);
            PipeBarrier<PIPE_V>();
            SwishActiveInplaceTemplate(this->x1Ub32, movingNum);
            Cast(xUb, this->x1Ub32, this->GetRoundMode(), movingNum);
            PipeBarrier<PIPE_ALL>();
        }
        LocalTensor<T1> xUbFp16 = xUb.template ReinterpretCast<T1>();
#if __CCE_AICORE__ == 220 or __CCE_AICORE__ == 310
        DataCopyPad(this->yGm[movedNum], xUbFp16, {1, static_cast<uint16_t>(movingNum * sizeof(T2)), 0, 0});
#else
        this->CopyOutWithOutPadT2(this->yGm[movedNum], xUbFp16, movingNum);
#endif
        movedNum += movingNum;
        groupIdGlobal = (groupIdGlobal + movingNum) % this->tiling->numGroups;
        movingNum = this->GetMin(this->tiling->numGroups - groupIdGlobal, loopENum);
        PipeBarrier<PIPE_ALL>();
        this->inQueueX.template FreeTensor(xUb);
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeEqualYDiffType(const int64_t groupNum)
{
    int64_t groupIdGlobal = (this->blockIdx * this->tiling->groupPerCore) % this->tiling->numGroups;
    int64_t movingNum = this->GetMin(this->tiling->numGroups - groupIdGlobal, loopENum);
    int64_t movedNum = 0;
    while (movedNum < groupNum) {
        LocalTensor<T2> xUb = this->inQueueX.template AllocTensor<T2>();
#if __CCE_AICORE__ == 220 or __CCE_AICORE__ == 310
        DataCopyPad(
            xUb, this->betaGm[groupIdGlobal], {1, static_cast<uint16_t>(movingNum * sizeof(T2)), 0, 0},
            {false, 0, 0, 0});
#else
        int64_t copyNumAlign = this->CeilDiv(movingNum, this->elementsPerBlockT2) * this->elementsPerBlockT2;
        DataCopy(xUb, this->betaGm[groupIdGlobal], copyNumAlign);
#endif
        PipeBarrier<PIPE_ALL>();
        if (this->tiling->activateSwish) {
            SwishActiveInplaceTemplate(xUb, movingNum);
        }
        LocalTensor<T1> xUbFp16 = xUb.template ReinterpretCast<T1>();
        Cast(xUbFp16, xUb, this->GetRoundMode(), movingNum);
        PipeBarrier<PIPE_ALL>();
#if __CCE_AICORE__ == 220 or __CCE_AICORE__ == 310
        DataCopyPad(this->yGm[movedNum], xUbFp16, {1, static_cast<uint16_t>(movingNum * sizeof(T1)), 0, 0});
#else
        this->CopyOutWithOutPadT1(this->yGm[movedNum], xUbFp16, movingNum);
#endif
        movedNum += movingNum;
        groupIdGlobal = (groupIdGlobal + movingNum) % this->tiling->numGroups;
        movingNum = this->GetMin(this->tiling->numGroups - groupIdGlobal, loopENum);
        PipeBarrier<PIPE_ALL>();
        this->inQueueX.template FreeTensor(xUb);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::SubSquareVf(
    __ubuf__ float* dstPtr, __ubuf__ float* srcPtr, const float mean, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<float> vSrc0, vSrc1;
    AscendC::MicroAPI::RegTensor<float> vSub0, vSub1;
    AscendC::MicroAPI::RegTensor<float> vSquare0, vSquare1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vSrc0, srcPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vSrc1, srcPtr + offset1);
        AscendC::MicroAPI::Adds(vSub0, vSrc0, -mean, maskFull0);
        AscendC::MicroAPI::Adds(vSub1, vSrc1, -mean, maskFull1);
        AscendC::MicroAPI::Mul(vSquare0, vSub0, vSub0, maskFull0);
        AscendC::MicroAPI::Mul(vSquare1, vSub1, vSub1, maskFull1);
        AscendC::MicroAPI::StoreAlign(dstPtr + offset0, vSquare0, maskFull0);
        AscendC::MicroAPI::StoreAlign(dstPtr + offset1, vSquare1, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::GroupNormSwishActiveVf(
    __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean, const float rstd,
    const float scaleFactor, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<float> vX0, vGamma0, vBeta0, vSub0, vNorm0, vMul0, vY0;
    AscendC::MicroAPI::RegTensor<float> vDenScaled0, vDenExp0, vDen0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vGamma1, vBeta1, vSub1, vNorm1, vMul1, vY1;
    AscendC::MicroAPI::RegTensor<float> vDenScaled1, vDenExp1, vDen1, vOut1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vGamma0, gammaPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vBeta0, betaPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::LoadAlign(vGamma1, gammaPtr + offset1);
        AscendC::MicroAPI::LoadAlign(vBeta1, betaPtr + offset1);
        AscendC::MicroAPI::Adds(vSub0, vX0, -mean, maskFull0);
        AscendC::MicroAPI::Adds(vSub1, vX1, -mean, maskFull1);
        AscendC::MicroAPI::Muls(vNorm0, vSub0, rstd, maskFull0);
        AscendC::MicroAPI::Muls(vNorm1, vSub1, rstd, maskFull1);
        AscendC::MicroAPI::Mul(vMul0, vNorm0, vGamma0, maskFull0);
        AscendC::MicroAPI::Mul(vMul1, vNorm1, vGamma1, maskFull1);
        AscendC::MicroAPI::Add(vY0, vMul0, vBeta0, maskFull0);
        AscendC::MicroAPI::Add(vY1, vMul1, vBeta1, maskFull1);
        AscendC::MicroAPI::Muls(vDenScaled0, vY0, scaleFactor, maskFull0);
        AscendC::MicroAPI::Muls(vDenScaled1, vY1, scaleFactor, maskFull1);
        AscendC::MicroAPI::Exp(vDenExp0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Exp(vDenExp1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vDen0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vDen1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vOut0, vY0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vOut1, vY1, vDen1, maskFull1);
        AscendC::MicroAPI::StoreAlign(xPtr + offset0, vOut0, maskFull0);
        AscendC::MicroAPI::StoreAlign(xPtr + offset1, vOut1, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::GroupNormNoSwishVf(
    __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean, const float rstd,
    uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<float> vX0, vGamma0, vBeta0, vSub0, vNorm0, vMul0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vGamma1, vBeta1, vSub1, vNorm1, vMul1, vOut1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vGamma0, gammaPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vBeta0, betaPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::LoadAlign(vGamma1, gammaPtr + offset1);
        AscendC::MicroAPI::LoadAlign(vBeta1, betaPtr + offset1);
        AscendC::MicroAPI::Adds(vSub0, vX0, -mean, maskFull0);
        AscendC::MicroAPI::Adds(vSub1, vX1, -mean, maskFull1);
        AscendC::MicroAPI::Muls(vNorm0, vSub0, rstd, maskFull0);
        AscendC::MicroAPI::Muls(vNorm1, vSub1, rstd, maskFull1);
        AscendC::MicroAPI::Mul(vMul0, vNorm0, vGamma0, maskFull0);
        AscendC::MicroAPI::Mul(vMul1, vNorm1, vGamma1, maskFull1);
        AscendC::MicroAPI::Add(vOut0, vMul0, vBeta0, maskFull0);
        AscendC::MicroAPI::Add(vOut1, vMul1, vBeta1, maskFull1);
        AscendC::MicroAPI::StoreAlign(xPtr + offset0, vOut0, maskFull0);
        AscendC::MicroAPI::StoreAlign(xPtr + offset1, vOut1, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::SwishActiveInplaceVf(
    __ubuf__ float* xPtr, const float scaleFactor, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<float> vX0, vDenScaled0, vDenExp0, vDen0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vDenScaled1, vDenExp1, vDen1, vOut1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::Muls(vDenScaled0, vX0, scaleFactor, maskFull0);
        AscendC::MicroAPI::Muls(vDenScaled1, vX1, scaleFactor, maskFull1);
        AscendC::MicroAPI::Exp(vDenExp0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Exp(vDenExp1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vDen0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vDen1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vOut0, vX0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vOut1, vX1, vDen1, maskFull1);
        AscendC::MicroAPI::StoreAlign(xPtr + offset0, vOut0, maskFull0);
        AscendC::MicroAPI::StoreAlign(xPtr + offset1, vOut1, maskFull1);
    }
}

} // namespace GroupNormSwish
#endif // GROUP_NORM_SWISH_HW1_B16_H
