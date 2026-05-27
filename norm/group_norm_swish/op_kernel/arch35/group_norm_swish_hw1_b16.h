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

constexpr static AscendC::MicroAPI::CastTrait hw1CastB16ToB32 = {AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr static AscendC::MicroAPI::CastTrait hw1CastB32ToB16 = {AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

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
    __aicore__ inline void AccumulateXandX2OneLoop(const LocalTensor<T1>& xLocal);
    __aicore__ inline void ComputeOneLoopInner(
        const int64_t groupId, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal,
        const LocalTensor<T1>& xLocal);
    __aicore__ inline void ComputeMultipleLoop(const int64_t groupNum);
    __aicore__ inline void ComputeMultipleLoopInner(const int64_t groupBegin, const int64_t groupEnd);
    __aicore__ inline void ComputeMeanAndRstd(const int64_t groupId);
    __aicore__ inline void ComputeMeanAndRstdInner(
        const int64_t groupId, const int64_t loopTimeBegin, const int64_t loopTimeEnd);
    __aicore__ inline void ComputeSumTwoPass(const int64_t num, const int64_t index);
    __aicore__ inline void ComputeGroupNormSwish(
        const int64_t gammaOffset, const float mean, const float rstd, const int64_t calcNum);
    static __simd_vf__ inline void SubSquareReduceWithMeanVf(
        __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr, __ubuf__ float* workPtr, __ubuf__ T1* srcPtr,
        const float numRec, uint32_t calCount);
    __aicore__ inline void SubSquareReduceWithMeanTemplate(
        const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal,
        const LocalTensor<float>& workLocal, const LocalTensor<T1>& srcLocal,
        const float numRec, const int64_t calcNum);
    static __simd_vf__ inline void SubSquareReduceSumWithMeanVf(
        __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr, __ubuf__ float* workPtr, __ubuf__ T1* srcPtr,
        const float numRec, uint32_t calCount);
    __aicore__ inline void SubSquareReduceSumWithMeanTemplate(
        const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal,
        const LocalTensor<float>& workLocal, const LocalTensor<T1>& srcLocal,
        const float numRec, const int64_t calcNum);
    static __simd_vf__ inline void SubSquareVf(
        __ubuf__ float* dstPtr, __ubuf__ float* srcPtr, const float mean, uint32_t calCount);
    __aicore__ inline void SubSquareTemplate(
        const LocalTensor<float>& dstLocal, const LocalTensor<float>& srcLocal, const float mean,
        const int64_t calcNum);
    static __simd_vf__ inline void GroupNormSwishActiveVf(
        __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean, const float rstd,
        const float scaleFactor, uint32_t calCount);
    static __simd_vf__ inline void GroupNormSwishActiveVf(
        __ubuf__ T1* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean,
        const float rstd, const float scaleFactor, uint32_t calCount);
    static __simd_vf__ inline void GroupNormSwishActiveVf(
        __ubuf__ float* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean,
        const float rstd, const float scaleFactor, uint32_t calCount);
    static __simd_vf__ inline void GroupNormNoSwishVf(
        __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean, const float rstd,
        uint32_t calCount);
    static __simd_vf__ inline void GroupNormNoSwishVf(
        __ubuf__ T1* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean,
        const float rstd, uint32_t calCount);
    static __simd_vf__ inline void GroupNormNoSwishVf(
        __ubuf__ float* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean,
        const float rstd, uint32_t calCount);
    __aicore__ inline void GroupNormSwishTemplate(
        const LocalTensor<float>& xLocal, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal,
        const float mean, const float rstd, const int64_t calcNum);
    __aicore__ inline void GroupNormSwishTemplate(
        const LocalTensor<T1>& xLocal, const LocalTensor<T1>& yLocal, const LocalTensor<float>& gammaLocal,
        const LocalTensor<float>& betaLocal, const float mean, const float rstd, const int64_t calcNum);
    __aicore__ inline void GroupNormSwishTemplate(
        const LocalTensor<float>& xLocal, const LocalTensor<T1>& yLocal, const LocalTensor<float>& gammaLocal,
        const LocalTensor<float>& betaLocal, const float mean, const float rstd, const int64_t calcNum);
    static __simd_vf__ inline void GroupNormSwishStatsVf(
        __ubuf__ T1* yPtr, __ubuf__ T1* xPtr, __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr,
        __ubuf__ float* meanOutPtr, __ubuf__ float* rstdOutPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr,
        uint32_t outOffset, const float numRec, const float epsilon, const float scaleFactor, uint32_t calCount);
    static __simd_vf__ inline void GroupNormNoSwishStatsVf(
        __ubuf__ T1* yPtr, __ubuf__ T1* xPtr, __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr,
        __ubuf__ float* meanOutPtr, __ubuf__ float* rstdOutPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr,
        uint32_t outOffset, const float numRec, const float epsilon, uint32_t calCount);
    __aicore__ inline void GroupNormSwishStatsTemplate(
        const LocalTensor<T1>& xLocal, const LocalTensor<T1>& yLocal, const LocalTensor<float>& meanLocal,
        const LocalTensor<float>& rstdLocal, const LocalTensor<float>& meanOutLocal,
        const LocalTensor<float>& rstdOutLocal, const LocalTensor<float>& gammaLocal,
        const LocalTensor<float>& betaLocal, const int64_t outOffset, const int64_t calcNum);
    static __simd_vf__ inline void StoreScalarVf(__ubuf__ float* dstPtr, uint32_t offset, const float value);
    __aicore__ inline void StoreScalarTemplate(
        const LocalTensor<float>& dstLocal, const int64_t offset, const float value);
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
        LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
        AccumulateXandX2OneLoop(xUb);
        ComputeOneLoopInner(groupId, gammaLocal, betaLocal, xUb);
        this->inQueueX.template FreeTensor(xUb);
        this->inQueueGamma.template FreeTensor(gammaLocal);
        this->inQueueBeta.template FreeTensor(betaLocal);
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::AccumulateXandX2OneLoop(const LocalTensor<T1>& xLocal)
{
    SubSquareReduceSumWithMeanTemplate(
        this->meanUb, this->rstdUb, this->x2Ub32, xLocal, this->numRec, this->tiling->numPerGroup);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeOneLoopInner(
    const int64_t groupId, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal,
    const LocalTensor<T1>& xLocal)
{
    LocalTensor<T1> yUb = this->outQueueY.template AllocTensor<T1>();
    GroupNormSwishStatsTemplate(
        xLocal, yUb, this->meanUb, this->rstdUb, this->meanOut, this->rstdOut, gammaLocal, betaLocal, groupId,
        this->tiling->shapeD);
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
        StoreScalarTemplate(this->meanOut, groupId - groupBegin, mean);
        StoreScalarTemplate(this->rstdOut, groupId - groupBegin, rstd);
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
    SubSquareReduceWithMeanTemplate(
        this->meanUb[index * 2], this->rstdUb[index * 2], this->x2Ub32, xUb, float(1.0) / float(num), num);
    this->inQueueX.template FreeTensor(xUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::ComputeGroupNormSwish(
    const int64_t gammaOffset, const float mean, const float rstd, const int64_t calcNum)
{
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    this->CopyInGammaAndBeta(gammaOffset, this->tiling->numPerLoop, calcNum);
    LocalTensor<float> gammaLocal = this->inQueueGamma.template DeQue<float>();
    LocalTensor<float> betaLocal = this->inQueueBeta.template DeQue<float>();
    if constexpr (!std::is_same_v<T2, float>) {
        this->CastGammaAndBeta(gammaLocal, betaLocal, this->tiling->numPerLoop);
    }
    LocalTensor<T1> yUb = this->outQueueY.template AllocTensor<T1>();
    GroupNormSwishTemplate(xUb, yUb, gammaLocal, betaLocal, mean, rstd, calcNum);
    this->inQueueX.template FreeTensor(xUb);
    this->inQueueGamma.template FreeTensor(gammaLocal);
    this->inQueueBeta.template FreeTensor(betaLocal);
    this->outQueueY.template EnQue(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::SubSquareReduceWithMeanTemplate(
    const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal,
    const LocalTensor<float>& workLocal, const LocalTensor<T1>& srcLocal,
    const float numRec, const int64_t calcNum)
{
    __ubuf__ float* meanPtr = (__ubuf__ float*)meanLocal.GetPhyAddr();
    __ubuf__ float* rstdPtr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __ubuf__ float* workPtr = (__ubuf__ float*)workLocal.GetPhyAddr();
    __ubuf__ T1* srcPtr = (__ubuf__ T1*)srcLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    SubSquareReduceWithMeanVf(
        meanPtr, rstdPtr, workPtr, srcPtr, numRec, static_cast<uint32_t>(calcNum));
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::SubSquareReduceSumWithMeanTemplate(
    const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal,
    const LocalTensor<float>& workLocal, const LocalTensor<T1>& srcLocal,
    const float numRec, const int64_t calcNum)
{
    __ubuf__ float* meanPtr = (__ubuf__ float*)meanLocal.GetPhyAddr();
    __ubuf__ float* rstdPtr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __ubuf__ float* workPtr = (__ubuf__ float*)workLocal.GetPhyAddr();
    __ubuf__ T1* srcPtr = (__ubuf__ T1*)srcLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    SubSquareReduceSumWithMeanVf(
        meanPtr, rstdPtr, workPtr, srcPtr, numRec, static_cast<uint32_t>(calcNum));
    PipeBarrier<PIPE_V>();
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
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::GroupNormSwishTemplate(
    const LocalTensor<T1>& xLocal, const LocalTensor<T1>& yLocal, const LocalTensor<float>& gammaLocal,
    const LocalTensor<float>& betaLocal, const float mean, const float rstd, const int64_t calcNum)
{
    __ubuf__ T1* xPtr = (__ubuf__ T1*)xLocal.GetPhyAddr();
    __ubuf__ T1* yPtr = (__ubuf__ T1*)yLocal.GetPhyAddr();
    __ubuf__ float* gammaPtr = (__ubuf__ float*)gammaLocal.GetPhyAddr();
    __ubuf__ float* betaPtr = (__ubuf__ float*)betaLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    if (this->tiling->activateSwish) {
        GroupNormSwishActiveVf(
            xPtr, yPtr, gammaPtr, betaPtr, mean, rstd, -this->tiling->swishScale, static_cast<uint32_t>(calcNum));
    } else {
        GroupNormNoSwishVf(xPtr, yPtr, gammaPtr, betaPtr, mean, rstd, static_cast<uint32_t>(calcNum));
    }
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::GroupNormSwishTemplate(
    const LocalTensor<float>& xLocal, const LocalTensor<T1>& yLocal, const LocalTensor<float>& gammaLocal,
    const LocalTensor<float>& betaLocal, const float mean, const float rstd, const int64_t calcNum)
{
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr();
    __ubuf__ T1* yPtr = (__ubuf__ T1*)yLocal.GetPhyAddr();
    __ubuf__ float* gammaPtr = (__ubuf__ float*)gammaLocal.GetPhyAddr();
    __ubuf__ float* betaPtr = (__ubuf__ float*)betaLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    if (this->tiling->activateSwish) {
        GroupNormSwishActiveVf(
            xPtr, yPtr, gammaPtr, betaPtr, mean, rstd, -this->tiling->swishScale, static_cast<uint32_t>(calcNum));
    } else {
        GroupNormNoSwishVf(xPtr, yPtr, gammaPtr, betaPtr, mean, rstd, static_cast<uint32_t>(calcNum));
    }
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::GroupNormSwishStatsTemplate(
    const LocalTensor<T1>& xLocal, const LocalTensor<T1>& yLocal, const LocalTensor<float>& meanLocal,
    const LocalTensor<float>& rstdLocal, const LocalTensor<float>& meanOutLocal,
    const LocalTensor<float>& rstdOutLocal, const LocalTensor<float>& gammaLocal,
    const LocalTensor<float>& betaLocal, const int64_t outOffset, const int64_t calcNum)
{
    __ubuf__ T1* xPtr = (__ubuf__ T1*)xLocal.GetPhyAddr();
    __ubuf__ T1* yPtr = (__ubuf__ T1*)yLocal.GetPhyAddr();
    __ubuf__ float* meanPtr = (__ubuf__ float*)meanLocal.GetPhyAddr();
    __ubuf__ float* rstdPtr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __ubuf__ float* meanOutPtr = (__ubuf__ float*)meanOutLocal.GetPhyAddr();
    __ubuf__ float* rstdOutPtr = (__ubuf__ float*)rstdOutLocal.GetPhyAddr();
    __ubuf__ float* gammaPtr = (__ubuf__ float*)gammaLocal.GetPhyAddr();
    __ubuf__ float* betaPtr = (__ubuf__ float*)betaLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    if (this->tiling->activateSwish) {
        GroupNormSwishStatsVf(
            yPtr, xPtr, meanPtr, rstdPtr, meanOutPtr, rstdOutPtr, gammaPtr, betaPtr,
            static_cast<uint32_t>(outOffset), this->numRec, this->tiling->epsilon, -this->tiling->swishScale,
            static_cast<uint32_t>(calcNum));
    } else {
        GroupNormNoSwishStatsVf(
            yPtr, xPtr, meanPtr, rstdPtr, meanOutPtr, rstdOutPtr, gammaPtr, betaPtr,
            static_cast<uint32_t>(outOffset), this->numRec, this->tiling->epsilon, static_cast<uint32_t>(calcNum));
    }
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishHW1B16<T1, T2>::StoreScalarTemplate(
    const LocalTensor<float>& dstLocal, const int64_t offset, const float value)
{
    __ubuf__ float* dstPtr = (__ubuf__ float*)dstLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    StoreScalarVf(dstPtr, static_cast<uint32_t>(offset), value);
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
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::SubSquareReduceWithMeanVf(
    __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr, __ubuf__ float* workPtr, __ubuf__ T1* srcPtr,
    const float numRec, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::MaskReg maskReduce0;
    AscendC::MicroAPI::MaskReg maskReduce1;
    AscendC::MicroAPI::MaskReg maskScalar;
    AscendC::MicroAPI::UnalignRegForStore uStoreMeanWork;
    AscendC::MicroAPI::UnalignRegForStore uStoreRstdWork;
    AscendC::MicroAPI::UnalignRegForStore uStoreMean;
    AscendC::MicroAPI::UnalignRegForStore uStoreRstd;
    AscendC::MicroAPI::RegTensor<T1> vSrc0B16, vSrc1B16;
    AscendC::MicroAPI::RegTensor<float> vMeanScalar, vMeanZero, vMean0, vMean1;
    AscendC::MicroAPI::RegTensor<float> vSrc0, vSrc1;
    AscendC::MicroAPI::RegTensor<float> vSub0, vSub1;
    AscendC::MicroAPI::RegTensor<float> vSquare0, vSquare1;
    AscendC::MicroAPI::RegTensor<float> vReduce0, vReduce1;
    AscendC::MicroAPI::RegTensor<float> vMeanSum;

    uint32_t scalarCount = 1;
    maskScalar = AscendC::MicroAPI::UpdateMask<float>(scalarCount);

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    __ubuf__ float* workStorePtr = workPtr;
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc0B16, srcPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc1B16, srcPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vSrc0, vSrc0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vSrc1, vSrc1B16, maskFull1);
        AscendC::MicroAPI::ReduceSum(vReduce0, vSrc0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vReduce1, vSrc1, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce0, uStoreMeanWork, scalarCount);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce1, uStoreMeanWork, scalarCount);
    }
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr, uStoreMeanWork, static_cast<int32_t>(0));

    uint32_t firstReduceCount =
        calCount > static_cast<uint32_t>(reduceNum) ? reduceNum / oneRepeatSizeB32 : fullRepeatTimes;
    uint32_t secondReduceCount = fullRepeatTimes - firstReduceCount;
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    maskReduce0 = AscendC::MicroAPI::UpdateMask<float>(firstReduceCount);
    AscendC::MicroAPI::LoadAlign(vSrc0, workPtr);
    AscendC::MicroAPI::ReduceSum(vReduce0, vSrc0, maskReduce0);
    if (secondReduceCount > 0) {
        maskReduce1 = AscendC::MicroAPI::UpdateMask<float>(secondReduceCount);
        AscendC::MicroAPI::LoadAlign(vSrc1, workPtr + firstReduceCount);
        AscendC::MicroAPI::ReduceSum(vReduce1, vSrc1, maskReduce1);
    } else {
        AscendC::MicroAPI::Duplicate(vReduce1, float(0.0), maskScalar);
    }
    AscendC::MicroAPI::Add(vMeanSum, vReduce0, vReduce1, maskScalar);
    AscendC::MicroAPI::Muls(vMeanScalar, vMeanSum, numRec, maskScalar);
    AscendC::MicroAPI::Duplicate(vMeanZero, float(0.0), maskScalar);
    __ubuf__ float* meanStorePtr = meanPtr;
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vMeanScalar, uStoreMean, scalarCount);
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vMeanZero, uStoreMean, scalarCount);
    AscendC::MicroAPI::StoreUnAlignPost(meanStorePtr, uStoreMean, static_cast<int32_t>(0));

    workStorePtr = workPtr;
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc0B16, srcPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc1B16, srcPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vSrc0, vSrc0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vSrc1, vSrc1B16, maskFull1);
        AscendC::MicroAPI::Duplicate(vMean0, vMeanScalar, maskFull0);
        AscendC::MicroAPI::Duplicate(vMean1, vMeanScalar, maskFull1);
        AscendC::MicroAPI::Sub(vSub0, vSrc0, vMean0, maskFull0);
        AscendC::MicroAPI::Sub(vSub1, vSrc1, vMean1, maskFull1);
        AscendC::MicroAPI::Mul(vSquare0, vSub0, vSub0, maskFull0);
        AscendC::MicroAPI::Mul(vSquare1, vSub1, vSub1, maskFull1);
        AscendC::MicroAPI::ReduceSum(vReduce0, vSquare0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vReduce1, vSquare1, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce0, uStoreRstdWork, scalarCount);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce1, uStoreRstdWork, scalarCount);
    }
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr, uStoreRstdWork, static_cast<int32_t>(0));

    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    maskReduce0 = AscendC::MicroAPI::UpdateMask<float>(firstReduceCount);
    AscendC::MicroAPI::LoadAlign(vSquare0, workPtr);
    AscendC::MicroAPI::ReduceSum(vReduce0, vSquare0, maskReduce0);
    if (secondReduceCount > 0) {
        maskReduce1 = AscendC::MicroAPI::UpdateMask<float>(secondReduceCount);
        AscendC::MicroAPI::LoadAlign(vSquare1, workPtr + firstReduceCount);
        AscendC::MicroAPI::ReduceSum(vReduce1, vSquare1, maskReduce1);
    } else {
        AscendC::MicroAPI::Duplicate(vReduce1, float(0.0), maskScalar);
    }
    __ubuf__ float* rstdStorePtr = rstdPtr;
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vReduce0, uStoreRstd, scalarCount);
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vReduce1, uStoreRstd, scalarCount);
    AscendC::MicroAPI::StoreUnAlignPost(rstdStorePtr, uStoreRstd, static_cast<int32_t>(0));
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::SubSquareReduceSumWithMeanVf(
    __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr, __ubuf__ float* workPtr, __ubuf__ T1* srcPtr,
    const float numRec, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::MaskReg maskReduce0;
    AscendC::MicroAPI::MaskReg maskReduce1;
    AscendC::MicroAPI::MaskReg maskScalar;
    AscendC::MicroAPI::UnalignRegForStore uStoreMeanWork;
    AscendC::MicroAPI::UnalignRegForStore uStoreRstdWork;
    AscendC::MicroAPI::UnalignRegForStore uStoreMean;
    AscendC::MicroAPI::UnalignRegForStore uStoreRstd;
    AscendC::MicroAPI::RegTensor<T1> vSrc0B16, vSrc1B16;
    AscendC::MicroAPI::RegTensor<float> vMeanScalar, vMean0, vMean1;
    AscendC::MicroAPI::RegTensor<float> vSrc0, vSrc1;
    AscendC::MicroAPI::RegTensor<float> vSub0, vSub1;
    AscendC::MicroAPI::RegTensor<float> vSquare0, vSquare1;
    AscendC::MicroAPI::RegTensor<float> vReduce0, vReduce1;
    AscendC::MicroAPI::RegTensor<float> vMeanSum;

    uint32_t scalarCount = 1;
    maskScalar = AscendC::MicroAPI::UpdateMask<float>(scalarCount);

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    __ubuf__ float* workStorePtr = workPtr;
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc0B16, srcPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc1B16, srcPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vSrc0, vSrc0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vSrc1, vSrc1B16, maskFull1);
        AscendC::MicroAPI::ReduceSum(vReduce0, vSrc0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vReduce1, vSrc1, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce0, uStoreMeanWork, scalarCount);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce1, uStoreMeanWork, scalarCount);
    }
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr, uStoreMeanWork, static_cast<int32_t>(0));

    uint32_t firstReduceCount =
        calCount > static_cast<uint32_t>(reduceNum) ? reduceNum / oneRepeatSizeB32 : fullRepeatTimes;
    uint32_t secondReduceCount = fullRepeatTimes - firstReduceCount;
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    maskReduce0 = AscendC::MicroAPI::UpdateMask<float>(firstReduceCount);
    AscendC::MicroAPI::LoadAlign(vSrc0, workPtr);
    AscendC::MicroAPI::ReduceSum(vReduce0, vSrc0, maskReduce0);
    if (secondReduceCount > 0) {
        maskReduce1 = AscendC::MicroAPI::UpdateMask<float>(secondReduceCount);
        AscendC::MicroAPI::LoadAlign(vSrc1, workPtr + firstReduceCount);
        AscendC::MicroAPI::ReduceSum(vReduce1, vSrc1, maskReduce1);
    } else {
        AscendC::MicroAPI::Duplicate(vReduce1, float(0.0), maskScalar);
    }
    AscendC::MicroAPI::Add(vMeanSum, vReduce0, vReduce1, maskScalar);
    AscendC::MicroAPI::Muls(vMeanScalar, vMeanSum, numRec, maskScalar);
    __ubuf__ float* meanStorePtr = meanPtr;
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vReduce0, uStoreMean, scalarCount);
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vReduce1, uStoreMean, scalarCount);
    AscendC::MicroAPI::StoreUnAlignPost(meanStorePtr, uStoreMean, static_cast<int32_t>(0));

    workStorePtr = workPtr;
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc0B16, srcPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc1B16, srcPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vSrc0, vSrc0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vSrc1, vSrc1B16, maskFull1);
        AscendC::MicroAPI::Duplicate(vMean0, vMeanScalar, maskFull0);
        AscendC::MicroAPI::Duplicate(vMean1, vMeanScalar, maskFull1);
        AscendC::MicroAPI::Sub(vSub0, vSrc0, vMean0, maskFull0);
        AscendC::MicroAPI::Sub(vSub1, vSrc1, vMean1, maskFull1);
        AscendC::MicroAPI::Mul(vSquare0, vSub0, vSub0, maskFull0);
        AscendC::MicroAPI::Mul(vSquare1, vSub1, vSub1, maskFull1);
        AscendC::MicroAPI::ReduceSum(vReduce0, vSquare0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vReduce1, vSquare1, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce0, uStoreRstdWork, scalarCount);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce1, uStoreRstdWork, scalarCount);
    }
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr, uStoreRstdWork, static_cast<int32_t>(0));

    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    maskReduce0 = AscendC::MicroAPI::UpdateMask<float>(firstReduceCount);
    AscendC::MicroAPI::LoadAlign(vSquare0, workPtr);
    AscendC::MicroAPI::ReduceSum(vReduce0, vSquare0, maskReduce0);
    if (secondReduceCount > 0) {
        maskReduce1 = AscendC::MicroAPI::UpdateMask<float>(secondReduceCount);
        AscendC::MicroAPI::LoadAlign(vSquare1, workPtr + firstReduceCount);
        AscendC::MicroAPI::ReduceSum(vReduce1, vSquare1, maskReduce1);
    } else {
        AscendC::MicroAPI::Duplicate(vReduce1, float(0.0), maskScalar);
    }
    __ubuf__ float* rstdStorePtr = rstdPtr;
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vReduce0, uStoreRstd, scalarCount);
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vReduce1, uStoreRstd, scalarCount);
    AscendC::MicroAPI::StoreUnAlignPost(rstdStorePtr, uStoreRstd, static_cast<int32_t>(0));
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::GroupNormSwishStatsVf(
    __ubuf__ T1* yPtr, __ubuf__ T1* xPtr, __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr,
    __ubuf__ float* meanOutPtr, __ubuf__ float* rstdOutPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr,
    uint32_t outOffset, const float numRec, const float epsilon, const float scaleFactor, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::MaskReg maskPair;
    AscendC::MicroAPI::UnalignRegForLoad uLoadMean;
    AscendC::MicroAPI::UnalignRegForLoad uLoadRstd;
    AscendC::MicroAPI::UnalignRegForStore uStoreMean;
    AscendC::MicroAPI::UnalignRegForStore uStoreRstd;
    AscendC::MicroAPI::RegTensor<T1> vX0B16, vX1B16, vOut0B16, vOut1B16;
    AscendC::MicroAPI::RegTensor<float> vMeanPair, vRstdPair, vMeanSum, vVarSum, vMeanScalar, vVar, vVarEps;
    AscendC::MicroAPI::RegTensor<float> vSqrt, vOne, vRstdScalar, vMean0, vMean1, vRstd0, vRstd1;
    AscendC::MicroAPI::RegTensor<float> vX0, vGamma0, vBeta0, vSub0, vNorm0, vMul0, vY0;
    AscendC::MicroAPI::RegTensor<float> vDenScaled0, vDenExp0, vDen0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vGamma1, vBeta1, vSub1, vNorm1, vMul1, vY1;
    AscendC::MicroAPI::RegTensor<float> vDenScaled1, vDenExp1, vDen1, vOut1;
    uint32_t pairCount = 2;
    maskPair = AscendC::MicroAPI::UpdateMask<float>(pairCount);

    AscendC::MicroAPI::LoadUnAlignPre(uLoadMean, meanPtr);
    AscendC::MicroAPI::LoadUnAlign(vMeanPair, uLoadMean, meanPtr);
    AscendC::MicroAPI::LoadUnAlignPre(uLoadRstd, rstdPtr);
    AscendC::MicroAPI::LoadUnAlign(vRstdPair, uLoadRstd, rstdPtr);
    AscendC::MicroAPI::ReduceSum(vMeanSum, vMeanPair, maskPair);
    AscendC::MicroAPI::ReduceSum(vVarSum, vRstdPair, maskPair);
    AscendC::MicroAPI::Muls(vMeanScalar, vMeanSum, numRec, maskPair);
    AscendC::MicroAPI::Muls(vVar, vVarSum, numRec, maskPair);
    AscendC::MicroAPI::Adds(vVarEps, vVar, epsilon, maskPair);
    AscendC::MicroAPI::Sqrt(vSqrt, vVarEps, maskPair);
    AscendC::MicroAPI::Duplicate(vOne, float(1.0), maskPair);
    AscendC::MicroAPI::Div(vRstdScalar, vOne, vSqrt, maskPair);
    __ubuf__ float* meanStorePtr = meanOutPtr + outOffset;
    __ubuf__ float* rstdStorePtr = rstdOutPtr + outOffset;
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vMeanScalar, uStoreMean, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(meanStorePtr, uStoreMean, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vRstdScalar, uStoreRstd, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(rstdStorePtr, uStoreRstd, static_cast<int32_t>(0));

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX0B16, xPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX1B16, xPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vX0, vX0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vX1, vX1B16, maskFull1);
        AscendC::MicroAPI::LoadAlign(vGamma0, gammaPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vBeta0, betaPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vGamma1, gammaPtr + offset1);
        AscendC::MicroAPI::LoadAlign(vBeta1, betaPtr + offset1);
        AscendC::MicroAPI::Duplicate(vMean0, vMeanScalar, maskFull0);
        AscendC::MicroAPI::Duplicate(vMean1, vMeanScalar, maskFull1);
        AscendC::MicroAPI::Duplicate(vRstd0, vRstdScalar, maskFull0);
        AscendC::MicroAPI::Duplicate(vRstd1, vRstdScalar, maskFull1);
        AscendC::MicroAPI::Sub(vSub0, vX0, vMean0, maskFull0);
        AscendC::MicroAPI::Sub(vSub1, vX1, vMean1, maskFull1);
        AscendC::MicroAPI::Mul(vNorm0, vSub0, vRstd0, maskFull0);
        AscendC::MicroAPI::Mul(vNorm1, vSub1, vRstd1, maskFull1);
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
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut0B16, vOut0, maskFull0);
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut1B16, vOut1, maskFull1);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset0, vOut0B16, maskFull0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset1, vOut1B16, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::GroupNormNoSwishStatsVf(
    __ubuf__ T1* yPtr, __ubuf__ T1* xPtr, __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr,
    __ubuf__ float* meanOutPtr, __ubuf__ float* rstdOutPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr,
    uint32_t outOffset, const float numRec, const float epsilon, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::MaskReg maskPair;
    AscendC::MicroAPI::UnalignRegForLoad uLoadMean;
    AscendC::MicroAPI::UnalignRegForLoad uLoadRstd;
    AscendC::MicroAPI::UnalignRegForStore uStoreMean;
    AscendC::MicroAPI::UnalignRegForStore uStoreRstd;
    AscendC::MicroAPI::RegTensor<T1> vX0B16, vX1B16, vOut0B16, vOut1B16;
    AscendC::MicroAPI::RegTensor<float> vMeanPair, vRstdPair, vMeanSum, vVarSum, vMeanScalar, vVar, vVarEps;
    AscendC::MicroAPI::RegTensor<float> vSqrt, vOne, vRstdScalar, vMean0, vMean1, vRstd0, vRstd1;
    AscendC::MicroAPI::RegTensor<float> vX0, vGamma0, vBeta0, vSub0, vNorm0, vMul0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vGamma1, vBeta1, vSub1, vNorm1, vMul1, vOut1;
    uint32_t pairCount = 2;
    maskPair = AscendC::MicroAPI::UpdateMask<float>(pairCount);

    AscendC::MicroAPI::LoadUnAlignPre(uLoadMean, meanPtr);
    AscendC::MicroAPI::LoadUnAlign(vMeanPair, uLoadMean, meanPtr);
    AscendC::MicroAPI::LoadUnAlignPre(uLoadRstd, rstdPtr);
    AscendC::MicroAPI::LoadUnAlign(vRstdPair, uLoadRstd, rstdPtr);
    AscendC::MicroAPI::ReduceSum(vMeanSum, vMeanPair, maskPair);
    AscendC::MicroAPI::ReduceSum(vVarSum, vRstdPair, maskPair);
    AscendC::MicroAPI::Muls(vMeanScalar, vMeanSum, numRec, maskPair);
    AscendC::MicroAPI::Muls(vVar, vVarSum, numRec, maskPair);
    AscendC::MicroAPI::Adds(vVarEps, vVar, epsilon, maskPair);
    AscendC::MicroAPI::Sqrt(vSqrt, vVarEps, maskPair);
    AscendC::MicroAPI::Duplicate(vOne, float(1.0), maskPair);
    AscendC::MicroAPI::Div(vRstdScalar, vOne, vSqrt, maskPair);
    __ubuf__ float* meanStorePtr = meanOutPtr + outOffset;
    __ubuf__ float* rstdStorePtr = rstdOutPtr + outOffset;
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vMeanScalar, uStoreMean, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(meanStorePtr, uStoreMean, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vRstdScalar, uStoreRstd, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(rstdStorePtr, uStoreRstd, static_cast<int32_t>(0));

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX0B16, xPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX1B16, xPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vX0, vX0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vX1, vX1B16, maskFull1);
        AscendC::MicroAPI::LoadAlign(vGamma0, gammaPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vBeta0, betaPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vGamma1, gammaPtr + offset1);
        AscendC::MicroAPI::LoadAlign(vBeta1, betaPtr + offset1);
        AscendC::MicroAPI::Duplicate(vMean0, vMeanScalar, maskFull0);
        AscendC::MicroAPI::Duplicate(vMean1, vMeanScalar, maskFull1);
        AscendC::MicroAPI::Duplicate(vRstd0, vRstdScalar, maskFull0);
        AscendC::MicroAPI::Duplicate(vRstd1, vRstdScalar, maskFull1);
        AscendC::MicroAPI::Sub(vSub0, vX0, vMean0, maskFull0);
        AscendC::MicroAPI::Sub(vSub1, vX1, vMean1, maskFull1);
        AscendC::MicroAPI::Mul(vNorm0, vSub0, vRstd0, maskFull0);
        AscendC::MicroAPI::Mul(vNorm1, vSub1, vRstd1, maskFull1);
        AscendC::MicroAPI::Mul(vMul0, vNorm0, vGamma0, maskFull0);
        AscendC::MicroAPI::Mul(vMul1, vNorm1, vGamma1, maskFull1);
        AscendC::MicroAPI::Add(vOut0, vMul0, vBeta0, maskFull0);
        AscendC::MicroAPI::Add(vOut1, vMul1, vBeta1, maskFull1);
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut0B16, vOut0, maskFull0);
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut1B16, vOut1, maskFull1);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset0, vOut0B16, maskFull0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset1, vOut1B16, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::StoreScalarVf(
    __ubuf__ float* dstPtr, uint32_t offset, const float value)
{
    AscendC::MicroAPI::UnalignRegForStore uStore;
    AscendC::MicroAPI::RegTensor<float> vValue;
    __ubuf__ float* storePtr = dstPtr + offset;

    AscendC::MicroAPI::Duplicate(vValue, value);
    AscendC::MicroAPI::StoreUnAlign(storePtr, vValue, uStore, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(storePtr, uStore, static_cast<int32_t>(0));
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
    __ubuf__ T1* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean,
    const float rstd, const float scaleFactor, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<T1> vX0B16, vX1B16, vOut0B16, vOut1B16;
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
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX0B16, xPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX1B16, xPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vX0, vX0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vX1, vX1B16, maskFull1);
        AscendC::MicroAPI::LoadAlign(vGamma0, gammaPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vBeta0, betaPtr + offset0);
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
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut0B16, vOut0, maskFull0);
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut1B16, vOut1, maskFull1);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset0, vOut0B16, maskFull0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset1, vOut1B16, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::GroupNormSwishActiveVf(
    __ubuf__ float* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean,
    const float rstd, const float scaleFactor, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<T1> vOut0B16, vOut1B16;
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
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut0B16, vOut0, maskFull0);
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut1B16, vOut1, maskFull1);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset0, vOut0B16, maskFull0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset1, vOut1B16, maskFull1);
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
    __ubuf__ T1* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean,
    const float rstd, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<T1> vX0B16, vX1B16, vOut0B16, vOut1B16;
    AscendC::MicroAPI::RegTensor<float> vX0, vGamma0, vBeta0, vSub0, vNorm0, vMul0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vGamma1, vBeta1, vSub1, vNorm1, vMul1, vOut1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX0B16, xPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX1B16, xPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vX0, vX0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, hw1CastB16ToB32>(vX1, vX1B16, maskFull1);
        AscendC::MicroAPI::LoadAlign(vGamma0, gammaPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vBeta0, betaPtr + offset0);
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
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut0B16, vOut0, maskFull0);
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut1B16, vOut1, maskFull1);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset0, vOut0B16, maskFull0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset1, vOut1B16, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishHW1B16<T1, T2>::GroupNormNoSwishVf(
    __ubuf__ float* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, const float mean,
    const float rstd, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<T1> vOut0B16, vOut1B16;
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
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut0B16, vOut0, maskFull0);
        AscendC::MicroAPI::Cast<T1, float, hw1CastB32ToB16>(vOut1B16, vOut1, maskFull1);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset0, vOut0B16, maskFull0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset1, vOut1B16, maskFull1);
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
