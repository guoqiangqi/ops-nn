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
 * \file group_norm_swish_norm_b16.h
 * \brief
 */

#ifndef GROUP_NORM_SWISH_NORM_B16_H
#define GROUP_NORM_SWISH_NORM_B16_H

#include "group_norm_swish_base.h"

namespace GroupNormSwish {
using namespace AscendC;

template <typename T1, typename T2>
class GroupNormSwishNormB16 : public GroupNormSwishBase<T1, T2> {
public:
    __aicore__ inline GroupNormSwishNormB16(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
        const GroupNormSwishTilingData* tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessPerCore(const int64_t groupNum);
    __aicore__ inline void Compute(const int64_t groupNum);
    __aicore__ inline void ComputeSmallHW(const int64_t groupNum);
    __aicore__ inline void ComputeNormHW(const int64_t groupNum);
    __aicore__ inline void ComputeMeanAndRstd(const int64_t groupId);
    __aicore__ inline void ComputeSumTwoPass(const int64_t num, const int64_t index);
    __aicore__ inline void SubSquareReduceWithMeanTemplate(
        const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal,
        const LocalTensor<float>& xLocal, const LocalTensor<float>& workLocal, const int64_t calcNum);
    static __simd_vf__ inline void ReduceMeanOneSegmentVf(
        __ubuf__ float* meanPtr, __ubuf__ float* xPtr, __ubuf__ float* workPtr,
        const float meanFactor, uint32_t calCount);
    static __simd_vf__ inline void ReduceMeanTwoSegmentVf(
        __ubuf__ float* meanPtr, __ubuf__ float* xPtr, __ubuf__ float* workPtr,
        const float meanFactor, uint32_t tailCount);
    static __simd_vf__ inline void SubSquareReduceOneSegmentVf(
        __ubuf__ float* rstdPtr, __ubuf__ float* xPtr, __ubuf__ float* workPtr, uint32_t calCount);
    static __simd_vf__ inline void SubSquareReduceTwoSegmentVf(
        __ubuf__ float* rstdPtr, __ubuf__ float* xPtr, __ubuf__ float* workPtr, uint32_t tailCount);
    __aicore__ inline void ComputeSmallHWInner(
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const float mean, const float rstd,
        const int64_t dBegin, const int64_t dNum);
    __aicore__ inline void ComputeNormHWInner(
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset,
        const float mean, const float rstd, const int64_t calcNum);
    __aicore__ inline void ScaleBiasTemplate(
        const LocalTensor<float>& xLocal, const int64_t offset, const LocalTensor<float>& gammaLocal,
        const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset, const float mean, const float rstd,
        const int64_t calcNum);
    static __simd_vf__ inline void ScaleBiasVf(
        __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, uint32_t gammaBetaOffset,
        const float mean, const float rstd, uint32_t calCount);

private:
    int32_t loopDNum = 0;
    int32_t loopDTimes = 0;
    int32_t loopDTail = 0;
    static constexpr uint32_t oneRepeatSizeB32 = AscendC::GetVecLen() / sizeof(float);
};

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::Init(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
    const GroupNormSwishTilingData* tilingData, TPipe* pipeIn)
{
    GroupNormSwishBase<T1, T2>::InitGlobal(x, gamma, beta, y, mean, rstd, tilingData, pipeIn);
    GroupNormSwishBase<T1, T2>::InitLocal(
        this->tiling->shapeCAlign, this->tiling->groupPerCoreAlign, this->tiling->loopTimesAlign * 2);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::Process()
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
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ProcessPerCore(const int64_t groupNum)
{
    this->CopyInGammaAndBeta(0, this->tiling->shapeCAlign, this->tiling->shapeC);
    Compute(groupNum);
    this->CastMeanAndRstd(groupNum);
    this->CopyOutMeanAndRstd(groupNum);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::Compute(const int64_t groupNum)
{
    if (this->tiling->hwNum <= this->tiling->numPerLoop && this->tiling->hwNum % 8 == 0) {
        loopDNum = this->tiling->numPerLoop / this->tiling->hwNum;
        loopDTimes = this->CeilDiv(this->tiling->shapeD, loopDNum);
        loopDTail = this->CeilRem(this->tiling->shapeD, loopDNum);
        ComputeSmallHW(groupNum);
    } else {
        loopDTimes = this->CeilDiv(this->tiling->hwNum, this->tiling->numPerLoop);
        loopDTail = this->CeilRem(this->tiling->hwNum, this->tiling->numPerLoop);
        ComputeNormHW(groupNum);
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ComputeSmallHW(const int64_t groupNum)
{
    LocalTensor<float> gammaLocal = this->inQueueGamma.template DeQue<float>();
    LocalTensor<float> betaLocal = this->inQueueBeta.template DeQue<float>();
    if constexpr (!std::is_same_v<T2, float>) {
        this->CastGammaAndBeta(gammaLocal, betaLocal, this->tiling->shapeCAlign);
    }
    for (int64_t groupId = 0; groupId < groupNum; groupId++) {
        int64_t groupIdGlobal = (this->blockIdx * this->tiling->groupPerCore + groupId) % this->tiling->numGroups;
        int64_t channelIdGlobal = groupIdGlobal * this->tiling->shapeD;
        ComputeMeanAndRstd(groupId);
        float mean = this->sum[0];
        float rstd = this->sum[1];
        mean = mean / this->tiling->numPerGroup;
        rstd = float(1.0) / sqrt(rstd + this->tiling->epsilon);
        this->meanOut.SetValue(groupId, mean);
        this->rstdOut.SetValue(groupId, rstd);
        int64_t xOffset = groupId * this->tiling->numPerGroup;
        for (int64_t i = 0; i < loopDTimes - 1; i++) {
            this->CopyInX(xOffset, loopDNum * this->tiling->hwNum);
            ComputeSmallHWInner(gammaLocal, betaLocal, mean, rstd, channelIdGlobal + i * loopDNum, loopDNum);
            this->CopyOutY(xOffset, loopDNum * this->tiling->hwNum);
            xOffset += loopDNum * this->tiling->hwNum;
        }
        this->CopyInX(xOffset, loopDTail * this->tiling->hwNum);
        ComputeSmallHWInner(
            gammaLocal, betaLocal, mean, rstd, channelIdGlobal + this->tiling->shapeD - loopDTail, loopDTail);
        this->CopyOutY(xOffset, loopDTail * this->tiling->hwNum);
    }
    this->inQueueGamma.template FreeTensor(gammaLocal);
    this->inQueueBeta.template FreeTensor(betaLocal);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ComputeNormHW(const int64_t groupNum)
{
    LocalTensor<float> gammaLocal = this->inQueueGamma.template DeQue<float>();
    LocalTensor<float> betaLocal = this->inQueueBeta.template DeQue<float>();
    if constexpr (!std::is_same_v<T2, float>) {
        this->CastGammaAndBeta(gammaLocal, betaLocal, this->tiling->shapeCAlign);
    }
    for (int64_t groupId = 0; groupId < groupNum; groupId++) {
        ComputeMeanAndRstd(groupId);
        float mean = this->sum[0];
        float rstd = this->sum[1];
        mean = mean / this->tiling->numPerGroup;
        rstd = float(1.0) / sqrt(rstd + this->tiling->epsilon);
        this->meanOut.SetValue(groupId, mean);
        this->rstdOut.SetValue(groupId, rstd);
        int64_t groupIdGlobal = (this->blockIdx * this->tiling->groupPerCore + groupId) % this->tiling->numGroups;
        int64_t channelIdGlobal = groupIdGlobal * this->tiling->shapeD;
        int64_t xOffset = groupId * this->tiling->numPerGroup;
        for (int64_t i = 0; i < this->tiling->shapeD; i++) {
            for (int64_t j = 0; j < loopDTimes - 1; j++) {
                this->CopyInX(xOffset, this->tiling->numPerLoop);
                ComputeNormHWInner(
                    gammaLocal, betaLocal, channelIdGlobal + i, mean, rstd, this->tiling->numPerLoop);
                this->CopyOutY(xOffset, this->tiling->numPerLoop);
                xOffset += this->tiling->numPerLoop;
            }
            this->CopyInX(xOffset, loopDTail);
            ComputeNormHWInner(gammaLocal, betaLocal, channelIdGlobal + i, mean, rstd, loopDTail);
            this->CopyOutY(xOffset, loopDTail);
            xOffset += loopDTail;
        }
    }
    this->inQueueGamma.template FreeTensor(gammaLocal);
    this->inQueueBeta.template FreeTensor(betaLocal);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ComputeMeanAndRstd(const int64_t groupId)
{
    int64_t offset = groupId * this->tiling->numPerGroup;
    for (int64_t i = 0; i < this->tiling->loopTimes - 1; i++) {
        this->CopyInX(offset, this->tiling->numPerLoop);
        offset += this->tiling->numPerLoop;
        ComputeSumTwoPass(this->tiling->numPerLoop, i);
    }
    this->CopyInX(offset, this->tiling->numTailLoop);
    ComputeSumTwoPass(this->tiling->numTailLoop, this->tiling->loopTimes - 1);

    this->c[0] = 0;
    this->c[1] = 0;
    this->sum[0] = 0;
    this->sum[1] = 0;
    event_t eventIdVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIdVToS);
    WaitFlag<HardEvent::V_S>(eventIdVToS);
    this->TwoPassSumOneLoop(this->tiling->loopTimes);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ComputeSumTwoPass(const int64_t num, const int64_t index)
{
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    Cast(this->x1Ub32, xUb, RoundMode::CAST_NONE, num);
    PipeBarrier<PIPE_V>();
    this->inQueueX.template FreeTensor(xUb);

    SubSquareReduceWithMeanTemplate(
        this->meanUb[index * 2], this->rstdUb[index * 2], this->x1Ub32, this->x2Ub32, num);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ComputeSmallHWInner(
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const float mean, const float rstd,
    const int64_t dBegin, const int64_t dNum)
{
    int64_t calcNum = dNum * this->tiling->hwNum;
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    Cast(this->x1Ub32, xUb, RoundMode::CAST_NONE, calcNum);
    PipeBarrier<PIPE_V>();
    this->inQueueX.template FreeTensor(xUb);
    for (int64_t i = 0; i < dNum; i++) {
        ScaleBiasTemplate(
            this->x1Ub32, i * this->tiling->hwNum, gammaLocal, betaLocal, dBegin + i, mean, rstd,
            this->tiling->hwNum);
    }
    PipeBarrier<PIPE_V>();
    this->ComputeSwishB16(calcNum);
    LocalTensor<T1> yUb = this->outQueueY.template AllocTensor<T1>();
    Cast(yUb, this->x1Ub32, this->GetRoundMode(), calcNum);
    PipeBarrier<PIPE_V>();
    this->outQueueY.template EnQue(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ComputeNormHWInner(
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset,
    const float mean, const float rstd, const int64_t calcNum)
{
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    Cast(this->x1Ub32, xUb, RoundMode::CAST_NONE, calcNum);
    PipeBarrier<PIPE_V>();
    this->inQueueX.template FreeTensor(xUb);

    ScaleBiasTemplate(this->x1Ub32, 0, gammaLocal, betaLocal, gammaBetaOffset, mean, rstd, calcNum);
    PipeBarrier<PIPE_V>();
    this->ComputeSwishB16(calcNum);
    LocalTensor<T1> yUb = this->outQueueY.template AllocTensor<T1>();
    Cast(yUb, this->x1Ub32, this->GetRoundMode(), calcNum);
    PipeBarrier<PIPE_V>();
    this->outQueueY.template EnQue(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::SubSquareReduceWithMeanTemplate(
    const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal,
    const LocalTensor<float>& xLocal, const LocalTensor<float>& workLocal, const int64_t calcNum)
{
    __ubuf__ float* meanPtr = (__ubuf__ float*)meanLocal.GetPhyAddr();
    __ubuf__ float* rstdPtr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr();
    __ubuf__ float* workPtr = (__ubuf__ float*)workLocal.GetPhyAddr();
    float meanFactor = float(1.0) / static_cast<float>(calcNum);

    PipeBarrier<PIPE_V>();
    if (calcNum <= reduceNum) {
        ReduceMeanOneSegmentVf(meanPtr, xPtr, workPtr, meanFactor, static_cast<uint32_t>(calcNum));
        PipeBarrier<PIPE_V>();
        SubSquareReduceOneSegmentVf(rstdPtr, xPtr, workPtr, static_cast<uint32_t>(calcNum));
    } else {
        uint32_t tailCount = static_cast<uint32_t>(calcNum - reduceNum);
        ReduceMeanTwoSegmentVf(meanPtr, xPtr, workPtr, meanFactor, tailCount);
        PipeBarrier<PIPE_V>();
        SubSquareReduceTwoSegmentVf(rstdPtr, xPtr, workPtr, tailCount);
    }
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::ReduceMeanOneSegmentVf(
    __ubuf__ float* meanPtr, __ubuf__ float* xPtr, __ubuf__ float* workPtr,
    const float meanFactor, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull;
    AscendC::MicroAPI::MaskReg maskScalar;
    AscendC::MicroAPI::UnalignRegForStore uStorePart;
    AscendC::MicroAPI::UnalignRegForStore uStoreMean;
    AscendC::MicroAPI::UnalignRegForStore uStoreMeanAvg;
    AscendC::MicroAPI::RegTensor<float> vX, vPartial, vPart, vZero, vMeanAvg;
    uint32_t repeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint32_t storeCount = 1;
    __ubuf__ float* workStorePtr = workPtr;

    maskScalar = AscendC::MicroAPI::UpdateMask<float>(storeCount);
    AscendC::MicroAPI::Duplicate(vZero, float(0.0), maskScalar);
    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint32_t offset = i * oneRepeatSizeB32;
        uint32_t maskCount = calCount > offset ? calCount - offset : 0;
        maskFull = AscendC::MicroAPI::UpdateMask<float>(maskCount);
        AscendC::MicroAPI::LoadAlign(vX, xPtr + offset);
        AscendC::MicroAPI::Duplicate(vPart, float(0.0), maskScalar);
        AscendC::MicroAPI::ReduceSum(vPart, vX, maskFull);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vPart, uStorePart, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr, uStorePart, static_cast<int32_t>(0));

    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    uint32_t partCount = repeatTimes;
    maskFull = AscendC::MicroAPI::UpdateMask<float>(partCount);
    AscendC::MicroAPI::LoadAlign(vPartial, workPtr);
    AscendC::MicroAPI::Duplicate(vPart, float(0.0), maskScalar);
    AscendC::MicroAPI::ReduceSum(vPart, vPartial, maskFull);

    __ubuf__ float* meanStorePtr = meanPtr;
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vPart, uStoreMean, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vZero, uStoreMean, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(meanStorePtr, uStoreMean, static_cast<int32_t>(0));

    AscendC::MicroAPI::Muls(vMeanAvg, vPart, meanFactor, maskScalar);
    __ubuf__ float* meanAvgStorePtr = workPtr;
    AscendC::MicroAPI::StoreUnAlign(meanAvgStorePtr, vMeanAvg, uStoreMeanAvg, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(meanAvgStorePtr, uStoreMeanAvg, static_cast<int32_t>(0));
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::ReduceMeanTwoSegmentVf(
    __ubuf__ float* meanPtr, __ubuf__ float* xPtr, __ubuf__ float* workPtr,
    const float meanFactor, uint32_t tailCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::MaskReg maskScalar;
    AscendC::MicroAPI::UnalignRegForStore uStorePart0;
    AscendC::MicroAPI::UnalignRegForStore uStorePart1;
    AscendC::MicroAPI::UnalignRegForStore uStoreMean;
    AscendC::MicroAPI::UnalignRegForStore uStoreMeanAvg;
    AscendC::MicroAPI::RegTensor<float> vX, vPartial0, vPartial1;
    AscendC::MicroAPI::RegTensor<float> vPart0, vPart1, vMeanSum, vMeanAvg;
    uint32_t repeat0 = reduceNum / oneRepeatSizeB32;
    uint32_t repeat1 = (tailCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint32_t storeCount = 1;
    __ubuf__ float* workStorePtr0 = workPtr;
    __ubuf__ float* workStorePtr1 = workPtr + oneRepeatSizeB32;

    maskScalar = AscendC::MicroAPI::UpdateMask<float>(storeCount);
    for (uint16_t i = 0; i < repeat0; i++) {
        uint32_t offset = i * oneRepeatSizeB32;
        uint32_t maskCount0 = reduceNum > offset ? reduceNum - offset : 0;
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(maskCount0);
        AscendC::MicroAPI::LoadAlign(vX, xPtr + offset);
        AscendC::MicroAPI::Duplicate(vPart0, float(0.0), maskScalar);
        AscendC::MicroAPI::ReduceSum(vPart0, vX, maskFull0);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr0, vPart0, uStorePart0, static_cast<uint32_t>(1));
    }
    for (uint16_t i = 0; i < repeat1; i++) {
        uint32_t offset = i * oneRepeatSizeB32;
        uint32_t maskCount1 = tailCount > offset ? tailCount - offset : 0;
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(maskCount1);
        AscendC::MicroAPI::LoadAlign(vX, xPtr + reduceNum + offset);
        AscendC::MicroAPI::Duplicate(vPart1, float(0.0), maskScalar);
        AscendC::MicroAPI::ReduceSum(vPart1, vX, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr1, vPart1, uStorePart1, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr0, uStorePart0, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr1, uStorePart1, static_cast<int32_t>(0));

    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    uint32_t partCount0 = repeat0;
    uint32_t partCount1 = repeat1;
    maskFull0 = AscendC::MicroAPI::UpdateMask<float>(partCount0);
    maskFull1 = AscendC::MicroAPI::UpdateMask<float>(partCount1);
    AscendC::MicroAPI::LoadAlign(vPartial0, workPtr);
    AscendC::MicroAPI::LoadAlign(vPartial1, workPtr + oneRepeatSizeB32);
    AscendC::MicroAPI::Duplicate(vPart0, float(0.0), maskScalar);
    AscendC::MicroAPI::Duplicate(vPart1, float(0.0), maskScalar);
    AscendC::MicroAPI::ReduceSum(vPart0, vPartial0, maskFull0);
    AscendC::MicroAPI::ReduceSum(vPart1, vPartial1, maskFull1);
    AscendC::MicroAPI::Add(vMeanSum, vPart0, vPart1, maskScalar);

    __ubuf__ float* meanStorePtr = meanPtr;
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vPart0, uStoreMean, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vPart1, uStoreMean, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(meanStorePtr, uStoreMean, static_cast<int32_t>(0));

    AscendC::MicroAPI::Muls(vMeanAvg, vMeanSum, meanFactor, maskScalar);
    __ubuf__ float* meanAvgStorePtr = workPtr;
    AscendC::MicroAPI::StoreUnAlign(meanAvgStorePtr, vMeanAvg, uStoreMeanAvg, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(meanAvgStorePtr, uStoreMeanAvg, static_cast<int32_t>(0));
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::SubSquareReduceOneSegmentVf(
    __ubuf__ float* rstdPtr, __ubuf__ float* xPtr, __ubuf__ float* workPtr, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull;
    AscendC::MicroAPI::MaskReg maskScalar;
    AscendC::MicroAPI::UnalignRegForStore uStorePart;
    AscendC::MicroAPI::UnalignRegForStore uStoreRstd;
    AscendC::MicroAPI::RegTensor<float> vMean, vX, vDelta, vSquare, vPartial, vPart, vZero;
    uint32_t repeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint32_t storeCount = 1;
    __ubuf__ float* workStorePtr = workPtr;

    maskScalar = AscendC::MicroAPI::UpdateMask<float>(storeCount);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vMean, workPtr);
    AscendC::MicroAPI::Duplicate(vZero, float(0.0), maskScalar);
    for (uint16_t i = 0; i < repeatTimes; i++) {
        uint32_t offset = i * oneRepeatSizeB32;
        uint32_t maskCount = calCount > offset ? calCount - offset : 0;
        maskFull = AscendC::MicroAPI::UpdateMask<float>(maskCount);
        AscendC::MicroAPI::LoadAlign(vX, xPtr + offset);
        AscendC::MicroAPI::Sub(vDelta, vX, vMean, maskFull);
        AscendC::MicroAPI::Mul(vSquare, vDelta, vDelta, maskFull);
        AscendC::MicroAPI::Duplicate(vPart, float(0.0), maskScalar);
        AscendC::MicroAPI::ReduceSum(vPart, vSquare, maskFull);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vPart, uStorePart, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr, uStorePart, static_cast<int32_t>(0));

    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    uint32_t partCount = repeatTimes;
    maskFull = AscendC::MicroAPI::UpdateMask<float>(partCount);
    AscendC::MicroAPI::LoadAlign(vPartial, workPtr);
    AscendC::MicroAPI::Duplicate(vPart, float(0.0), maskScalar);
    AscendC::MicroAPI::ReduceSum(vPart, vPartial, maskFull);

    __ubuf__ float* rstdStorePtr = rstdPtr;
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vPart, uStoreRstd, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vZero, uStoreRstd, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(rstdStorePtr, uStoreRstd, static_cast<int32_t>(0));
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::SubSquareReduceTwoSegmentVf(
    __ubuf__ float* rstdPtr, __ubuf__ float* xPtr, __ubuf__ float* workPtr, uint32_t tailCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::MaskReg maskScalar;
    AscendC::MicroAPI::UnalignRegForStore uStorePart0;
    AscendC::MicroAPI::UnalignRegForStore uStorePart1;
    AscendC::MicroAPI::UnalignRegForStore uStoreRstd;
    AscendC::MicroAPI::RegTensor<float> vMean, vX, vDelta, vSquare;
    AscendC::MicroAPI::RegTensor<float> vPartial0, vPartial1, vPart0, vPart1;
    uint32_t repeat0 = reduceNum / oneRepeatSizeB32;
    uint32_t repeat1 = (tailCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint32_t storeCount = 1;
    __ubuf__ float* workStorePtr0 = workPtr;
    __ubuf__ float* workStorePtr1 = workPtr + oneRepeatSizeB32;

    maskScalar = AscendC::MicroAPI::UpdateMask<float>(storeCount);
    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(vMean, workPtr);
    for (uint16_t i = 0; i < repeat0; i++) {
        uint32_t offset = i * oneRepeatSizeB32;
        uint32_t maskCount0 = reduceNum > offset ? reduceNum - offset : 0;
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(maskCount0);
        AscendC::MicroAPI::LoadAlign(vX, xPtr + offset);
        AscendC::MicroAPI::Sub(vDelta, vX, vMean, maskFull0);
        AscendC::MicroAPI::Mul(vSquare, vDelta, vDelta, maskFull0);
        AscendC::MicroAPI::Duplicate(vPart0, float(0.0), maskScalar);
        AscendC::MicroAPI::ReduceSum(vPart0, vSquare, maskFull0);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr0, vPart0, uStorePart0, static_cast<uint32_t>(1));
    }
    for (uint16_t i = 0; i < repeat1; i++) {
        uint32_t offset = i * oneRepeatSizeB32;
        uint32_t maskCount1 = tailCount > offset ? tailCount - offset : 0;
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(maskCount1);
        AscendC::MicroAPI::LoadAlign(vX, xPtr + reduceNum + offset);
        AscendC::MicroAPI::Sub(vDelta, vX, vMean, maskFull1);
        AscendC::MicroAPI::Mul(vSquare, vDelta, vDelta, maskFull1);
        AscendC::MicroAPI::Duplicate(vPart1, float(0.0), maskScalar);
        AscendC::MicroAPI::ReduceSum(vPart1, vSquare, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr1, vPart1, uStorePart1, static_cast<uint32_t>(1));
    }
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr0, uStorePart0, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr1, uStorePart1, static_cast<int32_t>(0));

    AscendC::Reg::LocalMemBar<AscendC::Reg::MemType::VEC_STORE, AscendC::Reg::MemType::VEC_LOAD>();
    uint32_t partCount0 = repeat0;
    uint32_t partCount1 = repeat1;
    maskFull0 = AscendC::MicroAPI::UpdateMask<float>(partCount0);
    maskFull1 = AscendC::MicroAPI::UpdateMask<float>(partCount1);
    AscendC::MicroAPI::LoadAlign(vPartial0, workPtr);
    AscendC::MicroAPI::LoadAlign(vPartial1, workPtr + oneRepeatSizeB32);
    AscendC::MicroAPI::Duplicate(vPart0, float(0.0), maskScalar);
    AscendC::MicroAPI::Duplicate(vPart1, float(0.0), maskScalar);
    AscendC::MicroAPI::ReduceSum(vPart0, vPartial0, maskFull0);
    AscendC::MicroAPI::ReduceSum(vPart1, vPartial1, maskFull1);

    __ubuf__ float* rstdStorePtr = rstdPtr;
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vPart0, uStoreRstd, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vPart1, uStoreRstd, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(rstdStorePtr, uStoreRstd, static_cast<int32_t>(0));
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ScaleBiasTemplate(
    const LocalTensor<float>& xLocal, const int64_t offset, const LocalTensor<float>& gammaLocal,
    const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset, const float mean, const float rstd,
    const int64_t calcNum)
{
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr() + offset;
    __ubuf__ float* gammaPtr = (__ubuf__ float*)gammaLocal.GetPhyAddr();
    __ubuf__ float* betaPtr = (__ubuf__ float*)betaLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    ScaleBiasVf(
        xPtr, gammaPtr, betaPtr, static_cast<uint32_t>(gammaBetaOffset), mean, rstd,
        static_cast<uint32_t>(calcNum));
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::ScaleBiasVf(
    __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, uint32_t gammaBetaOffset,
    const float mean, const float rstd, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskAll;
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<float> vGamma, vBeta, vScale, vBias;
    AscendC::MicroAPI::RegTensor<float> vX0, vX1, vOut0, vOut1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    maskAll = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vGamma, gammaPtr + gammaBetaOffset);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vBeta, betaPtr + gammaBetaOffset);
    AscendC::MicroAPI::Muls(vScale, vGamma, rstd, maskAll);
    AscendC::MicroAPI::Muls(vBias, vScale, -mean, maskAll);
    AscendC::MicroAPI::Add(vBias, vBias, vBeta, maskAll);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        uint32_t maskCount0 = calCount > offset0 ? calCount - offset0 : 0;
        uint32_t maskCount1 = calCount > offset1 ? calCount - offset1 : 0;
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(maskCount0);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(maskCount1);
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::Mul(vOut0, vX0, vScale, maskFull0);
        AscendC::MicroAPI::Mul(vOut1, vX1, vScale, maskFull1);
        AscendC::MicroAPI::Add(vOut0, vOut0, vBias, maskFull0);
        AscendC::MicroAPI::Add(vOut1, vOut1, vBias, maskFull1);
        AscendC::MicroAPI::StoreAlign(xPtr + offset0, vOut0, maskFull0);
        AscendC::MicroAPI::StoreAlign(xPtr + offset1, vOut1, maskFull1);
    }
}
} // namespace GroupNormSwish
#endif // GROUP_NORM_SWISH_NORM_B16_H
