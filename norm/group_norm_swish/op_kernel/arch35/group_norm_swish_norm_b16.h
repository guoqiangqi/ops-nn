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

constexpr static AscendC::MicroAPI::CastTrait castB16ToB32 = {AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
constexpr static AscendC::MicroAPI::CastTrait castB32ToB16 = {AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT, AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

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
    __aicore__ inline void ComputeSmallHWInner(
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const float mean, const float rstd,
        const int64_t dBegin, const int64_t dNum);
    __aicore__ inline void ComputeNormHWInner(
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset,
        const float mean, const float rstd, const int64_t calcNum);
    static __simd_vf__ inline void SubSquareReduceWithMeanVf(
        __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr, __ubuf__ float* workPtr, __ubuf__ T1* srcPtr,
        const float numRec, uint32_t calCount);
    __aicore__ inline void SubSquareReduceWithMeanTemplate(
        const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal,
        const LocalTensor<float>& workLocal, const LocalTensor<T1>& srcLocal,
        const float numRec, const int64_t calcNum);
    static __simd_vf__ inline void ScaleBiasSwishVf(
        __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, uint32_t gammaBetaOffset,
        const float mean, const float rstd, const float scaleFactor, uint32_t calCount);
    static __simd_vf__ inline void ScaleBiasSwishVf(
        __ubuf__ T1* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr,
        uint32_t gammaBetaOffset, const float mean, const float rstd, const float scaleFactor, uint32_t calCount);
    static __simd_vf__ inline void ScaleBiasNoSwishVf(
        __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, uint32_t gammaBetaOffset,
        const float mean, const float rstd, uint32_t calCount);
    static __simd_vf__ inline void ScaleBiasNoSwishVf(
        __ubuf__ T1* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr,
        uint32_t gammaBetaOffset, const float mean, const float rstd, uint32_t calCount);
    __aicore__ inline void ScaleBiasSwishTemplate(
        const LocalTensor<float>& xLocal, const int64_t offset, const LocalTensor<float>& gammaLocal,
        const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset, const float mean, const float rstd,
        const int64_t calcNum);
    __aicore__ inline void ScaleBiasSwishTemplate(
        const LocalTensor<T1>& xLocal, const LocalTensor<T1>& yLocal, const int64_t offset,
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset,
        const float mean, const float rstd, const int64_t calcNum);
    static __simd_vf__ inline void StoreScalarVf(__ubuf__ float* dstPtr, uint32_t offset, const float value);
    __aicore__ inline void StoreScalarTemplate(
        const LocalTensor<float>& dstLocal, const int64_t offset, const float value);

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
        StoreScalarTemplate(this->meanOut, groupId, mean);
        StoreScalarTemplate(this->rstdOut, groupId, rstd);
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
        StoreScalarTemplate(this->meanOut, groupId, mean);
        StoreScalarTemplate(this->rstdOut, groupId, rstd);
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
    PipeBarrier<PIPE_V>();
    this->TwoPassSumOneLoop(this->tiling->loopTimes);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ComputeSumTwoPass(const int64_t num, const int64_t index)
{
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    SubSquareReduceWithMeanTemplate(
        this->meanUb[index * 2], this->rstdUb[index * 2], this->x2Ub32, xUb,
        float(1.0) / float(num), num);
    this->inQueueX.template FreeTensor(xUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ComputeSmallHWInner(
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const float mean, const float rstd,
    const int64_t dBegin, const int64_t dNum)
{
    int64_t calcNum = dNum * this->tiling->hwNum;
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    LocalTensor<T1> yUb = this->outQueueY.template AllocTensor<T1>();
    for (int64_t i = 0; i < dNum; i++) {
        ScaleBiasSwishTemplate(
            xUb, yUb, i * this->tiling->hwNum, gammaLocal, betaLocal, dBegin + i, mean, rstd,
            this->tiling->hwNum);
    }
    this->inQueueX.template FreeTensor(xUb);
    this->outQueueY.template EnQue(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ComputeNormHWInner(
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset,
    const float mean, const float rstd, const int64_t calcNum)
{
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    LocalTensor<T1> yUb = this->outQueueY.template AllocTensor<T1>();
    ScaleBiasSwishTemplate(xUb, yUb, 0, gammaLocal, betaLocal, gammaBetaOffset, mean, rstd, calcNum);
    this->inQueueX.template FreeTensor(xUb);
    this->outQueueY.template EnQue(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::SubSquareReduceWithMeanTemplate(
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
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ScaleBiasSwishTemplate(
    const LocalTensor<float>& xLocal, const int64_t offset, const LocalTensor<float>& gammaLocal,
    const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset, const float mean, const float rstd,
    const int64_t calcNum)
{
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr() + offset;
    __ubuf__ float* gammaPtr = (__ubuf__ float*)gammaLocal.GetPhyAddr();
    __ubuf__ float* betaPtr = (__ubuf__ float*)betaLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    if (this->tiling->activateSwish) {
        ScaleBiasSwishVf(
            xPtr, gammaPtr, betaPtr, static_cast<uint32_t>(gammaBetaOffset), mean, rstd,
            -this->tiling->swishScale, static_cast<uint32_t>(calcNum));
    } else {
        ScaleBiasNoSwishVf(
            xPtr, gammaPtr, betaPtr, static_cast<uint32_t>(gammaBetaOffset), mean, rstd,
            static_cast<uint32_t>(calcNum));
    }
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::ScaleBiasSwishTemplate(
    const LocalTensor<T1>& xLocal, const LocalTensor<T1>& yLocal, const int64_t offset,
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset,
    const float mean, const float rstd, const int64_t calcNum)
{
    __ubuf__ T1* xPtr = (__ubuf__ T1*)xLocal.GetPhyAddr() + offset;
    __ubuf__ T1* yPtr = (__ubuf__ T1*)yLocal.GetPhyAddr() + offset;
    __ubuf__ float* gammaPtr = (__ubuf__ float*)gammaLocal.GetPhyAddr();
    __ubuf__ float* betaPtr = (__ubuf__ float*)betaLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    if (this->tiling->activateSwish) {
        ScaleBiasSwishVf(
            xPtr, yPtr, gammaPtr, betaPtr, static_cast<uint32_t>(gammaBetaOffset), mean, rstd,
            -this->tiling->swishScale, static_cast<uint32_t>(calcNum));
    } else {
        ScaleBiasNoSwishVf(
            xPtr, yPtr, gammaPtr, betaPtr, static_cast<uint32_t>(gammaBetaOffset), mean, rstd,
            static_cast<uint32_t>(calcNum));
    }
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishNormB16<T1, T2>::StoreScalarTemplate(
    const LocalTensor<float>& dstLocal, const int64_t offset, const float value)
{
    __ubuf__ float* dstPtr = (__ubuf__ float*)dstLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    StoreScalarVf(dstPtr, static_cast<uint32_t>(offset), value);
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::SubSquareReduceWithMeanVf(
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

    uint32_t fullRepeatTimes = calCount / oneRepeatSizeB32;
    uint32_t tailCount = calCount % oneRepeatSizeB32;
    uint32_t reduceRepeatTimes = fullRepeatTimes + (tailCount == 0 ? 0 : 1);
    uint16_t pairRepeatTimes = static_cast<uint16_t>(fullRepeatTimes / 2);
    __ubuf__ float* workStorePtr = workPtr;
    maskFull0 = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    maskFull1 = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc0B16, srcPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc1B16, srcPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vSrc0, vSrc0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vSrc1, vSrc1B16, maskFull1);
        AscendC::MicroAPI::ReduceSum(vReduce0, vSrc0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vReduce1, vSrc1, maskFull1);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce0, uStoreMeanWork, scalarCount);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce1, uStoreMeanWork, scalarCount);
    }
    if ((fullRepeatTimes % 2) != 0) {
        uint32_t offset0 = (fullRepeatTimes - 1) * oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc0B16, srcPtr + offset0);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vSrc0, vSrc0B16, maskFull0);
        AscendC::MicroAPI::ReduceSum(vReduce0, vSrc0, maskFull0);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce0, uStoreMeanWork, scalarCount);
    }
    if (tailCount != 0) {
        uint32_t offset0 = fullRepeatTimes * oneRepeatSizeB32;
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(tailCount);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc0B16, srcPtr + offset0);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vSrc0, vSrc0B16, maskFull0);
        AscendC::MicroAPI::ReduceSum(vReduce0, vSrc0, maskFull0);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce0, uStoreMeanWork, scalarCount);
    }
    AscendC::MicroAPI::StoreUnAlignPost(workStorePtr, uStoreMeanWork, static_cast<int32_t>(0));

    uint32_t firstReduceCount =
        calCount > static_cast<uint32_t>(reduceNum) ? reduceNum / oneRepeatSizeB32 : reduceRepeatTimes;
    uint32_t secondReduceCount = reduceRepeatTimes - firstReduceCount;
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
    __ubuf__ float* meanStorePtr = meanPtr;
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vReduce0, uStoreMean, scalarCount);
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vReduce1, uStoreMean, scalarCount);
    AscendC::MicroAPI::StoreUnAlignPost(meanStorePtr, uStoreMean, static_cast<int32_t>(0));
    AscendC::MicroAPI::Add(vMeanSum, vReduce0, vReduce1, maskScalar);
    AscendC::MicroAPI::Muls(vMeanScalar, vMeanSum, numRec, maskScalar);

    workStorePtr = workPtr;
    maskFull0 = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    maskFull1 = AscendC::MicroAPI::CreateMask<float, AscendC::MicroAPI::MaskPattern::ALL>();
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc0B16, srcPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc1B16, srcPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vSrc0, vSrc0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vSrc1, vSrc1B16, maskFull1);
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
    if ((fullRepeatTimes % 2) != 0) {
        uint32_t offset0 = (fullRepeatTimes - 1) * oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc0B16, srcPtr + offset0);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vSrc0, vSrc0B16, maskFull0);
        AscendC::MicroAPI::Duplicate(vMean0, vMeanScalar, maskFull0);
        AscendC::MicroAPI::Sub(vSub0, vSrc0, vMean0, maskFull0);
        AscendC::MicroAPI::Mul(vSquare0, vSub0, vSub0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vReduce0, vSquare0, maskFull0);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce0, uStoreRstdWork, scalarCount);
    }
    if (tailCount != 0) {
        uint32_t offset0 = fullRepeatTimes * oneRepeatSizeB32;
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(tailCount);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vSrc0B16, srcPtr + offset0);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vSrc0, vSrc0B16, maskFull0);
        AscendC::MicroAPI::Duplicate(vMean0, vMeanScalar, maskFull0);
        AscendC::MicroAPI::Sub(vSub0, vSrc0, vMean0, maskFull0);
        AscendC::MicroAPI::Mul(vSquare0, vSub0, vSub0, maskFull0);
        AscendC::MicroAPI::ReduceSum(vReduce0, vSquare0, maskFull0);
        AscendC::MicroAPI::StoreUnAlign(workStorePtr, vReduce0, uStoreRstdWork, scalarCount);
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
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::ScaleBiasSwishVf(
    __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, uint32_t gammaBetaOffset,
    const float mean, const float rstd, const float scaleFactor, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<float> vGamma, vBeta;
    AscendC::MicroAPI::RegTensor<float> vX0, vMul0, vBias0, vY0, vDenScaled0, vDenExp0, vDen0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vMul1, vBias1, vY1, vDenScaled1, vDenExp1, vDen1, vOut1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vGamma, gammaPtr + gammaBetaOffset);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vBeta, betaPtr + gammaBetaOffset);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::Mul(vMul0, vX0, vGamma, maskFull0);
        AscendC::MicroAPI::Mul(vMul1, vX1, vGamma, maskFull1);
        AscendC::MicroAPI::Muls(vMul0, vMul0, rstd, maskFull0);
        AscendC::MicroAPI::Muls(vMul1, vMul1, rstd, maskFull1);
        AscendC::MicroAPI::Muls(vBias0, vGamma, -rstd * mean, maskFull0);
        AscendC::MicroAPI::Muls(vBias1, vGamma, -rstd * mean, maskFull1);
        AscendC::MicroAPI::Add(vBias0, vBias0, vBeta, maskFull0);
        AscendC::MicroAPI::Add(vBias1, vBias1, vBeta, maskFull1);
        AscendC::MicroAPI::Add(vY0, vMul0, vBias0, maskFull0);
        AscendC::MicroAPI::Add(vY1, vMul1, vBias1, maskFull1);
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
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::ScaleBiasSwishVf(
    __ubuf__ T1* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr,
    uint32_t gammaBetaOffset, const float mean, const float rstd, const float scaleFactor, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<T1> vX0B16, vX1B16, vOut0B16, vOut1B16;
    AscendC::MicroAPI::RegTensor<float> vGamma, vBeta;
    AscendC::MicroAPI::RegTensor<float> vX0, vMul0, vBias0, vY0, vDenScaled0, vDenExp0, vDen0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vMul1, vBias1, vY1, vDenScaled1, vDenExp1, vDen1, vOut1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vGamma, gammaPtr + gammaBetaOffset);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vBeta, betaPtr + gammaBetaOffset);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX0B16, xPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX1B16, xPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vX0, vX0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vX1, vX1B16, maskFull1);
        AscendC::MicroAPI::Mul(vMul0, vX0, vGamma, maskFull0);
        AscendC::MicroAPI::Mul(vMul1, vX1, vGamma, maskFull1);
        AscendC::MicroAPI::Muls(vMul0, vMul0, rstd, maskFull0);
        AscendC::MicroAPI::Muls(vMul1, vMul1, rstd, maskFull1);
        AscendC::MicroAPI::Muls(vBias0, vGamma, -rstd * mean, maskFull0);
        AscendC::MicroAPI::Muls(vBias1, vGamma, -rstd * mean, maskFull1);
        AscendC::MicroAPI::Add(vBias0, vBias0, vBeta, maskFull0);
        AscendC::MicroAPI::Add(vBias1, vBias1, vBeta, maskFull1);
        AscendC::MicroAPI::Add(vY0, vMul0, vBias0, maskFull0);
        AscendC::MicroAPI::Add(vY1, vMul1, vBias1, maskFull1);
        AscendC::MicroAPI::Muls(vDenScaled0, vY0, scaleFactor, maskFull0);
        AscendC::MicroAPI::Muls(vDenScaled1, vY1, scaleFactor, maskFull1);
        AscendC::MicroAPI::Exp(vDenExp0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Exp(vDenExp1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vDen0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vDen1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vOut0, vY0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vOut1, vY1, vDen1, maskFull1);
        AscendC::MicroAPI::Cast<T1, float, castB32ToB16>(vOut0B16, vOut0, maskFull0);
        AscendC::MicroAPI::Cast<T1, float, castB32ToB16>(vOut1B16, vOut1, maskFull1);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset0, vOut0B16, maskFull0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset1, vOut1B16, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::ScaleBiasNoSwishVf(
    __ubuf__ T1* xPtr, __ubuf__ T1* yPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr,
    uint32_t gammaBetaOffset, const float mean, const float rstd, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<T1> vX0B16, vX1B16, vOut0B16, vOut1B16;
    AscendC::MicroAPI::RegTensor<float> vGamma, vBeta;
    AscendC::MicroAPI::RegTensor<float> vX0, vMul0, vBias0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vMul1, vBias1, vOut1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vGamma, gammaPtr + gammaBetaOffset);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vBeta, betaPtr + gammaBetaOffset);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX0B16, xPtr + offset0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
            vX1B16, xPtr + offset1);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vX0, vX0B16, maskFull0);
        AscendC::MicroAPI::Cast<float, T1, castB16ToB32>(vX1, vX1B16, maskFull1);
        AscendC::MicroAPI::Mul(vMul0, vX0, vGamma, maskFull0);
        AscendC::MicroAPI::Mul(vMul1, vX1, vGamma, maskFull1);
        AscendC::MicroAPI::Muls(vMul0, vMul0, rstd, maskFull0);
        AscendC::MicroAPI::Muls(vMul1, vMul1, rstd, maskFull1);
        AscendC::MicroAPI::Muls(vBias0, vGamma, -rstd * mean, maskFull0);
        AscendC::MicroAPI::Muls(vBias1, vGamma, -rstd * mean, maskFull1);
        AscendC::MicroAPI::Add(vBias0, vBias0, vBeta, maskFull0);
        AscendC::MicroAPI::Add(vBias1, vBias1, vBeta, maskFull1);
        AscendC::MicroAPI::Add(vOut0, vMul0, vBias0, maskFull0);
        AscendC::MicroAPI::Add(vOut1, vMul1, vBias1, maskFull1);
        AscendC::MicroAPI::Cast<T1, float, castB32ToB16>(vOut0B16, vOut0, maskFull0);
        AscendC::MicroAPI::Cast<T1, float, castB32ToB16>(vOut1B16, vOut1, maskFull1);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset0, vOut0B16, maskFull0);
        AscendC::MicroAPI::DataCopy<T1, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
            yPtr + offset1, vOut1B16, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::ScaleBiasNoSwishVf(
    __ubuf__ float* xPtr, __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, uint32_t gammaBetaOffset,
    const float mean, const float rstd, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::RegTensor<float> vGamma, vBeta;
    AscendC::MicroAPI::RegTensor<float> vX0, vMul0, vBias0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vMul1, vBias1, vOut1;

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vGamma, gammaPtr + gammaBetaOffset);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vBeta, betaPtr + gammaBetaOffset);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::Mul(vMul0, vX0, vGamma, maskFull0);
        AscendC::MicroAPI::Mul(vMul1, vX1, vGamma, maskFull1);
        AscendC::MicroAPI::Muls(vMul0, vMul0, rstd, maskFull0);
        AscendC::MicroAPI::Muls(vMul1, vMul1, rstd, maskFull1);
        AscendC::MicroAPI::Muls(vBias0, vGamma, -rstd * mean, maskFull0);
        AscendC::MicroAPI::Muls(vBias1, vGamma, -rstd * mean, maskFull1);
        AscendC::MicroAPI::Add(vBias0, vBias0, vBeta, maskFull0);
        AscendC::MicroAPI::Add(vBias1, vBias1, vBeta, maskFull1);
        AscendC::MicroAPI::Add(vOut0, vMul0, vBias0, maskFull0);
        AscendC::MicroAPI::Add(vOut1, vMul1, vBias1, maskFull1);
        AscendC::MicroAPI::StoreAlign(xPtr + offset0, vOut0, maskFull0);
        AscendC::MicroAPI::StoreAlign(xPtr + offset1, vOut1, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishNormB16<T1, T2>::StoreScalarVf(
    __ubuf__ float* dstPtr, uint32_t offset, const float value)
{
    AscendC::MicroAPI::UnalignRegForStore uStore;
    AscendC::MicroAPI::RegTensor<float> vValue;
    __ubuf__ float* storePtr = dstPtr + offset;

    AscendC::MicroAPI::Duplicate(vValue, value);
    AscendC::MicroAPI::StoreUnAlign(storePtr, vValue, uStore, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(storePtr, uStore, static_cast<int32_t>(0));
}
} // namespace GroupNormSwish
#endif // GROUP_NORM_SWISH_NORM_B16_H
