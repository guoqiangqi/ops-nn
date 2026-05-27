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
 * \file group_norm_swish_small_b32.h
 * \brief
 */

#ifndef GROUP_NORM_SWISH_SMALL_B32_H
#define GROUP_NORM_SWISH_SMALL_B32_H

#include "group_norm_swish_base.h"

namespace GroupNormSwish {
using namespace AscendC;

template <typename T1, typename T2>
class GroupNormSwishSmallB32 : public GroupNormSwishBase<T1, T2> {
public:
    __aicore__ inline GroupNormSwishSmallB32(){};
    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
        const GroupNormSwishTilingData* tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ProcessPerCore(const int64_t groupNum);
    __aicore__ inline void Compute(const int64_t groupNum);
    __aicore__ inline void ComputeOneLoop(const int64_t groupNum);
    __aicore__ inline void ComputeMeanAndRstd(const int64_t groupId, const LocalTensor<float>& xUb);
    __aicore__ inline void ComputeOneLoopInner(
        const int64_t groupId, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal,
        const LocalTensor<float>& xUb);
    __aicore__ inline void ComputeMulLoop(const int64_t groupNum);
    __aicore__ inline void ComputeMulLoopInner(
        const int64_t groupId, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal);
    __aicore__ inline void CalcGroupNormSwish(
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset,
        const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal);
    static __simd_vf__ inline void SubSquareReduceWithMeanVf(
        __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr, __ubuf__ float* workPtr, __ubuf__ float* srcPtr,
        const float numRec, uint32_t calCount);
    __aicore__ inline void SubSquareReduceWithMeanTemplate(
        const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal,
        const LocalTensor<float>& workLocal, const LocalTensor<float>& srcLocal, const float numRec,
        const int64_t calcNum);
    static __simd_vf__ inline void StoreStatsVf(
        __ubuf__ float* meanOutPtr, __ubuf__ float* rstdOutPtr, __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr,
        uint32_t outOffset, const float numRec, const float epsilon);
    __aicore__ inline void StoreStatsTemplate(
        const LocalTensor<float>& meanOutLocal, const LocalTensor<float>& rstdOutLocal,
        const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal, const int64_t outOffset);
    static __simd_vf__ inline void GroupNormSwishStatsVf(
        __ubuf__ float* yPtr, __ubuf__ float* xPtr, __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr,
        __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, uint32_t gammaBetaOffset, const float numRec,
        const float epsilon, const float scaleFactor, uint32_t calCount);
    static __simd_vf__ inline void GroupNormNoSwishStatsVf(
        __ubuf__ float* yPtr, __ubuf__ float* xPtr, __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr,
        __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, uint32_t gammaBetaOffset, const float numRec,
        const float epsilon, uint32_t calCount);
    __aicore__ inline void GroupNormSwishStatsTemplate(
        const LocalTensor<float>& yLocal, const LocalTensor<float>& xLocal, const int64_t offset,
        const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset,
        const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal, const int64_t calcNum);

private:
    static constexpr uint32_t oneRepeatSizeB32 = AscendC::GetVecLen() / sizeof(float);
};

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::Init(
    GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR y, GM_ADDR mean, GM_ADDR rstd,
    const GroupNormSwishTilingData* tilingData, TPipe* pipeIn)
{
    GroupNormSwishBase<T1, T2>::InitGlobal(x, gamma, beta, y, mean, rstd, tilingData, pipeIn);
    GroupNormSwishBase<T1, T2>::InitLocalB32(this->tiling->shapeCAlign, this->tiling->groupPerCoreAlign, oneBlockNum);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::Process()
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
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::ProcessPerCore(const int64_t groupNum)
{
    this->CopyInGammaAndBeta(0, this->tiling->shapeCAlign, this->tiling->shapeC);
    Compute(groupNum);
    this->CastMeanAndRstd(groupNum);
    this->CopyOutMeanAndRstd(groupNum);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::Compute(const int64_t groupNum)
{
    if (this->tiling->hwNum % 8 == 0) {
        ComputeOneLoop(groupNum);
    } else {
        ComputeMulLoop(groupNum);
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::ComputeOneLoop(const int64_t groupNum)
{
    LocalTensor<float> gammaLocal = this->inQueueGamma.template DeQue<float>();
    LocalTensor<float> betaLocal = this->inQueueBeta.template DeQue<float>();
    for (int64_t groupId = 0; groupId < groupNum; groupId++) {
        this->CopyInX(groupId * this->tiling->numPerGroup, this->tiling->numPerGroup);
        LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
        ComputeMeanAndRstd(groupId, xUb);
        ComputeOneLoopInner(groupId, gammaLocal, betaLocal, xUb);
        this->inQueueX.template FreeTensor(xUb);
        this->CopyOutY(groupId * this->tiling->numPerGroup, this->tiling->numPerGroup);
    }
    this->inQueueGamma.template FreeTensor(gammaLocal);
    this->inQueueBeta.template FreeTensor(betaLocal);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::ComputeMeanAndRstd(
    const int64_t groupId, const LocalTensor<float>& xUb)
{
    SubSquareReduceWithMeanTemplate(
        this->meanUb, this->rstdUb, this->x2Ub32, xUb, this->numRec, this->tiling->numPerGroup);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::ComputeOneLoopInner(
    const int64_t groupId, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal,
    const LocalTensor<float>& xUb)
{
    int64_t groupIdGlobal = (this->blockIdx * this->tiling->groupPerCore + groupId) % this->tiling->numGroups;
    int64_t channelIdGlobal = groupIdGlobal * this->tiling->shapeD;
    StoreStatsTemplate(this->meanOut, this->rstdOut, this->meanUb, this->rstdUb, groupId);
    LocalTensor<T1> yUb = this->outQueueY.template AllocTensor<T1>();
    for (int64_t i = 0; i < this->tiling->shapeD; i++) {
        int64_t xOffset = i * this->tiling->hwNum;
        GroupNormSwishStatsTemplate(
            yUb, xUb, xOffset, gammaLocal, betaLocal, channelIdGlobal + i, this->meanUb, this->rstdUb,
            this->tiling->hwNum);
    }
    this->outQueueY.template EnQue(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::ComputeMulLoop(const int64_t groupNum)
{
    LocalTensor<float> gammaLocal = this->inQueueGamma.template DeQue<float>();
    LocalTensor<float> betaLocal = this->inQueueBeta.template DeQue<float>();
    for (int64_t groupId = 0; groupId < groupNum; groupId++) {
        this->CopyInX(groupId * this->tiling->numPerGroup, this->tiling->numPerGroup);
        LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
        ComputeMeanAndRstd(groupId, xUb);
        this->inQueueX.template FreeTensor(xUb);
        ComputeMulLoopInner(groupId, gammaLocal, betaLocal);
    }
    this->inQueueGamma.template FreeTensor(gammaLocal);
    this->inQueueBeta.template FreeTensor(betaLocal);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::ComputeMulLoopInner(
    const int64_t groupId, const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal)
{
    int64_t groupIdGlobal = (this->blockIdx * this->tiling->groupPerCore + groupId) % this->tiling->numGroups;
    int64_t channelIdGlobal = groupIdGlobal * this->tiling->shapeD;
    StoreStatsTemplate(this->meanOut, this->rstdOut, this->meanUb, this->rstdUb, groupId);
    for (int64_t i = 0; i < this->tiling->shapeD; i++) {
        int64_t xOffset = groupId * this->tiling->numPerGroup + i * this->tiling->hwNum;
        this->CopyInX(xOffset, this->tiling->hwNum);
        CalcGroupNormSwish(gammaLocal, betaLocal, channelIdGlobal + i, this->meanUb, this->rstdUb);
        this->CopyOutY(xOffset, this->tiling->hwNum);
    }
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::CalcGroupNormSwish(
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset,
    const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal)
{
    LocalTensor<T1> xUb = this->inQueueX.template DeQue<T1>();
    LocalTensor<T1> yUb = this->outQueueY.template AllocTensor<T1>();
    GroupNormSwishStatsTemplate(
        yUb, xUb, 0, gammaLocal, betaLocal, gammaBetaOffset, meanLocal, rstdLocal, this->tiling->hwNum);
    this->inQueueX.template FreeTensor(xUb);
    this->outQueueY.template EnQue(yUb);
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::SubSquareReduceWithMeanTemplate(
    const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal,
    const LocalTensor<float>& workLocal, const LocalTensor<float>& srcLocal, const float numRec,
    const int64_t calcNum)
{
    __ubuf__ float* meanPtr = (__ubuf__ float*)meanLocal.GetPhyAddr();
    __ubuf__ float* rstdPtr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __ubuf__ float* workPtr = (__ubuf__ float*)workLocal.GetPhyAddr();
    __ubuf__ float* srcPtr = (__ubuf__ float*)srcLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    SubSquareReduceWithMeanVf(meanPtr, rstdPtr, workPtr, srcPtr, numRec, static_cast<uint32_t>(calcNum));
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::StoreStatsTemplate(
    const LocalTensor<float>& meanOutLocal, const LocalTensor<float>& rstdOutLocal,
    const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal, const int64_t outOffset)
{
    __ubuf__ float* meanOutPtr = (__ubuf__ float*)meanOutLocal.GetPhyAddr();
    __ubuf__ float* rstdOutPtr = (__ubuf__ float*)rstdOutLocal.GetPhyAddr();
    __ubuf__ float* meanPtr = (__ubuf__ float*)meanLocal.GetPhyAddr();
    __ubuf__ float* rstdPtr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    StoreStatsVf(
        meanOutPtr, rstdOutPtr, meanPtr, rstdPtr, static_cast<uint32_t>(outOffset), this->numRec,
        this->tiling->epsilon);
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__aicore__ inline void GroupNormSwishSmallB32<T1, T2>::GroupNormSwishStatsTemplate(
    const LocalTensor<float>& yLocal, const LocalTensor<float>& xLocal, const int64_t offset,
    const LocalTensor<float>& gammaLocal, const LocalTensor<float>& betaLocal, const int64_t gammaBetaOffset,
    const LocalTensor<float>& meanLocal, const LocalTensor<float>& rstdLocal, const int64_t calcNum)
{
    __ubuf__ float* yPtr = (__ubuf__ float*)yLocal.GetPhyAddr() + offset;
    __ubuf__ float* xPtr = (__ubuf__ float*)xLocal.GetPhyAddr() + offset;
    __ubuf__ float* gammaPtr = (__ubuf__ float*)gammaLocal.GetPhyAddr();
    __ubuf__ float* betaPtr = (__ubuf__ float*)betaLocal.GetPhyAddr();
    __ubuf__ float* meanPtr = (__ubuf__ float*)meanLocal.GetPhyAddr();
    __ubuf__ float* rstdPtr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    PipeBarrier<PIPE_V>();
    if (this->tiling->activateSwish) {
        GroupNormSwishStatsVf(
            yPtr, xPtr, meanPtr, rstdPtr, gammaPtr, betaPtr, static_cast<uint32_t>(gammaBetaOffset), this->numRec,
            this->tiling->epsilon,
            -this->tiling->swishScale, static_cast<uint32_t>(calcNum));
    } else {
        GroupNormNoSwishStatsVf(
            yPtr, xPtr, meanPtr, rstdPtr, gammaPtr, betaPtr, static_cast<uint32_t>(gammaBetaOffset), this->numRec,
            this->tiling->epsilon,
            static_cast<uint32_t>(calcNum));
    }
    PipeBarrier<PIPE_V>();
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishSmallB32<T1, T2>::SubSquareReduceWithMeanVf(
    __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr, __ubuf__ float* workPtr, __ubuf__ float* srcPtr,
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
        AscendC::MicroAPI::LoadAlign(vSrc0, srcPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vSrc1, srcPtr + offset1);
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
    __ubuf__ float* meanStorePtr = meanPtr;
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vReduce0, uStoreMean, scalarCount);
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vReduce1, uStoreMean, scalarCount);
    AscendC::MicroAPI::StoreUnAlignPost(meanStorePtr, uStoreMean, static_cast<int32_t>(0));
    AscendC::MicroAPI::Add(vMeanSum, vReduce0, vReduce1, maskScalar);
    AscendC::MicroAPI::Muls(vMeanScalar, vMeanSum, numRec, maskScalar);

    workStorePtr = workPtr;
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vSrc0, srcPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vSrc1, srcPtr + offset1);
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
__simd_vf__ inline void GroupNormSwishSmallB32<T1, T2>::StoreStatsVf(
    __ubuf__ float* meanOutPtr, __ubuf__ float* rstdOutPtr, __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr,
    uint32_t outOffset, const float numRec, const float epsilon)
{
    AscendC::MicroAPI::MaskReg maskPair;
    AscendC::MicroAPI::UnalignRegForLoad uLoadMean;
    AscendC::MicroAPI::UnalignRegForLoad uLoadRstd;
    AscendC::MicroAPI::UnalignRegForStore uStoreMean;
    AscendC::MicroAPI::UnalignRegForStore uStoreRstd;
    AscendC::MicroAPI::RegTensor<float> vMeanPair, vRstdPair;
    AscendC::MicroAPI::RegTensor<float> vMeanSum, vVarSum, vMean, vVar, vVarEps, vSqrt, vOne, vRstd;
    uint32_t pairCount = 2;
    maskPair = AscendC::MicroAPI::UpdateMask<float>(pairCount);

    AscendC::MicroAPI::LoadUnAlignPre(uLoadMean, meanPtr);
    AscendC::MicroAPI::LoadUnAlign(vMeanPair, uLoadMean, meanPtr);
    AscendC::MicroAPI::LoadUnAlignPre(uLoadRstd, rstdPtr);
    AscendC::MicroAPI::LoadUnAlign(vRstdPair, uLoadRstd, rstdPtr);
    AscendC::MicroAPI::ReduceSum(vMeanSum, vMeanPair, maskPair);
    AscendC::MicroAPI::ReduceSum(vVarSum, vRstdPair, maskPair);
    AscendC::MicroAPI::Muls(vMean, vMeanSum, numRec, maskPair);
    AscendC::MicroAPI::Muls(vVar, vVarSum, numRec, maskPair);
    AscendC::MicroAPI::Adds(vVarEps, vVar, epsilon, maskPair);
    AscendC::MicroAPI::Sqrt(vSqrt, vVarEps, maskPair);
    AscendC::MicroAPI::Duplicate(vOne, float(1.0), maskPair);
    AscendC::MicroAPI::Div(vRstd, vOne, vSqrt, maskPair);
    __ubuf__ float* meanStorePtr = meanOutPtr + outOffset;
    __ubuf__ float* rstdStorePtr = rstdOutPtr + outOffset;
    AscendC::MicroAPI::StoreUnAlign(meanStorePtr, vMean, uStoreMean, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(meanStorePtr, uStoreMean, static_cast<int32_t>(0));
    AscendC::MicroAPI::StoreUnAlign(rstdStorePtr, vRstd, uStoreRstd, static_cast<uint32_t>(1));
    AscendC::MicroAPI::StoreUnAlignPost(rstdStorePtr, uStoreRstd, static_cast<int32_t>(0));
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishSmallB32<T1, T2>::GroupNormSwishStatsVf(
    __ubuf__ float* yPtr, __ubuf__ float* xPtr, __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr,
    __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, uint32_t gammaBetaOffset, const float numRec,
    const float epsilon, const float scaleFactor, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::MaskReg maskPair;
    AscendC::MicroAPI::UnalignRegForLoad uLoadMean;
    AscendC::MicroAPI::UnalignRegForLoad uLoadRstd;
    AscendC::MicroAPI::RegTensor<float> vMeanPair, vRstdPair, vMeanSum, vVarSum, vMeanScalar, vVar, vVarEps;
    AscendC::MicroAPI::RegTensor<float> vSqrt, vOne, vRstdScalar, vMean0, vMean1, vRstd0, vRstd1;
    AscendC::MicroAPI::RegTensor<float> vGamma, vBeta;
    AscendC::MicroAPI::RegTensor<float> vX0, vSub0, vNorm0, vMul0, vY0, vDenScaled0, vDenExp0, vDen0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vSub1, vNorm1, vMul1, vY1, vDenScaled1, vDenExp1, vDen1, vOut1;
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
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vGamma, gammaPtr + gammaBetaOffset);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vBeta, betaPtr + gammaBetaOffset);

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::Duplicate(vMean0, vMeanScalar, maskFull0);
        AscendC::MicroAPI::Duplicate(vMean1, vMeanScalar, maskFull1);
        AscendC::MicroAPI::Duplicate(vRstd0, vRstdScalar, maskFull0);
        AscendC::MicroAPI::Duplicate(vRstd1, vRstdScalar, maskFull1);
        AscendC::MicroAPI::Sub(vSub0, vX0, vMean0, maskFull0);
        AscendC::MicroAPI::Sub(vSub1, vX1, vMean1, maskFull1);
        AscendC::MicroAPI::Mul(vNorm0, vSub0, vRstd0, maskFull0);
        AscendC::MicroAPI::Mul(vNorm1, vSub1, vRstd1, maskFull1);
        AscendC::MicroAPI::Mul(vMul0, vNorm0, vGamma, maskFull0);
        AscendC::MicroAPI::Mul(vMul1, vNorm1, vGamma, maskFull1);
        AscendC::MicroAPI::Add(vY0, vMul0, vBeta, maskFull0);
        AscendC::MicroAPI::Add(vY1, vMul1, vBeta, maskFull1);
        AscendC::MicroAPI::Muls(vDenScaled0, vY0, scaleFactor, maskFull0);
        AscendC::MicroAPI::Muls(vDenScaled1, vY1, scaleFactor, maskFull1);
        AscendC::MicroAPI::Exp(vDenExp0, vDenScaled0, maskFull0);
        AscendC::MicroAPI::Exp(vDenExp1, vDenScaled1, maskFull1);
        AscendC::MicroAPI::Adds(vDen0, vDenExp0, float(1.0), maskFull0);
        AscendC::MicroAPI::Adds(vDen1, vDenExp1, float(1.0), maskFull1);
        AscendC::MicroAPI::Div(vOut0, vY0, vDen0, maskFull0);
        AscendC::MicroAPI::Div(vOut1, vY1, vDen1, maskFull1);
        AscendC::MicroAPI::StoreAlign(yPtr + offset0, vOut0, maskFull0);
        AscendC::MicroAPI::StoreAlign(yPtr + offset1, vOut1, maskFull1);
    }
}

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormSwishSmallB32<T1, T2>::GroupNormNoSwishStatsVf(
    __ubuf__ float* yPtr, __ubuf__ float* xPtr, __ubuf__ float* meanPtr, __ubuf__ float* rstdPtr,
    __ubuf__ float* gammaPtr, __ubuf__ float* betaPtr, uint32_t gammaBetaOffset, const float numRec,
    const float epsilon, uint32_t calCount)
{
    AscendC::MicroAPI::MaskReg maskFull0;
    AscendC::MicroAPI::MaskReg maskFull1;
    AscendC::MicroAPI::MaskReg maskPair;
    AscendC::MicroAPI::UnalignRegForLoad uLoadMean;
    AscendC::MicroAPI::UnalignRegForLoad uLoadRstd;
    AscendC::MicroAPI::RegTensor<float> vMeanPair, vRstdPair, vMeanSum, vVarSum, vMeanScalar, vVar, vVarEps;
    AscendC::MicroAPI::RegTensor<float> vSqrt, vOne, vRstdScalar, vMean0, vMean1, vRstd0, vRstd1;
    AscendC::MicroAPI::RegTensor<float> vGamma, vBeta;
    AscendC::MicroAPI::RegTensor<float> vX0, vSub0, vNorm0, vMul0, vOut0;
    AscendC::MicroAPI::RegTensor<float> vX1, vSub1, vNorm1, vMul1, vOut1;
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
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vGamma, gammaPtr + gammaBetaOffset);
    AscendC::MicroAPI::LoadAlign<float, AscendC::MicroAPI::LoadDist::DIST_BRC_B32>(
        vBeta, betaPtr + gammaBetaOffset);

    uint32_t fullRepeatTimes = (calCount + oneRepeatSizeB32 - 1) / oneRepeatSizeB32;
    uint16_t pairRepeatTimes = static_cast<uint16_t>((fullRepeatTimes + 1) / 2);
    for (uint16_t i = 0; i < pairRepeatTimes; i++) {
        maskFull0 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        maskFull1 = AscendC::MicroAPI::UpdateMask<float>(calCount);
        uint32_t offset0 = i * 2 * oneRepeatSizeB32;
        uint32_t offset1 = offset0 + oneRepeatSizeB32;
        AscendC::MicroAPI::LoadAlign(vX0, xPtr + offset0);
        AscendC::MicroAPI::LoadAlign(vX1, xPtr + offset1);
        AscendC::MicroAPI::Duplicate(vMean0, vMeanScalar, maskFull0);
        AscendC::MicroAPI::Duplicate(vMean1, vMeanScalar, maskFull1);
        AscendC::MicroAPI::Duplicate(vRstd0, vRstdScalar, maskFull0);
        AscendC::MicroAPI::Duplicate(vRstd1, vRstdScalar, maskFull1);
        AscendC::MicroAPI::Sub(vSub0, vX0, vMean0, maskFull0);
        AscendC::MicroAPI::Sub(vSub1, vX1, vMean1, maskFull1);
        AscendC::MicroAPI::Mul(vNorm0, vSub0, vRstd0, maskFull0);
        AscendC::MicroAPI::Mul(vNorm1, vSub1, vRstd1, maskFull1);
        AscendC::MicroAPI::Mul(vMul0, vNorm0, vGamma, maskFull0);
        AscendC::MicroAPI::Mul(vMul1, vNorm1, vGamma, maskFull1);
        AscendC::MicroAPI::Add(vOut0, vMul0, vBeta, maskFull0);
        AscendC::MicroAPI::Add(vOut1, vMul1, vBeta, maskFull1);
        AscendC::MicroAPI::StoreAlign(yPtr + offset0, vOut0, maskFull0);
        AscendC::MicroAPI::StoreAlign(yPtr + offset1, vOut1, maskFull1);
    }
}
} // namespace GroupNormSwish
#endif // GROUP_NORM_SWISH_SMALL_B32_H
