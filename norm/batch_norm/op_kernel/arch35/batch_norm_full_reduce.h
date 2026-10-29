/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/*!
 * \file batch_norm_full_reduce.h
 * \brief
 */
#ifndef NORM_BATCH_NORM_FULL_REDUCE_H
#define NORM_BATCH_NORM_FULL_REDUCE_H

#include "batch_norm_base.h"
#include "vf/batch_norm_vf_common.h"

namespace BatchNormOps {
using AscendC::Reg::Cast;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::UpdateMask;

using namespace AscendC;

// 仅被 VF 体内使用的命名空间级常量。
constexpr static int64_t FULL_REDUCE_DICHOTOMY_ADD_COEFF = 2;

/* !
 * \brief VF body of BatchNormFullReduce::CalculateMeanVarRLessThanVL64VF：
 *        R 维 < 64 时的 mean/var 一步归约。
 */

/* !
 * \brief VF body of BatchNormFullReduce::CalculateMeanVarVF：R 维二分累加
 * mean/var。 binaryAddLastNum 由包装函数从成员取值传入。
 */

/* !
 * \brief VF body of BatchNormFullReduce::CalculateNormalizeVF：
 *        y = (x - mean) * rstd * beta + gamma（mean/rstd 按行广播）。
 */
template <typename T1, typename T2>
__simd_vf__ inline void FullReduceNormalizeVF(__ubuf__ T1* xInUb, __ubuf__ T1* yInUb, __ubuf__ T2* betaInUb,
                                              __ubuf__ T2* gammaInUb, __ubuf__ float* batchMeanInUb,
                                              __ubuf__ float* batchRstdInUb, uint16_t currentANum, int64_t calcNum,
                                              uint32_t xyUbOffset, uint16_t loopCount)
{
    RegTensor<float> mean;

    RegTensor<float> x2;
    RegTensor<float> y2;
    RegTensor<float> rsqrtVar;

    RegTensor<float> beta;
    RegTensor<float> gamma;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregLoop;

    for (uint16_t k = 0; k < currentANum; k++) {
        LoadTwoTensorForDtypeTBrc<T2>(beta, gamma, betaInUb, gammaInUb, pregMain, pregMain, k, k);
        uint32_t sreg3 = calcNum;
        for (uint16_t i = 0; i < loopCount; i++) {
            pregLoop = UpdateMask<float>(sreg3);
            LoadTensorForDtypeT<T1>(x2, xInUb, pregLoop, static_cast<uint32_t>((i * VL_FP32 + k * xyUbOffset)));
            AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(k, 1);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, batchMeanInUb, arOff0);
            Sub(x2, x2, mean, pregLoop);
            AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(k, 1);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(rsqrtVar, batchRstdInUb, arOff1);
            Mul(y2, x2, rsqrtVar, pregLoop);
            Mul(y2, y2, beta, pregLoop);
            Add(y2, y2, gamma, pregLoop);
            if constexpr (IsSameType<T1, half>::value) {
                RegTensor<half> yFp16;
                Cast<half, float, castTraitB322B16>(yFp16, y2, pregLoop);
                StoreAlign<half, StoreDist::DIST_PACK_B32>(
                    ((__ubuf__ half*)yInUb + static_cast<uint32_t>(i * VL_FP32 + k * xyUbOffset)), yFp16, pregLoop);
            } else if constexpr (IsSameType<T1, bfloat16_t>::value) {
                RegTensor<bfloat16_t> xBf16;
                Cast<bfloat16_t, float, castTraitB322B16>(xBf16, y2, pregLoop);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(
                    ((__ubuf__ bfloat16_t*)yInUb + static_cast<uint32_t>(i * VL_FP32 + k * xyUbOffset)), xBf16,
                    pregLoop);
            } else {
                StoreAlign(((__ubuf__ float*)yInUb + static_cast<uint32_t>(i * VL_FP32 + k * xyUbOffset)), y2,
                           pregLoop);
            }
        }
    }
}

} // namespace BatchNormOps

namespace BatchNormOps {
template <typename T1>
__simd_vf__ inline void FullReduceMeanVarRLessThanVL64VF(__ubuf__ T1* xInUb, __ubuf__ float* batchMeanInUb,
                                                         __ubuf__ float* batchRstdInUb, uint16_t currentANum,
                                                         int64_t calcNum, float n, float nCorrectionFactor,
                                                         uint32_t xyUbOffset)
{
    RegTensor<float> x1;
    RegTensor<float> y1;
    RegTensor<float> y1Pow;
    RegTensor<float> var_sum;
    RegTensor<float> var;

    RegTensor<float> x;
    RegTensor<float> mean_sum;
    RegTensor<float> mean;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    uint32_t sreg0 = calcNum;
    MaskReg pregLoop = UpdateMask<float>(sreg0);
    for (uint16_t k = 0; k < currentANum; k++) {
        LoadTensorForDtypeT<T1>(x, xInUb, pregLoop, static_cast<uint32_t>((k * xyUbOffset)));

        Muls(mean_sum, x, n, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, mean_sum, pregLoop);
        Muls(mean, mean, nCorrectionFactor, pregMerge);

        // save mean
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(k, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(batchMeanInUb, mean, arOff2, pregMerge);

        Duplicate(mean, mean, pregMain);
        Muls(mean, mean, (float)-1.0, pregMain);

        LoadTensorForDtypeT<T1>(x1, xInUb, pregLoop, static_cast<uint32_t>((k * xyUbOffset)));
        Add(y1, x1, mean, pregLoop);
        Mul(y1Pow, y1, y1, pregLoop);
        Muls(var_sum, y1Pow, n, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, var_sum, pregLoop);
        Muls(var, var, nCorrectionFactor, pregMerge);
        AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(k, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(batchRstdInUb, var, arOff3, pregMerge);
    }
}
template <typename T1>
__simd_vf__ inline void FullReduceMeanVarVF(__ubuf__ T1* xInUb, __ubuf__ float* batchMeanInUb,
                                            __ubuf__ float* batchRstdInUb, __ubuf__ float* binaryAddTensorAddr,
                                            uint16_t currentANum, float n, float nCorrectionFactor, uint32_t xyUbOffset,
                                            uint32_t binaryAddQuotientOffset, int64_t binaryAddRemainder,
                                            uint16_t binaryAddRemainderLoop, uint16_t binaryAddQuotientLoop,
                                            uint16_t binaryAddKLoop, uint16_t binaryAddLoopMean,
                                            uint16_t binaryAddLoopVar, uint32_t binaryAddLastNum)
{
    RegTensor<float> x1;
    RegTensor<float> y1;
    RegTensor<float> y1Pow;
    RegTensor<float> var_sum;
    RegTensor<float> var;

    RegTensor<float> x;
    RegTensor<float> mean_sum;
    RegTensor<float> mean;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;

    RegTensor<float> binaryAddQ;
    RegTensor<float> binaryAddR;
    RegTensor<float> vlMean;

    RegTensor<float> binaryAddQPow;
    RegTensor<float> binaryAddRPow;
    RegTensor<float> vlVar;

    for (uint16_t k = 0; k < currentANum; k++) {
        uint32_t sreg0 = binaryAddRemainder;
        for (uint16_t i = 0; i < static_cast<uint16_t>(binaryAddRemainderLoop - 1); i++) {
            pregLoop = UpdateMask<float>(sreg0);
            LoadTwoTensorForDtypeT<T1>(binaryAddQ, binaryAddR, xInUb, xInUb, pregLoop, pregLoop,
                                       static_cast<uint32_t>((i * VL_FP32 + k * xyUbOffset)),
                                       static_cast<uint32_t>((i * VL_FP32 + k * xyUbOffset + binaryAddQuotientOffset)));
            Muls(binaryAddQ, binaryAddQ, n, pregLoop);
            Muls(binaryAddR, binaryAddR, n, pregLoop);
            Add(binaryAddQ, binaryAddQ, binaryAddR, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlMean, binaryAddQ, pregLoop);
            AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(binaryAddTensorAddr, vlMean, arOff4, pregMerge);
        }
        {
            pregLoop = UpdateMask<float>(sreg0);
            LoadTwoTensorForDtypeT<T1>(
                binaryAddQ, binaryAddR, xInUb, xInUb, pregMain, pregLoop,
                ((binaryAddRemainderLoop - 1) * VL_FP32 + k * xyUbOffset),
                ((binaryAddRemainderLoop - 1) * VL_FP32 + k * xyUbOffset + binaryAddQuotientOffset));
            Muls(binaryAddQ, binaryAddQ, n, pregMain);
            Muls(binaryAddR, binaryAddR, n, pregLoop);
            Add(binaryAddQ, binaryAddQ, binaryAddR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlMean, binaryAddQ, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                (binaryAddTensorAddr + static_cast<uint32_t>(binaryAddRemainderLoop - 1)), vlMean, pregMerge);
        }
        for (uint16_t i = 0; i < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderLoop); i++) {
            LoadTensorForDtypeT<T1>(x, xInUb, pregMain,
                                    static_cast<uint32_t>(((i + binaryAddRemainderLoop) * VL_FP32 + k * xyUbOffset)));
            Muls(x, x, n, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlMean, x, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                (binaryAddTensorAddr + static_cast<uint32_t>(binaryAddRemainderLoop + i)), vlMean, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        uint16_t curBinaryAddLoopMean = binaryAddLoopMean;
        for (uint16_t i = 0; i < binaryAddKLoop; i++) {
            curBinaryAddLoopMean = curBinaryAddLoopMean / FULL_REDUCE_DICHOTOMY_ADD_COEFF;
            for (uint16_t j = 0; j < curBinaryAddLoopMean; j++) {
                AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(j, VL_FP32);
                LoadAlign(binaryAddQ, binaryAddTensorAddr, arOff5);
                LoadAlign(binaryAddR,
                          (binaryAddTensorAddr + static_cast<uint32_t>((j + curBinaryAddLoopMean) * VL_FP32)));
                Add(binaryAddQ, binaryAddQ, binaryAddR, pregMain);
                AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<float>(j, VL_FP32);
                StoreAlign(binaryAddTensorAddr, binaryAddQ, arOff6, pregMain);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }
        {
            uint32_t sreg2 = binaryAddLastNum;
            pregLoop = UpdateMask<float>(sreg2);
            LoadAlign(mean_sum, (binaryAddTensorAddr));
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, mean_sum, pregLoop);
            Muls(mean, mean, nCorrectionFactor, pregMerge);
        }

        // batch mean
        AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(k, 1);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(batchMeanInUb, mean, arOff7, pregMerge);

        Duplicate(mean, mean, pregMain);
        LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();

        uint32_t sreg1 = binaryAddRemainder;
        for (uint16_t i = 0; i < static_cast<uint16_t>(binaryAddRemainderLoop - 1); i++) {
            pregLoop = UpdateMask<float>(sreg1);
            LoadTwoTensorForDtypeT<T1>(binaryAddQ, binaryAddR, xInUb, xInUb, pregLoop, pregLoop,
                                       static_cast<uint32_t>((i * VL_FP32 + k * xyUbOffset)),
                                       static_cast<uint32_t>((i * VL_FP32 + k * xyUbOffset + binaryAddQuotientOffset)));
            Sub(binaryAddQ, binaryAddQ, mean, pregLoop);
            Sub(binaryAddR, binaryAddR, mean, pregLoop);
            Mul(binaryAddQPow, binaryAddQ, binaryAddQ, pregLoop);
            Mul(binaryAddRPow, binaryAddR, binaryAddR, pregLoop);
            Muls(binaryAddQPow, binaryAddQPow, n, pregLoop);
            Muls(binaryAddRPow, binaryAddRPow, n, pregLoop);
            Add(binaryAddQPow, binaryAddQPow, binaryAddRPow, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlVar, binaryAddQPow, pregLoop);
            AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(binaryAddTensorAddr, vlVar, arOff8, pregMerge);
        }
        {
            pregLoop = UpdateMask<float>(sreg1);
            LoadTwoTensorForDtypeT<T1>(
                binaryAddQ, binaryAddR, xInUb, xInUb, pregMain, pregLoop,
                ((binaryAddRemainderLoop - 1) * VL_FP32 + k * xyUbOffset),
                ((binaryAddRemainderLoop - 1) * VL_FP32 + k * xyUbOffset + binaryAddQuotientOffset));
            Sub(binaryAddQ, binaryAddQ, mean, pregMain);
            Sub(binaryAddR, binaryAddR, mean, pregLoop);
            Mul(binaryAddQPow, binaryAddQ, binaryAddQ, pregMain);
            Mul(binaryAddRPow, binaryAddR, binaryAddR, pregLoop);
            Muls(binaryAddQPow, binaryAddQPow, n, pregMain);
            Muls(binaryAddRPow, binaryAddRPow, n, pregLoop);
            Add(binaryAddQPow, binaryAddQPow, binaryAddRPow, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlVar, binaryAddQPow, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                (binaryAddTensorAddr + static_cast<uint32_t>(binaryAddRemainderLoop - 1)), vlVar, pregMerge);
        }
        for (uint16_t i = 0; i < static_cast<uint16_t>(binaryAddQuotientLoop - binaryAddRemainderLoop); i++) {
            LoadTensorForDtypeT<T1>(x1, xInUb, pregMain,
                                    static_cast<uint32_t>(((i + binaryAddRemainderLoop) * VL_FP32 + k * xyUbOffset)));
            Sub(y1, x1, mean, pregMain);
            Mul(y1Pow, y1, y1, pregMain);
            Muls(y1Pow, y1Pow, n, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(vlVar, y1Pow, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                (binaryAddTensorAddr + static_cast<uint32_t>(binaryAddRemainderLoop + i)), vlVar, pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        uint16_t curBinaryAddLoopVar = binaryAddLoopVar;
        for (uint16_t i = 0; i < binaryAddKLoop; i++) {
            curBinaryAddLoopVar = curBinaryAddLoopVar / FULL_REDUCE_DICHOTOMY_ADD_COEFF;
            for (uint16_t j = 0; j < curBinaryAddLoopVar; j++) {
                AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<float>(j, VL_FP32);
                LoadAlign(binaryAddQ, binaryAddTensorAddr, arOff9);
                LoadAlign(binaryAddR,
                          (binaryAddTensorAddr + static_cast<uint32_t>((j + curBinaryAddLoopVar) * VL_FP32)));
                Add(binaryAddQ, binaryAddQ, binaryAddR, pregMain);
                AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<float>(j, VL_FP32);
                StoreAlign(binaryAddTensorAddr, binaryAddQ, arOff10, pregMain);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }
        {
            uint32_t sreg2 = binaryAddLastNum;
            pregLoop = UpdateMask<float>(sreg2);
            LoadAlign(var_sum, (binaryAddTensorAddr));
            Reduce<AscendC::Reg::ReduceType::SUM>(var, var_sum, pregLoop);
            Muls(var, var, nCorrectionFactor, pregMerge);
            AscendC::Reg::AddrReg arOff11 = AscendC::Reg::CreateAddrReg<float>(k, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(batchRstdInUb, var, arOff11, pregMerge);
        }
        LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
    }
}

template <typename T1, typename T2>
class BatchNormFullReduce {
public:
    __aicore__ inline BatchNormFullReduce(const BatchNormFullReduceRegbaseTilingData* tilingData, TPipe* pipeIn)
    {
        this->pipe = pipeIn;
        this->r1 = tilingData->r1;
        this->aFactor = tilingData->aFactor;
        this->a = tilingData->a;
        this->r0 = tilingData->r0;
        this->blockNum = tilingData->blockNum;
        this->aBlockFactor = tilingData->aBlockFactor;
        this->r1r0LoopCount = tilingData->r1r0LoopCount;
        this->epsilon = tilingData->epsilon;
        this->momentum = tilingData->momentum;
        this->useRunningMeanVar = tilingData->useRunningMeanVar > 0 ? true : false;

        if (useRunningMeanVar) {
            float one = 1.0;
            this->oneSubMomentum = one - this->momentum;
        }

        int64_t reduceNum = this->r1 * this->r0;
        this->besselCorrectionFactor = (static_cast<float>(reduceNum) / static_cast<float>(reduceNum - 1));

        this->powerOfTwoForR = tilingData->powerOfTwoForR;
        this->binaryAddQuotient = tilingData->binaryAddQuotient;
        this->binaryAddK = tilingData->binaryAddK;
        this->binaryAddLastNum = tilingData->binaryAddLastNum;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR beta, GM_ADDR gamma, GM_ADDR mean, GM_ADDR var, GM_ADDR y,
                                GM_ADDR mean_out, GM_ADDR var_out, GM_ADDR batch_mean, GM_ADDR batch_rstd)
    {
        auto blockIdx = GetBlockIdx();

        this->r1r0Align = (((this->r1 * this->r0 * sizeof(T1) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) /
                          sizeof(T1);
        this->singleA = (blockIdx == this->blockNum - 1) ? (this->a - this->aBlockFactor * (this->blockNum - 1)) :
                                                           this->aBlockFactor;

        int64_t aGmOffset = this->aBlockFactor * blockIdx;
        int64_t arGmOffset = aGmOffset * this->r0;
        xGm.SetGlobalBuffer((__gm__ T1*)x + arGmOffset);
        betaGm.SetGlobalBuffer((__gm__ T2*)beta + aGmOffset);
        gammaGm.SetGlobalBuffer((__gm__ T2*)gamma + aGmOffset);
        if (useRunningMeanVar) {
            runningMeanGm.SetGlobalBuffer((__gm__ T2*)mean + aGmOffset);
            runningVarGm.SetGlobalBuffer((__gm__ T2*)var + aGmOffset);
        }

        yGm.SetGlobalBuffer((__gm__ T1*)y + arGmOffset);
        batchMeanGm.SetGlobalBuffer((__gm__ T2*)batch_mean + aGmOffset);
        batchRstdGm.SetGlobalBuffer((__gm__ T2*)batch_rstd + aGmOffset);
        runningMeanOutGm.SetGlobalBuffer((__gm__ T2*)mean_out + aGmOffset);
        runningVarOutGm.SetGlobalBuffer((__gm__ T2*)var_out + aGmOffset);

        int64_t aFactorAlign = (((this->aFactor * sizeof(T2) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T2);
        pipe->InitBuffer(betaQueue, DOUBLE_BUFFER, aFactorAlign * sizeof(T2));
        pipe->InitBuffer(gammaQueue, DOUBLE_BUFFER, aFactorAlign * sizeof(T2));
        int64_t aFactorAlignF32 = (((this->aFactor * FLOAT_BYTES + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) /
                                  FLOAT_BYTES;
        pipe->InitBuffer(batchMeanQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
        pipe->InitBuffer(batchRstdQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));

        if (useRunningMeanVar) {
            pipe->InitBuffer(runningMeanInQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
            pipe->InitBuffer(runningVarInQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
        }
        pipe->InitBuffer(runningMeanOutQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));
        pipe->InitBuffer(runningVarOutQueue, DOUBLE_BUFFER, aFactorAlignF32 * sizeof(float));

        int64_t xBufferSize = this->aFactor * this->r1r0Align;
        pipe->InitBuffer(xQueue, DOUBLE_BUFFER, xBufferSize * sizeof(T1));
        pipe->InitBuffer(yQueue, DOUBLE_BUFFER, xBufferSize * sizeof(T1));

        int64_t binaryAddBufSize = (((binaryAddQuotient / VL_FP32) * FLOAT_BYTES + BLOCK_SIZE - 1) / BLOCK_SIZE) *
                                   BLOCK_SIZE;
        if (binaryAddBufSize > 0) {
            pipe->InitBuffer(binaryAddBuf, binaryAddBufSize);
        }
    }

    __aicore__ inline void Process()
    {
        int64_t quotient = (this->singleA + this->aFactor - 1) / this->aFactor;
        for (int64_t ubLoopIdx = 0; ubLoopIdx < quotient; ubLoopIdx++) {
            int64_t offset = ubLoopIdx * this->aFactor * this->r0;
            int64_t aOffset = ubLoopIdx * this->aFactor;
            int64_t currentA = (ubLoopIdx == (quotient - 1)) ? (this->singleA - (quotient - 1) * this->aFactor) :
                                                               this->aFactor;
            ProcessUB(offset, aOffset, currentA);
        }
    }

private:
    __aicore__ inline void ProcessUB(int64_t raOffset, int64_t aOffset, int64_t currentANum)
    {
        CopyInX(raOffset, currentANum);

        LocalTensor<T1> xInUb = xQueue.template DeQue<T1>();
        __ubuf__ T1* xInUbAddr = (__ubuf__ T1*)xInUb.GetPhyAddr();
        LocalTensor<float> batchMeanOutUb = batchMeanQueue.AllocTensor<float>();
        LocalTensor<float> batchRstdOutUb = batchRstdQueue.AllocTensor<float>();
        __ubuf__ float* batchMeanInUbAddr = (__ubuf__ float*)batchMeanOutUb.GetPhyAddr();
        __ubuf__ float* batchRstdInUbAddr = (__ubuf__ float*)batchRstdOutUb.GetPhyAddr();
        if (this->r1 * this->r0 <= VL_FP32) {
            int64_t calcNum = this->r1 * this->r0;
            float n = static_cast<float>(1) / static_cast<float>(this->powerOfTwoForR);
            float nCorrectionFactor = static_cast<float>(this->powerOfTwoForR) / static_cast<float>(calcNum);
            uint32_t xyUbOffset = this->r1r0Align;
            asc_vf_call<FullReduceMeanVarRLessThanVL64VF<T1>>(xInUbAddr, batchMeanInUbAddr, batchRstdInUbAddr,
                                                              currentANum, calcNum, n, nCorrectionFactor, xyUbOffset);
        } else {
            int64_t reduceNum = this->r1 * this->r0;
            float n = static_cast<float>(1) / static_cast<float>(this->powerOfTwoForR);
            float nCorrectionFactor = static_cast<float>(this->powerOfTwoForR) / static_cast<float>(reduceNum);
            uint32_t xyUbOffset = this->r1r0Align;

            uint32_t binaryAddQuotientOffset = this->binaryAddQuotient;
            int64_t binaryAddRemainder = reduceNum - this->binaryAddQuotient;
            uint16_t binaryAddRemainderLoop = ops::CeilDiv(binaryAddRemainder, static_cast<int64_t>(VL_FP32));
            uint16_t binaryAddQuotientLoop = ops::CeilDiv(this->binaryAddQuotient, static_cast<int64_t>(VL_FP32));

            uint16_t binaryAddKLoop = this->binaryAddK;
            uint16_t binaryAddLoopMean = ((this->binaryAddQuotient / VL_FP32) / VL_FP32);
            uint16_t binaryAddLoopVar = binaryAddLoopMean;
            LocalTensor<float> binaryAddTensor = binaryAddBuf.Get<float>();
            __ubuf__ float* binaryAddTensorAddr = (__ubuf__ float*)binaryAddTensor.GetPhyAddr();
            uint32_t binaryAddLastNumTmp = static_cast<uint32_t>(this->binaryAddLastNum);
            asc_vf_call<FullReduceMeanVarVF<T1>>(
                xInUbAddr, batchMeanInUbAddr, batchRstdInUbAddr, binaryAddTensorAddr, currentANum, n, nCorrectionFactor,
                xyUbOffset, binaryAddQuotientOffset, binaryAddRemainder, binaryAddRemainderLoop, binaryAddQuotientLoop,
                binaryAddKLoop, binaryAddLoopMean, binaryAddLoopVar, binaryAddLastNumTmp);
        }

        CopyInGammaBeta(aOffset, currentANum);
        if (useRunningMeanVar) {
            CopyInRunningMeanVar(aOffset, currentANum);
        }

        LocalTensor<T2> betaInUb = betaQueue.template DeQue<T2>();
        LocalTensor<T2> gammaInUb = gammaQueue.template DeQue<T2>();
        __ubuf__ T2* betaInUbAddr = (__ubuf__ T2*)betaInUb.GetPhyAddr();
        __ubuf__ T2* gammaInUbAddr = (__ubuf__ T2*)gammaInUb.GetPhyAddr();

        LocalTensor<T2> runningMeanInUb;
        LocalTensor<T2> runningVarInUb;
        __ubuf__ T2* runningMeanInUbAddr = nullptr;
        __ubuf__ T2* runningVarInUbAddr = nullptr;

        if (useRunningMeanVar) {
            runningMeanInUb = runningMeanInQueue.template DeQue<T2>();
            runningVarInUb = runningVarInQueue.template DeQue<T2>();
            runningMeanInUbAddr = (__ubuf__ T2*)runningMeanInUb.GetPhyAddr();
            runningVarInUbAddr = (__ubuf__ T2*)runningVarInUb.GetPhyAddr();
        }

        LocalTensor<T1> yInUb = yQueue.AllocTensor<T1>();
        LocalTensor<T2> runningMeanOutUb = runningMeanOutQueue.AllocTensor<T2>();
        LocalTensor<T2> runningVarOutUb = runningVarOutQueue.AllocTensor<T2>();
        __ubuf__ T1* yInUbAddr = (__ubuf__ T1*)yInUb.GetPhyAddr();
        __ubuf__ T2* runningMeanOutUbAddr = (__ubuf__ T2*)runningMeanOutUb.GetPhyAddr();
        __ubuf__ T2* runningVarOutUbAddr = (__ubuf__ T2*)runningVarOutUb.GetPhyAddr();
        uint16_t currentANumU16 = static_cast<uint16_t>(currentANum);
        uint16_t aLoop = ops::CeilDiv(currentANumU16, VL_FP32);
        float besselCorrection = this->besselCorrectionFactor;
        float m = this->momentum;
        float oneSubM = this->oneSubMomentum;
        bool vfUseRunningMeanVar = useRunningMeanVar;
        float epsilonTmp = this->epsilon;
        asc_vf_call<RunningMeanVarRstdVF<T2>>(
            batchMeanInUbAddr, batchRstdInUbAddr, runningMeanInUbAddr, runningVarInUbAddr, runningMeanOutUbAddr,
            runningVarOutUbAddr, aLoop, besselCorrection, m, oneSubM, vfUseRunningMeanVar, epsilonTmp, currentANumU16);

        if (useRunningMeanVar) {
            runningMeanInQueue.FreeTensor(runningMeanInUb);
            runningVarInQueue.FreeTensor(runningVarInUb);
        }
        batchMeanQueue.EnQue(batchMeanOutUb);
        batchRstdQueue.EnQue(batchRstdOutUb);
        runningMeanOutQueue.EnQue(runningMeanOutUb);
        runningVarOutQueue.EnQue(runningVarOutUb);

        CopyOutBatchMeanRstd(aOffset, currentANum);
        CopyOutRunningMeanVar(aOffset, currentANum);

        int64_t calcNum = this->r1 * this->r0;
        uint32_t xyUbOffset = this->r1r0Align;
        uint16_t loopCount = this->r1r0LoopCount;
        asc_vf_call<FullReduceNormalizeVF<T1, T2>>(xInUbAddr, yInUbAddr, betaInUbAddr, gammaInUbAddr, batchMeanInUbAddr,
                                                   batchRstdInUbAddr, currentANum, calcNum, xyUbOffset, loopCount);

        xQueue.FreeTensor(xInUb);
        betaQueue.FreeTensor(betaInUb);
        gammaQueue.FreeTensor(gammaInUb);
        yQueue.EnQue(yInUb);

        CopyOutY(raOffset, currentANum);
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T1> xInUb = xQueue.AllocTensor<T1>();
        if (this->r0 * sizeof(T1) <= NDDMA_THRESHOLD) {
            T1 constValue = 0;
            static constexpr NdDmaConfig config = {false};

            NdDmaLoopInfo<NDDMA_DIM_NUM> loopInfo;
            loopInfo.loopSize[0] = this->r0;
            loopInfo.loopSrcStride[0] = 1;
            loopInfo.loopDstStride[0] = 1;
            loopInfo.loopLpSize[0] = 0;
            loopInfo.loopRpSize[0] = 0;

            loopInfo.loopSize[NDDMA_SECOND_DIM] = currentANum;
            loopInfo.loopSrcStride[NDDMA_SECOND_DIM] = this->r0;
            loopInfo.loopDstStride[NDDMA_SECOND_DIM] = this->r1r0Align;
            loopInfo.loopLpSize[NDDMA_SECOND_DIM] = 0;
            loopInfo.loopRpSize[NDDMA_SECOND_DIM] = 0;

            loopInfo.loopSize[NDDMA_THIRD_DIM] = this->r1;
            loopInfo.loopSrcStride[NDDMA_THIRD_DIM] = this->a * this->r0;
            loopInfo.loopDstStride[NDDMA_THIRD_DIM] = this->r0;
            loopInfo.loopLpSize[NDDMA_THIRD_DIM] = 0;
            loopInfo.loopRpSize[NDDMA_THIRD_DIM] = 0;
            NdDmaParams<T1, NDDMA_DIM_NUM> paramsMain = {loopInfo, constValue};
            DataCopy<T1, NDDMA_DIM_NUM, config>(xInUb, xGm[offset], paramsMain);
        } else {
            uint64_t r1LoopSrcStride = this->r0 * sizeof(T1);
            uint64_t r1LoopDstStride = this->r1r0Align * sizeof(T1);
            LoopModeParams loopParams;
            loopParams.loop2Size = 1;
            loopParams.loop1Size = currentANum;
            loopParams.loop2SrcStride = 0;
            loopParams.loop2DstStride = 0;
            loopParams.loop1SrcStride = r1LoopSrcStride;
            loopParams.loop1DstStride = r1LoopDstStride;
            SetLoopModePara(loopParams, DataCopyMVType::OUT_TO_UB);
            DataCopyPadExtParams<T1> dataCopyPadExtParams;
            dataCopyPadExtParams.isPad = false;
            dataCopyPadExtParams.leftPadding = 0;
            dataCopyPadExtParams.rightPadding = 0;
            dataCopyPadExtParams.paddingValue = 0;
            DataCopyExtParams copyInParams;
            copyInParams.blockCount = this->r1;
            copyInParams.blockLen = this->r0 * sizeof(T1);
            copyInParams.srcStride = (this->a - 1) * this->r0 * sizeof(T1);
            copyInParams.dstStride = 0;
            DataCopyPad<T1, PaddingMode::Compact>(xInUb, xGm[offset], copyInParams, dataCopyPadExtParams);
            ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
        }
        xQueue.EnQue(xInUb);
    }

    __aicore__ inline void CopyInGammaBeta(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T2> betaInUb = betaQueue.AllocTensor<T2>();
        LocalTensor<T2> gammaInUb = gammaQueue.AllocTensor<T2>();
        DataCopyPadExtParams<T2> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(T2);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(betaInUb, betaGm[offset], copyInParams, dataCopyPadExtParams);
        DataCopyPad(gammaInUb, gammaGm[offset], copyInParams, dataCopyPadExtParams);
        betaQueue.EnQue(betaInUb);
        gammaQueue.EnQue(gammaInUb);
    }

    __aicore__ inline void CopyInRunningMeanVar(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T2> runningMeanInUb = runningMeanInQueue.AllocTensor<T2>();
        LocalTensor<T2> runningVarInUb = runningVarInQueue.AllocTensor<T2>();
        DataCopyPadExtParams<T2> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = false;
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = 0;
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(T2);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(runningMeanInUb, runningMeanGm[offset], copyInParams, dataCopyPadExtParams);
        DataCopyPad(runningVarInUb, runningVarGm[offset], copyInParams, dataCopyPadExtParams);
        runningMeanInQueue.EnQue(runningMeanInUb);
        runningVarInQueue.EnQue(runningVarInUb);
    }

    __aicore__ inline void CopyOutY(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T1> yOutUb = yQueue.template DeQue<T1>();

        uint64_t r1LoopSrcStride = this->r1r0Align * sizeof(T1);
        uint64_t r1LoopDstStride = this->r0 * sizeof(T1);
        LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = currentANum;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = r1LoopSrcStride;
        loopParams.loop1DstStride = r1LoopDstStride;
        SetLoopModePara(loopParams, DataCopyMVType::UB_TO_OUT);
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = this->r1;
        copyInParams.blockLen = this->r0 * sizeof(T1);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = (this->a - 1) * this->r0 * sizeof(T1);
        DataCopyPad<T1, PaddingMode::Compact>(yGm[offset], yOutUb, copyInParams);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
        yQueue.FreeTensor(yOutUb);
    }

    __aicore__ inline void CopyOutBatchMeanRstd(int64_t offset, int64_t currentANum)
    {
        LocalTensor<float> batchMeanInUb = batchMeanQueue.template DeQue<float>();
        LocalTensor<float> batchRstdInUb = batchRstdQueue.template DeQue<float>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(float);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(batchMeanGm[offset], batchMeanInUb, copyInParams);
        DataCopyPad(batchRstdGm[offset], batchRstdInUb, copyInParams);
        batchMeanQueue.FreeTensor(batchMeanInUb);
        batchRstdQueue.FreeTensor(batchRstdInUb);
    }

    __aicore__ inline void CopyOutRunningMeanVar(int64_t offset, int64_t currentANum)
    {
        LocalTensor<T2> runningMeanOutUb = runningMeanOutQueue.template DeQue<T2>();
        LocalTensor<T2> runningVarOutUb = runningVarOutQueue.template DeQue<T2>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(T2);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(runningMeanOutGm[offset], runningMeanOutUb, copyInParams);
        DataCopyPad(runningVarOutGm[offset], runningVarOutUb, copyInParams);
        runningMeanOutQueue.FreeTensor(runningMeanOutUb);
        runningVarOutQueue.FreeTensor(runningVarOutUb);
    }

    /* global memory address */
    GlobalTensor<T1> xGm;
    GlobalTensor<T2> betaGm;
    GlobalTensor<T2> gammaGm;
    GlobalTensor<T2> runningMeanGm;
    GlobalTensor<T2> runningVarGm;

    GlobalTensor<T1> yGm;
    GlobalTensor<float> batchMeanGm;
    GlobalTensor<float> batchRstdGm;
    GlobalTensor<T2> runningMeanOutGm;
    GlobalTensor<T2> runningVarOutGm;

    /* variable */
    int64_t powerOfTwoForR;
    int64_t r1;
    int64_t aFactor;
    int64_t a;
    int64_t r0;
    int64_t r1r0Align;

    int64_t blockNum;
    int64_t aBlockFactor;
    int64_t singleA;

    int64_t r1r0LoopCount;

    int64_t binaryAddQuotient;
    int64_t binaryAddK;
    int64_t binaryAddLastNum;

    float epsilon = 1e-5;
    float momentum = 0.1;
    float besselCorrectionFactor;
    float oneSubMomentum;

    bool useRunningMeanVar = true;

    /* ascendc variable */
    TPipe* pipe;
    TQue<QuePosition::VECIN, 1> xQueue;
    TQue<QuePosition::VECIN, 1> betaQueue;
    TQue<QuePosition::VECIN, 1> gammaQueue;
    TQue<QuePosition::VECIN, 1> runningMeanInQueue;
    TQue<QuePosition::VECIN, 1> runningVarInQueue;

    TQue<QuePosition::VECOUT, 1> yQueue;
    TQue<QuePosition::VECOUT, 1> batchMeanQueue;
    TQue<QuePosition::VECOUT, 1> batchRstdQueue;
    TQue<QuePosition::VECOUT, 1> runningMeanOutQueue;
    TQue<QuePosition::VECOUT, 1> runningVarOutQueue;

    TBuf<TPosition::VECCALC> binaryAddBuf;
};
} // namespace BatchNormOps

#endif // NORM_BATCH_NORM_FULL_REDUCE_H
