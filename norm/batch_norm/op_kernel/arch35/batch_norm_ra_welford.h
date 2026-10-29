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
 * \file batch_norm_ra_welford.h
 * \brief
 */
#ifndef NORM_BATCH_NORM_RA_WELFORD_H
#define NORM_BATCH_NORM_RA_WELFORD_H

#include "batch_norm_base.h"
#include "vf/batch_norm_vf_common.h"

namespace BatchNormOps {
using namespace AscendC;

// 与类内常量同值（ra_welford 的 SCALE_COEF_EIGHT 为 4；包装代码仍使用类内成员，
static constexpr int64_t SCALE_COEF_EIGHT = 4;

/* !
 * \brief VF body of BatchNormRAWelford::CaculateCountBuf：count 缓冲按段填充。
 */

/* !
 * \brief VF body of BatchNormRAWelford::WelfordParallelUpdateWithInitVF：
 *        首轮 Welford 更新（mean/var 清零后累加）。
 */

/* !
 * \brief VF body of BatchNormRAWelford::WelfordParallelUpdateVF：Welford
 * 并行更新。
 */

/* !
 * \brief VF body of BatchNormRAWelford::WelfordFinalizeMeanVF：
 *        Welford 最终 mean 归并（尾块 8 行折叠 + 二分累加）。
 */

/* !
 * \brief VF body of BatchNormRAWelford::WelfordFinalizeVarVF：
 *        Welford 最终 var 归并（相对 batchMean 的偏差平方 + M2 折叠，无
 * scaleCorrection）。
 */

/* !
 * \brief VF body of BatchNormRAWelford::CalculateRunningMeanVar：
 *        running mean/var 动量更新 + rstd 就地牛顿迭代。epsilonTmp
 * 由包装函数取值传入。
 */

/* !
 * \brief VF body of BatchNormRAWelford::NormalizeVF：
 *        y = (x - mean) * rstd * beta + gamma（beta/gamma 按 A 广播）。
 */

} // namespace BatchNormOps

namespace BatchNormOps {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;
template <typename T2>
__simd_vf__ inline void RaWelfordCalculateRunningMeanVarVF(
    __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchRstdInUbAddr, __ubuf__ T2* runningMeanInUbAddr,
    __ubuf__ T2* runningVarInUbAddr, __ubuf__ T2* runningMeanOutUbAddr, __ubuf__ T2* runningVarOutUbAddr,
    uint16_t aLoop, float besselCorrectionFactorVf, float momentumVf, float oneSubMomentumVf, bool vfUseRunningMeanVar,
    float epsilonTmp, int64_t currentANum)
{
    RegTensor<float> mean;
    RegTensor<float> var;

    RegTensor<float> one;

    RegTensor<float> runningMean;
    RegTensor<float> saveMean;
    RegTensor<float> runningVar;
    RegTensor<float> saveVar;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();

    RegTensor<float> r;
    RegTensor<float> y;
    RegTensor<float> s;
    RegTensor<float> t;
    RegTensor<float> scalar1;
    RegTensor<float> scalarInf;
    RegTensor<float> scalarZero;
    RegTensor<float> t1;
    RegTensor<float> t3;
    RegTensor<float> t4;
    RegTensor<float> rstd;

    MaskReg cmpRegZero;
    MaskReg cmpRegInf;
    MaskReg pregLoop;

    Duplicate(one, 1.0, pregMain);
    uint32_t sreg2 = currentANum;
    for (uint16_t k = 0; k < aLoop; k++) {
        pregLoop = UpdateMask<float>(sreg2);
        Duplicate(scalar1, float(0.5), pregLoop);
        Duplicate(scalarInf, POS_INF, pregLoop);
        Duplicate(scalarZero, float(0.0), pregLoop);
        Duplicate(t1, float(1.5), pregLoop);
        Duplicate(s, float(1.0), pregLoop);
        // running var
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign(var, batchRstdInUbAddr, arOff0);
        Muls(saveVar, var, besselCorrectionFactorVf, pregLoop);
        Muls(saveVar, saveVar, momentumVf, pregLoop);
        if (vfUseRunningMeanVar) {
            LoadTensorForDtypeT<T2>(runningVar, runningVarInUbAddr, pregLoop, static_cast<uint32_t>(k * VL_FP32));
            Muls(runningVar, runningVar, oneSubMomentumVf, pregLoop);
            Add(saveVar, saveVar, runningVar, pregLoop);
        }

        StoreTensorForDtypeT<T2>(runningVarOutUbAddr, saveVar, pregLoop, static_cast<uint32_t>(k * VL_FP32));

        // rstd
        Adds(var, var, epsilonTmp, pregLoop);
        Div(r, one, var, pregLoop);
        Sqrt(y, r, pregLoop);
        Muls(t, var, float(-0.5), pregLoop);
        Mul(t, t, y, pregLoop);                // -0.5 * x * y
        Mula(t1, t, y, pregLoop);              // 1.5 + (-0.5 * x * y) * y
        Mul(rstd, y, t1, pregLoop);            // y = y * (1.5 - 0.5 * x * y)
        Muls(t3, var, float(-1.0), pregLoop);  // -1 * x
        Mula(s, t3, r, pregLoop);              // 1 + (-1) * x * r
        Muls(t4, rstd, float(-1.0), pregLoop); // (-1) * y
        Mula(r, t4, rstd, pregLoop);           // r + (-1) * y * y
        Mula(s, var, r, pregLoop);             // s + x * t
        Mul(s, s, rstd, pregLoop);             // e * y
        Mula(rstd, s, scalar1, pregLoop);      // y + y * e * 0.5
        Compares(cmpRegZero, var, POS_INF, pregLoop);
        Select(rstd, scalarZero, rstd, cmpRegZero);
        Compares(cmpRegInf, var, float(0.0), pregLoop);
        Select(rstd, scalarInf, rstd, cmpRegInf);
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        StoreAlign(batchRstdInUbAddr, rstd, arOff1, pregLoop);

        // running mean
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(k, VL_FP32);
        LoadAlign(mean, batchMeanInUbAddr, arOff2);
        Muls(saveMean, mean, momentumVf, pregLoop);
        if (vfUseRunningMeanVar) {
            LoadTensorForDtypeT<T2>(runningMean, runningMeanInUbAddr, pregLoop, static_cast<uint32_t>(k * VL_FP32));
            Muls(runningMean, runningMean, oneSubMomentumVf, pregLoop);
            Add(saveMean, saveMean, runningMean, pregLoop);
        }

        StoreTensorForDtypeT<T2>(runningMeanOutUbAddr, saveMean, pregLoop, static_cast<uint32_t>(k * VL_FP32));
    }
}
template <typename T1, typename T2>
__simd_vf__ inline void RaWelfordNormalizeVF(__ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchRstdInUbAddr,
                                             __ubuf__ T2* betaInUbAddr, __ubuf__ T2* gammaInUbAddr,
                                             __ubuf__ T1* xInUbAddr, __ubuf__ T1* yInUbAddr, uint16_t rLoopCount,
                                             uint16_t aLoopCount, uint32_t rLoopStride, int64_t currentANum)
{
    RegTensor<float> mean;
    RegTensor<float> rstd;

    RegTensor<float> gamma;
    RegTensor<float> beta;

    RegTensor<float> x2;
    RegTensor<float> y2;

    MaskReg pregLoop;
    uint32_t sreg = currentANum;
    for (uint16_t aIndex = 0; aIndex < aLoopCount; aIndex++) {
        uint32_t aLoopOffset = aIndex * VL_FP32;
        pregLoop = UpdateMask<float>(sreg);

        LoadTwoTensorForDtypeT<T2>(beta, gamma, betaInUbAddr, gammaInUbAddr, pregLoop, pregLoop, aLoopOffset,
                                   aLoopOffset);

        LoadTwoTensorForDtypeT<T2>(mean, rstd, batchMeanInUbAddr, batchRstdInUbAddr, pregLoop, pregLoop, aLoopOffset,
                                   aLoopOffset);

        for (uint16_t rIndex = 0; rIndex < rLoopCount; rIndex++) {
            uint32_t offset = rIndex * rLoopStride + aLoopOffset;
            LoadTensorForDtypeT<T1>(x2, xInUbAddr, pregLoop, offset);
            Sub(x2, x2, mean, pregLoop);
            Mul(y2, x2, rstd, pregLoop);
            Mul(y2, y2, beta, pregLoop);
            Add(y2, y2, gamma, pregLoop);
            StoreTensorForDtypeT<T1>(yInUbAddr, y2, pregLoop, offset);
        }
    }
}
template <typename T1>
__simd_vf__ inline void RaWelfordParallelUpdateVF(__ubuf__ T1* x1Local, __ubuf__ float* tmpMeanLocal,
                                                  __ubuf__ float* tmpVarLocal, uint64_t calLen, uint16_t loopCount,
                                                  float scale)
{
    RegTensor<float> x1;
    RegTensor<float> tmpMean;
    RegTensor<float> tmpVar;
    RegTensor<float> delta1;
    RegTensor<float> delta2;
    RegTensor<float> delta3;
    RegTensor<float> delat4;
    MaskReg pregLoop;
    uint32_t sreg0 = calLen;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        LoadTensorForDtypeT<T1>(x1, x1Local, pregLoop, static_cast<uint32_t>(i * VL_FP32));

        AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(tmpMean, tmpMeanLocal, arOff3);
        // delata1 = x1 - mean
        Sub(delta1, x1, tmpMean, pregLoop);
        // delta2 = delta1 * scale
        Muls(delta2, delta1, scale, pregLoop);
        // mean = mean + delta2
        Add(tmpMean, tmpMean, delta2, pregLoop);
        AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpMeanLocal, tmpMean, arOff4, pregLoop);

        AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(tmpVar, tmpVarLocal, arOff5);
        // delta3 = x1 - mean
        Sub(delta3, x1, tmpMean, pregLoop);
        // delta4 = delta1 * delta3
        Mul(delat4, delta1, delta3, pregLoop);
        // var = var + delta4
        Add(tmpVar, tmpVar, delat4, pregLoop);
        AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpVarLocal, tmpVar, arOff6, pregLoop);
    }
}
template <typename T1>
__simd_vf__ inline void RaWelfordParallelUpdateWithInitVF(__ubuf__ T1* x1Local, __ubuf__ float* tmpMeanLocal,
                                                          __ubuf__ float* tmpVarLocal, uint64_t calLen,
                                                          uint16_t loopCount, float scale)
{
    RegTensor<float> x1;
    RegTensor<float> tmpMean;
    RegTensor<float> tmpVar;
    RegTensor<float> delta1;
    RegTensor<float> delta2;
    RegTensor<float> delta3;
    RegTensor<float> delat4;
    vector_bool pregMain = pset_b8(PAT_ALL);
    vector_bool pregLoop;
    uint32_t sreg0 = calLen;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = plt_b32(sreg0, POST_UPDATE);
        LoadTensorForDtypeT<T1>(x1, x1Local, pregLoop, static_cast<uint32_t>(i * VL_FP32));
        Duplicate(tmpMean, 0.0, pregLoop);
        // delata1 = x1 - mean
        Sub(delta1, x1, tmpMean, pregLoop);
        // delta2 = delta1 * scale
        Muls(delta2, delta1, scale, pregLoop);
        // mean = mean + delta2
        Add(tmpMean, tmpMean, delta2, pregLoop);
        AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpMeanLocal, tmpMean, arOff7, pregLoop);

        Duplicate(tmpVar, 0.0, pregLoop);
        // delta3 = x1 - mean
        Sub(delta3, x1, tmpMean, pregLoop);
        // delta4 = delta1 * delta3
        Mul(delat4, delta1, delta3, pregLoop);
        // var = var + delta4
        Add(tmpVar, tmpVar, delat4, pregLoop);
        AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpVarLocal, tmpVar, arOff8, pregLoop);
    }
}

template <typename T1, typename T2>
class BatchNormRAWelford {
public:
    __aicore__ inline BatchNormRAWelford(const BatchNormRAWelfordTilingData* tilingData, TPipe* pipeIn)
    {
        this->pipe = pipeIn;
        this->r = tilingData->r;
        this->rFactor = tilingData->rFactor;
        this->a = tilingData->a;

        this->blockNum = tilingData->blockNum;
        this->aBlockFactor = tilingData->aBlockFactor;
        this->aFactor = tilingData->aFactor;

        this->binaryAddQuotient = tilingData->binaryAddQuotient;
        this->binaryAddK = tilingData->binaryAddK;
        this->binaryAddLast = tilingData->binaryAddLast;

        this->epsilon = tilingData->epsilon;
        this->momentum = tilingData->momentum;

        this->useRunningMeanVar = tilingData->useRunningMeanVar > 0 ? true : false;

        if (useRunningMeanVar) {
            float one = 1.0;
            this->oneSubMomentum = one - this->momentum;
        }
        this->besselCorrectionFactor = (static_cast<float>(this->r) / static_cast<float>(this->r - 1));

        int64_t powerOfTwoForR = tilingData->powerOfTwoForR;
        this->nFactor = static_cast<float>(1) / static_cast<float>(powerOfTwoForR);
        this->nCorrectionFactor = static_cast<float>(powerOfTwoForR) / static_cast<float>(this->r);
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR beta, GM_ADDR gamma, GM_ADDR mean, GM_ADDR var, GM_ADDR y,
                                GM_ADDR mean_out, GM_ADDR var_out, GM_ADDR batch_mean, GM_ADDR batch_rstd)
    {
        auto blockIdx = GetBlockIdx();

        this->singleA = (blockIdx == this->blockNum - 1) ? (this->a - this->aBlockFactor * (this->blockNum - 1)) :
                                                           this->aBlockFactor;
        int64_t aGmOffset = this->aBlockFactor * blockIdx;
        xGm.SetGlobalBuffer((__gm__ T1*)x + aGmOffset);
        betaGm.SetGlobalBuffer((__gm__ T2*)beta + aGmOffset);
        gammaGm.SetGlobalBuffer((__gm__ T2*)gamma + aGmOffset);
        if (useRunningMeanVar) {
            runningMeanGm.SetGlobalBuffer((__gm__ T2*)mean + aGmOffset);
            runningVarGm.SetGlobalBuffer((__gm__ T2*)var + aGmOffset);
        }

        yGm.SetGlobalBuffer((__gm__ T1*)y + aGmOffset);
        batchMeanGm.SetGlobalBuffer((__gm__ float*)batch_mean + aGmOffset);
        batchRstdGm.SetGlobalBuffer((__gm__ float*)batch_rstd + aGmOffset);
        runningMeanOutGm.SetGlobalBuffer((__gm__ T2*)mean_out + aGmOffset);
        runningVarOutGm.SetGlobalBuffer((__gm__ T2*)var_out + aGmOffset);

        pipe->InitBuffer(xQueue, DOUBLE_BUFFER, this->rFactor * this->aFactor * sizeof(T1));
        pipe->InitBuffer(yQueue, DOUBLE_BUFFER, this->rFactor * this->aFactor * sizeof(T1));

        pipe->InitBuffer(betaQueue, 1, this->aFactor * sizeof(T2));
        pipe->InitBuffer(gammaQueue, 1, this->aFactor * sizeof(T2));

        pipe->InitBuffer(batchMeanQueue, 1, this->aFactor * sizeof(float));
        pipe->InitBuffer(batchRstdQueue, 1, this->aFactor * sizeof(float));

        if (useRunningMeanVar) {
            pipe->InitBuffer(runningMeanInQueue, 1, this->aFactor * sizeof(float));
            pipe->InitBuffer(runningVarInQueue, 1, this->aFactor * sizeof(float));
        }
        pipe->InitBuffer(runningMeanOutQueue, 1, this->aFactor * sizeof(float));
        pipe->InitBuffer(runningVarOutQueue, 1, this->aFactor * sizeof(float));

        pipe->InitBuffer(tMeanBuff, this->rFactor * this->aFactor * sizeof(float));
        pipe->InitBuffer(tVarBuff, this->rFactor * this->aFactor * sizeof(float));
        int64_t rFactorAlign = (((this->rFactor * sizeof(float) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) /
                               sizeof(float);
        pipe->InitBuffer(tCountBuff, rFactorAlign * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        LocalTensor<float> tCountTensor = tCountBuff.Get<float>();
        __ubuf__ float* tmpCountLocal = (__ubuf__ float*)tCountTensor.GetPhyAddr();
        int64_t parallelCount = this->r / this->rFactor;
        int64_t parallelReminder = this->r % this->rFactor;
        float quotientAddCount = static_cast<float>(parallelCount);
        float remaninderAddCount = static_cast<float>(parallelCount + 1);
        uint16_t quotientLoopCount = ops::CeilDiv(this->rFactor, static_cast<int64_t>(VL_FP32));
        uint16_t remainderLoopCount = ops::CeilDiv(parallelReminder, static_cast<int64_t>(VL_FP32));
        uint32_t quotientNum = this->rFactor;
        uint32_t remainderNum = parallelReminder;

        asc_vf_call<RaWelfordCaculateCountBufVF>(tmpCountLocal, quotientAddCount, remaninderAddCount, quotientNum,
                                                 remainderNum, quotientLoopCount, remainderLoopCount);
        int64_t quotient = (this->singleA + this->aFactor - 1) / this->aFactor;
        for (int64_t ubLoopIdx = 0; ubLoopIdx < quotient; ubLoopIdx++) {
            int64_t aOffset = ubLoopIdx * this->aFactor;
            int64_t currentA = (ubLoopIdx == (quotient - 1)) ? (this->singleA - (quotient - 1) * this->aFactor) :
                                                               this->aFactor;
            currentANumAlign = (((currentA * sizeof(T1) + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE) / sizeof(T1);
            currentALoopCount = ops::CeilDiv(currentA, static_cast<int64_t>(VL_FP32));
            ProcessAInner(aOffset, currentA);
        }
    }

private:
    __aicore__ inline void ProcessAInner(int64_t aOffset, int64_t currentANum)
    {
        LocalTensor<float> tMeanTensor = tMeanBuff.Get<float>();
        LocalTensor<float> tVarTensor = tVarBuff.Get<float>();
        LocalTensor<float> tCountTensor = tCountBuff.Get<float>();
        __ubuf__ float* tmpMeanLocal = (__ubuf__ float*)tMeanTensor.GetPhyAddr();
        __ubuf__ float* tmpVarLocal = (__ubuf__ float*)tVarTensor.GetPhyAddr();
        __ubuf__ float* tmpCountLocal = (__ubuf__ float*)tCountTensor.GetPhyAddr();

        ProcessWelfordUpdate(aOffset, currentANum, tmpMeanLocal, tmpVarLocal, tmpCountLocal);
        CopyInRunningMeanVar(aOffset, currentANum);

        LocalTensor<float> batchMeanOutUb = batchMeanQueue.AllocTensor<float>();
        LocalTensor<float> batchRstdOutUb = batchRstdQueue.AllocTensor<float>();
        __ubuf__ float* batchMeanInUbAddr = (__ubuf__ float*)batchMeanOutUb.GetPhyAddr();
        __ubuf__ float* batchRstdInUbAddr = (__ubuf__ float*)batchRstdOutUb.GetPhyAddr();
        ProcessWelfordFinalize(aOffset, currentANum, tmpMeanLocal, tmpVarLocal, tmpCountLocal, batchMeanInUbAddr,
                               batchRstdInUbAddr);
        CalculateRunningMeanVar(aOffset, currentANum, batchMeanInUbAddr, batchRstdInUbAddr);
        batchMeanQueue.EnQue(batchMeanOutUb);
        batchRstdQueue.EnQue(batchRstdOutUb);
        CopyOutRunningMeanVar(aOffset, currentANum);
        Normalize(aOffset, currentANum, batchMeanInUbAddr, batchRstdInUbAddr);
        CopyOutSaveMeanVar(aOffset, currentANum);
    }

    __aicore__ inline void ProcessWelfordUpdate(int64_t aOffset, int64_t currentANum, __ubuf__ float* tmpMeanLocal,
                                                __ubuf__ float* tmpVarLocal, __ubuf__ float* tmpCountLocal)
    {
        int64_t quotient = (this->r + this->rFactor - 1) / this->rFactor;
        for (int64_t rLoopIdx = 0; rLoopIdx < quotient; rLoopIdx++) {
            int64_t copyXOffset = rLoopIdx * this->rFactor * this->a + aOffset;
            int64_t currentR = (rLoopIdx == (quotient - 1)) ? (this->r - (quotient - 1) * this->rFactor) :
                                                              this->rFactor;

            CopyInX(copyXOffset, currentR, currentANum);

            LocalTensor<T1> xInUb = xQueue.DeQue<T1>();
            __ubuf__ T1* xLocal = (__ubuf__ T1*)xInUb.GetPhyAddr();
            // process welford after copy ubSize data into ub.
            float scale = (float)1.0 / static_cast<float>(rLoopIdx + 1);
            uint64_t processNum = currentR * currentANumAlign;
            uint16_t updateLoopCount = ops::CeilDiv(processNum, static_cast<uint64_t>(VL_FP32));
            if (rLoopIdx == 0) {
                // 第一次更新时，需要将tmp mean和tmp var清0
                asc_vf_call<RaWelfordParallelUpdateWithInitVF<T1>>(xLocal, tmpMeanLocal, tmpVarLocal, processNum,
                                                                   updateLoopCount, scale);
            } else {
                asc_vf_call<RaWelfordParallelUpdateVF<T1>>(xLocal, tmpMeanLocal, tmpVarLocal, processNum,
                                                           updateLoopCount, scale);
            }
            xQueue.FreeTensor(xInUb);
        }
    }

    __aicore__ inline void CopyInX(int64_t offset, int64_t currentRNum, int64_t currentANum)
    {
        LocalTensor<T1> xInUb = xQueue.AllocTensor<T1>();
        if (currentANum * sizeof(T1) <= NDDMA_THRESHOLD) {
            T1 constValue = 0;
            static constexpr NdDmaConfig config = {false};

            NdDmaLoopInfo<NDDMA_DIM_NUM> loopInfo;
            loopInfo.loopSize[0] = currentANum;
            loopInfo.loopSrcStride[0] = 1;
            loopInfo.loopDstStride[0] = 1;
            loopInfo.loopLpSize[0] = 0;
            loopInfo.loopRpSize[0] = 0;

            loopInfo.loopSize[1] = currentRNum;
            loopInfo.loopSrcStride[1] = this->a;
            loopInfo.loopDstStride[1] = currentANumAlign;
            loopInfo.loopLpSize[1] = 0;
            loopInfo.loopRpSize[1] = 0;
            NdDmaParams<T1, NDDMA_DIM_NUM> paramsMain = {loopInfo, constValue};
            DataCopy<T1, NDDMA_DIM_NUM, config>(xInUb, xGm[offset], paramsMain);
        } else {
            DataCopyPadExtParams<T1> dataCopyPadExtParams;
            dataCopyPadExtParams.isPad = (currentANum != currentANumAlign);
            dataCopyPadExtParams.leftPadding = 0;
            // isPad配置True，rightPadding配置0，表示自动Pad到32B对齐
            dataCopyPadExtParams.rightPadding = 0;
            dataCopyPadExtParams.paddingValue = 0;
            DataCopyExtParams copyInParams;
            copyInParams.blockCount = currentRNum;
            copyInParams.blockLen = currentANum * sizeof(T1);
            copyInParams.srcStride = (this->a - currentANum) * sizeof(T1);
            copyInParams.dstStride = 0;
            DataCopyPad(xInUb, xGm[offset], copyInParams, dataCopyPadExtParams);
        }
        xQueue.EnQue(xInUb);
    }

    __aicore__ inline void CopyInRunningMeanVar(int64_t aOffset, int64_t currentANum)
    {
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

        // beta, gamma
        LocalTensor<T2> betaInUb = betaQueue.AllocTensor<T2>();
        LocalTensor<T2> gammaInUb = gammaQueue.AllocTensor<T2>();
        DataCopyPad(betaInUb, betaGm[aOffset], copyInParams, dataCopyPadExtParams);
        DataCopyPad(gammaInUb, gammaGm[aOffset], copyInParams, dataCopyPadExtParams);
        betaQueue.EnQue(betaInUb);
        gammaQueue.EnQue(gammaInUb);

        // mean, var
        if (useRunningMeanVar) {
            LocalTensor<T2> runningMeanInUb = runningMeanInQueue.AllocTensor<T2>();
            LocalTensor<T2> runningVarInUb = runningVarInQueue.AllocTensor<T2>();
            DataCopyPad(runningMeanInUb, runningMeanGm[aOffset], copyInParams, dataCopyPadExtParams);
            DataCopyPad(runningVarInUb, runningVarGm[aOffset], copyInParams, dataCopyPadExtParams);
            runningMeanInQueue.EnQue(runningMeanInUb);
            runningVarInQueue.EnQue(runningVarInUb);
        }
    }

    __aicore__ inline void ProcessWelfordFinalize(int64_t aOffset, int64_t currentANum, __ubuf__ float* tmpMeanLocal,
                                                  __ubuf__ float* tmpVarLocal, __ubuf__ float* tmpCountLocal,
                                                  __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchRstdInUbAddr)
    {
        LocalTensor<T1> yInUb = yQueue.AllocTensor<T1>();
        __ubuf__ float* yInUbAddr = (__ubuf__ float*)yInUb.GetPhyAddr();
        uint16_t aLoopCount = this->currentALoopCount;
        uint32_t rLoopStride = currentANumAlign;

        uint16_t remainderLoopCount = (this->rFactor - this->binaryAddQuotient) / SCALE_COEF_EIGHT;
        uint16_t quotientLoopCount = (this->binaryAddQuotient / SCALE_COEF_EIGHT) - remainderLoopCount;
        uint32_t baseLineOffset = SCALE_COEF_EIGHT * rLoopStride;
        uint32_t remainderOffset = this->binaryAddQuotient * currentANumAlign;
        uint32_t remainderCountOffset = this->binaryAddQuotient;

        uint16_t binaryAddKLoop = this->binaryAddK;
        uint16_t binaryAddInnerLoop = this->binaryAddQuotient / SCALE_COEF_EIGHT;
        uint16_t binaryAddLastLoop = this->binaryAddLast;

        float numScale = this->nFactor;
        float scaleCorrection = this->nCorrectionFactor;

        uint32_t twoRLoopSize = ROW_TWO_OFFSET * rLoopStride;
        uint32_t threeRLoopSize = ROW_THREE_OFFSET * rLoopStride;
        asc_vf_call<RaWelfordFinalizeMeanVF>(tmpMeanLocal, tmpVarLocal, tmpCountLocal, batchMeanInUbAddr,
                                             batchRstdInUbAddr, yInUbAddr, aLoopCount, rLoopStride, remainderLoopCount,
                                             quotientLoopCount, baseLineOffset, remainderOffset, remainderCountOffset,
                                             binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop, numScale,
                                             scaleCorrection, twoRLoopSize, threeRLoopSize, currentANum);
        float varNumScale = (float)1.0 / static_cast<float>(this->r);
        asc_vf_call<RaWelfordFinalizeVarVF>(tmpMeanLocal, tmpVarLocal, tmpCountLocal, batchMeanInUbAddr,
                                            batchRstdInUbAddr, yInUbAddr, aLoopCount, rLoopStride, remainderLoopCount,
                                            quotientLoopCount, baseLineOffset, remainderOffset, remainderCountOffset,
                                            binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop, varNumScale,
                                            twoRLoopSize, threeRLoopSize, currentANum);
        yQueue.FreeTensor(yInUb);
    }

    __aicore__ inline void CalculateRunningMeanVar(int64_t aOffset, int64_t currentANum,
                                                   __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchRstdInUbAddr)
    {
        uint16_t aLoop = currentALoopCount;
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

        LocalTensor<T2> runningMeanOutUb = runningMeanOutQueue.AllocTensor<T2>();
        LocalTensor<T2> runningVarOutUb = runningVarOutQueue.AllocTensor<T2>();

        __ubuf__ T2* runningMeanOutUbAddr = (__ubuf__ T2*)runningMeanOutUb.GetPhyAddr();
        __ubuf__ T2* runningVarOutUbAddr = (__ubuf__ T2*)runningVarOutUb.GetPhyAddr();

        float besselCorrectionFactorVf = this->besselCorrectionFactor;
        float momentumVf = this->momentum;
        float oneSubMomentumVf = this->oneSubMomentum;

        bool vfUseRunningMeanVar = useRunningMeanVar;
        float epsilonTmp = this->epsilon;
        asc_vf_call<RaWelfordCalculateRunningMeanVarVF<T2>>(
            batchMeanInUbAddr, batchRstdInUbAddr, runningMeanInUbAddr, runningVarInUbAddr, runningMeanOutUbAddr,
            runningVarOutUbAddr, aLoop, besselCorrectionFactorVf, momentumVf, oneSubMomentumVf, vfUseRunningMeanVar,
            epsilonTmp, currentANum);
        if (vfUseRunningMeanVar) {
            runningMeanInQueue.FreeTensor(runningMeanInUb);
            runningVarInQueue.FreeTensor(runningVarInUb);
        }
        runningMeanOutQueue.EnQue(runningMeanOutUb);
        runningVarOutQueue.EnQue(runningVarOutUb);
    }

    __aicore__ inline void Normalize(int64_t aOffset, int64_t currentANum, __ubuf__ float* batchMeanInUbAddr,
                                     __ubuf__ float* batchRstdInUbAddr)
    {
        LocalTensor<T2> betaInUb = betaQueue.template DeQue<T2>();
        LocalTensor<T2> gammaInUb = gammaQueue.template DeQue<T2>();
        __ubuf__ T2* betaInUbAddr = (__ubuf__ T2*)betaInUb.GetPhyAddr();
        __ubuf__ T2* gammaInUbAddr = (__ubuf__ T2*)gammaInUb.GetPhyAddr();
        int64_t quotient = (this->r + this->rFactor - 1) / this->rFactor;
        for (int64_t rLoopIdx = 0; rLoopIdx < quotient; rLoopIdx++) {
            int64_t copyXOffset = rLoopIdx * this->rFactor * this->a + aOffset;
            int64_t currentR = (rLoopIdx == (quotient - 1)) ? (this->r - (quotient - 1) * this->rFactor) :
                                                              this->rFactor;

            CopyInX(copyXOffset, currentR, currentANum);
            NormalizeVF(currentR, currentANum, batchMeanInUbAddr, batchRstdInUbAddr, betaInUbAddr, gammaInUbAddr);
            CopyOutY(copyXOffset, currentR, currentANum);
        }
        betaQueue.FreeTensor(betaInUb);
        gammaQueue.FreeTensor(gammaInUb);
    }

    __aicore__ inline void NormalizeVF(int64_t currentR, int64_t currentANum, __ubuf__ float* batchMeanInUbAddr,
                                       __ubuf__ float* batchRstdInUbAddr, __ubuf__ T2* betaInUbAddr,
                                       __ubuf__ T2* gammaInUbAddr)
    {
        LocalTensor<T1> xInUb = xQueue.DeQue<T1>();
        LocalTensor<T1> yInUb = yQueue.AllocTensor<T1>();
        __ubuf__ T1* xInUbAddr = (__ubuf__ T1*)xInUb.GetPhyAddr();
        __ubuf__ T1* yInUbAddr = (__ubuf__ T1*)yInUb.GetPhyAddr();

        uint16_t rLoopCount = currentR;
        uint16_t aLoopCount = currentALoopCount;
        uint32_t rLoopStride = currentANumAlign;
        asc_vf_call<RaWelfordNormalizeVF<T1, T2>>(batchMeanInUbAddr, batchRstdInUbAddr, betaInUbAddr, gammaInUbAddr,
                                                  xInUbAddr, yInUbAddr, rLoopCount, aLoopCount, rLoopStride,
                                                  currentANum);
        yQueue.EnQue(yInUb);
        xQueue.FreeTensor(xInUb);
    }

    __aicore__ inline void CopyOutRunningMeanVar(int64_t aOffset, int64_t currentANum)
    {
        LocalTensor<T2> runningMeanOutUb = runningMeanOutQueue.template DeQue<T2>();
        LocalTensor<T2> runningVarOutUb = runningVarOutQueue.template DeQue<T2>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(T2);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(runningMeanOutGm[aOffset], runningMeanOutUb, copyInParams);
        DataCopyPad(runningVarOutGm[aOffset], runningVarOutUb, copyInParams);
        runningMeanOutQueue.FreeTensor(runningMeanOutUb);
        runningVarOutQueue.FreeTensor(runningVarOutUb);
    }

    __aicore__ inline void CopyOutSaveMeanVar(int64_t aOffset, int64_t currentANum)
    {
        LocalTensor<float> batchMeanInUb = batchMeanQueue.template DeQue<float>();
        LocalTensor<float> batchRstdInUb = batchRstdQueue.template DeQue<float>();
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = 1;
        copyInParams.blockLen = currentANum * sizeof(float);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = 0;
        DataCopyPad(batchMeanGm[aOffset], batchMeanInUb, copyInParams);
        DataCopyPad(batchRstdGm[aOffset], batchRstdInUb, copyInParams);
        batchMeanQueue.FreeTensor(batchMeanInUb);
        batchRstdQueue.FreeTensor(batchRstdInUb);
    }

    __aicore__ inline void CopyOutY(int64_t offset, int64_t currentRNum, int64_t currentANum)
    {
        LocalTensor<T1> yOutUb = yQueue.template DeQue<T1>();

        DataCopyExtParams copyInParams;
        copyInParams.blockCount = currentRNum;
        copyInParams.blockLen = currentANum * sizeof(T1);
        copyInParams.srcStride = 0;
        copyInParams.dstStride = (this->a - currentANum) * sizeof(T1);
        DataCopyPad(yGm[offset], yOutUb, copyInParams);
        yQueue.FreeTensor(yOutUb);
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
    int64_t r;
    int64_t rFactor;
    int64_t aFactor;
    int64_t a;

    int64_t blockNum;
    int64_t aBlockFactor;
    int64_t singleA;
    int64_t currentANumAlign;
    int64_t currentALoopCount;

    int64_t binaryAddQuotient;
    int64_t binaryAddK;
    int64_t binaryAddLast;

    static constexpr int64_t SCALE_COEF_EIGHT = 4;
    constexpr static int64_t NDDMA_DIM_NUM = 2;

    static constexpr uint32_t ROW_TWO_OFFSET = 2;
    static constexpr uint32_t ROW_THREE_OFFSET = 3;
    static constexpr uint32_t ROW_FOUR_OFFSET = 4;
    static constexpr uint32_t ROW_FIVE_OFFSET = 5;
    static constexpr uint32_t ROW_SIX_OFFSET = 6;
    static constexpr uint32_t ROW_SEVEN_OFFSET = 7;

    float epsilon = 1e-5;
    float momentum = 0.1;
    float besselCorrectionFactor;
    float oneSubMomentum;
    float nFactor;
    float nCorrectionFactor;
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

    TBuf<TPosition::VECCALC> tMeanBuff;
    TBuf<TPosition::VECCALC> tVarBuff;
    TBuf<TPosition::VECCALC> tCountBuff;

private:
    static __simd_vf__ inline void RaWelfordCaculateCountBufVF(__ubuf__ float* tmpCountLocal, float quotientAddCount,
                                                               float remaninderAddCount, uint32_t quotientNum,
                                                               uint32_t remainderNum, uint16_t quotientLoopCount,
                                                               uint16_t remainderLoopCount)
    {
        RegTensor<float> tmpCount;

        MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregLoop;

        uint32_t sreg1 = quotientNum;
        Duplicate(tmpCount, quotientAddCount, pregMain);
        for (uint16_t i = 0; i < quotientLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg1);
            AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            StoreAlign(tmpCountLocal, tmpCount, arOff9, pregLoop);
        }
        uint32_t sreg2 = remainderNum;
        Duplicate(tmpCount, remaninderAddCount, pregMain);
        for (uint16_t i = 0; i < remainderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg2);
            AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            StoreAlign(tmpCountLocal, tmpCount, arOff10, pregLoop);
        }
    }

    static __simd_vf__ inline void RaWelfordFinalizeMeanVF(
        __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal, __ubuf__ float* tmpCountLocal,
        __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchRstdInUbAddr, __ubuf__ float* binaryAddTmpAddr,
        uint16_t aLoopCount, uint32_t rLoopStride, uint16_t remainderLoopCount, uint16_t quotientLoopCount,
        uint32_t baseLineOffset, uint32_t remainderOffset, uint32_t remainderCountOffset, uint16_t binaryAddKLoop,
        uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop, float numScale, float scaleCorrection,
        uint32_t twoRLoopSize, uint32_t threeRLoopSize, int64_t currentANum)
    {
        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> x3;
        RegTensor<float> x4;

        RegTensor<float> nextRow;
        RegTensor<float> rem;
        RegTensor<float> remNextRow;

        RegTensor<float> rowCount;
        RegTensor<float> nextRowCount;
        RegTensor<float> remCount;
        RegTensor<float> nextRemCount;

        MaskReg pregLoop;
        uint32_t sreg0 = currentANum;
        for (uint16_t aIndex = 0; aIndex < aLoopCount; aIndex++) {
            uint32_t aLoopOffset = aIndex * VL_FP32;
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            for (uint16_t i = 0; i < remainderLoopCount; i++) {
                uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
                uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
                uint32_t quotCountOffset = i * SCALE_COEF_EIGHT;
                uint32_t remCountOffset = i * SCALE_COEF_EIGHT + remainderCountOffset;
                TwoRowAddForMeanWithTail(x1, tmpMeanLocal, tmpCountLocal, pregLoop, quotOffset, remOffset,
                                         quotOffset + rLoopStride, remOffset + rLoopStride, quotCountOffset,
                                         remCountOffset, quotCountOffset + 1, remCountOffset + 1, rem, nextRow,
                                         remNextRow, rowCount, nextRowCount, remCount, nextRemCount, numScale);
                TwoRowAddForMeanWithTail(x2, tmpMeanLocal, tmpCountLocal, pregLoop, quotOffset + twoRLoopSize,
                                         remOffset + twoRLoopSize, quotOffset + threeRLoopSize,
                                         remOffset + threeRLoopSize, quotCountOffset + ROW_TWO_OFFSET,
                                         remCountOffset + ROW_TWO_OFFSET, quotCountOffset + ROW_THREE_OFFSET,
                                         remCountOffset + ROW_THREE_OFFSET, rem, nextRow, remNextRow, rowCount,
                                         nextRowCount, remCount, nextRemCount, numScale);
                Add(x1, x1, x2, pregLoop);
                AscendC::Reg::AddrReg binAddr = AscendC::Reg::CreateAddrReg<float>(aIndex, VL_FP32, i, rLoopStride);
                AscendC::Reg::StoreAlign(binaryAddTmpAddr, x1, binAddr, pregLoop);
            }
            // 剩余的前半部分，一次for循环，处理8行
            for (uint16_t i = 0; i < quotientLoopCount; i++) {
                uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
                uint32_t baseCountOffset = (remainderLoopCount + i) * SCALE_COEF_EIGHT;
                TwoRowAddForMean(x1, tmpMeanLocal, tmpCountLocal, pregLoop, baseOffset, baseOffset + rLoopStride,
                                 baseCountOffset, baseCountOffset + 1, rem, rowCount, nextRowCount, numScale);
                TwoRowAddForMean(x2, tmpMeanLocal, tmpCountLocal, pregLoop, baseOffset + twoRLoopSize,
                                 baseOffset + threeRLoopSize, baseCountOffset + ROW_TWO_OFFSET,
                                 baseCountOffset + ROW_THREE_OFFSET, rem, rowCount, nextRowCount, numScale);
                Add(x1, x1, x2, pregLoop);
                StoreAlign(
                    (binaryAddTmpAddr + static_cast<uint32_t>((remainderLoopCount + i) * rLoopStride + aLoopOffset)),
                    x1, pregLoop);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            BinaryAddVF<true>(binaryAddTmpAddr, rLoopStride, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop,
                              pregLoop, aLoopOffset, x1, x2, x3, x4, aIndex, VL_FP32);
            LoadAlign(x1, (binaryAddTmpAddr + aLoopOffset));
            Muls(x1, x1, scaleCorrection, pregLoop);
            StoreAlign((batchMeanInUbAddr + aLoopOffset), x1, pregLoop);
        }
    }

    static __simd_vf__ inline void RaWelfordFinalizeVarVF(
        __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal, __ubuf__ float* tmpCountLocal,
        __ubuf__ float* batchMeanInUbAddr, __ubuf__ float* batchRstdInUbAddr, __ubuf__ float* binaryAddTmpAddr,
        uint16_t aLoopCount, uint32_t rLoopStride, uint16_t remainderLoopCount, uint16_t quotientLoopCount,
        uint32_t baseLineOffset, uint32_t remainderOffset, uint32_t remainderCountOffset, uint16_t binaryAddKLoop,
        uint16_t binaryAddInnerLoop, uint16_t binaryAddLastLoop, float numScale, uint32_t twoRLoopSize,
        uint32_t threeRLoopSize, int64_t currentANum)
    {
        RegTensor<float> saveMean;

        RegTensor<float> x1;
        RegTensor<float> x2;
        RegTensor<float> x3;
        RegTensor<float> x4;

        RegTensor<float> nextRow;
        RegTensor<float> rem;
        RegTensor<float> remNextRow;

        RegTensor<float> rowCount;
        RegTensor<float> nextRowCount;
        RegTensor<float> remCount;
        RegTensor<float> nextRemCount;

        RegTensor<float> rowM2;
        RegTensor<float> nextRowM2;
        RegTensor<float> remM2;
        RegTensor<float> nextRemM2;

        MaskReg pregLoop;
        uint32_t sreg0 = currentANum;
        for (uint16_t aIndex = 0; aIndex < aLoopCount; aIndex++) {
            uint32_t aLoopOffset = aIndex * VL_FP32;
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            LoadAlign(saveMean, (batchMeanInUbAddr + aLoopOffset));
            for (uint16_t i = 0; i < remainderLoopCount; i++) {
                uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
                uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
                uint32_t quotCountOffset = i * SCALE_COEF_EIGHT;
                uint32_t remCountOffset = i * SCALE_COEF_EIGHT + remainderCountOffset;
                TwoRowAddForVarWithTail(x1, tmpMeanLocal, tmpVarLocal, tmpCountLocal, pregLoop, quotOffset, remOffset,
                                        quotOffset + rLoopStride, remOffset + rLoopStride, quotCountOffset,
                                        remCountOffset, quotCountOffset + 1, remCountOffset + 1, saveMean, rem, nextRow,
                                        remNextRow, rowCount, nextRowCount, remCount, nextRemCount, rowM2, nextRowM2,
                                        remM2, nextRemM2, numScale);
                TwoRowAddForVarWithTail(x2, tmpMeanLocal, tmpVarLocal, tmpCountLocal, pregLoop,
                                        quotOffset + twoRLoopSize, remOffset + twoRLoopSize,
                                        quotOffset + threeRLoopSize, remOffset + threeRLoopSize,
                                        quotCountOffset + ROW_TWO_OFFSET, remCountOffset + ROW_TWO_OFFSET,
                                        quotCountOffset + ROW_THREE_OFFSET, remCountOffset + ROW_THREE_OFFSET, saveMean,
                                        rem, nextRow, remNextRow, rowCount, nextRowCount, remCount, nextRemCount, rowM2,
                                        nextRowM2, remM2, nextRemM2, numScale);
                Add(x1, x1, x2, pregLoop);
                AscendC::Reg::AddrReg binAddr = AscendC::Reg::CreateAddrReg<float>(aIndex, VL_FP32, i, rLoopStride);
                AscendC::Reg::StoreAlign(binaryAddTmpAddr, x1, binAddr, pregLoop);
            }
            // 剩余的前半部分，一次for循环，处理8行
            for (uint16_t i = 0; i < quotientLoopCount; i++) {
                uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
                uint32_t baseCountOffset = (remainderLoopCount + i) * SCALE_COEF_EIGHT;
                TwoRowAddForVar(x1, tmpMeanLocal, tmpVarLocal, tmpCountLocal, pregLoop, baseOffset,
                                baseOffset + rLoopStride, baseCountOffset, baseCountOffset + 1, saveMean, rem, rowCount,
                                nextRowCount, rowM2, remM2, numScale);
                TwoRowAddForVar(x2, tmpMeanLocal, tmpVarLocal, tmpCountLocal, pregLoop, baseOffset + twoRLoopSize,
                                baseOffset + threeRLoopSize, baseCountOffset + ROW_TWO_OFFSET,
                                baseCountOffset + ROW_THREE_OFFSET, saveMean, rem, rowCount, nextRowCount, rowM2, remM2,
                                numScale);
                Add(x1, x1, x2, pregLoop);
                StoreAlign(
                    (binaryAddTmpAddr + static_cast<uint32_t>((remainderLoopCount + i) * rLoopStride + aLoopOffset)),
                    x1, pregLoop);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            BinaryAddVF<true>(binaryAddTmpAddr, rLoopStride, binaryAddKLoop, binaryAddInnerLoop, binaryAddLastLoop,
                              pregLoop, aLoopOffset, x1, x2, x3, x4, aIndex, VL_FP32);
            LoadAlign(x1, (binaryAddTmpAddr + aLoopOffset));
            StoreAlign((batchRstdInUbAddr + aLoopOffset), x1, pregLoop);
        }
    }
};
} // namespace BatchNormOps

#endif // NORM_BATCH_NORM_RA_WELFORD_H
