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
 * \file batch_norm_welford.h
 * \brief
 */
#ifndef NORM_BATCH_NORM_WELFORD_H
#define NORM_BATCH_NORM_WELFORD_H

#include "../../norm_common/reduce_common_regbase.h"
#include "batch_norm_base.h"
#include "vf/batch_norm_welford_vf.h"
namespace BatchNormOps {
using namespace AscendC;

using AscendC::Reg::Duplicate;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskMergeMode;
using AscendC::Reg::MaskReg;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
template <typename T2>
__simd_vf__ inline void WelfordCalculateRunningMeanAndVarVF(__ubuf__ float* batchMeanLocal,
                                                            __ubuf__ float* batchVarLocal, __ubuf__ T2* meanLocal,
                                                            __ubuf__ T2* varLocal, __ubuf__ T2* outMeanLocal,
                                                            __ubuf__ T2* outVarLocal, uint16_t loopCount,
                                                            uint32_t calLen, bool vfUseRunningMeanVar, float vfMomentum,
                                                            float vfMomentumForVar, float vfOneSubMomentum)
{
    RegTensor<float> batchMean;
    RegTensor<float> batchVar;
    RegTensor<float> mean;
    RegTensor<float> var;
    uint32_t sreg0 = calLen;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);

        // mean
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(batchMean, batchMeanLocal, arOff0);
        Muls(batchMean, batchMean, vfMomentum, pregLoop);

        if (vfUseRunningMeanVar) {
            LoadTensorForDtypeT<T2>(mean, meanLocal, pregLoop, static_cast<uint32_t>(i * VL_FP32));
            Muls(mean, mean, vfOneSubMomentum, pregLoop);
            Add(batchMean, mean, batchMean, pregLoop);
        }
        StoreTensorForDtypeT<T2>(outMeanLocal, batchMean, pregLoop, static_cast<uint32_t>(i * VL_FP32));

        // var
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(batchVar, batchVarLocal, arOff1);
        Muls(batchVar, batchVar, vfMomentumForVar, pregLoop);
        if (vfUseRunningMeanVar) {
            LoadTensorForDtypeT<T2>(var, varLocal, pregLoop, static_cast<uint32_t>(i * VL_FP32));
            Muls(var, var, vfOneSubMomentum, pregLoop);
            Add(batchVar, var, batchVar, pregLoop);
        }
        StoreTensorForDtypeT<T2>(outVarLocal, batchVar, pregLoop, static_cast<uint32_t>(i * VL_FP32));
    }
}
template <typename T1>
__simd_vf__ inline void WelfordParallelUpdateVF(__ubuf__ T1* x1Local, __ubuf__ float* tmpMeanLocal,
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
        LoadTensorForDtypeT(x1, x1Local, pregLoop, static_cast<uint32_t>(i * VL_FP32));

        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(tmpMean, tmpMeanLocal, arOff2);
        // delata1 = x1 - mean
        Sub(delta1, x1, tmpMean, pregLoop);
        // delta2 = delta1 * scale
        Muls(delta2, delta1, scale, pregLoop);
        // mean = mean + delta2
        Add(tmpMean, tmpMean, delta2, pregLoop);
        AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpMeanLocal, tmpMean, arOff3, pregLoop);

        AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(tmpVar, tmpVarLocal, arOff4);
        // delta3 = x1 - mean
        Sub(delta3, x1, tmpMean, pregLoop);
        // delta4 = delta1 * delta3
        Mul(delat4, delta1, delta3, pregLoop);
        // var = var + delta4
        Add(tmpVar, tmpVar, delat4, pregLoop);
        AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpVarLocal, tmpVar, arOff5, pregLoop);
    }
}
template <typename T1>
__simd_vf__ inline void WelfordParallelUpdateWithInitVF(__ubuf__ T1* x1Local, __ubuf__ float* tmpMeanLocal,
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
        LoadTensorForDtypeT(x1, x1Local, pregLoop, static_cast<uint32_t>(i * VL_FP32));
        Duplicate(tmpMean, 0.0, pregLoop);
        // delata1 = x1 - mean
        Sub(delta1, x1, tmpMean, pregLoop);
        // delta2 = delta1 * scale
        Muls(delta2, delta1, scale, pregLoop);
        // mean = mean + delta2
        Add(tmpMean, tmpMean, delta2, pregLoop);
        AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpMeanLocal, tmpMean, arOff6, pregLoop);

        Duplicate(tmpVar, 0.0, pregLoop);
        // delta3 = x1 - mean
        Sub(delta3, x1, tmpMean, pregLoop);
        // delta4 = delta1 * delta3
        Mul(delat4, delta1, delta3, pregLoop);
        // var = var + delta4
        Add(tmpVar, tmpVar, delat4, pregLoop);
        AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpVarLocal, tmpVar, arOff7, pregLoop);
    }
}

template <typename T1, typename T2>
class BatchNormWelford {
    static constexpr int32_t FOUR_UNROLL = 4;
    static constexpr int32_t INDEX_0 = 0;
    static constexpr int32_t INDEX_1 = 1;
    static constexpr int32_t INDEX_2 = 2;
    static constexpr int32_t INDEX_3 = 3;

public:
    __aicore__ inline BatchNormWelford(){};
    __aicore__ inline uint32_t RoundUp32(uint32_t x, int32_t size)
    {
        if (size == 0) {
            return x;
        }

        int64_t blockElemNum = BLOCK_SIZE / size;
        return (x + blockElemNum - 1) / blockElemNum * blockElemNum;
    }

    __aicore__ inline BatchNormWelford(const BatchNormWelfordRegbaseTilingData* tilingData, TPipe* pipeIn)
    {
        pipe = pipeIn;
        elemNum = tilingData->elemNum; // all R axis number in one common axis.
        loopR1outer = tilingData->loopR1outer;
        loopR0outer = tilingData->loopR0outer;
        r1Factor = tilingData->r1Factor;
        r0Factor = tilingData->r0Factor;
        aBlockFactor = tilingData->aBlockFactor;
        aGatherLimit = tilingData->aGatherLimit;
        a0 = tilingData->a0;
        r0 = tilingData->r0;
        r1 = tilingData->r1;
        eps = tilingData->epsilon;
        momentum = tilingData->momentum;
        realCoreNum = tilingData->realCoreNum;
        aBlockFactor = tilingData->aBlockFactor;
        numLastCore = tilingData->numLastCore;
        parallelN = tilingData->parallelN;
        ubSize = tilingData->ubSize;
        binaryAddK = tilingData->binaryAddK;
        binaryAddLastNum = tilingData->binaryAddLastNum;
        binaryAddQuotient = tilingData->binaryAddQuotient;
        cutR1OrR0 = tilingData->cutR1OrR0;
        useRunningMeanVar = tilingData->useRunningMeanVar > 0 ? true : false;
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR mean, GM_ADDR var, GM_ADDR y,
                                GM_ADDR mean_out, GM_ADDR var_out, GM_ADDR batch_mean, GM_ADDR batch_rstd)
    {
        auto blockIdx = GetBlockIdx();

        oneSubMomentum = (float)1.0 - momentum;
        momentumForVar = momentum * elemNum / (elemNum - 1);
        isLastCore = (blockIdx == realCoreNum - 1) && (numLastCore != 0);
        processNumPerCore = isLastCore ? numLastCore : aBlockFactor;

        float cofFactor0 = static_cast<float>(FindCofFactor(static_cast<uint32_t>(elemNum)));
        float cofFactor1 = static_cast<float>(FindCofFactor(static_cast<uint32_t>(parallelN)));
        reduceScale0 = float(1.0) / cofFactor0;
        reduceScale1 = cofFactor0 / static_cast<float>(elemNum);
        scale0 = float(1.0) / cofFactor1;
        scale1 = cofFactor1 / static_cast<float>(parallelN);

        int64_t aGmOffset = aBlockFactor * blockIdx;
        int64_t arGmOffset = aGmOffset * r0;
        xGm.SetGlobalBuffer((__gm__ T1*)x + arGmOffset);
        betaGm.SetGlobalBuffer((__gm__ T2*)beta + aGmOffset);
        gammaGm.SetGlobalBuffer((__gm__ T2*)gamma + aGmOffset);
        if (this->useRunningMeanVar) {
            meanGm.SetGlobalBuffer((__gm__ T2*)mean + aGmOffset);
            varGm.SetGlobalBuffer((__gm__ T2*)var + aGmOffset);
        }

        yGm.SetGlobalBuffer((__gm__ T1*)y + arGmOffset);
        batchMeanGm.SetGlobalBuffer((__gm__ float*)batch_mean + aGmOffset);
        batchRstdGm.SetGlobalBuffer((__gm__ float*)batch_rstd + aGmOffset);
        outMeanGm.SetGlobalBuffer((__gm__ T2*)mean_out + aGmOffset);
        outVarGm.SetGlobalBuffer((__gm__ T2*)var_out + aGmOffset);

        int64_t aGatherLimitBetaGamaAlign = RoundUp32(aGatherLimit, sizeof(T2));
        pipe->InitBuffer(betaQueue, DOUBLE_BUFFER, aGatherLimitBetaGamaAlign * sizeof(T2));
        pipe->InitBuffer(gammaQueue, DOUBLE_BUFFER, aGatherLimitBetaGamaAlign * sizeof(T2));

        int64_t aGatherLimitAlign = RoundUp32(aGatherLimit, sizeof(float));
        if (this->useRunningMeanVar) {
            pipe->InitBuffer(meanQueue, DOUBLE_BUFFER, aGatherLimitAlign * sizeof(float));
            pipe->InitBuffer(varQueue, DOUBLE_BUFFER, aGatherLimitAlign * sizeof(float));
        }
        pipe->InitBuffer(batchMeanQueue, DOUBLE_BUFFER, aGatherLimitAlign * sizeof(float));
        pipe->InitBuffer(batchRstdQueue, DOUBLE_BUFFER, aGatherLimitAlign * sizeof(float));
        pipe->InitBuffer(outMeanQueue, DOUBLE_BUFFER, aGatherLimitAlign * sizeof(float));
        pipe->InitBuffer(outVarQueue, DOUBLE_BUFFER, aGatherLimitAlign * sizeof(float));

        pipe->InitBuffer(xQueue, DOUBLE_BUFFER, ubSize * sizeof(T1));
        pipe->InitBuffer(yQueue, DOUBLE_BUFFER, ubSize * sizeof(T1));
        pipe->InitBuffer(tMeanBuff, ubSize * sizeof(float));
        pipe->InitBuffer(tVarBuff, ubSize * sizeof(float));
        pipe->InitBuffer(batchVarBuff, aGatherLimitAlign * sizeof(float));
        int64_t vcaddNum = RoundUp32(binaryAddQuotient / VL_FP32, sizeof(float));
        pipe->InitBuffer(dichotomyAddBuf, vcaddNum * sizeof(float));
    }

    __aicore__ inline uint32_t FindCofFactor(uint32_t n)
    {
        // 找到比n大的最邻近的二次幂数, n = 15，结果为16
        if ((n & (n - 1)) != 0) {
            uint32_t temp = n - 1;
            temp |= temp >> 1;
            temp |= temp >> 2;
            temp |= temp >> 4;
            temp |= temp >> 8;
            temp |= temp >> 16;
            return (temp + 1);
        } else {
            return n;
        }
    }

    __aicore__ inline void Process()
    {
        if (blockIdx >= this->realCoreNum) {
            return;
        }

        int32_t aCycle = ops::CeilDiv(processNumPerCore, aGatherLimit);
        int32_t aGatherTail = processNumPerCore % aGatherLimit;
        int32_t aProcessLength = aGatherLimit;

        for (int32_t i = 0; i < aCycle; i++) {
            if (aGatherTail != 0 and i == aCycle - 1) {
                aProcessLength = aGatherTail;
            }
            ProcessAParallel(i, aProcessLength);
        }
    }

    __aicore__ inline void ProcessCutR0(__ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
                                        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal,
                                        __ubuf__ float* dichotomyAddLocal, int32_t aParallelIndex,
                                        int32_t aParallelLength)
    {
        int64_t r0Tail = r0 % r0Factor;
        bool r0HasTail = r0Tail != 0;
        for (int64_t i = 0; i < aParallelLength; i++) {
            int64_t count = 0;
            int64_t countTail = 0;
            int64_t nBurst = 1;
            int64_t burstLen = r0Factor;
            for (uint64_t j = 0; j < loopR1outer; j++) {
                for (uint64_t k = 0; k < loopR0outer; k++) {
                    int64_t index = j * r1Factor * a0 * r0 + (aParallelIndex * aGatherLimit + i) * r0 + k * r0Factor;
                    // after ub spit, there may comes tail block at the end cycle.
                    if (r0HasTail && k == loopR0outer - 1) {
                        continue;
                    }

                    bool isFirstStep = count == 0;
                    count = count + 1;
                    ProcessSplitWelfordUpdate(tmpMeanLocal, tmpVarLocal, index, nBurst, burstLen, count, isFirstStep);
                }
            }

            // process r0 tail block
            int64_t index_last_k = r0 / r0Factor;
            burstLen = r0Tail;
            if (r0HasTail) {
                for (uint64_t j = 0; j < loopR1outer; j++) {
                    int64_t index = j * r1Factor * a0 * r0 + (aParallelIndex * aGatherLimit + i) * r0 +
                                    index_last_k * r0Factor;
                    // after ub spit, there may comes tail block at the end cycle.
                    bool isFirstStep = count == 0;
                    count = count + 1;
                    countTail = countTail + 1;
                    ProcessSplitWelfordUpdate(tmpMeanLocal, tmpVarLocal, index, nBurst, burstLen, count, isFirstStep);
                }
            }
            if (countTail == 0) {
                VFWelfordParallelFinalizeAlign(meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal,
                                               dichotomyAddLocal, parallelN, binaryAddQuotient, binaryAddK,
                                               binaryAddLastNum, i, reduceScale0, reduceScale1, scale0, scale1, count,
                                               eps);
            } else {
                countTail = count - countTail;
                VFWelfordParallelFinalizeNonAlign(meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal,
                                                  dichotomyAddLocal, parallelN, binaryAddQuotient, binaryAddK,
                                                  binaryAddLastNum, i, r0Tail, reduceScale0, reduceScale1, countTail,
                                                  count, eps);
            }
        }
    }

    __aicore__ inline void ProcessCutR1(__ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
                                        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal,
                                        __ubuf__ float* dichotomyAddLocal, int32_t aParallelIndex,
                                        int32_t aParallelLength)
    {
        int64_t r1Tail = r1 % r1Factor;
        bool r1HasTail = r1Tail != 0;
        for (int64_t i = 0; i < aParallelLength; i++) {
            int64_t count = 0;
            int64_t countTail = 0;
            uint64_t nBurst = r1Factor;
            int64_t burstLen = r0Factor;
            for (uint64_t j = 0; j < loopR1outer; j++) {
                int64_t index = j * r1Factor * a0 * r0 + (aParallelIndex * aGatherLimit + i) * r0;
                if (r1HasTail && j == loopR1outer - 1) {
                    nBurst = r1Tail;
                    countTail = 1;
                }

                bool isFirstStep = count == 0;
                count = count + 1;
                ProcessSplitWelfordUpdate(tmpMeanLocal, tmpVarLocal, index, nBurst, burstLen, count, isFirstStep);
            }
            if (countTail == 0) {
                VFWelfordParallelFinalizeAlign(meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal,
                                               dichotomyAddLocal, parallelN, binaryAddQuotient, binaryAddK,
                                               binaryAddLastNum, i, reduceScale0, reduceScale1, scale0, scale1, count,
                                               eps);
            } else {
                countTail = count - countTail;
                uint32_t tailNum = r1Tail * r0Factor;
                VFWelfordParallelFinalizeNonAlign(meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal,
                                                  dichotomyAddLocal, parallelN, binaryAddQuotient, binaryAddK,
                                                  binaryAddLastNum, i, tailNum, reduceScale0, reduceScale1, countTail,
                                                  count, eps);
            }
        }
    }

    __aicore__ inline void ProcessAParallel(int32_t aParallelIndex, int32_t aParallelLength)
    {
        // process core
        LocalTensor<float> tMeanTensor = tMeanBuff.Get<float>();
        LocalTensor<float> tVarTensor = tVarBuff.Get<float>();
        LocalTensor<float> batchVarTensor = batchVarBuff.Get<float>();
        LocalTensor<float> dichotomyAddTensor = dichotomyAddBuf.Get<float>();
        LocalTensor<float> batchMeanTensor = batchMeanQueue.AllocTensor<float>();
        LocalTensor<float> batchRstdTensor = batchRstdQueue.AllocTensor<float>();

        __ubuf__ float* batchMeanLocal = (__ubuf__ float*)batchMeanTensor.GetPhyAddr();
        __ubuf__ float* batchVarLocal = (__ubuf__ float*)batchVarTensor.GetPhyAddr();
        __ubuf__ float* batchRstdLocal = (__ubuf__ float*)batchRstdTensor.GetPhyAddr();
        __ubuf__ float* tmpMeanLocal = (__ubuf__ float*)tMeanTensor.GetPhyAddr();
        __ubuf__ float* tmpVarLocal = (__ubuf__ float*)tVarTensor.GetPhyAddr();
        __ubuf__ float* dichotomyAddLocal = (__ubuf__ float*)dichotomyAddTensor.GetPhyAddr();

        // copy small tensor to ub
        int32_t index_a = blockIdx * this->aBlockFactor + aParallelIndex * aGatherLimit;
        int32_t copyLen = aParallelLength;
        CopySmallTensor2UB(index_a, copyLen);

        // process A loop
        if (cutR1OrR0 == 0) {
            ProcessCutR0(tmpMeanLocal, tmpVarLocal, batchMeanLocal, batchRstdLocal, batchVarLocal, dichotomyAddLocal,
                         aParallelIndex, aParallelLength);
        } else if (cutR1OrR0 == 1) {
            ProcessCutR1(tmpMeanLocal, tmpVarLocal, batchMeanLocal, batchRstdLocal, batchVarLocal, dichotomyAddLocal,
                         aParallelIndex, aParallelLength);
        }

        LocalTensor<T2> meanTensor;
        LocalTensor<T2> varTensor;
        __ubuf__ T2* meanLocal = nullptr;
        __ubuf__ T2* varLocal = nullptr;

        if (this->useRunningMeanVar) {
            meanTensor = meanQueue.DeQue<T2>();
            varTensor = varQueue.DeQue<T2>();
            meanLocal = (__ubuf__ T2*)meanTensor.GetPhyAddr();
            varLocal = (__ubuf__ T2*)varTensor.GetPhyAddr();
        }

        LocalTensor<T2> outMeanTensor = outMeanQueue.AllocTensor<T2>();
        LocalTensor<T2> outVarTensor = outVarQueue.AllocTensor<T2>();

        __ubuf__ T2* outMeanLocal = (__ubuf__ T2*)outMeanTensor.GetPhyAddr();
        __ubuf__ T2* outVarLocal = (__ubuf__ T2*)outVarTensor.GetPhyAddr();

        uint16_t loopCount2 = ops::CeilDiv(aParallelLength, static_cast<int32_t>(VL_FP32));

        __ubuf__ float* batchMeanLocal2 = (__ubuf__ float*)batchMeanTensor.GetPhyAddr();
        __ubuf__ float* batchVarLocal2 = (__ubuf__ float*)batchVarTensor.GetPhyAddr();
        bool vfUseRunningMeanVar = this->useRunningMeanVar;
        float vfMomentum = this->momentum;
        float vfMomentumForVar = this->momentumForVar;
        float vfOneSubMomentum = this->oneSubMomentum;
        asc_vf_call<WelfordCalculateRunningMeanAndVarVF<T2>>(
            batchMeanLocal2, batchVarLocal2, meanLocal, varLocal, outMeanLocal, outVarLocal, loopCount2,
            aParallelLength, vfUseRunningMeanVar, vfMomentum, vfMomentumForVar, vfOneSubMomentum);

        if (this->useRunningMeanVar) {
            meanQueue.FreeTensor(meanTensor);
            varQueue.FreeTensor(varTensor);
        }

        batchMeanQueue.EnQue(batchMeanTensor);
        batchRstdQueue.EnQue(batchRstdTensor);
        outMeanQueue.EnQue(outMeanTensor);
        outVarQueue.EnQue(outVarTensor);

        CopyOutMeanAndVar2GM(index_a, aParallelLength);
        ProcessNormalize(index_a, aParallelIndex, aParallelLength);
    }

private:
    __aicore__ inline void ProcessSplitWelfordUpdate(__ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
                                                     int64_t index, int64_t nBurst, int64_t burstLen, int64_t count,
                                                     bool isFirstStep)
    {
        // copy large data into ub
        CopyInX(index, nBurst, burstLen);

        LocalTensor<T1> xInUb = xQueue.DeQue<T1>();
        __ubuf__ T1* xLocal = (__ubuf__ T1*)xInUb.GetPhyAddr();
        // process welford after copy ubSize data into ub.
        float scale = (float)1.0 / static_cast<float>(count);
        uint64_t processNum = nBurst * burstLen;
        uint16_t updateLoopCount = ops::CeilDiv(processNum, static_cast<uint64_t>(VL_FP32));
        if (isFirstStep) {
            // 第一次更新时，需要将tmp mean和tmp var清0
            asc_vf_call<WelfordParallelUpdateWithInitVF<T1>>(xLocal, tmpMeanLocal, tmpVarLocal, processNum,
                                                             updateLoopCount, scale);
        } else {
            asc_vf_call<WelfordParallelUpdateVF<T1>>(xLocal, tmpMeanLocal, tmpVarLocal, processNum, updateLoopCount,
                                                     scale);
        }
        xQueue.FreeTensor(xInUb);
    }

    __aicore__ inline void CopyInX(const int64_t& index, const int64_t& nBurst, const int64_t& burstLen)
    {
        LocalTensor<T1> xInUb = xQueue.AllocTensor<T1>();
        DataCopyPadExtParams<T1> padParams;
        padParams.isPad = false;

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = nBurst;
        dataCopyParams.blockLen = burstLen * sizeof(T1);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        if (nBurst != 1) {
            dataCopyParams.srcStride = (a0 - 1) * r0 * sizeof(T1);
        }
        DataCopyPad<T1, PaddingMode::Compact>(xInUb, xGm[index], dataCopyParams, padParams);

        xQueue.EnQue(xInUb);
    }

    __aicore__ inline void CopySmallTensor2UB(const int64_t& index, const int64_t& copyLen)
    {
        DataCopyPadExtParams<T2> padParams;
        padParams.isPad = true;
        padParams.paddingValue = static_cast<T2>(0.0);
        // isPad配置True，rightPadding配置0，表示自动Pad到32B对齐
        padParams.rightPadding = 0;

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = copyLen * sizeof(T2);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        LocalTensor<T2> gammaInUb = gammaQueue.AllocTensor<T2>();
        LocalTensor<T2> betaInUb = betaQueue.AllocTensor<T2>();
        DataCopyPad(gammaInUb, gammaGm[index], dataCopyParams, padParams);
        DataCopyPad(betaInUb, betaGm[index], dataCopyParams, padParams);
        gammaQueue.EnQue(gammaInUb);
        betaQueue.EnQue(betaInUb);

        if (this->useRunningMeanVar) {
            LocalTensor<T2> meanInUb = meanQueue.AllocTensor<T2>();
            LocalTensor<T2> varInUb = varQueue.AllocTensor<T2>();
            DataCopyPad(meanInUb, meanGm[index], dataCopyParams, padParams);
            DataCopyPad(varInUb, varGm[index], dataCopyParams, padParams);
            meanQueue.EnQue(meanInUb);
            varQueue.EnQue(varInUb);
        }
    }

    __aicore__ inline void CopyY2Gm(const int64_t& index, const int64_t& nBurst, const int64_t& burstLen)
    {
        LocalTensor<T1> yOutUb = yQueue.DeQue<T1>();

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = nBurst;
        dataCopyParams.blockLen = burstLen * sizeof(T1);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        if (nBurst != 1) {
            dataCopyParams.dstStride = (a0 - 1) * r0 * sizeof(T1);
        }
        DataCopyPad<T1, PaddingMode::Compact>(yGm[index], yOutUb, dataCopyParams);
        yQueue.FreeTensor(yOutUb);
    }

    __aicore__ inline void CopyOutMeanAndVar2GM(int64_t index, int64_t copyLen)
    {
        LocalTensor<T2> outMeanTensor = outMeanQueue.DeQue<T2>();
        LocalTensor<T2> outVarTensor = outVarQueue.DeQue<T2>();

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = copyLen * sizeof(T2);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPad(outMeanGm[index], outMeanTensor, dataCopyParams);
        DataCopyPad(outVarGm[index], outVarTensor, dataCopyParams);

        outMeanQueue.FreeTensor(outMeanTensor);
        outVarQueue.FreeTensor(outVarTensor);
    }

    __aicore__ inline void CopyBatchMeanAndRstd2GM(int64_t index, int64_t copyLen, LocalTensor<float> batchMeanTensor,
                                                   LocalTensor<float> batchRstdTensor)
    {
        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = copyLen * sizeof(float);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPad(batchMeanGm[index], batchMeanTensor, dataCopyParams);
        DataCopyPad(batchRstdGm[index], batchRstdTensor, dataCopyParams);

        batchMeanQueue.FreeTensor(batchMeanTensor);
        batchRstdQueue.FreeTensor(batchRstdTensor);
    }

    /*
      Welford Finalize对齐场景计算公式如下:
      finalize_mean = sum_fun(mean) / parallel_N
      finalize_delta = mean - finalize_mean
      finalize_delta_square = finalize_delta * finalize_delta
      M2_fixed = M2 + float(count) * finalize_delta_square
      finalize_std = sum_fun(M2_fixed) / float(parallel_N * count)
    */
    __aicore__ inline void VFWelfordParallelFinalizeAlign(
        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
        __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount,
        uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
        float reduceScale0, float reduceScale1, float scale0, float scale1, float cnt, float eps)
    {
        uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
        uint16_t dichotomyAddReminderLoopCount = ops::CeilDiv(dichotomyAddReminder, static_cast<uint32_t>(VL_FP32));
        uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
        uint16_t innerLoopCountOrigin = dichotomyAddPowerLoopCount / VL_FP32;
        asc_vf_call<WelfordParallelFinalizeAlignVF>(
            meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, dichotomyAddReminder,
            dichotomyAddReminderLoopCount, dichotomyAddPowerLoopCount, innerLoopCountOrigin, dichotomyAddPower,
            dichotomyAddK, dichotomyAddLastNum, offset, reduceScale0, reduceScale1, scale0, scale1, cnt, eps);
    }
    /*
      // Welford Finalize非对齐场景计算公式如下:
      counts = np.ones(len(mean), dtype=np.float32)*count
      for i in range(tail_size):
          counts[i] += 1
      finalize_mean = np.sum(mean*counts) / np.sum(counts)
      finalize_delta = mean - finalize_mean
      finalize_delta_square = finalize_delta * finalize_delta
      M2_fixed = M2 + counts * finalize_delta_square
      finalize_std = np.sum(M2_fixed) / np.sum(counts)

      // Welford Finalize非对齐场景下，二分累加存在如下几种场景:
      首先,非对齐场景下存在两种尾块类型
      1.
      welford自身的整块和尾块，需要注意的是，welford自身的整块也可能非对齐，整块+尾块=并行度
      2. 二分累加的整块和尾块
      3.
      3.1 welford整块小于二分累加整块，这种场景下，可以进一步细分为两种场景
      3.1.1
      welford整块小于二分累加尾块向上对齐，那么welford整块处理逻辑就需要体现在二分累加整尾块折叠逻辑中
      3.1.2
      welford整块大于等于二分累加尾块向上对齐，那么welford整块处理逻辑就需要体现剩余整块回刷UB逻辑中
      3.2
      welford整块大于等于二分累加整块，那么welford整块处理逻辑就需要体现在二分累加整尾块折叠逻辑中
    */

    __aicore__ inline void VFWelfordParallelFinalizeNonAlign(
        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
        __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount,
        uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
        uint32_t tailSize, float reduceScale0, float reduceScale1, float cnt, float tailCnt, float eps)
    {
        // 非对齐Welford
        // finalize阶段由于自身存在整尾块，二分折叠存在整尾块，会出现多种不同的场景，每个场景都有独立的VF
        uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
        uint32_t dichotomyAddReminderRoundUp = ops::CeilDiv(dichotomyAddReminder, static_cast<uint32_t>(VL_FP32)) *
                                               VL_FP32;
        if (tailSize >= dichotomyAddPower) {
            // welford整块大于等于二分累加整块
            // cnt  是不带尾块的累加次数
            // tailCnt 是带尾块的累加次数， tailCnt >= cnt
            float coeff = tailCnt / cnt;
            float tailCountScale = tailCnt * reduceScale0;
            float countScale = cnt * reduceScale0;

            uint16_t dichotomyAddReminderRealLoopCount = ops::CeilDiv(dichotomyAddReminder,
                                                                      static_cast<uint32_t>(VL_FP32));
            uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
            uint16_t innerLoopCountOrigin = dichotomyAddPowerLoopCount / VL_FP32;

            uint32_t welfordDiff = tailSize - dichotomyAddPower;
            uint16_t welfordDiffLoopCount = welfordDiff / VL_FP32;
            uint32_t welfordDiffReminder = welfordDiff - welfordDiffLoopCount * VL_FP32;
            uint32_t welfordDiffReminderAlign = welfordDiffReminder == 0 ? 0 : VL_FP32;
            uint16_t welfordReminderLoopCount = welfordDiffReminderAlign / VL_FP32;

            uint32_t dichotomyAddReminderAfterSplit = dichotomyAddReminder -
                                                      (welfordDiffLoopCount + welfordReminderLoopCount) * VL_FP32;
            uint16_t dichotomyAddReminderLoopCount = ops::CeilDiv(dichotomyAddReminderAfterSplit,
                                                                  static_cast<uint32_t>(VL_FP32));
            asc_vf_call<WelfordFinalizeNonAlignS1VF>(
                meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, coeff, tailCountScale,
                countScale, dichotomyAddReminder, dichotomyAddReminderRealLoopCount, dichotomyAddReminderLoopCount,
                dichotomyAddPowerLoopCount, innerLoopCountOrigin, dichotomyAddPower, dichotomyAddK, dichotomyAddLastNum,
                offset, welfordDiffLoopCount, welfordDiffReminder, welfordDiffReminderAlign, welfordReminderLoopCount,
                reduceScale0, reduceScale1, cnt, tailCnt, eps);
            return;
        }
        if (tailSize <= dichotomyAddReminderRoundUp) {
            // welford整块小于二分累加整块，并且小于等于二分累加尾块向上对齐
            float coeff = tailCnt / cnt;
            float tailCountScale = tailCnt * reduceScale0;
            float countScale = cnt * reduceScale0;

            uint16_t welfordDiffLoopCount = tailSize / VL_FP32;
            uint32_t welfordDiffReminder = tailSize - welfordDiffLoopCount * VL_FP32;
            uint32_t welfordDiffReminderAlign = welfordDiffReminder == 0 ? 0 : VL_FP32;
            uint16_t welfordReminderLoopCount = welfordDiffReminderAlign / VL_FP32;

            uint16_t dichotomyAddReminderRealLoopCount = ops::CeilDiv(dichotomyAddReminder,
                                                                      static_cast<uint32_t>(VL_FP32));
            uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
            uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
            uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;

            uint32_t dichotomyAddReminderAfterSplit = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32 -
                                                      welfordDiffReminderAlign;
            uint16_t dichotomyAddReminderLoopCount = ops::CeilDiv(dichotomyAddReminderAfterSplit,
                                                                  static_cast<uint32_t>(VL_FP32));
            asc_vf_call<WelfordFinalizeNonAlignS2VF>(
                meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, coeff, tailCountScale,
                countScale, dichotomyAddReminder, dichotomyAddReminderRealLoopCount, dichotomyAddReminderLoopCount,
                dichotomyAddPowerLoopCount, innerLoopCountOrigin, dichotomyAddPower, dichotomyAddK, dichotomyAddLastNum,
                offset, welfordDiffLoopCount, welfordDiffReminder, welfordDiffReminderAlign, welfordReminderLoopCount,
                reduceScale0, reduceScale1, cnt, tailCnt, eps);
            return;
        }
        // 场景3：welford整块小于二分累加整块，并且大于二分累加尾块向上对齐
        float coeff = tailCnt / cnt;
        float tailCountScale = tailCnt * reduceScale0;
        float countScale = cnt * reduceScale0;

        // 二分累加
        uint16_t dichotomyAddReminderLoopCount = ops::CeilDiv(dichotomyAddReminder, static_cast<uint32_t>(VL_FP32));
        uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
        uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
        uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;
        uint32_t dichotomyAddReminderRoundUpS3 = dichotomyAddReminderLoopCount * VL_FP32;

        uint32_t welfordDiff = tailSize - dichotomyAddReminderRoundUpS3;
        uint16_t welfordDiffLoopCount = welfordDiff / VL_FP32;
        uint32_t welfordDiffReminder = welfordDiff - welfordDiffLoopCount * VL_FP32;
        uint32_t welfordDiffReminderAlign = welfordDiffReminder == 0 ? 0 : VL_FP32;
        uint16_t welfordReminderLoopCount = welfordDiffReminderAlign / VL_FP32;
        uint16_t dichotomyAddPowerRemainLoopCount = dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount -
                                                    welfordDiffLoopCount - welfordReminderLoopCount;
        uint32_t dichotomyAddPowerOffset = dichotomyAddReminderRoundUpS3 + welfordDiffLoopCount * VL_FP32 +
                                           welfordDiffReminderAlign;

        asc_vf_call<WelfordFinalizeNonAlignS3VF>(
            meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, coeff, tailCountScale,
            countScale, dichotomyAddReminder, dichotomyAddReminderLoopCount, dichotomyAddPowerLoopCount,
            innerLoopCountOrigin, dichotomyAddPower, dichotomyAddK, dichotomyAddLastNum, offset,
            dichotomyAddReminderRoundUpS3, welfordDiffLoopCount, welfordDiffReminder, welfordDiffReminderAlign,
            welfordReminderLoopCount, dichotomyAddPowerRemainLoopCount, dichotomyAddPowerOffset, reduceScale0,
            reduceScale1, cnt, tailCnt, eps);
    }

    __aicore__ inline void ProcessNormalize(int32_t index_a, int32_t aParallelIndex, int32_t aParallelLength)
    {
        LocalTensor<T2> betaTensor = betaQueue.DeQue<T2>();
        LocalTensor<T2> gammaTensor = gammaQueue.DeQue<T2>();
        LocalTensor<float> batchMeanTensor = batchMeanQueue.DeQue<float>();
        LocalTensor<float> batchRstdTensor = batchRstdQueue.DeQue<float>();
        __ubuf__ T2* gammaLocal = (__ubuf__ T2*)gammaTensor.GetPhyAddr();
        __ubuf__ T2* betaLocal = (__ubuf__ T2*)betaTensor.GetPhyAddr();
        __ubuf__ float* meanLocal = (__ubuf__ float*)batchMeanTensor.GetPhyAddr();
        __ubuf__ float* rstdLocal = (__ubuf__ float*)batchRstdTensor.GetPhyAddr();

        int64_t actualProcessSize = 0;
        int64_t r0FactorTail = r0 % r0Factor;
        int64_t r1FactorTail = r1 % r1Factor;
        bool r0HasTail = r0FactorTail != 0;
        bool r1HasTail = r1FactorTail != 0;
        for (int64_t i = 0; i < aParallelLength; i++) {
            for (uint64_t j = 0; j < loopR1outer; j++) {
                int64_t nBurst = r1Factor;
                if (r1HasTail && j == loopR1outer - 1) {
                    nBurst = r1FactorTail;
                }
                for (uint64_t k = 0; k < loopR0outer; k++) {
                    int64_t index = j * r1Factor * a0 * r0 + (aParallelIndex * aGatherLimit + i) * r0 + k * r0Factor;
                    // after ub spit, there may comes tail block at the end cycle.
                    int64_t burstLen = r0Factor;
                    if (r0HasTail && k == loopR0outer - 1) {
                        burstLen = r0FactorTail;
                    }

                    actualProcessSize = nBurst * burstLen;
                    CopyInX(index, nBurst, burstLen);
                    LocalTensor<T1> xInUb = xQueue.DeQue<T1>();
                    LocalTensor<T1> yOutUb = yQueue.AllocTensor<T1>();

                    __ubuf__ T1* xLocal = (__ubuf__ T1*)xInUb.GetPhyAddr();
                    __ubuf__ T1* yOutLocal = (__ubuf__ T1*)yOutUb.GetPhyAddr();

                    int32_t loopCount = ops::CeilDiv(actualProcessSize, static_cast<int64_t>(VL_FP32));
                    int32_t reduceCount = actualProcessSize;
                    asc_vf_call<WelfordNormalizeVF<T1, T2>>(xLocal, gammaLocal, betaLocal, meanLocal, rstdLocal,
                                                            yOutLocal, i, loopCount, reduceCount);
                    yQueue.EnQue(yOutUb);
                    CopyY2Gm(index, nBurst, burstLen);
                    xQueue.FreeTensor(xInUb);
                }
            }
        }

        CopyBatchMeanAndRstd2GM(index_a, aParallelLength, batchMeanTensor, batchRstdTensor);
        betaQueue.FreeTensor(betaTensor);
        gammaQueue.FreeTensor(gammaTensor);
    }

    /* global memory address */
    GlobalTensor<T1> xGm;
    GlobalTensor<T2> betaGm;
    GlobalTensor<T2> gammaGm;
    GlobalTensor<T2> meanGm;
    GlobalTensor<T2> varGm;

    GlobalTensor<T1> yGm;
    GlobalTensor<float> batchMeanGm;
    GlobalTensor<float> batchRstdGm;
    GlobalTensor<T2> outMeanGm;
    GlobalTensor<T2> outVarGm;

    int64_t realCoreNum;
    int64_t numPerCore;
    int64_t numLastCore;
    int64_t elemNum; // all reduce num in one A for cycle.

    int64_t a0;
    int64_t r0;
    int64_t r1;
    float eps;
    float momentum;
    float oneSubMomentum;
    float momentumForVar;

    int64_t aBlockFactor;
    int64_t aGatherLimit;
    int64_t processNumPerCore; // A loop size after block spilt.
    int64_t loopR1outer;       // outside R loop size
    int64_t loopR0outer;       // inside R loop size
    int64_t r1Factor;          // outside R loop size
    int64_t r0Factor;          // inside R loop size
    int64_t ubSize;
    uint32_t binaryAddK;
    uint32_t binaryAddLastNum;
    uint32_t binaryAddQuotient;
    int64_t cutR1OrR0;

    int64_t parallelN;       // welford每个分组的元素

    bool isLastCore = false; // judge if process last core currently.
    int32_t blockIdx = 0;

    float reduceScale0 = 0;
    float reduceScale1 = 0;
    float scale0 = 0;
    float scale1 = 0;

    bool useRunningMeanVar = true;

    /* ascendc variable */
    TPipe* pipe;
    TQue<QuePosition::VECIN, 1> xQueue;
    TQue<QuePosition::VECIN, 1> betaQueue;
    TQue<QuePosition::VECIN, 1> gammaQueue;
    TQue<QuePosition::VECIN, 1> meanQueue;
    TQue<QuePosition::VECIN, 1> varQueue;

    TQue<QuePosition::VECOUT, 1> yQueue;
    TQue<QuePosition::VECOUT, 1> batchMeanQueue;
    TQue<QuePosition::VECOUT, 1> batchRstdQueue;
    TQue<QuePosition::VECOUT, 1> outMeanQueue;
    TQue<QuePosition::VECOUT, 1> outVarQueue;

    TBuf<TPosition::VECCALC> tMeanBuff;
    TBuf<TPosition::VECCALC> tVarBuff;
    TBuf<TPosition::VECCALC> batchVarBuff;
    TBuf<TPosition::VECCALC> dichotomyAddBuf;

private:
    static __simd_vf__ inline void WelfordFinalizeNonAlignS1VF(
        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
        __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, float coeff, float tailCountScale,
        float countScale, uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderRealLoopCount,
        uint16_t dichotomyAddReminderLoopCount, uint16_t dichotomyAddPowerLoopCount, uint16_t innerLoopCountOrigin,
        uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
        uint16_t welfordDiffLoopCount, uint32_t welfordDiffReminder, uint32_t welfordDiffReminderAlign,
        uint16_t welfordReminderLoopCount, float reduceScale0, float reduceScale1, float cnt, float tailCnt, float eps)
    {
        RegTensor<float> dichotomyAddMeanL;
        RegTensor<float> dichotomyAddMeanR;
        RegTensor<float> dichotomyAddVarL;
        RegTensor<float> dichotomyAddVarR;
        RegTensor<float> sumMean;
        RegTensor<float> mean;
        RegTensor<float> sumVar;
        RegTensor<float> var;
        RegTensor<float> deltaL;
        RegTensor<float> deltaR;
        RegTensor<float> one;
        RegTensor<float> rstd;
        RegTensor<float> tmp;

        MaskReg pregLoop;
        MaskReg pregLoop1;
        MaskReg pregMain = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        MaskReg pregMerge = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
        uint32_t sreg0;

        // 整块使用tailCountScale,尾块使用tailCountScale
        for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
            AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff8);
            AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff9);
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, tailCountScale, pregMain);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff10, pregMerge);
        }

        // 处理welford第一次非对齐点,
        // 整块使用tailCountScale,尾块部分使用tailCountScale, 部分使用countScale
        sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
        uint32_t sreg1 = welfordDiffReminder;
        for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            pregLoop1 = AscendC::Reg::UpdateMask<float>(sreg1);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
            LoadAlign(dichotomyAddMeanR,
                      tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
            Muls(tmp, dichotomyAddMeanR, coeff, pregLoop1);
            Copy<float, MaskMergeMode::MERGING>(dichotomyAddMeanR, tmp, pregLoop1);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff11 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount, mean,
                                                                 arOff11, pregMerge);
        }

        // 整块使用tailCountScale,尾块使用countScale
        for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                              welfordDiffReminderAlign));
            LoadAlign(dichotomyAddMeanR,
                      tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                           welfordDiffReminderAlign + dichotomyAddPower));
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(i + welfordDiffLoopCount + welfordReminderLoopCount), mean,
                pregMerge);
        }
        // PART2: 整块剩余部分vcadd回刷UB,使用tailCountScale
        for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
             i++) {
            LoadAlign(dichotomyAddMeanL,
                      tmpMeanLocal + static_cast<uint32_t>((i + dichotomyAddReminderRealLoopCount) * VL_FP32));
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderRealLoopCount + i), mean, pregMerge);
        }
        DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        Muls(mean, mean, reduceScale1, pregMerge);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

        // 计算rstd
        Duplicate(one, float(1.0), pregMain);
        Duplicate<float, AscendC::Reg::HighLowPart::LOWEST, MaskMergeMode::ZEROING>(mean, mean, pregMain);
        for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
            AscendC::Reg::AddrReg arOff12 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff12);
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, tailCnt, pregMain);
            AscendC::Reg::AddrReg arOff13 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff13);
            Sub(deltaR, dichotomyAddMeanR, mean, pregMain);
            Mul(deltaR, deltaR, deltaR, pregMain);
            Muls(deltaR, deltaR, tailCnt, pregMain);

            AscendC::Reg::AddrReg arOff14 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff14);
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            AscendC::Reg::AddrReg arOff15 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff15);
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMain);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregMain);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff16 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff16, pregMerge);
        }
        sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
        sreg1 = welfordDiffReminder;
        for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            pregLoop1 = AscendC::Reg::UpdateMask<float>(sreg1);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, tailCnt, pregMain);
            LoadAlign(dichotomyAddMeanR,
                      tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
            Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
            Mul(deltaR, deltaR, deltaR, pregLoop);
            Muls(deltaR, deltaR, cnt, pregLoop);
            Muls(tmp, deltaR, coeff, pregLoop1);
            Copy<float, MaskMergeMode::MERGING>(deltaR, tmp, pregLoop1);

            LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            LoadAlign(dichotomyAddVarR,
                      tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff17 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount, var, arOff17,
                                                                 pregMerge);
        }

        for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                              welfordDiffReminderAlign));
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, tailCnt, pregMain);
            LoadAlign(dichotomyAddMeanR,
                      tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                           welfordDiffReminderAlign + dichotomyAddPower));
            Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
            Mul(deltaR, deltaR, deltaR, pregLoop);
            Muls(deltaR, deltaR, cnt, pregLoop);

            LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                            welfordDiffReminderAlign));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            LoadAlign(dichotomyAddVarR,
                      tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                          welfordDiffReminderAlign + dichotomyAddPower));
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);
            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(i + welfordDiffLoopCount + welfordReminderLoopCount), var,
                pregMerge);
        }
        for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
             i++) {
            LoadAlign(dichotomyAddMeanL,
                      tmpMeanLocal + static_cast<uint32_t>((i + dichotomyAddReminderRealLoopCount) * VL_FP32));
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, tailCnt, pregMain);
            LoadAlign(dichotomyAddVarL,
                      tmpVarLocal + static_cast<uint32_t>((i + dichotomyAddReminderRealLoopCount) * VL_FP32));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderRealLoopCount + i), var, pregMerge);
        }
        DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        Muls(var, var, reduceScale1, pregMerge);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varLocal + offset, var, pregMerge);
        NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
    }

    static __simd_vf__ inline void WelfordFinalizeNonAlignS2VF(
        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
        __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, float coeff, float tailCountScale,
        float countScale, uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderRealLoopCount,
        uint16_t dichotomyAddReminderLoopCount, uint16_t dichotomyAddPowerLoopCount, uint16_t innerLoopCountOrigin,
        uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
        uint16_t welfordDiffLoopCount, uint32_t welfordDiffReminder, uint32_t welfordDiffReminderAlign,
        uint16_t welfordReminderLoopCount, float reduceScale0, float reduceScale1, float cnt, float tailCnt, float eps)
    {
        RegTensor<float> dichotomyAddMeanL;
        RegTensor<float> dichotomyAddMeanR;
        RegTensor<float> dichotomyAddVarL;
        RegTensor<float> dichotomyAddVarR;
        RegTensor<float> sumMean;
        RegTensor<float> mean;
        RegTensor<float> sumVar;
        RegTensor<float> var;
        RegTensor<float> deltaL;
        RegTensor<float> deltaR;
        RegTensor<float> one;
        RegTensor<float> rstd;
        RegTensor<float> tmp;

        MaskReg pregLoop;
        MaskReg pregLoop1;
        MaskReg pregMain = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        MaskReg pregMerge = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
        uint32_t sreg0;
        uint32_t sreg1;

        // 整块使用tailCountScale,尾块使用countScale
        for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
            AscendC::Reg::AddrReg arOff18 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff18);
            AscendC::Reg::AddrReg arOff19 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff19);
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregMain);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff20 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff20, pregMerge);
        }

        // 处理welford第一次非对齐点, 尾块使用countScale,整块部分使用tailCountScale,
        // 部分使用countScale
        sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
        sreg1 = welfordDiffReminder;
        for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            pregLoop1 = AscendC::Reg::UpdateMask<float>(sreg1);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
            LoadAlign(dichotomyAddMeanR,
                      tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
            Muls(tmp, dichotomyAddMeanL, coeff, pregLoop1);
            Copy<float, MaskMergeMode::MERGING>(dichotomyAddMeanL, tmp, pregLoop1);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff21 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount, mean,
                                                                 arOff21, pregMerge);
        }

        // 整块使用countScale,尾块使用countScale
        for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                              welfordDiffReminderAlign));
            LoadAlign(dichotomyAddMeanR,
                      tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                           welfordDiffReminderAlign + dichotomyAddPower));
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(i + welfordDiffLoopCount + welfordReminderLoopCount), mean,
                pregMerge);
        }
        // PART2: 整块剩余部分vcadd回刷UB,使用countScale
        for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
             i++) {
            LoadAlign(dichotomyAddMeanL,
                      tmpMeanLocal + static_cast<uint32_t>((i + dichotomyAddReminderRealLoopCount) * VL_FP32));
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderRealLoopCount + i), mean, pregMerge);
        }
        DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        Muls(mean, mean, reduceScale1, pregMerge);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

        // 计算rstd
        Duplicate(one, float(1.0), pregMain);
        Duplicate<float, AscendC::Reg::HighLowPart::LOWEST, MaskMergeMode::ZEROING>(mean, mean, pregMain);
        for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
            AscendC::Reg::AddrReg arOff22 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff22);
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, tailCnt, pregMain);
            AscendC::Reg::AddrReg arOff23 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff23);
            Sub(deltaR, dichotomyAddMeanR, mean, pregMain);
            Mul(deltaR, deltaR, deltaR, pregMain);
            Muls(deltaR, deltaR, cnt, pregMain);

            AscendC::Reg::AddrReg arOff24 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff24);
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            AscendC::Reg::AddrReg arOff25 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff25);
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMain);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregMain);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff26 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff26, pregMerge);
        }
        sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
        sreg1 = welfordDiffReminder;
        for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            pregLoop1 = AscendC::Reg::UpdateMask<float>(sreg1);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, cnt, pregMain);
            LoadAlign(dichotomyAddMeanR,
                      tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
            Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
            Mul(deltaR, deltaR, deltaR, pregLoop);
            Muls(deltaR, deltaR, cnt, pregLoop);
            Muls(tmp, deltaL, coeff, pregLoop1);
            Copy<float, MaskMergeMode::MERGING>(deltaL, tmp, pregLoop1);

            LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            LoadAlign(dichotomyAddVarR,
                      tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff27 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount, var, arOff27,
                                                                 pregMerge);
        }

        for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                              welfordDiffReminderAlign));
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, cnt, pregMain);
            LoadAlign(dichotomyAddMeanR,
                      tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                           welfordDiffReminderAlign + dichotomyAddPower));
            Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
            Mul(deltaR, deltaR, deltaR, pregLoop);
            Muls(deltaR, deltaR, cnt, pregLoop);

            LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                            welfordDiffReminderAlign));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            LoadAlign(dichotomyAddVarR,
                      tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                          welfordDiffReminderAlign + dichotomyAddPower));
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);
            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(i + welfordDiffLoopCount + welfordReminderLoopCount), var,
                pregMerge);
        }

        for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
             i++) {
            LoadAlign(dichotomyAddMeanL,
                      tmpMeanLocal + static_cast<uint32_t>((i + dichotomyAddReminderRealLoopCount) * VL_FP32));
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, cnt, pregMain);
            LoadAlign(dichotomyAddVarL,
                      tmpVarLocal + static_cast<uint32_t>((i + dichotomyAddReminderRealLoopCount) * VL_FP32));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderRealLoopCount + i), var, pregMerge);
        }
        DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        Muls(var, var, reduceScale1, pregMerge);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varLocal + offset, var, pregMerge);
        NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
    }

    static __simd_vf__ inline void WelfordFinalizeNonAlignS3VF(
        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
        __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, float coeff, float tailCountScale,
        float countScale, uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderLoopCount,
        uint16_t dichotomyAddPowerLoopCount, uint16_t innerLoopCountOrigin, uint32_t dichotomyAddPower,
        uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset, uint32_t dichotomyAddReminderRoundUp,
        uint16_t welfordDiffLoopCount, uint32_t welfordDiffReminder, uint32_t welfordDiffReminderAlign,
        uint16_t welfordReminderLoopCount, uint16_t dichotomyAddPowerRemainLoopCount, uint32_t dichotomyAddPowerOffset,
        float reduceScale0, float reduceScale1, float cnt, float tailCnt, float eps)
    {
        RegTensor<float> dichotomyAddMeanL;
        RegTensor<float> dichotomyAddMeanR;
        RegTensor<float> dichotomyAddVarL;
        RegTensor<float> dichotomyAddVarR;
        RegTensor<float> sumMean;
        RegTensor<float> mean;
        RegTensor<float> sumVar;
        RegTensor<float> var;
        RegTensor<float> deltaL;
        RegTensor<float> deltaR;
        RegTensor<float> one;
        RegTensor<float> rstd;
        RegTensor<float> tmp;

        MaskReg pregLoop;
        MaskReg pregMain = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        MaskReg pregMerge = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
        uint32_t sreg0 = dichotomyAddReminder;
        // 整块使用tailCountScale, 尾块使用CountScale
        for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg arOff28 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff28);
            AscendC::Reg::AddrReg arOff29 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff29);
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff30 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff30, pregMerge);
        }

        // 剩余整块需要拆分成多部分
        // 整块剩余部分回刷UB，整块使用tailCountScale
        for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
            AscendC::Reg::AddrReg arOff31 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddReminderRoundUp, arOff31);

            Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), mean, pregMerge);
        }

        sreg0 = welfordDiffReminder;
        for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                              dichotomyAddReminderRoundUp));
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
            Muls(tmp, dichotomyAddMeanL, coeff, pregLoop);
            Copy<float, MaskMergeMode::MERGING>(dichotomyAddMeanL, tmp, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount + i),
                mean, pregMerge);
        }

        for (uint16_t i = 0; i < dichotomyAddPowerRemainLoopCount; i++) {
            AscendC::Reg::AddrReg arOff32 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddPowerOffset, arOff32);
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount +
                                                          welfordReminderLoopCount + i),
                mean, pregMerge);
        }

        DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        Muls(mean, mean, reduceScale1, pregMerge);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

        // 计算rstd
        Duplicate(one, float(1.0), pregMain);
        Duplicate<float, AscendC::Reg::HighLowPart::LOWEST, MaskMergeMode::ZEROING>(mean, mean, pregMain);
        // 整块使用tailCountScale, 尾块使用CountScale
        sreg0 = dichotomyAddReminder;
        for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg arOff33 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff33);
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, tailCnt, pregMain);
            AscendC::Reg::AddrReg arOff34 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff34);
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);

            AscendC::Reg::AddrReg arOff35 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff35);
            Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
            Mul(deltaR, deltaR, deltaR, pregLoop);
            Muls(deltaR, deltaR, cnt, pregLoop);
            AscendC::Reg::AddrReg arOff36 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff36);
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff37 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff37, pregMerge);
        }

        // 整块剩余部分回刷UB，整块使用tailCountScale
        for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
            AscendC::Reg::AddrReg arOff38 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddReminderRoundUp, arOff38);

            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, tailCnt, pregMain);
            AscendC::Reg::AddrReg arOff39 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarL, tmpVarLocal + dichotomyAddReminderRoundUp, arOff39);
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), var, pregMerge);
        }

        sreg0 = welfordDiffReminder;
        for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                              dichotomyAddReminderRoundUp));
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, cnt, pregMain);
            Muls(tmp, deltaL, coeff, pregLoop);
            Copy<float, MaskMergeMode::MERGING>(deltaL, tmp, pregLoop);
            LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                            dichotomyAddReminderRoundUp));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount + i),
                var, pregMerge);
        }

        for (uint16_t i = 0; i < dichotomyAddPowerRemainLoopCount; i++) {
            AscendC::Reg::AddrReg arOff40 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddPowerOffset, arOff40);
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, cnt, pregMain);
            AscendC::Reg::AddrReg arOff41 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarL, tmpVarLocal + dichotomyAddPowerOffset, arOff41);
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount +
                                                          welfordReminderLoopCount + i),
                var, pregMerge);
        }

        DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        Muls(var, var, reduceScale1, pregMerge);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varLocal + offset, var, pregMerge);
        NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
    }

    static __simd_vf__ inline void WelfordParallelFinalizeAlignVF(
        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
        __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, uint32_t dichotomyAddReminder,
        uint16_t dichotomyAddReminderLoopCount, uint16_t dichotomyAddPowerLoopCount, uint16_t innerLoopCountOrigin,
        uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
        float reduceScale0, float reduceScale1, float scale0, float scale1, float cnt, float eps)
    {
        RegTensor<float> dichotomyAddMeanL;
        RegTensor<float> dichotomyAddMeanR;
        RegTensor<float> dichotomyAddVarL;
        RegTensor<float> dichotomyAddVarR;
        RegTensor<float> sumMean;
        RegTensor<float> mean;
        RegTensor<float> sumVar;
        RegTensor<float> var;
        RegTensor<float> deltaL;
        RegTensor<float> deltaR;
        RegTensor<float> one;
        RegTensor<float> rstd;
        MaskReg pregLoop;
        MaskReg pregMain = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        MaskReg pregMerge = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
        uint32_t sreg0 = dichotomyAddReminder;
        // 计算mean
        // PART1: 整尾块合并
        for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg arOff42 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff42);
            AscendC::Reg::AddrReg arOff43 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff43);
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale0, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, scale0, pregLoop);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff44 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff44, pregMerge);
        }

        // PART2: 整块剩余部分vcadd回刷UB
        for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount);
             i++) {
            LoadAlign(dichotomyAddMeanL,
                      tmpMeanLocal + static_cast<uint32_t>((i + dichotomyAddReminderLoopCount) * VL_FP32));
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale0, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), mean, pregMerge);
        }

        DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        Muls(mean, mean, scale1, pregMerge);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

        Duplicate(one, float(1.0), pregMain);
        Duplicate<float, AscendC::Reg::HighLowPart::LOWEST, MaskMergeMode::ZEROING>(mean, mean, pregMain);
        sreg0 = dichotomyAddReminder;
        // PART1: 整尾块合并
        for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg arOff45 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff45);
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, cnt, pregMain);
            AscendC::Reg::AddrReg arOff46 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff46);
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);

            AscendC::Reg::AddrReg arOff47 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff47);
            Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
            Mul(deltaR, deltaR, deltaR, pregLoop);
            Muls(deltaR, deltaR, cnt, pregLoop);
            AscendC::Reg::AddrReg arOff48 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff48);
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff49 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff49, pregMerge);
        }

        // PART2: 整块剩余部分vcadd回刷UB
        for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount);
             i++) {
            LoadAlign(dichotomyAddMeanL,
                      tmpMeanLocal + static_cast<uint32_t>((i + dichotomyAddReminderLoopCount) * VL_FP32));
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, cnt, pregMain);
            LoadAlign(dichotomyAddVarL,
                      tmpVarLocal + static_cast<uint32_t>((i + dichotomyAddReminderLoopCount) * VL_FP32));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), var, pregMerge);
        }

        DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        Muls(var, var, reduceScale1, pregMerge);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varLocal + offset, var, pregMerge);
        NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
    }
};
} // namespace BatchNormOps

#endif // NORM_BATCH_NORM_WELFORD_H
