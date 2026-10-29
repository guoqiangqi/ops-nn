/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/* !
 * \file batch_norm_v3_welford.h
 * \brief
 */
#ifndef BATCH_NORM_V3_WELFORD_REGBASE_H
#define BATCH_NORM_V3_WELFORD_REGBASE_H

#include "../../norm_common/reduce_common_regbase.h"
#include "batch_norm_v3_regbase_common.h"
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace BatchNormV3Ops {
using namespace AscendC;

using AscendC::Reg::Cast;
using AscendC::Reg::Duplicate;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskMergeMode;
using AscendC::Reg::MaskReg;
using AscendC::Reg::Move;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;

/**
 * @brief VF body of BatchNormV3Welford::CalculateRunningMeanAndVar.
 *        momentum / oneSubMomentum / momentumForVar are the member values
 * passed in by the entry wrapper.
 */

/**
 * @brief VF body of BatchNormV3Welford::VFWelfordParallelFinalizeAlign.
 *        The reminder/power loop counts are precomputed by the wrapper.
 */

/**
 * @brief VF body of
 * BatchNormV3Welford::VFWelfordParallelFinalizeNonAlignSituation1
 *        (welford整块大于等于二分累加整块). All split offsets / loop counts /
 * scales are precomputed by the wrapper.
 */

/**
 * @brief VF body of
 * BatchNormV3Welford::VFWelfordParallelFinalizeNonAlignSituation2
 *        (welford整块小于二分累加整块，并且小于等于二分累加尾块向上对齐).
 */

/**
 * @brief VF body of
 * BatchNormV3Welford::VFWelfordParallelFinalizeNonAlignSituation3
 *        (场景3：welford整块小于二分累加整块，并且大于二分累加尾块向上对齐).
 */

/**
 * @brief VF body of BatchNormV3Welford::VFNormalize.
 */
template <typename T, typename T_BETA>
__simd_vf__ inline void WelfordVFNormalizeBody(__ubuf__ T* xLocal, __ubuf__ T_BETA* gammaLocal,
                                               __ubuf__ T_BETA* betaLocal, __ubuf__ float* meanLocal,
                                               __ubuf__ float* rstdLocal, __ubuf__ T* yLocal, int64_t i,
                                               uint16_t loopCount, int32_t reduceCount)
{
    constexpr uint32_t VL_FP32 = VECTOR_REG_WIDTH / sizeof(float);

    RegTensor<float> x;
    RegTensor<float> gamma;
    RegTensor<float> beta;
    RegTensor<float> mean;
    RegTensor<float> rstd;
    RegTensor<float> y;

    MaskReg pregLoop;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd, rstdLocal + i);
    LoadAlign<float, LoadDist::DIST_BRC_B32>(mean, meanLocal + i);
    MaskReg pregMain = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    LoadTwoTensorForDtypeTBrc(gammaLocal, betaLocal, gamma, beta, pregMain, pregMain, i, i);
    uint32_t sreg0 = reduceCount;
    for (uint16_t j = 0; j < loopCount; j++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        // norm
        LoadOneTensorForDtypeT(xLocal, x, pregLoop, static_cast<uint32_t>(j * VL_FP32));
        Sub(x, x, mean, pregLoop);
        Mul(x, x, rstd, pregLoop);
        Mul(x, x, gamma, pregLoop);
        Add(y, x, beta, pregLoop);

        if constexpr (IsSameType<T, half>::value) {
            RegTensor<half> yFp16;
            Cast<half, float, NormCommon::castTraitB322B16>(yFp16, y, pregLoop);
            AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<half>(j, VL_FP32);
            StoreAlign<half, StoreDist::DIST_PACK_B32>(((__ubuf__ half*)yLocal), yFp16, arOff0, pregLoop);

        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            RegTensor<bfloat16_t> xBf16;
            Cast<bfloat16_t, float, NormCommon::castTraitB322B16>(xBf16, y, pregLoop);
            AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<bfloat16_t>(j, VL_FP32);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(((__ubuf__ bfloat16_t*)yLocal), xBf16, arOff1, pregLoop);

        } else {
            AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(j, VL_FP32);
            StoreAlign(((__ubuf__ float*)yLocal), y, arOff2, pregLoop);
        }
    }
}

} // namespace BatchNormV3Ops

namespace BatchNormV3Ops {
using namespace AscendC;

template <typename T_RUNNING_MEAN>
__simd_vf__ inline void WelfordCalculateRunningMeanAndVarBody(
    __ubuf__ float* batchMeanLocal, __ubuf__ float* batchVarLocal, __ubuf__ T_RUNNING_MEAN* meanLocal,
    __ubuf__ T_RUNNING_MEAN* varLocal, __ubuf__ T_RUNNING_MEAN* outMeanLocal, __ubuf__ T_RUNNING_MEAN* outVarLocal,
    uint16_t loopCount, uint32_t calLen, float momentum, float oneSubMomentum, float momentumForVar)
{
    constexpr uint32_t VL_FP32 = VECTOR_REG_WIDTH / sizeof(float);

    RegTensor<float> batchMean;
    RegTensor<float> batchVar;
    RegTensor<float> mean;
    RegTensor<float> var;
    uint32_t sreg0 = calLen;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        if constexpr (!IsSameType<T_RUNNING_MEAN, float>::value) {
            // 需要把T_RUNNING_MEAN的输入cast到float
            AscendC::Reg::RegTensor<T_RUNNING_MEAN> meanTmp;
            AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<T_RUNNING_MEAN>(i, VL_FP32);
            AscendC::Reg::LoadAlign<T_RUNNING_MEAN, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(meanTmp, meanLocal,
                                                                                             arOff3);

            AscendC::Reg::Cast<float, T_RUNNING_MEAN, NormCommon::castTraitB162B32>(mean, meanTmp, pregLoop);
        } else {
            AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            AscendC::Reg::LoadAlign(mean, (__ubuf__ float*)meanLocal, arOff4);
        }
        AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(batchMean, batchMeanLocal, arOff5);
        Muls(batchMean, batchMean, momentum, pregLoop);
        Muls(mean, mean, oneSubMomentum, pregLoop);
        Add(mean, mean, batchMean, pregLoop);
        if constexpr (!IsSameType<T_RUNNING_MEAN, float>::value) {
            // 需要把float的结果cast回T_RUNNING_MEAN
            AscendC::Reg::RegTensor<T_RUNNING_MEAN> outMeanTmp;
            AscendC::Reg::Cast<T_RUNNING_MEAN, float, NormCommon::castTraitB322B16>(outMeanTmp, mean, pregLoop);
            AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<T_RUNNING_MEAN>(i, VL_FP32);
            AscendC::Reg::StoreAlign<T_RUNNING_MEAN, AscendC::Reg::StoreDist::DIST_PACK_B32>(outMeanLocal, outMeanTmp,
                                                                                             arOff6, pregLoop);

        } else {
            AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            AscendC::Reg::StoreAlign((__ubuf__ float*)outMeanLocal, mean, arOff7, pregLoop);
        }

        if constexpr (!IsSameType<T_RUNNING_MEAN, float>::value) {
            // 需要把T_RUNNING_MEAN的输入cast到float
            AscendC::Reg::RegTensor<T_RUNNING_MEAN> varTmp;
            AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<T_RUNNING_MEAN>(i, VL_FP32);
            AscendC::Reg::LoadAlign<T_RUNNING_MEAN, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(varTmp, varLocal, arOff8);

            AscendC::Reg::Cast<float, T_RUNNING_MEAN, NormCommon::castTraitB162B32>(var, varTmp, pregLoop);
        } else {
            AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            AscendC::Reg::LoadAlign(var, (__ubuf__ float*)varLocal, arOff9);
        }
        AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(batchVar, batchVarLocal, arOff10);
        Muls(batchVar, batchVar, momentumForVar, pregLoop);
        Muls(var, var, oneSubMomentum, pregLoop);
        Add(var, var, batchVar, pregLoop);
        if constexpr (!IsSameType<T_RUNNING_MEAN, float>::value) {
            // 需要把float的结果cast回T_RUNNING_MEAN
            AscendC::Reg::RegTensor<T_RUNNING_MEAN> outVarTmp;
            AscendC::Reg::Cast<T_RUNNING_MEAN, float, NormCommon::castTraitB322B16>(outVarTmp, var, pregLoop);
            AscendC::Reg::AddrReg arOff11 = AscendC::Reg::CreateAddrReg<T_RUNNING_MEAN>(i, VL_FP32);
            AscendC::Reg::StoreAlign<T_RUNNING_MEAN, AscendC::Reg::StoreDist::DIST_PACK_B32>(outVarLocal, outVarTmp,
                                                                                             arOff11, pregLoop);

        } else {
            AscendC::Reg::AddrReg arOff12 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            AscendC::Reg::StoreAlign((__ubuf__ float*)outVarLocal, var, arOff12, pregLoop);
        }
    }
}

template <typename T, typename T_BETA, typename T_RUNNING_MEAN>
class BatchNormV3Welford {
    static constexpr uint32_t BLOCK_SIZE = GetUbBlockSize();
    static constexpr uint16_t VECTOR_LENGTH = GetVRegSize();
    static constexpr uint32_t VL_FP32 = VECTOR_LENGTH / sizeof(float);
    static constexpr int32_t FLOAT_BYTE_SIZE = 4;
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int32_t FOUR_UNROLL = 4;
    static constexpr int32_t INDEX_0 = 0;
    static constexpr int32_t INDEX_1 = 1;
    static constexpr int32_t INDEX_2 = 2;
    static constexpr int32_t INDEX_3 = 3;
    static constexpr int32_t INDEX_4 = 4;
    static constexpr int32_t INDEX_8 = 8;
    static constexpr int32_t INDEX_16 = 16;

public:
    __aicore__ inline BatchNormV3Welford(){};
    __aicore__ inline uint32_t RoundUp32(uint32_t x, int32_t size)
    {
        if (size == 0) {
            return x;
        }

        int64_t blockElemNum = BLOCK_SIZE / size;
        return (x + blockElemNum - 1) / blockElemNum * blockElemNum;
    }

    __aicore__ inline BatchNormV3Welford(const BatchNormV3WelfordRegbaseTilingData* tilingData)
    {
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
    }

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR mean, GM_ADDR var, GM_ADDR y,
                                GM_ADDR mean_out, GM_ADDR var_out, GM_ADDR batch_mean, GM_ADDR batch_rstd)
    {
        auto blockIdx = GetBlockIdx();

        oneSubMomentum = (float)1.0 - momentum;
        momentumForVar = elemNum == 1 ? AscendC::NumericLimits<float>::QuietNaN() : momentum * elemNum / (elemNum - 1);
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
        xGm.SetGlobalBuffer((__gm__ T*)x + arGmOffset);
        betaGm.SetGlobalBuffer((__gm__ T_BETA*)beta + aGmOffset);
        gammaGm.SetGlobalBuffer((__gm__ T_BETA*)gamma + aGmOffset);
        meanGm.SetGlobalBuffer((__gm__ T_RUNNING_MEAN*)mean + aGmOffset);
        varGm.SetGlobalBuffer((__gm__ T_RUNNING_MEAN*)var + aGmOffset);

        yGm.SetGlobalBuffer((__gm__ T*)y + arGmOffset);
        batchMeanGm.SetGlobalBuffer((__gm__ float*)batch_mean + aGmOffset);
        batchRstdGm.SetGlobalBuffer((__gm__ float*)batch_rstd + aGmOffset);
        outMeanGm.SetGlobalBuffer((__gm__ T_RUNNING_MEAN*)mean_out + aGmOffset);
        outVarGm.SetGlobalBuffer((__gm__ T_RUNNING_MEAN*)var_out + aGmOffset);

        int64_t aGatherLimitBetaGamaAlign = RoundUp32(aGatherLimit, sizeof(T_BETA));
        pipe.InitBuffer(betaQueue, BUFFER_NUM, aGatherLimitBetaGamaAlign * sizeof(T_BETA));
        pipe.InitBuffer(gammaQueue, BUFFER_NUM, aGatherLimitBetaGamaAlign * sizeof(T_BETA));

        int64_t aGatherLimitAlign = RoundUp32(aGatherLimit, sizeof(float));
        pipe.InitBuffer(meanQueue, BUFFER_NUM, aGatherLimitAlign * sizeof(float));
        pipe.InitBuffer(varQueue, BUFFER_NUM, aGatherLimitAlign * sizeof(float));
        pipe.InitBuffer(batchMeanQueue, BUFFER_NUM, aGatherLimitAlign * sizeof(float));
        pipe.InitBuffer(batchRstdQueue, BUFFER_NUM, aGatherLimitAlign * sizeof(float));
        pipe.InitBuffer(outMeanQueue, BUFFER_NUM, aGatherLimitAlign * sizeof(float));
        pipe.InitBuffer(outVarQueue, BUFFER_NUM, aGatherLimitAlign * sizeof(float));

        pipe.InitBuffer(xQueue, BUFFER_NUM, ubSize * sizeof(T));
        pipe.InitBuffer(yQueue, BUFFER_NUM, ubSize * sizeof(T));
        pipe.InitBuffer(tMeanBuff, ubSize * sizeof(float));
        pipe.InitBuffer(tVarBuff, ubSize * sizeof(float));
        pipe.InitBuffer(batchVarBuff, aGatherLimitAlign * sizeof(float));
        int64_t vcaddNum = RoundUp32(binaryAddQuotient / VL_FP32, sizeof(float));
        pipe.InitBuffer(dichotomyAddBuf, vcaddNum * sizeof(float));
    }

    __aicore__ inline uint32_t FindCofFactor(uint32_t n)
    {
        // 找到比n大的最邻近的二次幂数, n = 15，结果为16
        if ((n & (n - 1)) != 0) {
            uint32_t temp = n - 1;
            temp |= temp >> 1;
            temp |= temp >> INDEX_2;
            temp |= temp >> INDEX_4;
            temp |= temp >> INDEX_8;
            temp |= temp >> INDEX_16;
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

        int32_t aCycle = CeilDiv(processNumPerCore, aGatherLimit);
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

        LocalTensor<T_RUNNING_MEAN> meanTensor = meanQueue.DeQue<T_RUNNING_MEAN>();
        LocalTensor<T_RUNNING_MEAN> varTensor = varQueue.DeQue<T_RUNNING_MEAN>();
        LocalTensor<T_RUNNING_MEAN> outMeanTensor = outMeanQueue.AllocTensor<T_RUNNING_MEAN>();
        LocalTensor<T_RUNNING_MEAN> outVarTensor = outVarQueue.AllocTensor<T_RUNNING_MEAN>();
        __ubuf__ T_RUNNING_MEAN* meanLocal = (__ubuf__ T_RUNNING_MEAN*)meanTensor.GetPhyAddr();
        __ubuf__ T_RUNNING_MEAN* varLocal = (__ubuf__ T_RUNNING_MEAN*)varTensor.GetPhyAddr();
        __ubuf__ T_RUNNING_MEAN* outMeanLocal = (__ubuf__ T_RUNNING_MEAN*)outMeanTensor.GetPhyAddr();
        __ubuf__ T_RUNNING_MEAN* outVarLocal = (__ubuf__ T_RUNNING_MEAN*)outVarTensor.GetPhyAddr();

        uint16_t loopCount2 = CeilDiv(aParallelLength, VL_FP32);

        __ubuf__ float* batchMeanLocal2 = (__ubuf__ float*)batchMeanTensor.GetPhyAddr();
        __ubuf__ float* batchVarLocal2 = (__ubuf__ float*)batchVarTensor.GetPhyAddr();
        asc_vf_call<WelfordCalculateRunningMeanAndVarBody<T_RUNNING_MEAN>>(
            batchMeanLocal2, batchVarLocal2, meanLocal, varLocal, outMeanLocal, outVarLocal, loopCount2,
            aParallelLength, this->momentum, this->oneSubMomentum, this->momentumForVar);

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

        LocalTensor<T> xInUb = xQueue.DeQue<T>();
        __ubuf__ T* xLocal = (__ubuf__ T*)xInUb.GetPhyAddr();
        // process welford after copy ubSize data into ub.
        float scale = (float)1.0 / static_cast<float>(count);
        uint64_t processNum = nBurst * burstLen;
        uint16_t updateLoopCount = CeilDiv(processNum, VL_FP32);
        if (isFirstStep) {
            // 第一次更新时，需要将tmp mean和tmp var清0
            BatchNormV3Ops::WelfordParallelUpdateVF<true>(xLocal, tmpMeanLocal, tmpVarLocal, processNum,
                                                          updateLoopCount, scale, VL_FP32);
        } else {
            BatchNormV3Ops::WelfordParallelUpdateVF<false>(xLocal, tmpMeanLocal, tmpVarLocal, processNum,
                                                           updateLoopCount, scale, VL_FP32);
        }
        xQueue.FreeTensor(xInUb);
    }

    __aicore__ inline void CopyInX(const int64_t& index, const int64_t& nBurst, const int64_t& burstLen)
    {
        LocalTensor<T> xInUb = xQueue.AllocTensor<T>();
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = nBurst;
        dataCopyParams.blockLen = burstLen * sizeof(T);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        if (nBurst != 1) {
            dataCopyParams.srcStride = (a0 - 1) * r0 * sizeof(T);
        }
        DataCopyPad<T, PaddingMode::Compact>(xInUb, xGm[index], dataCopyParams, padParams);

        xQueue.EnQue(xInUb);
    }

    __aicore__ inline void CopySmallTensor2UB(const int64_t& index, const int64_t& copyLen)
    {
        LocalTensor<T_BETA> gammaInUb = gammaQueue.AllocTensor<T_BETA>();
        LocalTensor<T_BETA> betaInUb = betaQueue.AllocTensor<T_BETA>();
        LocalTensor<T_RUNNING_MEAN> meanInUb = meanQueue.AllocTensor<T_RUNNING_MEAN>();
        LocalTensor<T_RUNNING_MEAN> varInUb = varQueue.AllocTensor<T_RUNNING_MEAN>();

        DataCopyPadExtParams<T_BETA> padParamsBetaGamma;
        padParamsBetaGamma.isPad = true;
        padParamsBetaGamma.paddingValue = static_cast<T_BETA>(0.0);
        // isPad配置True，rightPadding配置0，表示自动Pad到32B对齐
        padParamsBetaGamma.rightPadding = 0;

        DataCopyExtParams dataCopyParamsBetaGamma;
        dataCopyParamsBetaGamma.blockCount = 1;
        dataCopyParamsBetaGamma.blockLen = copyLen * sizeof(T_BETA);
        dataCopyParamsBetaGamma.srcStride = 0;
        dataCopyParamsBetaGamma.dstStride = 0;

        DataCopyPad(gammaInUb, gammaGm[index], dataCopyParamsBetaGamma, padParamsBetaGamma);
        DataCopyPad(betaInUb, betaGm[index], dataCopyParamsBetaGamma, padParamsBetaGamma);

        DataCopyPadExtParams<T_RUNNING_MEAN> padParams;
        padParams.isPad = true;
        padParams.paddingValue = static_cast<T_RUNNING_MEAN>(0.0);
        // isPad配置True，rightPadding配置0，表示自动Pad到32B对齐
        padParams.rightPadding = 0;

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = copyLen * sizeof(T_RUNNING_MEAN);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;

        DataCopyPad(meanInUb, meanGm[index], dataCopyParams, padParams);
        DataCopyPad(varInUb, varGm[index], dataCopyParams, padParams);

        gammaQueue.EnQue(gammaInUb);
        betaQueue.EnQue(betaInUb);
        meanQueue.EnQue(meanInUb);
        varQueue.EnQue(varInUb);
    }

    __aicore__ inline void CopyY2Gm(const int64_t& index, const int64_t& nBurst, const int64_t& burstLen)
    {
        LocalTensor<T> yOutUb = yQueue.DeQue<T>();

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = nBurst;
        dataCopyParams.blockLen = burstLen * sizeof(T);
        dataCopyParams.srcStride = 0;
        dataCopyParams.dstStride = 0;
        if (nBurst != 1) {
            dataCopyParams.dstStride = (a0 - 1) * r0 * sizeof(T);
        }
        DataCopyPad<T, PaddingMode::Compact>(yGm[index], yOutUb, dataCopyParams);
        yQueue.FreeTensor(yOutUb);
    }

    __aicore__ inline void CopyOutMeanAndVar2GM(int64_t index, int64_t copyLen)
    {
        LocalTensor<T_RUNNING_MEAN> outMeanTensor = outMeanQueue.DeQue<T_RUNNING_MEAN>();
        LocalTensor<T_RUNNING_MEAN> outVarTensor = outVarQueue.DeQue<T_RUNNING_MEAN>();

        DataCopyExtParams dataCopyParams;
        dataCopyParams.blockCount = 1;
        dataCopyParams.blockLen = copyLen * sizeof(T_RUNNING_MEAN);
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
        uint16_t dichotomyAddReminderLoopCount = CeilDiv(dichotomyAddReminder, VL_FP32);
        uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
        uint16_t innerLoopCountOrigin = dichotomyAddPowerLoopCount / VL_FP32;
        asc_vf_call<WelfordParallelFinalizeAlignBody>(
            meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, reduceCount,
            dichotomyAddPower, dichotomyAddK, dichotomyAddLastNum, offset, dichotomyAddReminder,
            dichotomyAddReminderLoopCount, dichotomyAddPowerLoopCount, innerLoopCountOrigin, reduceScale0, reduceScale1,
            scale0, scale1, cnt, eps);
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
        uint32_t dichotomyAddReminderRoundUp = CeilDiv(dichotomyAddReminder, VL_FP32) * VL_FP32;
        if (tailSize >= dichotomyAddPower) {
            // welford整块大于等于二分累加整块
            // cnt  是不带尾块的累加次数
            // tailCnt 是带尾块的累加次数， tailCnt >= cnt
            float coeff = tailCnt / cnt;
            float tailCountScale = tailCnt * reduceScale0;
            float countScale = cnt * reduceScale0;

            uint16_t dichotomyAddReminderRealLoopCount = CeilDiv(dichotomyAddReminder, VL_FP32);
            uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
            uint16_t innerLoopCountOrigin = dichotomyAddPowerLoopCount / VL_FP32;

            uint32_t welfordDiff = tailSize - dichotomyAddPower;
            uint16_t welfordDiffLoopCount = welfordDiff / VL_FP32;
            uint32_t welfordDiffReminder = welfordDiff - welfordDiffLoopCount * VL_FP32;
            uint32_t welfordDiffReminderAlign = welfordDiffReminder == 0 ? 0 : VL_FP32;
            uint16_t welfordReminderLoopCount = welfordDiffReminderAlign / VL_FP32;
            uint32_t dichotomyAddReminderAfterSplit = dichotomyAddReminder -
                                                      (welfordDiffLoopCount + welfordReminderLoopCount) * VL_FP32;
            uint16_t dichotomyAddReminderLoopCount = CeilDiv(dichotomyAddReminderAfterSplit, VL_FP32);
            asc_vf_call<WelfordParallelFinalizeNonAlignSituation1Body>(
                meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, reduceCount,
                dichotomyAddPower, dichotomyAddK, dichotomyAddLastNum, offset, tailSize, reduceScale0, reduceScale1,
                cnt, tailCnt, eps, dichotomyAddReminder, dichotomyAddReminderRealLoopCount, dichotomyAddPowerLoopCount,
                innerLoopCountOrigin, welfordDiffLoopCount, welfordDiffReminder, welfordDiffReminderAlign,
                welfordReminderLoopCount, dichotomyAddReminderLoopCount, coeff, tailCountScale, countScale);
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

            uint16_t dichotomyAddReminderRealLoopCount = CeilDiv(dichotomyAddReminder, VL_FP32);
            uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
            uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
            uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;

            uint32_t dichotomyAddReminderAfterSplit = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32 -
                                                      welfordDiffReminderAlign;
            uint16_t dichotomyAddReminderLoopCount = CeilDiv(dichotomyAddReminderAfterSplit, VL_FP32);
            asc_vf_call<WelfordParallelFinalizeNonAlignSituation2Body>(
                meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, reduceCount,
                dichotomyAddPower, dichotomyAddK, dichotomyAddLastNum, offset, tailSize, reduceScale0, reduceScale1,
                cnt, tailCnt, eps, dichotomyAddReminder, welfordDiffLoopCount, welfordDiffReminder,
                welfordDiffReminderAlign, welfordReminderLoopCount, dichotomyAddReminderRealLoopCount,
                dichotomyAddPowerLoopCount, innerLoopCountOrigin, dichotomyAddReminderLoopCount, coeff, tailCountScale,
                countScale);
            return;
        }
        // 场景3：welford整块小于二分累加整块，并且大于二分累加尾块向上对齐
        float coeff = tailCnt / cnt;
        float tailCountScale = tailCnt * reduceScale0;
        float countScale = cnt * reduceScale0;

        // 二分累加
        uint16_t dichotomyAddReminderLoopCount = CeilDiv(dichotomyAddReminder, VL_FP32);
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

        asc_vf_call<WelfordParallelFinalizeNonAlignSituation3Body>(
            meanLocal, rstdLocal, varLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, reduceCount,
            dichotomyAddPower, dichotomyAddK, dichotomyAddLastNum, offset, tailSize, reduceScale0, reduceScale1, cnt,
            tailCnt, eps, dichotomyAddReminder, dichotomyAddReminderLoopCount, dichotomyAddPowerLoopCount,
            innerLoopCountOrigin, dichotomyAddReminderRoundUpS3, welfordDiffLoopCount, welfordDiffReminder,
            welfordDiffReminderAlign, welfordReminderLoopCount, dichotomyAddPowerRemainLoopCount,
            dichotomyAddPowerOffset, coeff, tailCountScale, countScale);
    }

    __aicore__ inline void ProcessNormalize(int32_t index_a, int32_t aParallelIndex, int32_t aParallelLength)
    {
        LocalTensor<T_BETA> betaTensor = betaQueue.DeQue<T_BETA>();
        LocalTensor<T_BETA> gammaTensor = gammaQueue.DeQue<T_BETA>();
        LocalTensor<float> batchMeanTensor = batchMeanQueue.DeQue<float>();
        LocalTensor<float> batchRstdTensor = batchRstdQueue.DeQue<float>();
        __ubuf__ T_BETA* gammaLocal = (__ubuf__ T_BETA*)gammaTensor.GetPhyAddr();
        __ubuf__ T_BETA* betaLocal = (__ubuf__ T_BETA*)betaTensor.GetPhyAddr();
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
                    LocalTensor<T> xInUb = xQueue.DeQue<T>();
                    LocalTensor<T> yOutUb = yQueue.AllocTensor<T>();

                    __ubuf__ T* xLocal = (__ubuf__ T*)xInUb.GetPhyAddr();
                    __ubuf__ T* yOutLocal = (__ubuf__ T*)yOutUb.GetPhyAddr();

                    int32_t loopCount = CeilDiv(actualProcessSize, VL_FP32);
                    int32_t reduceCount = actualProcessSize;
                    asc_vf_call<WelfordVFNormalizeBody<T, T_BETA>>(xLocal, gammaLocal, betaLocal, meanLocal, rstdLocal,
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

    __aicore__ inline uint32_t CeilDiv(const uint32_t x, const uint32_t y)
    {
        if (y > 0) {
            return (x + y - 1) / y;
        }
        return 0;
    }

    /* global memory address */
    GlobalTensor<T> xGm;
    GlobalTensor<T_BETA> betaGm;
    GlobalTensor<T_BETA> gammaGm;
    GlobalTensor<T_RUNNING_MEAN> meanGm;
    GlobalTensor<T_RUNNING_MEAN> varGm;

    GlobalTensor<T> yGm;
    GlobalTensor<float> batchMeanGm;
    GlobalTensor<float> batchRstdGm;
    GlobalTensor<T_RUNNING_MEAN> outMeanGm;
    GlobalTensor<T_RUNNING_MEAN> outVarGm;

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

    /* ascendc variable */
    TPipe pipe;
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
    static __simd_vf__ inline void WelfordParallelFinalizeAlignBody(
        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
        __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount,
        uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
        uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderLoopCount, uint16_t dichotomyAddPowerLoopCount,
        uint16_t innerLoopCountOrigin, float reduceScale0, float reduceScale1, float scale0, float scale1, float cnt,
        float eps)
    {
        constexpr uint32_t VL_FP32 = VECTOR_REG_WIDTH / sizeof(float);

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
            AscendC::Reg::AddrReg arOff13 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff13);
            AscendC::Reg::AddrReg arOff14 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff14);
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale0, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, scale0, pregLoop);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff15 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff15, pregMerge);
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
            AscendC::Reg::AddrReg arOff16 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff16);
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, cnt, pregMain);
            AscendC::Reg::AddrReg arOff17 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff17);
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);

            AscendC::Reg::AddrReg arOff18 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff18);
            Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
            Mul(deltaR, deltaR, deltaR, pregLoop);
            Muls(deltaR, deltaR, cnt, pregLoop);
            AscendC::Reg::AddrReg arOff19 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff19);
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff20 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff20, pregMerge);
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

    static __simd_vf__ inline void WelfordParallelFinalizeNonAlignSituation1Body(
        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
        __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount,
        uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
        uint32_t tailSize, float reduceScale0, float reduceScale1, float cnt, float tailCnt, float eps,
        uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderRealLoopCount, uint16_t dichotomyAddPowerLoopCount,
        uint16_t innerLoopCountOrigin, uint16_t welfordDiffLoopCount, uint32_t welfordDiffReminder,
        uint32_t welfordDiffReminderAlign, uint16_t welfordReminderLoopCount, uint16_t dichotomyAddReminderLoopCount,
        float coeff, float tailCountScale, float countScale)
    {
        constexpr uint32_t VL_FP32 = VECTOR_REG_WIDTH / sizeof(float);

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
            AscendC::Reg::AddrReg arOff21 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff21);
            AscendC::Reg::AddrReg arOff22 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff22);
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, tailCountScale, pregMain);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff23 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff23, pregMerge);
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
            Move<float, MaskMergeMode::MERGING>(dichotomyAddMeanR, tmp, pregLoop1);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff24 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount, mean,
                                                                 arOff24, pregMerge);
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
            AscendC::Reg::AddrReg arOff25 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff25);
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, tailCnt, pregMain);
            AscendC::Reg::AddrReg arOff26 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff26);
            Sub(deltaR, dichotomyAddMeanR, mean, pregMain);
            Mul(deltaR, deltaR, deltaR, pregMain);
            Muls(deltaR, deltaR, tailCnt, pregMain);

            AscendC::Reg::AddrReg arOff27 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff27);
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            AscendC::Reg::AddrReg arOff28 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff28);
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMain);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregMain);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff29 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff29, pregMerge);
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
            Move<float, MaskMergeMode::MERGING>(deltaR, tmp, pregLoop1);

            LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            LoadAlign(dichotomyAddVarR,
                      tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff30 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount, var, arOff30,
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
             ++i) {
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

    static __simd_vf__ inline void WelfordParallelFinalizeNonAlignSituation2Body(
        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
        __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount,
        uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
        uint32_t tailSize, float reduceScale0, float reduceScale1, float cnt, float tailCnt, float eps,
        uint32_t dichotomyAddReminder, uint16_t welfordDiffLoopCount, uint32_t welfordDiffReminder,
        uint32_t welfordDiffReminderAlign, uint16_t welfordReminderLoopCount,
        uint16_t dichotomyAddReminderRealLoopCount, uint16_t dichotomyAddPowerLoopCount, uint16_t innerLoopCountOrigin,
        uint16_t dichotomyAddReminderLoopCount, float coeff, float tailCountScale, float countScale)
    {
        constexpr uint32_t VL_FP32 = VECTOR_REG_WIDTH / sizeof(float);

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
            AscendC::Reg::AddrReg arOff31 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff31);
            AscendC::Reg::AddrReg arOff32 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff32);
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregMain);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff33 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff33, pregMerge);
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
            Move<float, MaskMergeMode::MERGING>(dichotomyAddMeanL, tmp, pregLoop1);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff34 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount, mean,
                                                                 arOff34, pregMerge);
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
            AscendC::Reg::AddrReg arOff35 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff35);
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, tailCnt, pregMain);
            AscendC::Reg::AddrReg arOff36 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff36);
            Sub(deltaR, dichotomyAddMeanR, mean, pregMain);
            Mul(deltaR, deltaR, deltaR, pregMain);
            Muls(deltaR, deltaR, cnt, pregMain);

            AscendC::Reg::AddrReg arOff37 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff37);
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            AscendC::Reg::AddrReg arOff38 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff38);
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMain);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregMain);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff39 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff39, pregMerge);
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
            Move<float, MaskMergeMode::MERGING>(deltaL, tmp, pregLoop1);

            LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            LoadAlign(dichotomyAddVarR,
                      tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

            Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff40 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount, var, arOff40,
                                                                 pregMerge);
        }

        for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
            MaskReg pregMask = AscendC::Reg::UpdateMask<float>(sreg0);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                              welfordDiffReminderAlign));
            Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaL, deltaL, deltaL, pregMain);
            Muls(deltaL, deltaL, cnt, pregMain);
            LoadAlign(dichotomyAddMeanR,
                      tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                           welfordDiffReminderAlign + dichotomyAddPower));
            Sub(deltaR, dichotomyAddMeanR, mean, pregMask);
            Mul(deltaR, deltaR, deltaR, pregMask);
            Muls(deltaR, deltaR, cnt, pregMask);

            LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                            welfordDiffReminderAlign));
            Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
            Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
            LoadAlign(dichotomyAddVarR,
                      tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                          welfordDiffReminderAlign + dichotomyAddPower));
            Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMask);
            Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregMask);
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

    static __simd_vf__ inline void WelfordParallelFinalizeNonAlignSituation3Body(
        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
        __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount,
        uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
        uint32_t tailSize, float reduceScale0, float reduceScale1, float cnt, float tailCnt, float eps,
        uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderLoopCount, uint16_t dichotomyAddPowerLoopCount,
        uint16_t innerLoopCountOrigin, uint32_t dichotomyAddReminderRoundUp, uint16_t welfordDiffLoopCount,
        uint32_t welfordDiffReminder, uint32_t welfordDiffReminderAlign, uint16_t welfordReminderLoopCount,
        uint16_t dichotomyAddPowerRemainLoopCount, uint32_t dichotomyAddPowerOffset, float coeff, float tailCountScale,
        float countScale)
    {
        constexpr uint32_t VL_FP32 = VECTOR_REG_WIDTH / sizeof(float);

        RegTensor<float> dichotomyAddMeanL;
        RegTensor<float> dichotomyAddMeanR;
        RegTensor<float> dichotomyAddVarLReg;
        RegTensor<float> dichotomyAddVarRReg;
        RegTensor<float> sumMean;
        RegTensor<float> mean;
        RegTensor<float> sumVarReg;
        RegTensor<float> varReg;
        RegTensor<float> deltaLReg;
        RegTensor<float> deltaRReg;
        RegTensor<float> one;
        RegTensor<float> rstdReg;
        RegTensor<float> tmp;

        MaskReg pregLoop;
        MaskReg pregMain = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        MaskReg pregMerge = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
        uint32_t sreg0 = dichotomyAddReminder;
        // 整块使用tailCountScale, 尾块使用CountScale
        for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            AscendC::Reg::AddrReg arOff41 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff41);
            AscendC::Reg::AddrReg arOff42 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff42);
            Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
            Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
            Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff43 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff43, pregMerge);
        }

        // 剩余整块需要拆分成多部分
        // 整块剩余部分回刷UB，整块使用tailCountScale
        for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
            AscendC::Reg::AddrReg arOff44 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddReminderRoundUp, arOff44);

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
            Move<float, MaskMergeMode::MERGING>(dichotomyAddMeanL, tmp, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount + i),
                mean, pregMerge);
        }

        for (uint16_t i = 0; i < dichotomyAddPowerRemainLoopCount; i++) {
            AscendC::Reg::AddrReg arOff45 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddPowerOffset, arOff45);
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
            AscendC::Reg::AddrReg arOff46 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff46);
            Sub(deltaLReg, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaLReg, deltaLReg, deltaLReg, pregMain);
            Muls(deltaLReg, deltaLReg, tailCnt, pregMain);
            AscendC::Reg::AddrReg arOff47 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarLReg, tmpVarLocal, arOff47);
            Add(dichotomyAddVarLReg, dichotomyAddVarLReg, deltaLReg, pregMain);
            Muls(dichotomyAddVarLReg, dichotomyAddVarLReg, reduceScale0, pregMain);

            AscendC::Reg::AddrReg arOff48 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff48);
            Sub(deltaRReg, dichotomyAddMeanR, mean, pregLoop);
            Mul(deltaRReg, deltaRReg, deltaRReg, pregLoop);
            Muls(deltaRReg, deltaRReg, cnt, pregLoop);
            AscendC::Reg::AddrReg arOff49 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarRReg, tmpVarLocal + dichotomyAddPower, arOff49);
            Add(dichotomyAddVarRReg, dichotomyAddVarRReg, deltaRReg, pregLoop);
            Muls(dichotomyAddVarRReg, dichotomyAddVarRReg, reduceScale0, pregLoop);

            Add(sumVarReg, dichotomyAddVarLReg, dichotomyAddVarRReg, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(varReg, sumVarReg, pregMain);
            AscendC::Reg::AddrReg arOff50 = AscendC::Reg::CreateAddrReg<float>(i, 1);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, varReg, arOff50, pregMerge);
        }

        // 整块剩余部分回刷UB，整块使用tailCountScale
        for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
            AscendC::Reg::AddrReg arOff51 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddReminderRoundUp, arOff51);

            Sub(deltaLReg, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaLReg, deltaLReg, deltaLReg, pregMain);
            Muls(deltaLReg, deltaLReg, tailCnt, pregMain);
            AscendC::Reg::AddrReg arOff52 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarLReg, tmpVarLocal + dichotomyAddReminderRoundUp, arOff52);

            Add(dichotomyAddVarLReg, dichotomyAddVarLReg, deltaLReg, pregMain);
            Muls(dichotomyAddVarLReg, dichotomyAddVarLReg, reduceScale0, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(varReg, dichotomyAddVarLReg, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), varReg, pregMerge);
        }

        sreg0 = welfordDiffReminder;
        for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
            pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                              dichotomyAddReminderRoundUp));
            Sub(deltaLReg, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaLReg, deltaLReg, deltaLReg, pregMain);
            Muls(deltaLReg, deltaLReg, cnt, pregMain);
            Muls(tmp, deltaLReg, coeff, pregLoop);
            Move<float, MaskMergeMode::MERGING>(deltaLReg, tmp, pregLoop);
            LoadAlign(dichotomyAddVarLReg, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                               dichotomyAddReminderRoundUp));
            Add(dichotomyAddVarLReg, dichotomyAddVarLReg, deltaLReg, pregMain);
            Muls(dichotomyAddVarLReg, dichotomyAddVarLReg, reduceScale0, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(varReg, dichotomyAddVarLReg, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount + i),
                varReg, pregMerge);
        }

        for (uint16_t i = 0; i < dichotomyAddPowerRemainLoopCount; i++) {
            AscendC::Reg::AddrReg arOff53 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddPowerOffset, arOff53);
            Sub(deltaLReg, dichotomyAddMeanL, mean, pregMain);
            Mul(deltaLReg, deltaLReg, deltaLReg, pregMain);
            Muls(deltaLReg, deltaLReg, cnt, pregMain);
            AscendC::Reg::AddrReg arOff54 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
            LoadAlign(dichotomyAddVarLReg, tmpVarLocal + dichotomyAddPowerOffset, arOff54);
            Add(dichotomyAddVarLReg, dichotomyAddVarLReg, deltaLReg, pregMain);
            Muls(dichotomyAddVarLReg, dichotomyAddVarLReg, reduceScale0, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(varReg, dichotomyAddVarLReg, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount +
                                                          welfordReminderLoopCount + i),
                varReg, pregMerge);
        }

        DichotomyAddCallee(varReg, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        Muls(varReg, varReg, reduceScale1, pregMerge);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varLocal + offset, varReg, pregMerge);
        NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(varReg, rstdReg, pregMerge, eps);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstdReg, pregMerge);
    }
};
} // namespace BatchNormV3Ops
#endif
