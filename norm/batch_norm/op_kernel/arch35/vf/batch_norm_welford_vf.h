/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm_welford_vf.h
 * \brief SIMD VF functions for BatchNormWelford (Ascend 950, arch35).
 */

#ifndef BATCH_NORM_WELFORD_VF_H_
#define BATCH_NORM_WELFORD_VF_H_

#include "kernel_operator.h"
#include "batch_norm_vf_common.h"

namespace BatchNormOps {
using namespace AscendC;

using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskMergeMode;
using AscendC::Reg::MaskReg;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;

/* !
 * \brief VF body of BatchNormWelford::CalculateRunningMeanAndVar：
 *        running mean/var 动量更新。
 */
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
        LoadAlign(batchMean, (__ubuf__ float*)batchMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        Muls(batchMean, batchMean, vfMomentum, pregLoop);

        if (vfUseRunningMeanVar) {
            LoadTensorForDtypeT<T2>(mean, meanLocal, pregLoop, static_cast<uint32_t>(i * VL_FP32));
            Muls(mean, mean, vfOneSubMomentum, pregLoop);
            Add(batchMean, mean, batchMean, pregLoop);
        }
        StoreTensorForDtypeT<T2>(outMeanLocal, batchMean, pregLoop, static_cast<uint32_t>(i * VL_FP32));

        // var
        LoadAlign(batchVar, (__ubuf__ float*)batchVarLocal + static_cast<uint32_t>(i * VL_FP32));
        Muls(batchVar, batchVar, vfMomentumForVar, pregLoop);
        if (vfUseRunningMeanVar) {
            LoadTensorForDtypeT<T2>(var, varLocal, pregLoop, static_cast<uint32_t>(i * VL_FP32));
            Muls(var, var, vfOneSubMomentum, pregLoop);
            Add(batchVar, var, batchVar, pregLoop);
        }
        StoreTensorForDtypeT<T2>(outVarLocal, batchVar, pregLoop, static_cast<uint32_t>(i * VL_FP32));
    }
}

/* !
 * \brief VF body of BatchNormWelford::VFWelfordParallelUpdateWithInit：
 *        首轮 Welford 更新（mean/var 清零后累加）。
 */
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
        StoreAlign(tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32), tmpMean, pregLoop);

        Duplicate(tmpVar, 0.0, pregLoop);
        // delta3 = x1 - mean
        Sub(delta3, x1, tmpMean, pregLoop);
        // delta4 = delta1 * delta3
        Mul(delat4, delta1, delta3, pregLoop);
        // var = var + delta4
        Add(tmpVar, tmpVar, delat4, pregLoop);
        StoreAlign(tmpVarLocal + static_cast<uint32_t>(i * VL_FP32), tmpVar, pregLoop);
    }
}

/* !
 * \brief VF body of BatchNormWelford::VFWelfordParallelUpdate：Welford 并行更新。
 */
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

        LoadAlign(tmpMean, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        // delata1 = x1 - mean
        Sub(delta1, x1, tmpMean, pregLoop);
        // delta2 = delta1 * scale
        Muls(delta2, delta1, scale, pregLoop);
        // mean = mean + delta2
        Add(tmpMean, tmpMean, delta2, pregLoop);
        StoreAlign(tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32), tmpMean, pregLoop);

        LoadAlign(tmpVar, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32));
        // delta3 = x1 - mean
        Sub(delta3, x1, tmpMean, pregLoop);
        // delta4 = delta1 * delta3
        Mul(delat4, delta1, delta3, pregLoop);
        // var = var + delta4
        Add(tmpVar, tmpVar, delat4, pregLoop);
        StoreAlign(tmpVarLocal + static_cast<uint32_t>(i * VL_FP32), tmpVar, pregLoop);
    }
}

/* !
 * \brief VF body of BatchNormWelford::VFWelfordParallelFinalizeAlign（对齐场景）：
 *        finalize_mean = sum(mean) / parallel_N；M2 修正后二分累加求 var 与 rstd。
 */
__simd_vf__ inline void WelfordParallelFinalizeAlignVF(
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
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale0, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, scale0, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, mean, pregMerge);
    }

    // PART2: 整块剩余部分vcadd回刷UB
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount); i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderLoopCount) * VL_FP32);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale0, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + dichotomyAddReminderLoopCount + i,
                                                             mean, pregMerge);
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
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);

        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, var, pregMerge);
    }

    // PART2: 整块剩余部分vcadd回刷UB
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount); i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderLoopCount) * VL_FP32);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + dichotomyAddReminderLoopCount) * VL_FP32);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + dichotomyAddReminderLoopCount + i, var,
                                                             pregMerge);
    }

    DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(var, var, reduceScale1, pregMerge);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varLocal + offset, var, pregMerge);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

/* !
 * \brief VF body of BatchNormWelford::VFWelfordParallelFinalizeNonAlignSituation1
 *        （非对齐场景 1：welford 整块 >= 二分累加整块）。
 */
__simd_vf__ inline void WelfordFinalizeNonAlignS1VF(
    __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
    __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, float coeff, float tailCountScale, float countScale,
    uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderRealLoopCount, uint16_t dichotomyAddReminderLoopCount,
    uint16_t dichotomyAddPowerLoopCount, uint16_t innerLoopCountOrigin, uint32_t dichotomyAddPower,
    uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset, uint16_t welfordDiffLoopCount,
    uint32_t welfordDiffReminder, uint32_t welfordDiffReminderAlign, uint16_t welfordReminderLoopCount,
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
    MaskReg pregLoop1;
    MaskReg pregMain = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0;

    // 整块使用tailCountScale,尾块使用tailCountScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, tailCountScale, pregMain);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, mean, pregMerge);
    }

    // 处理welford第一次非对齐点, 整块使用tailCountScale,尾块部分使用tailCountScale, 部分使用countScale
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    uint32_t sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        pregLoop1 = AscendC::Reg::UpdateMask<float>(sreg1);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Muls(tmp, dichotomyAddMeanR, coeff, pregLoop1);
        Copy<float, MaskMergeMode::MERGING>(dichotomyAddMeanR, tmp, pregLoop1);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i + welfordDiffLoopCount, mean,
                                                             pregMerge);
    }

    // 整块使用tailCountScale,尾块使用countScale
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + i + welfordDiffLoopCount + welfordReminderLoopCount, mean, pregMerge);
    }
    // PART2: 整块剩余部分vcadd回刷UB,使用tailCountScale
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
         i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + dichotomyAddReminderRealLoopCount + i,
                                                             mean, pregMerge);
    }
    DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(mean, mean, reduceScale1, pregMerge);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

    // 计算rstd
    Duplicate(one, float(1.0), pregMain);
    Duplicate<float, AscendC::Reg::HighLowPart::LOWEST, MaskMergeMode::ZEROING>(mean, mean, pregMain);
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Sub(deltaR, dichotomyAddMeanR, mean, pregMain);
        Mul(deltaR, deltaR, deltaR, pregMain);
        Muls(deltaR, deltaR, tailCnt, pregMain);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMain);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregMain);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, var, pregMerge);
    }
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        pregLoop1 = AscendC::Reg::UpdateMask<float>(sreg1);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);
        Muls(tmp, deltaR, coeff, pregLoop1);
        Copy<float, MaskMergeMode::MERGING>(deltaR, tmp, pregLoop1);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i + welfordDiffLoopCount, var,
                                                             pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        LoadAlign(dichotomyAddVarR,
                  tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);
        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + i + welfordDiffLoopCount + welfordReminderLoopCount, var, pregMerge);
    }
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
         i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + dichotomyAddReminderRealLoopCount + i,
                                                             var, pregMerge);
    }
    DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(var, var, reduceScale1, pregMerge);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varLocal + offset, var, pregMerge);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

/* !
 * \brief VF body of BatchNormWelford::VFWelfordParallelFinalizeNonAlignSituation2
 *        （非对齐场景 2：welford 整块 < 二分累加整块，且 <= 二分累加尾块向上对齐）。
 */
__simd_vf__ inline void WelfordFinalizeNonAlignS2VF(
    __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
    __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, float coeff, float tailCountScale, float countScale,
    uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderRealLoopCount, uint16_t dichotomyAddReminderLoopCount,
    uint16_t dichotomyAddPowerLoopCount, uint16_t innerLoopCountOrigin, uint32_t dichotomyAddPower,
    uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset, uint16_t welfordDiffLoopCount,
    uint32_t welfordDiffReminder, uint32_t welfordDiffReminderAlign, uint16_t welfordReminderLoopCount,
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
    MaskReg pregLoop1;
    MaskReg pregMain = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0;
    uint32_t sreg1;

    // 整块使用tailCountScale,尾块使用countScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregMain);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, mean, pregMerge);
    }

    // 处理welford第一次非对齐点, 尾块使用countScale,整块部分使用tailCountScale, 部分使用countScale
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        pregLoop1 = AscendC::Reg::UpdateMask<float>(sreg1);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Muls(tmp, dichotomyAddMeanL, coeff, pregLoop1);
        Copy<float, MaskMergeMode::MERGING>(dichotomyAddMeanL, tmp, pregLoop1);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i + welfordDiffLoopCount, mean,
                                                             pregMerge);
    }

    // 整块使用countScale,尾块使用countScale
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + i + welfordDiffLoopCount + welfordReminderLoopCount, mean, pregMerge);
    }
    // PART2: 整块剩余部分vcadd回刷UB,使用countScale
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
         i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + dichotomyAddReminderRealLoopCount + i,
                                                             mean, pregMerge);
    }
    DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(mean, mean, reduceScale1, pregMerge);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

    // 计算rstd
    Duplicate(one, float(1.0), pregMain);
    Duplicate<float, AscendC::Reg::HighLowPart::LOWEST, MaskMergeMode::ZEROING>(mean, mean, pregMain);
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Sub(deltaR, dichotomyAddMeanR, mean, pregMain);
        Mul(deltaR, deltaR, deltaR, pregMain);
        Muls(deltaR, deltaR, cnt, pregMain);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMain);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregMain);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, var, pregMerge);
    }
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        pregLoop1 = AscendC::Reg::UpdateMask<float>(sreg1);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);
        Muls(tmp, deltaL, coeff, pregLoop1);
        Copy<float, MaskMergeMode::MERGING>(deltaL, tmp, pregLoop1);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i + welfordDiffLoopCount, var,
                                                             pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        LoadAlign(dichotomyAddVarR,
                  tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign + dichotomyAddPower);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);
        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + i + welfordDiffLoopCount + welfordReminderLoopCount, var, pregMerge);
    }

    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderRealLoopCount);
         i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + dichotomyAddReminderRealLoopCount) * VL_FP32);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + dichotomyAddReminderRealLoopCount + i,
                                                             var, pregMerge);
    }
    DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(var, var, reduceScale1, pregMerge);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varLocal + offset, var, pregMerge);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

/* !
 * \brief VF body of BatchNormWelford::VFWelfordParallelFinalizeNonAlignSituation3
 *        （非对齐场景 3：welford 整块 < 二分累加整块，且 > 二分累加尾块向上对齐）。
 */
__simd_vf__ inline void WelfordFinalizeNonAlignS3VF(
    __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* varLocal, __ubuf__ float* tmpMeanLocal,
    __ubuf__ float* tmpVarLocal, __ubuf__ float* dichotomyAddLocal, float coeff, float tailCountScale, float countScale,
    uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderLoopCount, uint16_t dichotomyAddPowerLoopCount,
    uint16_t innerLoopCountOrigin, uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum,
    uint32_t offset, uint32_t dichotomyAddReminderRoundUp, uint16_t welfordDiffLoopCount, uint32_t welfordDiffReminder,
    uint32_t welfordDiffReminderAlign, uint16_t welfordReminderLoopCount, uint16_t dichotomyAddPowerRemainLoopCount,
    uint32_t dichotomyAddPowerOffset, float reduceScale0, float reduceScale1, float cnt, float tailCnt, float eps)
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
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, mean, pregMerge);
    }

    // 剩余整块需要拆分成多部分
    // 整块剩余部分回刷UB，整块使用tailCountScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddReminderRoundUp));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + dichotomyAddReminderLoopCount + i,
                                                             mean, pregMerge);
    }

    sreg0 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddReminderRoundUp);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Muls(tmp, dichotomyAddMeanL, coeff, pregLoop);
        Copy<float, MaskMergeMode::MERGING>(dichotomyAddMeanL, tmp, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + welfordDiffLoopCount + i, mean, pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddPowerRemainLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPowerOffset));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + welfordDiffLoopCount + welfordReminderLoopCount + i,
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
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);

        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale0, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + i, var, pregMerge);
    }

    // 整块剩余部分回刷UB，整块使用tailCountScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddReminderRoundUp));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddReminderRoundUp));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + dichotomyAddReminderLoopCount + i, var,
                                                             pregMerge);
    }

    sreg0 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddReminderRoundUp);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        Muls(tmp, deltaL, coeff, pregLoop);
        Copy<float, MaskMergeMode::MERGING>(deltaL, tmp, pregLoop);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + (i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddReminderRoundUp);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + welfordDiffLoopCount + i, var, pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddPowerRemainLoopCount; i++) {
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPowerOffset));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>(i * VL_FP32 + dichotomyAddPowerOffset));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale0, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + dichotomyAddReminderLoopCount + welfordDiffLoopCount + welfordReminderLoopCount + i,
            var, pregMerge);
    }

    DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    Muls(var, var, reduceScale1, pregMerge);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(varLocal + offset, var, pregMerge);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

/* !
 * \brief VF body of BatchNormWelford::VFNormalize：
 *        y = (x - mean) * rstd * gamma + beta（mean/rstd/gamma/beta 按 i 广播）。
 */
template <typename T1, typename T2>
__simd_vf__ inline void WelfordNormalizeVF(__ubuf__ T1* xLocal, __ubuf__ T2* gammaLocal, __ubuf__ T2* betaLocal,
                                           __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ T1* yLocal,
                                           int64_t i, uint16_t loopCount, int32_t reduceCount)
{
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
    LoadTwoTensorForDtypeTBrc<T2>(gamma, beta, gammaLocal, betaLocal, pregMain, pregMain, i, i);
    uint32_t sreg0 = reduceCount;
    for (uint16_t j = 0; j < loopCount; j++) {
        pregLoop = AscendC::Reg::UpdateMask<float>(sreg0);
        // norm
        LoadTensorForDtypeT<T1>(x, xLocal, pregLoop, static_cast<uint32_t>(j * VL_FP32));
        Sub(x, x, mean, pregLoop);
        Mul(x, x, rstd, pregLoop);
        Mul(x, x, gamma, pregLoop);
        Add(y, x, beta, pregLoop);

        if constexpr (IsSameType<T1, half>::value) {
            RegTensor<half> yFp16;
            Cast<half, float, castTraitB322B16>(yFp16, y, pregLoop);
            StoreAlign<half, StoreDist::DIST_PACK_B32>(((__ubuf__ half*)yLocal) + static_cast<uint32_t>(j * VL_FP32),
                                                       yFp16, pregLoop);
        } else if constexpr (IsSameType<T1, bfloat16_t>::value) {
            RegTensor<bfloat16_t> xBf16;
            Cast<bfloat16_t, float, castTraitB322B16>(xBf16, y, pregLoop);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(
                ((__ubuf__ bfloat16_t*)yLocal) + static_cast<uint32_t>(j * VL_FP32), xBf16, pregLoop);
        } else {
            StoreAlign(((__ubuf__ float*)yLocal) + static_cast<uint32_t>(j * VL_FP32), y, pregLoop);
        }
    }
}

} // namespace BatchNormOps
#endif // BATCH_NORM_WELFORD_VF_H_
