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

/*!
 * \file group_norm_v2_regbase_base.h
 * \brief
 */
#ifndef GROUP_NORM_V2_REGBASE_BASE_H_
#define GROUP_NORM_V2_REGBASE_BASE_H_
#include "../../norm_common/reduce_common_regbase.h"
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"

namespace GroupNormV2 {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::UnalignRegForLoad;
using AscendC::Reg::UnalignRegForStore;

// Moved verbatim from group_norm_v2_regbase_base.h (all users are now VF bodies
// in this file).
static constexpr int32_t VL_FP32 = Ops::Base::GetVRegSize() / sizeof(float);

constexpr static AscendC::Reg::CastTrait castTraitB162B32Even = {
    AscendC::Reg::RegLayout::ZERO, // even
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitB162B32Odd = {
    AscendC::Reg::RegLayout::ONE, // odd
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitB322B16Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr static AscendC::Reg::CastTrait castTraitB322B16Odd = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
constexpr static AscendC::Reg::CastTrait castTraitB322B16Odd_Dav920x = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::MERGING,
    AscendC::RoundMode::CAST_RINT,
};
#endif

// ======================= helpers moved from group_norm_v2_regbase_base.h
// ======================= Only called inside __simd_vf__ VF bodies (all
// original call sites moved into VF bodies).

template <typename T>
__simd_callee__ inline void LoadInputData(RegTensor<float>& dst, __ubuf__ T* src, MaskReg& pregLoop, uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(dst, src + srcOffset);
    } else {
        RegTensor<T> tmp;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmp, src + srcOffset);
        Cast<float, T, castTraitB162B32Even>(dst, tmp, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void LoadInputDataAddrReg(RegTensor<float>& dst, __ubuf__ T* src, MaskReg& pregLoop,
                                                 AddrReg& srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(dst, src, srcOffset);
    } else {
        RegTensor<T> tmp;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmp, src, srcOffset);
        Cast<float, T, castTraitB162B32Even>(dst, tmp, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void LoadGammaAndBetaData(RegTensor<float>& gamma, RegTensor<float>& beta,
                                                 __ubuf__ T* gammaLocal, __ubuf__ T* betaLocal, MaskReg& pregLoop,
                                                 uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gamma, gammaLocal + srcOffset);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(beta, betaLocal + srcOffset);
    } else {
        RegTensor<T> gammaB16;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B16>(gammaB16, gammaLocal + srcOffset);
        Cast<float, T, castTraitB162B32Even>(gamma, gammaB16, pregLoop);
        RegTensor<T> betaB16;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_BRC_B16>(betaB16, betaLocal + srcOffset);
        Cast<float, T, castTraitB162B32Even>(beta, betaB16, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void StoreOutputData(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& pregLoop,
                                            uint32_t dstOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign(dst + dstOffset, src, pregLoop);
    } else {
        RegTensor<T> tmpB16;
        Cast<T, float, castTraitB322B16Even>(tmpB16, src, pregLoop);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + dstOffset, tmpB16, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void StoreOutputDataAddrReg(__ubuf__ T* dst, RegTensor<float>& src, MaskReg& pregLoop,
                                                   AddrReg& dstOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign(dst, src, dstOffset, pregLoop);
    } else {
        RegTensor<T> tmpB16;
        Cast<T, float, castTraitB322B16Even>(tmpB16, src, pregLoop);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, tmpB16, dstOffset, pregLoop);
    }
}

// Ascend960/950 架构融合指令辅助（__simd_callee__，VF 体内调用）
// #if 分支内容与 master 侧原始内联块逐字一致；950 路径语义零变化

// 交织 B16 打包：960 用 Even/Dav920x 双 CastTrait 直写 yTmp；950 用 Even/Odd
// 两份 + Or 合并
template <typename T1>
__simd_callee__ inline void CastB322B16InterleaveReg(AscendC::Reg::RegTensor<T1>& yTmp,
                                                     AscendC::Reg::RegTensor<float>& yEven,
                                                     AscendC::Reg::RegTensor<float>& yOdd,
                                                     AscendC::Reg::MaskReg& pregMain)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    Cast<T1, float, castTraitB322B16Even>(yTmp, yEven, pregMain);
    Cast<T1, float, castTraitB322B16Odd_Dav920x>(yTmp, yOdd, pregMain);
#else
    AscendC::Reg::RegTensor<T1> yEvenTmp;
    AscendC::Reg::RegTensor<T1> yOddTmp;
    Cast<T1, float, castTraitB322B16Even>(yEvenTmp, yEven, pregMain);
    Cast<T1, float, castTraitB322B16Odd>(yOddTmp, yOdd, pregMain);
    Or((AscendC::Reg::RegTensor<int16_t>&)yTmp, (AscendC::Reg::RegTensor<int16_t>&)yEvenTmp,
       (AscendC::Reg::RegTensor<int16_t>&)yOddTmp, pregMain);
#endif
}

// 归一化仿射：y = (x - mean) * rstd * gamma + beta
// 960 用 Sub/Mul/MulDstAdd 三步；950 用 Sub/Mul/Mul/Add 四步（x 被覆写与 master
// 一致）
__simd_callee__ inline void NormAffineBetaReg(AscendC::Reg::RegTensor<float>& y, AscendC::Reg::RegTensor<float>& x,
                                              AscendC::Reg::RegTensor<float>& mean,
                                              AscendC::Reg::RegTensor<float>& rstd,
                                              AscendC::Reg::RegTensor<float>& gamma,
                                              AscendC::Reg::RegTensor<float>& beta, AscendC::Reg::MaskReg& preg)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    Sub(y, x, mean, preg);
    Mul(y, y, rstd, preg);
    MulDstAdd<float, MaskMergeMode::ZEROING>(y, gamma, beta, preg);
#else
    Sub(x, x, mean, preg);
    Mul(x, x, rstd, preg);
    Mul(x, x, gamma, preg);
    Add(y, x, beta, preg);
#endif
}

__simd_callee__ inline void VFInnerNormalize(RegTensor<float>& x, RegTensor<float>& mean, RegTensor<float>& rstd,
                                             RegTensor<float>& gamma, RegTensor<float>& beta, RegTensor<float>& y,
                                             MaskReg& preg)
{
    NormAffineBetaReg(y, x, mean, rstd, gamma, beta, preg);
}

// __simd_callee__ copy of NormCommon::DichotomyAdd (reduce_common_regbase.h);
// the __aicore__ original is kept untouched for non-VF callers in other
// operators.
__simd_callee__ inline void DichotomyAddCallee(RegTensor<float>& dstReg, __ubuf__ float* src, uint16_t outerLoop,
                                               uint16_t innerLoop, uint32_t lastNum)
{
    RegTensor<float> tmpReg1;
    RegTensor<float> tmpReg2;
    RegTensor<float> tmpReg3;
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    for (uint16_t k = 0; k < outerLoop; k++) {
        innerLoop = innerLoop / NormCommon::DICHOTOMY_ADD_COEFF;
        for (uint16_t i = 0; i < innerLoop; i++) {
            DataCopy(tmpReg1, src + i * NormCommon::V_LENGTH);
            DataCopy(tmpReg2, src + (i + innerLoop) * NormCommon::V_LENGTH);
            Add(tmpReg3, tmpReg1, tmpReg2, pregMain);
            DataCopy(src + i * NormCommon::V_LENGTH, tmpReg3, pregMain);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    uint32_t sreg0 = lastNum;
    MaskReg pregLoop = UpdateMask<float>(sreg0);
    DataCopy(tmpReg3, src);
    ReduceSum(dstReg, tmpReg3, pregLoop);
}

// ======================= VFInnerWelfordParallelUpdateWithInit
// =======================

template <typename T>
__simd_vf__ inline void GroupNormV2InnerWelfordParallelUpdateWithInitVF(__ubuf__ T* x1Local,
                                                                        __ubuf__ float* tmpMeanLocal,
                                                                        __ubuf__ float* tmpVarLocal, uint64_t calLen,
                                                                        float scale, uint16_t loopCount)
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
        pregLoop = UpdateMask<float>(sreg0);
        LoadInputData<T>(x1, x1Local, pregLoop, static_cast<uint32_t>(i * VL_FP32));
        Duplicate(tmpMean, 0.0, pregLoop);
        Sub(delta1, x1, tmpMean, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Axpy(tmpMean, delta1, scale, pregLoop);
#else
        Muls(delta2, delta1, scale, pregLoop);
        Add(tmpMean, tmpMean, delta2, pregLoop);
#endif
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpMeanLocal, tmpMean, arOff0, pregLoop);

        Duplicate(tmpVar, 0.0, pregLoop);
        Sub(delta3, x1, tmpMean, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpVar, delta1, delta3, pregLoop);
#else
        Mul(delat4, delta1, delta3, pregLoop);
        Add(tmpVar, tmpVar, delat4, pregLoop);
#endif
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpVarLocal, tmpVar, arOff1, pregLoop);
    }
}

// ======================= VFInnerWelfordParallelUpdate =======================

template <typename T>
__simd_vf__ inline void GroupNormV2InnerWelfordParallelUpdateVF(__ubuf__ T* x1Local, __ubuf__ float* tmpMeanLocal,
                                                                __ubuf__ float* tmpVarLocal, uint64_t calLen,
                                                                float scale, uint16_t loopCount)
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
        pregLoop = UpdateMask<float>(sreg0);
        LoadInputData<T>(x1, x1Local, pregLoop, static_cast<uint32_t>(i * VL_FP32));
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(tmpMean, tmpMeanLocal, arOff2);
        Sub(delta1, x1, tmpMean, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Axpy(tmpMean, delta1, scale, pregLoop);
#else
        Muls(delta2, delta1, scale, pregLoop);
        Add(tmpMean, tmpMean, delta2, pregLoop);
#endif
        AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpMeanLocal, tmpMean, arOff3, pregLoop);

        AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(tmpVar, tmpVarLocal, arOff4);
        Sub(delta3, x1, tmpMean, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpVar, delta1, delta3, pregLoop);
#else
        Mul(delat4, delta1, delta3, pregLoop);
        Add(tmpVar, tmpVar, delat4, pregLoop);
#endif
        AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        StoreAlign(tmpVarLocal, tmpVar, arOff5, pregLoop);
    }
}

// ======================= VFWelfordParallelFinalizeAlign
// =======================

__simd_vf__ inline void GroupNormV2WelfordParallelFinalizeAlignVF(
    __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
    __ubuf__ float* dichotomyAddLocal, uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderLoopCount,
    uint16_t dichotomyAddPowerLoopCount, uint32_t dichotomyAddPower, uint16_t innerLoopCountOrigin,
    uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset, float reduceScale, float scale, float cnt,
    float eps)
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
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0 = dichotomyAddReminder;
    // 计算mean
    // PART1: 整尾块合并
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff6);
        AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff7);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, scale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff8, pregMerge);
    }

    // PART2: 整块剩余部分vcadd回刷UB
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount); i++) {
        LoadAlign(dichotomyAddMeanL,
                  tmpMeanLocal + static_cast<uint32_t>((i + dichotomyAddReminderLoopCount) * VL_FP32));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, scale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), mean, pregMerge);
    }

    DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

    Duplicate(one, float(1.0), pregMain);
    Duplicate(mean, mean, pregMain);
    sreg0 = dichotomyAddReminder;
    // PART1: 整尾块合并
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff9);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff10);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);

        AscendC::Reg::AddrReg arOff11 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff11);
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);
        AscendC::Reg::AddrReg arOff12 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff12);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        AscendC::Reg::AddrReg arOff13 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff13, pregMerge);
    }

    // PART2: 整块剩余部分vcadd回刷UB
    for (uint16_t i = 0; i < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount); i++) {
        LoadAlign(dichotomyAddMeanL,
                  tmpMeanLocal + static_cast<uint32_t>((i + dichotomyAddReminderLoopCount) * VL_FP32));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + dichotomyAddReminderLoopCount) * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), var, pregMerge);
    }

    DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

// ======================= VFWelfordParallelFinalizeNonAlignSituation1
// =======================

__simd_vf__ inline void GroupNormV2WelfordParallelFinalizeNonAlignSituation1VF(
    __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
    __ubuf__ float* dichotomyAddLocal, uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderRealLoopCount,
    uint16_t dichotomyAddReminderLoopCount, uint16_t dichotomyAddPowerLoopCount, uint32_t dichotomyAddPower,
    uint16_t innerLoopCountOrigin, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
    uint16_t welfordDiffLoopCount, uint32_t welfordDiffReminder, uint32_t welfordDiffReminderAlign,
    uint16_t welfordReminderLoopCount, float tailCnt, float coeff, float tailCountScale, float countScale,
    float reduceScale, float cnt, float eps)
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
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0;

    // 整块使用tailCountScale,尾块使用tailCountScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        AscendC::Reg::AddrReg arOff14 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff14);
        AscendC::Reg::AddrReg arOff15 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff15);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, tailCountScale, pregMain);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        AscendC::Reg::AddrReg arOff16 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff16, pregMerge);
    }

    // 处理welford第一次非对齐点,
    // 整块使用tailCountScale,尾块部分使用tailCountScale, 部分使用countScale
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    uint32_t sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        pregLoop1 = UpdateMask<float>(sreg1);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Muls(tmp, dichotomyAddMeanR, coeff, pregLoop1);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dichotomyAddMeanR, tmp, pregLoop1);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        AscendC::Reg::AddrReg arOff17 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount,
                                                                           mean, arOff17, pregMerge);
    }

    // 整块使用tailCountScale,尾块使用countScale
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                          welfordDiffReminderAlign));
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign +
                                                       dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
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
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderRealLoopCount + i), mean, pregMerge);
    }
    DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

    // 计算rstd
    Duplicate(one, float(1.0), pregMain);
    Duplicate(mean, mean, pregMain);
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        AscendC::Reg::AddrReg arOff18 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff18);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        AscendC::Reg::AddrReg arOff19 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff19);
        Sub(deltaR, dichotomyAddMeanR, mean, pregMain);
        Mul(deltaR, deltaR, deltaR, pregMain);
        Muls(deltaR, deltaR, tailCnt, pregMain);

        AscendC::Reg::AddrReg arOff20 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff20);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        AscendC::Reg::AddrReg arOff21 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff21);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMain);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregMain);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        AscendC::Reg::AddrReg arOff22 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff22, pregMerge);
    }
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        pregLoop1 = UpdateMask<float>(sreg1);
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
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(deltaR, tmp, pregLoop1);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        LoadAlign(dichotomyAddVarR,
                  tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        AscendC::Reg::AddrReg arOff23 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount,
                                                                           var, arOff23, pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                          welfordDiffReminderAlign));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign +
                                                       dichotomyAddPower));
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);

        LoadAlign(dichotomyAddVarL,
                  tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                        welfordDiffReminderAlign + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);
        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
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
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderRealLoopCount + i), var, pregMerge);
    }
    DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

// ======================= VFWelfordParallelFinalizeNonAlignSituation2
// =======================

__simd_vf__ inline void GroupNormV2WelfordParallelFinalizeNonAlignSituation2VF(
    __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
    __ubuf__ float* dichotomyAddLocal, uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderRealLoopCount,
    uint16_t dichotomyAddReminderLoopCount, uint16_t dichotomyAddPowerLoopCount, uint32_t dichotomyAddPower,
    uint16_t innerLoopCountOrigin, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
    uint16_t welfordDiffLoopCount, uint32_t welfordDiffReminder, uint32_t welfordDiffReminderAlign,
    uint16_t welfordReminderLoopCount, float tailCnt, float coeff, float tailCountScale, float countScale,
    float reduceScale, float cnt, float eps)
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
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0;
    uint32_t sreg1;

    // 整块使用tailCountScale,尾块使用countScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        AscendC::Reg::AddrReg arOff24 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff24);
        AscendC::Reg::AddrReg arOff25 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff25);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregMain);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        AscendC::Reg::AddrReg arOff26 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff26, pregMerge);
    }

    // 处理welford第一次非对齐点, 尾块使用countScale,整块部分使用tailCountScale,
    // 部分使用countScale
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        pregLoop1 = UpdateMask<float>(sreg1);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Muls(tmp, dichotomyAddMeanL, coeff, pregLoop1);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dichotomyAddMeanL, tmp, pregLoop1);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        AscendC::Reg::AddrReg arOff27 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount,
                                                                           mean, arOff27, pregMerge);
    }

    // 整块使用countScale,尾块使用countScale
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                          welfordDiffReminderAlign));
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign +
                                                       dichotomyAddPower));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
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
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderRealLoopCount + i), mean, pregMerge);
    }
    DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

    // 计算rstd
    Duplicate(one, float(1.0), pregMain);
    Duplicate(mean, mean, pregMain);
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        AscendC::Reg::AddrReg arOff28 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff28);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        AscendC::Reg::AddrReg arOff29 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff29);
        Sub(deltaR, dichotomyAddMeanR, mean, pregMain);
        Mul(deltaR, deltaR, deltaR, pregMain);
        Muls(deltaR, deltaR, cnt, pregMain);

        AscendC::Reg::AddrReg arOff30 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff30);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        AscendC::Reg::AddrReg arOff31 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff31);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregMain);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregMain);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        AscendC::Reg::AddrReg arOff32 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff32, pregMerge);
    }
    sreg0 = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32;
    sreg1 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        pregLoop1 = UpdateMask<float>(sreg1);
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
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(deltaL, tmp, pregLoop1);

        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        LoadAlign(dichotomyAddVarR,
                  tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        AscendC::Reg::AddrReg arOff33 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal + welfordDiffLoopCount,
                                                                           var, arOff33, pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                          welfordDiffReminderAlign));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        LoadAlign(dichotomyAddMeanR,
                  tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign +
                                                       dichotomyAddPower));
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);

        LoadAlign(dichotomyAddVarL,
                  tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 + welfordDiffReminderAlign));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                        welfordDiffReminderAlign + dichotomyAddPower));
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);
        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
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
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderRealLoopCount + i), var, pregMerge);
    }
    DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

// ======================= VFWelfordParallelFinalizeNonAlignSituation3
// =======================

__simd_vf__ inline void GroupNormV2WelfordParallelFinalizeNonAlignSituation3VF(
    __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
    __ubuf__ float* dichotomyAddLocal, uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderLoopCount,
    uint32_t dichotomyAddReminderRoundUp, uint16_t dichotomyAddPowerLoopCount, uint32_t dichotomyAddPower,
    uint16_t innerLoopCountOrigin, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t offset,
    uint16_t welfordDiffLoopCount, uint32_t welfordDiffReminder, uint32_t welfordDiffReminderAlign,
    uint16_t welfordReminderLoopCount, uint16_t dichotomyAddPowerRemainLoopCount, uint32_t dichotomyAddPowerOffset,
    float tailCnt, float coeff, float tailCountScale, float countScale, float reduceScale, float cnt, float eps)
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
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0 = dichotomyAddReminder;
    // 整块使用tailCountScale, 尾块使用CountScale
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        AscendC::Reg::AddrReg arOff34 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff34);
        AscendC::Reg::AddrReg arOff35 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff35);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Muls(dichotomyAddMeanR, dichotomyAddMeanR, countScale, pregLoop);
        Add(sumMean, dichotomyAddMeanL, dichotomyAddMeanR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
        AscendC::Reg::AddrReg arOff36 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff36, pregMerge);
    }

    // 剩余整块需要拆分成多部分
    // 整块剩余部分回刷UB，整块使用tailCountScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        AscendC::Reg::AddrReg arOff37 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddReminderRoundUp, arOff37);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, tailCountScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), mean, pregMerge);
    }

    sreg0 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                          dichotomyAddReminderRoundUp));
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Muls(tmp, dichotomyAddMeanL, coeff, pregLoop);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dichotomyAddMeanL, tmp, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount + i), mean,
            pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddPowerRemainLoopCount; i++) {
        AscendC::Reg::AddrReg arOff38 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddPowerOffset, arOff38);
        Muls(dichotomyAddMeanL, dichotomyAddMeanL, countScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddMeanL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount +
                                                      welfordReminderLoopCount + i),
            mean, pregMerge);
    }

    DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal + offset, mean, pregMerge);

    // 计算rstd
    Duplicate(one, float(1.0), pregMain);
    Duplicate(mean, mean, pregMain);
    // 整块使用tailCountScale, 尾块使用CountScale
    sreg0 = dichotomyAddReminder;
    for (uint16_t i = 0; i < dichotomyAddReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        AscendC::Reg::AddrReg arOff39 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal, arOff39);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        AscendC::Reg::AddrReg arOff40 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarL, tmpVarLocal, arOff40);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);

        AscendC::Reg::AddrReg arOff41 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanR, tmpMeanLocal + dichotomyAddPower, arOff41);
        Sub(deltaR, dichotomyAddMeanR, mean, pregLoop);
        Mul(deltaR, deltaR, deltaR, pregLoop);
        Muls(deltaR, deltaR, cnt, pregLoop);
        AscendC::Reg::AddrReg arOff42 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarR, tmpVarLocal + dichotomyAddPower, arOff42);
        Add(dichotomyAddVarR, dichotomyAddVarR, deltaR, pregLoop);
        Muls(dichotomyAddVarR, dichotomyAddVarR, reduceScale, pregLoop);

        Add(sumVar, dichotomyAddVarL, dichotomyAddVarR, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
        AscendC::Reg::AddrReg arOff43 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff43, pregMerge);
    }

    // 整块剩余部分回刷UB，整块使用tailCountScale
    for (uint16_t i = 0; i < welfordDiffLoopCount; i++) {
        AscendC::Reg::AddrReg arOff44 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddReminderRoundUp, arOff44);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, tailCnt, pregMain);
        AscendC::Reg::AddrReg arOff45 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + dichotomyAddReminderRoundUp, arOff45);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + i), var, pregMerge);
    }

    sreg0 = welfordDiffReminder;
    for (uint16_t i = 0; i < welfordReminderLoopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                          dichotomyAddReminderRoundUp));
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        Muls(tmp, deltaL, coeff, pregLoop);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(deltaL, tmp, pregLoop);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + static_cast<uint32_t>((i + welfordDiffLoopCount) * VL_FP32 +
                                                                        dichotomyAddReminderRoundUp));
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount + i), var,
            pregMerge);
    }

    for (uint16_t i = 0; i < dichotomyAddPowerRemainLoopCount; i++) {
        AscendC::Reg::AddrReg arOff46 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddMeanL, tmpMeanLocal + dichotomyAddPowerOffset, arOff46);
        Sub(deltaL, dichotomyAddMeanL, mean, pregMain);
        Mul(deltaL, deltaL, deltaL, pregMain);
        Muls(deltaL, deltaL, cnt, pregMain);
        AscendC::Reg::AddrReg arOff47 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(dichotomyAddVarL, tmpVarLocal + dichotomyAddPowerOffset, arOff47);
        Add(dichotomyAddVarL, dichotomyAddVarL, deltaL, pregMain);
        Muls(dichotomyAddVarL, dichotomyAddVarL, reduceScale, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddVarL, pregMain);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
            dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + welfordDiffLoopCount +
                                                      welfordReminderLoopCount + i),
            var, pregMerge);
    }

    DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
    NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
    StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal + offset, rstd, pregMerge);
}

// ======================= CalMeanAndRstdByDichotomyAdd =======================

template <typename T>
__simd_vf__ inline void GroupNormV2CalMeanAndRstdByDichotomyAddVF(
    __ubuf__ T* xLocal, __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ float* dichotomyAddLocal,
    uint16_t numPerCoreProcess, uint32_t dichotomyAddReminder, uint16_t dichotomyAddReminderLoopCount,
    uint16_t dichotomyAddPowerLoopCount, uint32_t dichotomyAddPower, uint16_t innerLoopCountOrigin,
    uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum, uint32_t elemNumAlign, float scale, float eps)
{
    RegTensor<float> dichotomyAddL;
    RegTensor<float> dichotomyAddR;
    RegTensor<float> sumMean;
    RegTensor<float> mean;
    RegTensor<float> sumVar;
    RegTensor<float> var;
    RegTensor<float> one;
    RegTensor<float> rstd;
    MaskReg pregLoop;
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    uint32_t sreg0;
    for (uint16_t i = 0; i < numPerCoreProcess; i++) {
        // 计算mean
        sreg0 = dichotomyAddReminder;
        for (uint16_t j = 0; j < dichotomyAddReminderLoopCount; j++) {
            pregLoop = plt_b32(sreg0, POST_UPDATE);
            AddrReg xOff = CreateAddrReg<T>(i, elemNumAlign, j, static_cast<uint32_t>(VL_FP32));
            LoadInputDataAddrReg<T>(dichotomyAddL, xLocal, pregMain, xOff);
            LoadInputDataAddrReg<T>(dichotomyAddR, xLocal + dichotomyAddPower, pregLoop, xOff);
            Muls(dichotomyAddL, dichotomyAddL, scale, pregMain);
            Muls(dichotomyAddR, dichotomyAddR, scale, pregLoop);
            Add(sumMean, dichotomyAddL, dichotomyAddR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, sumMean, pregMain);
            AscendC::Reg::AddrReg arOff48 = AscendC::Reg::CreateAddrReg<float>(j, 1);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, mean, arOff48,
                                                                               pregMerge);
        }

        // 整块剩余部分vcadd回刷UB
        for (uint16_t j = 0; j < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount);
             j++) {
            AddrReg xOff = CreateAddrReg<T>(i, elemNumAlign, j, static_cast<uint32_t>(VL_FP32));
            LoadInputDataAddrReg<T>(
                dichotomyAddL,
                xLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount) * static_cast<uint32_t>(VL_FP32),
                pregMain, xOff);
            Muls(dichotomyAddL, dichotomyAddL, scale, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(mean, dichotomyAddL, pregMain);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + j), mean, pregMerge);
        }

        DichotomyAddCallee(mean, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        AscendC::Reg::AddrReg arOff49 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal, mean, arOff49, pregMerge);

        // 计算rstd
        Duplicate(one, float(1.0), pregMain);
        Duplicate(mean, mean, pregMain);
        sreg0 = dichotomyAddReminder;
        for (uint16_t j = 0; j < dichotomyAddReminderLoopCount; j++) {
            pregLoop = UpdateMask<float>(sreg0);
            AddrReg xOff = CreateAddrReg<T>(i, elemNumAlign, j, static_cast<uint32_t>(VL_FP32));
            LoadInputDataAddrReg<T>(dichotomyAddL, xLocal, pregMain, xOff);
            LoadInputDataAddrReg<T>(dichotomyAddR, xLocal + dichotomyAddPower, pregLoop, xOff);
            Sub(dichotomyAddL, dichotomyAddL, mean, pregMain);
            Sub(dichotomyAddR, dichotomyAddR, mean, pregLoop);
            Mul(dichotomyAddL, dichotomyAddL, dichotomyAddL, pregMain);
            Mul(dichotomyAddR, dichotomyAddR, dichotomyAddR, pregLoop);
            Muls(dichotomyAddL, dichotomyAddL, scale, pregMain);
            Muls(dichotomyAddR, dichotomyAddR, scale, pregLoop);
            Add(sumVar, dichotomyAddL, dichotomyAddR, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, sumVar, pregMain);
            AscendC::Reg::AddrReg arOff50 = AscendC::Reg::CreateAddrReg<float>(j, 1);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(dichotomyAddLocal, var, arOff50,
                                                                               pregMerge);
        }

        // 整块剩余部分vcadd回刷UB
        for (uint16_t j = 0; j < static_cast<uint16_t>(dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount);
             j++) {
            AddrReg xOff = CreateAddrReg<T>(i, elemNumAlign, j, static_cast<uint32_t>(VL_FP32));
            LoadInputDataAddrReg<T>(
                dichotomyAddL,
                xLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount) * static_cast<uint32_t>(VL_FP32),
                pregMain, xOff);
            Sub(dichotomyAddL, dichotomyAddL, mean, pregMain);
            Mul(dichotomyAddL, dichotomyAddL, dichotomyAddL, pregMain);
            Muls(dichotomyAddL, dichotomyAddL, scale, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(var, dichotomyAddL, pregMain);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(
                dichotomyAddLocal + static_cast<uint32_t>(dichotomyAddReminderLoopCount + j), var, pregMerge);
        }
        DichotomyAddCallee(var, dichotomyAddLocal, dichotomyAddK, innerLoopCountOrigin, dichotomyAddLastNum);
        NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
        AscendC::Reg::AddrReg arOff51 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal, rstd, arOff51, pregMerge);
    }
}

// ======================= CalMeanAndRstdSpecial =======================

template <typename T>
__simd_vf__ inline void GroupNormV2CalMeanAndRstdSpecialVF(__ubuf__ T* xLocal, __ubuf__ float* meanLocal,
                                                           __ubuf__ float* rstdLocal, uint16_t numPerCoreProcess,
                                                           uint32_t elemNumAlign, uint64_t reduceCount, float scale,
                                                           float eps)
{
    RegTensor<float> x;
    RegTensor<float> xScale;
    RegTensor<float> mean;
    RegTensor<float> var;
    RegTensor<float> rstd;
    RegTensor<float> one;
    MaskReg pregLoop;
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, AscendC::Reg::MaskPattern::VL1>();
    Duplicate(one, float(1.0), pregMain);
    for (uint16_t i = 0; i < numPerCoreProcess; i++) {
        uint32_t sreg0 = reduceCount;
        pregLoop = UpdateMask<float>(sreg0);
        LoadInputData<T>(x, xLocal, pregLoop, static_cast<uint32_t>(i * elemNumAlign));
        Muls(xScale, x, scale, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(mean, xScale, pregLoop);
        AscendC::Reg::AddrReg arOff52 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(meanLocal, mean, arOff52, pregMerge);

        Duplicate(mean, mean, pregMain);
        Sub(x, x, mean, pregLoop);
        Mul(x, x, x, pregLoop);
        Muls(xScale, x, scale, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(var, xScale, pregLoop);
        NormCommon::ComputeRstdNewtonRaphsonRegCallee<false>(var, rstd, pregMerge, eps);
        AscendC::Reg::AddrReg arOff53 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(rstdLocal, rstd, arOff53, pregMerge);
    }
}

// ======================= VFNormalizeUnAlign =======================

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormV2NormalizeUnAlignVF(__ubuf__ T1* xLocal, __ubuf__ T2* gammaLocal,
                                                      __ubuf__ T2* betaLocal, __ubuf__ float* meanLocal,
                                                      __ubuf__ float* rstdLocal, __ubuf__ T1* yLocal,
                                                      uint32_t rowsCount, uint16_t loopCount, uint16_t tailNum,
                                                      uint16_t tailLoop, uint16_t VL)
{
    RegTensor<float> x;
    RegTensor<float> xOdd;
    RegTensor<float> xEven;
    RegTensor<float> gamma;
    RegTensor<float> beta;
    RegTensor<float> mean;
    RegTensor<float> rstd;
    RegTensor<float> y;
    RegTensor<float> yOdd;
    RegTensor<float> yEven;
    MaskReg pregLoop;
    MaskReg pregMain = CreateMask<T1, AscendC::Reg::MaskPattern::ALL>();

    UnalignRegForLoad uSrc;
    UnalignRegForStore uDst;
    LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstd, rstdLocal);
    LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(mean, meanLocal);
    LoadUnAlignPre<T1>(uSrc, xLocal);
    for (uint16_t i = 0; i < static_cast<uint16_t>(rowsCount); i++) {
        LoadGammaAndBetaData<T2>(gamma, beta, gammaLocal, betaLocal, pregMain, i);
        if constexpr (IsSameType<T1, half>::value || IsSameType<T1, bfloat16_t>::value) {
            RegTensor<T1> xTmp;
            RegTensor<T1> yEvenTmp;
            RegTensor<T1> yOddTmp;
            RegTensor<T1> yTmp;
            for (uint16_t j = 0; j < loopCount; j++) {
                LoadUnAlign(xTmp, uSrc, xLocal, VL);
                Cast<float, T1, castTraitB162B32Even>(xEven, xTmp, pregMain);
                Cast<float, T1, castTraitB162B32Odd>(xOdd, xTmp, pregMain);
                VFInnerNormalize(xEven, mean, rstd, gamma, beta, yEven, pregMain);
                VFInnerNormalize(xOdd, mean, rstd, gamma, beta, yOdd, pregMain);
                CastB322B16InterleaveReg<T1>(yTmp, yEven, yOdd, pregMain);
                StoreUnAlign(yLocal, yTmp, uDst, VL);
            }
            uint32_t sreg0 = tailNum;
            for (uint16_t k = 0; k < tailLoop; k++) {
                pregLoop = UpdateMask<half>(sreg0);
                LoadUnAlign(xTmp, uSrc, xLocal, tailNum);
                Cast<float, T1, castTraitB162B32Even>(xEven, xTmp, pregLoop);
                Cast<float, T1, castTraitB162B32Odd>(xOdd, xTmp, pregLoop);
                VFInnerNormalize(xEven, mean, rstd, gamma, beta, yEven, pregLoop);
                VFInnerNormalize(xOdd, mean, rstd, gamma, beta, yOdd, pregLoop);
                CastB322B16InterleaveReg<T1>(yTmp, yEven, yOdd, pregLoop);
                StoreUnAlign(yLocal, yTmp, uDst, tailNum);
            }
            StoreUnAlignPost(yLocal, uDst, 0);
        } else {
            for (uint16_t j = 0; j < loopCount; j++) {
                LoadUnAlign(x, uSrc, xLocal, VL_FP32);
                VFInnerNormalize(x, mean, rstd, gamma, beta, y, pregMain);
                StoreUnAlign(yLocal, y, uDst, VL_FP32);
            }
            uint32_t sreg0 = tailNum;
            for (uint16_t k = 0; k < tailLoop; k++) {
                pregLoop = UpdateMask<float>(sreg0);
                LoadUnAlign(x, uSrc, xLocal, tailNum);
                VFInnerNormalize(x, mean, rstd, gamma, beta, y, pregLoop);
                StoreUnAlign(yLocal, y, uDst, tailNum);
            }
            StoreUnAlignPost(yLocal, uDst, 0);
        }
    }
}

// ======================= VFNormalizeAlign =======================

template <typename T1, typename T2>
__simd_vf__ inline void GroupNormV2NormalizeAlignVF(__ubuf__ T1* xLocal, __ubuf__ T2* gammaLocal,
                                                    __ubuf__ T2* betaLocal, __ubuf__ float* meanLocal,
                                                    __ubuf__ float* rstdLocal, __ubuf__ T1* yLocal, uint16_t rowsCount,
                                                    int32_t reduceCount, uint16_t loopCount, uint32_t reduceCountAlign)
{
    RegTensor<float> x;
    RegTensor<float> gamma;
    RegTensor<float> beta;
    RegTensor<float> mean;
    RegTensor<float> rstd;
    RegTensor<float> y;
    MaskReg pregLoop;
    MaskReg pregMain = CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstd, rstdLocal);
    LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(mean, meanLocal);
    for (uint16_t i = 0; i < rowsCount; i++) {
        uint32_t sreg0 = reduceCount;
        LoadGammaAndBetaData<T2>(gamma, beta, gammaLocal, betaLocal, pregMain, i);
        for (uint16_t j = 0; j < loopCount; j++) {
            pregLoop = UpdateMask<float>(sreg0);
            AddrReg xOff = CreateAddrReg<T1>(i, reduceCountAlign, j, static_cast<uint32_t>(VL_FP32));
            LoadInputDataAddrReg<T1>(x, xLocal, pregLoop, xOff);
            VFInnerNormalize(x, mean, rstd, gamma, beta, y, pregLoop);
            StoreOutputDataAddrReg<T1>(yLocal, y, pregLoop, xOff);
        }
    }
}

// ======================= ProcessMeanAndRstd =======================

template <typename T1>
__simd_vf__ inline void GroupNormV2ProcessMeanAndRstdVF(__ubuf__ T1* meanOutLocal, __ubuf__ float* meanLocal,
                                                        __ubuf__ T1* rstdOutLocal, __ubuf__ float* rstdLocal,
                                                        uint16_t loopCount, uint32_t curNumPerCore)
{
    uint32_t sreg0 = curNumPerCore;
    MaskReg pregLoop;
    RegTensor<float> mean;
    RegTensor<float> rstd;
    RegTensor<T1> meanOut;
    RegTensor<T1> rstdOut;
    for (uint16_t i = 0; i < loopCount; i++) {
        pregLoop = UpdateMask<float>(sreg0);
        AscendC::Reg::AddrReg arOff54 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(mean, meanLocal, arOff54);
        AscendC::Reg::AddrReg arOff55 = AscendC::Reg::CreateAddrReg<float>(i, VL_FP32);
        LoadAlign(rstd, rstdLocal, arOff55);
        Cast<T1, float, castTraitB322B16Even>(meanOut, mean, pregLoop);
        Cast<T1, float, castTraitB322B16Even>(rstdOut, rstd, pregLoop);
        AscendC::Reg::AddrReg arOff56 = AscendC::Reg::CreateAddrReg<T1>(i, VL_FP32);
        StoreAlign<T1, AscendC::Reg::StoreDist::DIST_PACK_B32>(meanOutLocal, meanOut, arOff56, pregLoop);

        AscendC::Reg::AddrReg arOff57 = AscendC::Reg::CreateAddrReg<T1>(i, VL_FP32);
        StoreAlign<T1, AscendC::Reg::StoreDist::DIST_PACK_B32>(rstdOutLocal, rstdOut, arOff57, pregLoop);
    }
}

} // namespace GroupNormV2

namespace GroupNormV2 {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::UnalignRegForLoad;
using AscendC::Reg::UnalignRegForStore;
static constexpr int32_t BLOCK_SIZE = Ops::Base::GetUbBlockSize();
static constexpr int32_t FOUR_BUF = 4;
static constexpr int32_t FLOAT_BYTE_SIZE = 4;
static constexpr int32_t FOUR_UNROLL = 4;
static constexpr int32_t HALF = 2;
static constexpr int32_t INDEX_0 = 0;
static constexpr int32_t INDEX_1 = 1;
static constexpr int32_t INDEX_2 = 2;
static constexpr int32_t INDEX_3 = 3;
static constexpr int32_t BASIC_NUM = 1024;
static constexpr int32_t GROUP_NUM = 8;
static constexpr int32_t MAX_ONCE_NUM_PER_CORE = 2048;
static constexpr float ZERO = 0.0f;
// VL_FP32, the cast traits and the LoadInputData / LoadGammaAndBetaData /
// StoreOutputData /

__aicore__ inline uint32_t CeilDiv(uint32_t x, uint32_t y)
{
    if (y > 0) {
        return (x + y - 1) / y;
    }
    return 0;
}

template <typename T>
__aicore__ inline uint32_t RoundUp(uint32_t x)
{
    uint32_t elemNum = BLOCK_SIZE / sizeof(T);
    return (x + elemNum - 1) / elemNum * elemNum;
}

template <typename T>
__aicore__ inline uint16_t GetVLSize()
{
    return Ops::Base::GetVRegSize() / sizeof(T);
}

template <typename T>
__aicore__ inline uint32_t RoundDown(uint32_t x)
{
    uint32_t elemNum = BLOCK_SIZE / sizeof(T);
    return (x / elemNum) * elemNum;
}

/*
  Welford update 阶段计算公式如下:
  count += 1
  delta = new_value - mean
  mean += (delta / count)
  delta2 = new_value - mean
  var += delta * delta2
  return count, mean, var
*/
template <typename T>
__aicore__ inline void VFWelfordParallelUpdate(__ubuf__ T* x1Local, __ubuf__ float* tmpMeanLocal,
                                               __ubuf__ float* tmpVarLocal, uint64_t curLoop, uint64_t calLen,
                                               float scale)
{
    if (curLoop == 0) {
        uint16_t loopCount = CeilDiv(calLen, VL_FP32);
        asc_vf_call<GroupNormV2InnerWelfordParallelUpdateWithInitVF<T>>(x1Local, tmpMeanLocal, tmpVarLocal, calLen,
                                                                        scale, loopCount);
    } else {
        uint16_t loopCount = CeilDiv(calLen, VL_FP32);
        asc_vf_call<GroupNormV2InnerWelfordParallelUpdateVF<T>>(x1Local, tmpMeanLocal, tmpVarLocal, calLen, scale,
                                                                loopCount);
    }
}

/*
  Welford Finalize对齐场景计算公式如下:
  finalize_mean = sum_fun(mean) / parallel_N
  finalize_delta = mean - finalize_mean
  finalize_delta_square = finalize_delta * finalize_delta
  M2_fixed = M2 + float(count) * finalize_delta_square
  finalize_std = sum_fun(M2_fixed) / float(parallel_N * count)

  welford采用二分累加计算mean和variance, 基本逻辑为:
  先将尾块折叠到整块上，整尾块vadd之后，做一次vcadd回刷到UB上，剩余整块直接vcadd回刷到UB上，最后对UB上的结果做完全二分对折
*/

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

__aicore__ inline void VFWelfordParallelFinalizeNonAlign(__ubuf__ float* meanLocal, __ubuf__ float* rstdLocal,
                                                         __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
                                                         __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount,
                                                         uint32_t dichotomyAddPower, uint32_t dichotomyAddK,
                                                         uint32_t dichotomyAddLastNum, uint32_t offset,
                                                         uint32_t tailSize, float reduceScale, float cnt, float eps)
{
    // 非对齐Welford
    // finalize阶段由于自身存在整尾块，二分折叠存在整尾块，会出现多种不同的场景，每个场景都有独立的VF
    uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
    uint32_t dichotomyAddReminderRoundUp = CeilDiv(dichotomyAddReminder, VL_FP32) * VL_FP32;
    if (tailSize >= dichotomyAddPower) {
        // welford整块大于等于二分累加整块（dichotomyAddReminder
        // 复用上方局部，与包装内取值一致）
        float tailCnt = cnt + float(1.0);
        float coeff = tailCnt / cnt;
        float tailCountScale = tailCnt * reduceScale;
        float countScale = cnt * reduceScale;

        uint16_t dichotomyAddReminderRealLoopCount = CeilDiv(dichotomyAddReminder, VL_FP32);
        uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
        uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
        uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;

        uint32_t welfordDiff = tailSize - dichotomyAddPower;
        uint16_t welfordDiffLoopCount = welfordDiff / VL_FP32;
        uint32_t welfordDiffReminder = welfordDiff - welfordDiffLoopCount * VL_FP32;
        uint32_t welfordDiffReminderAlign = welfordDiffReminder == 0 ? 0 : VL_FP32;
        uint16_t welfordReminderLoopCount = welfordDiffReminderAlign / VL_FP32;

        uint32_t dichotomyAddReminderAfterSplit = dichotomyAddReminder - welfordDiffLoopCount * VL_FP32 -
                                                  welfordDiffReminderAlign;
        uint16_t dichotomyAddReminderLoopCount = CeilDiv(dichotomyAddReminderAfterSplit, VL_FP32);
        asc_vf_call<GroupNormV2WelfordParallelFinalizeNonAlignSituation1VF>(
            meanLocal, rstdLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, dichotomyAddReminder,
            dichotomyAddReminderRealLoopCount, dichotomyAddReminderLoopCount, dichotomyAddPowerLoopCount,
            dichotomyAddPower, innerLoopCountOrigin, dichotomyAddK, dichotomyAddLastNum, offset, welfordDiffLoopCount,
            welfordDiffReminder, welfordDiffReminderAlign, welfordReminderLoopCount, tailCnt, coeff, tailCountScale,
            countScale, reduceScale, cnt, eps);
        return;
    }
    if (tailSize <= dichotomyAddReminderRoundUp) {
        // welford整块小于二分累加整块，并且小于等于二分累加尾块向上对齐（dichotomyAddReminder
        // 复用上方局部）
        float tailCnt = cnt + float(1.0);
        float coeff = tailCnt / cnt;
        float tailCountScale = tailCnt * reduceScale;
        float countScale = cnt * reduceScale;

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
        asc_vf_call<GroupNormV2WelfordParallelFinalizeNonAlignSituation2VF>(
            meanLocal, rstdLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, dichotomyAddReminder,
            dichotomyAddReminderRealLoopCount, dichotomyAddReminderLoopCount, dichotomyAddPowerLoopCount,
            dichotomyAddPower, innerLoopCountOrigin, dichotomyAddK, dichotomyAddLastNum, offset, welfordDiffLoopCount,
            welfordDiffReminder, welfordDiffReminderAlign, welfordReminderLoopCount, tailCnt, coeff, tailCountScale,
            countScale, reduceScale, cnt, eps);
        return;
    }
    // 场景3：welford整块小于二分累加整块，并且大于二分累加尾块向上对齐
    // （dichotomyAddReminder 复用上方局部；roundUp 按包装内 uint16
    // 循环计数截断语义另名计算）
    float tailCnt = cnt + float(1.0);
    float coeff = tailCnt / cnt;
    float tailCountScale = tailCnt * reduceScale;
    float countScale = cnt * reduceScale;

    // 二分累加
    uint16_t dichotomyAddReminderLoopCount = CeilDiv(dichotomyAddReminder, VL_FP32);
    uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
    uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
    uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;
    uint32_t dichotomyAddReminderRoundUpSplit = dichotomyAddReminderLoopCount * VL_FP32;

    uint32_t welfordDiff = tailSize - dichotomyAddReminderRoundUpSplit;
    uint16_t welfordDiffLoopCount = welfordDiff / VL_FP32;
    uint32_t welfordDiffReminder = welfordDiff - welfordDiffLoopCount * VL_FP32;
    uint32_t welfordDiffReminderAlign = welfordDiffReminder == 0 ? 0 : VL_FP32;
    uint16_t welfordReminderLoopCount = welfordDiffReminderAlign / VL_FP32;
    uint16_t dichotomyAddPowerRemainLoopCount = dichotomyAddPowerLoopCount - dichotomyAddReminderLoopCount -
                                                welfordDiffLoopCount - welfordReminderLoopCount;
    uint32_t dichotomyAddPowerOffset = dichotomyAddReminderRoundUpSplit + welfordDiffLoopCount * VL_FP32 +
                                       welfordDiffReminderAlign;

    asc_vf_call<GroupNormV2WelfordParallelFinalizeNonAlignSituation3VF>(
        meanLocal, rstdLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, dichotomyAddReminder,
        dichotomyAddReminderLoopCount, dichotomyAddReminderRoundUpSplit, dichotomyAddPowerLoopCount, dichotomyAddPower,
        innerLoopCountOrigin, dichotomyAddK, dichotomyAddLastNum, offset, welfordDiffLoopCount, welfordDiffReminder,
        welfordDiffReminderAlign, welfordReminderLoopCount, dichotomyAddPowerRemainLoopCount, dichotomyAddPowerOffset,
        tailCnt, coeff, tailCountScale, countScale, reduceScale, cnt, eps);
}

__aicore__ inline void VFWelfordParallelFinalize(__ubuf__ float* meanLocal, __ubuf__ float* rstdLocal,
                                                 __ubuf__ float* tmpMeanLocal, __ubuf__ float* tmpVarLocal,
                                                 __ubuf__ float* dichotomyAddLocal, uint32_t reduceCount,
                                                 uint32_t dichotomyAddPower, uint32_t dichotomyAddK,
                                                 uint32_t dichotomyAddLastNum, uint32_t offset, uint32_t tailSize,
                                                 float reduceScale, float scale, float cnt, float eps,
                                                 bool welfordAlign)
{
    if (welfordAlign) {
        uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
        uint16_t dichotomyAddReminderLoopCount = CeilDiv(dichotomyAddReminder, VL_FP32);
        uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
        uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
        uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;
        asc_vf_call<GroupNormV2WelfordParallelFinalizeAlignVF>(
            meanLocal, rstdLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal, dichotomyAddReminder,
            dichotomyAddReminderLoopCount, dichotomyAddPowerLoopCount, dichotomyAddPower, innerLoopCountOrigin,
            dichotomyAddK, dichotomyAddLastNum, offset, reduceScale, scale, cnt, eps);
    } else {
        cnt = cnt - 1;
        VFWelfordParallelFinalizeNonAlign(meanLocal, rstdLocal, tmpMeanLocal, tmpVarLocal, dichotomyAddLocal,
                                          reduceCount, dichotomyAddPower, dichotomyAddK, dichotomyAddLastNum, offset,
                                          tailSize, reduceScale, cnt, eps);
    }
}

template <typename T>
__aicore__ inline void CalMeanAndRstd(__ubuf__ T* xLocal, __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal,
                                      __ubuf__ float* dichotomyAddLocal, uint16_t numPerCoreProcess,
                                      uint32_t dichotomyAddPower, uint32_t dichotomyAddK, uint32_t dichotomyAddLastNum,
                                      uint64_t reduceCount, float scale, float eps)
{
    if (dichotomyAddPower >= VL_FP32) {
        uint32_t dichotomyAddReminder = reduceCount - dichotomyAddPower;
        uint16_t dichotomyAddReminderLoopCount = CeilDiv(dichotomyAddReminder, VL_FP32);
        uint16_t dichotomyAddPowerLoopCount = dichotomyAddPower / VL_FP32;
        uint32_t tmpReduceCount = dichotomyAddPower / VL_FP32;
        uint16_t innerLoopCountOrigin = tmpReduceCount / VL_FP32;
        uint32_t elemNumAlign = RoundUp<T>(reduceCount);
        asc_vf_call<GroupNormV2CalMeanAndRstdByDichotomyAddVF<T>>(
            xLocal, meanLocal, rstdLocal, dichotomyAddLocal, numPerCoreProcess, dichotomyAddReminder,
            dichotomyAddReminderLoopCount, dichotomyAddPowerLoopCount, dichotomyAddPower, innerLoopCountOrigin,
            dichotomyAddK, dichotomyAddLastNum, elemNumAlign, scale, eps);
        return;
    }
    // R轴小于64
    uint32_t elemNumAlign = RoundUp<T>(reduceCount);
    asc_vf_call<GroupNormV2CalMeanAndRstdSpecialVF<T>>(xLocal, meanLocal, rstdLocal, numPerCoreProcess, elemNumAlign,
                                                       reduceCount, scale, eps);
}

template <typename T1, typename T2>
__aicore__ inline void VFNormalizeUnAlign(__ubuf__ T1* xLocal, __ubuf__ T2* gammaLocal, __ubuf__ T2* betaLocal,
                                          __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ T1* yLocal,
                                          uint32_t rowsCount, int32_t reduceCount)
{
    uint16_t VL = GetVLSize<T1>();
    uint16_t loopCount = reduceCount / VL;
    uint16_t tailNum = reduceCount - loopCount * VL;
    uint16_t tailLoop = CeilDiv(tailNum, VL);
    asc_vf_call<GroupNormV2NormalizeUnAlignVF<T1, T2>>(xLocal, gammaLocal, betaLocal, meanLocal, rstdLocal, yLocal,
                                                       rowsCount, loopCount, tailNum, tailLoop, VL);
}

template <typename T1, typename T2>
__aicore__ inline void VFNormalizeAlign(__ubuf__ T1* xLocal, __ubuf__ T2* gammaLocal, __ubuf__ T2* betaLocal,
                                        __ubuf__ float* meanLocal, __ubuf__ float* rstdLocal, __ubuf__ T1* yLocal,
                                        uint16_t rowsCount, int32_t reduceCount)
{
    uint16_t loopCount = CeilDiv(reduceCount, VL_FP32);
    uint32_t reduceCountAlign = RoundUp<T1>(reduceCount);
    asc_vf_call<GroupNormV2NormalizeAlignVF<T1, T2>>(xLocal, gammaLocal, betaLocal, meanLocal, rstdLocal, yLocal,
                                                     rowsCount, reduceCount, loopCount, reduceCountAlign);
}

template <typename T>
__aicore__ inline void CopyGammaAndBeta2UB(const GlobalTensor<T>& gammaGm, const GlobalTensor<T>& betaGm,
                                           const LocalTensor<T>& gammaTensor, const LocalTensor<T>& betaTensor,
                                           const uint16_t blockCount, const uint32_t copyLen, bool hasGamma = true,
                                           bool hasBeta = true)
{
    int32_t copyLenAlign = RoundUp<T>(copyLen);
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = true;
    padParams.paddingValue = static_cast<T>(0.0);
    padParams.rightPadding = 0;
    padParams.rightPadding = copyLenAlign - copyLen;

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = blockCount;
    dataCopyParams.blockLen = copyLen * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;

    if (hasGamma) {
        DataCopyPad(gammaTensor, gammaGm, dataCopyParams, padParams);
    }
    if (hasBeta) {
        DataCopyPad(betaTensor, betaGm, dataCopyParams, padParams);
    }
}

template <typename T>
__aicore__ inline void CopyX2UB(const GlobalTensor<T>& inputGm, const LocalTensor<T>& inputTensor,
                                const uint16_t blockCount, const uint32_t copyLen)
{
    int32_t copyLenAlign = RoundUp<T>(copyLen);
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = true;
    padParams.paddingValue = static_cast<T>(0.0);
    padParams.rightPadding = copyLenAlign - copyLen;

    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = blockCount;
    dataCopyParams.blockLen = copyLen * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPad(inputTensor, inputGm, dataCopyParams, padParams);
}

template <typename T>
__aicore__ inline void CopyMeanAndRstd2Gm(const GlobalTensor<T>& meanGm, const GlobalTensor<T>& rstdGm,
                                          const LocalTensor<T>& meanTensor, const LocalTensor<T>& rstdTensor,
                                          const uint16_t blockCount, const uint32_t copyLen)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = blockCount;
    dataCopyParams.blockLen = copyLen * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPad(meanGm, meanTensor, dataCopyParams);
    DataCopyPad(rstdGm, rstdTensor, dataCopyParams);
}

template <typename T1>
__aicore__ inline void ProcessMeanAndRstd(LocalTensor<float>& meanTensor, LocalTensor<T1>& meanOutTensor,
                                          GlobalTensor<T1>& meanGm, LocalTensor<float>& rstdTensor,
                                          LocalTensor<T1>& rstdOutTensor, GlobalTensor<T1>& rstdGm, uint64_t gmOffset,
                                          uint32_t curNumPerCore)
{
    if constexpr (IsSameType<T1, float>::value) {
        CopyMeanAndRstd2Gm<float>(meanGm[gmOffset], rstdGm[gmOffset], meanTensor, rstdTensor, 1, curNumPerCore);
    } else {
        __ubuf__ T1* meanOutLocal = (__ubuf__ T1*)meanOutTensor.GetPhyAddr();
        __ubuf__ float* meanLocal = (__ubuf__ float*)meanTensor.GetPhyAddr();
        __ubuf__ T1* rstdOutLocal = (__ubuf__ T1*)rstdOutTensor.GetPhyAddr();
        __ubuf__ float* rstdLocal = (__ubuf__ float*)rstdTensor.GetPhyAddr();
        uint16_t loopCount = CeilDiv(curNumPerCore, VL_FP32);
        asc_vf_call<GroupNormV2ProcessMeanAndRstdVF<T1>>(meanOutLocal, meanLocal, rstdOutLocal, rstdLocal, loopCount,
                                                         curNumPerCore);
        event_t eventIdVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventIdVToMte3);
        CopyMeanAndRstd2Gm<T1>(meanGm[gmOffset], rstdGm[gmOffset], meanOutTensor, rstdOutTensor, 1, curNumPerCore);
    }
}

template <typename T>
__aicore__ inline void CopyY2Gm(const GlobalTensor<T>& yGm, const LocalTensor<T>& yTensor, uint16_t blockCount,
                                const uint32_t copyLen)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = blockCount;
    dataCopyParams.blockLen = copyLen * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = 0;
    DataCopyPad(yGm, yTensor, dataCopyParams);
}

} // namespace GroupNormV2

#endif
