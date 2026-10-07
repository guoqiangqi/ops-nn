/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file rms_norm_dynamic_mx_quant_vf.h
 * \brief RmsNormDynamicMxQuant 的 SIMD VF 计算段（__simd_vf__）。
 *
 */

#ifndef RMS_NORM_DYNAMIC_MX_QUANT_VF_H_
#define RMS_NORM_DYNAMIC_MX_QUANT_VF_H_

#include "kernel_operator.h"
#include "../rms_norm_dynamic_mx_quant_common.h"

namespace RmsNormDynamicMxQuantNs {

// ---------------------------------------------------------------------------
// ==== Ascend960/950 架构融合指令辅助（__simd_callee__ 960Callee）====
// 以下 callee 函数体 = master 原 960 分支内容逐字搬入；
// 调用点保留 #if/#else 结构，950（A5）路径逐字不变
// ---------------------------------------------------------------------------

// 960 ScaleOCP：sharedExp/scaleValue 计算（bf16 乘法指数叠加 + E8m0 cast，
// 替代 950 Compare/Select/Sub/ShiftRights/Select 链）
__simd_callee__ inline void RmsNormDynMxQuantScaleExp960Callee(RegTensor<uint16_t>& sharedExp,
                                                               RegTensor<uint16_t>& vdMaxExp,
                                                               RegTensor<uint16_t>& maxExpValue,
                                                               RegTensor<uint16_t>& scaleValue, MaskReg& preMaskScale)
{
    AscendC::Reg::Mul<bfloat16_t>((AscendC::Reg::RegTensor<bfloat16_t>&)sharedExp,
                                  (AscendC::Reg::RegTensor<bfloat16_t>&)vdMaxExp,
                                  (AscendC::Reg::RegTensor<bfloat16_t>&)maxExpValue, preMaskScale);
    AscendC::Reg::Cast<fp8_e8m0_t, bfloat16_t, castTraitBf16ToE8m0>((AscendC::Reg::RegTensor<fp8_e8m0_t>&)scaleValue,
                                                                    (AscendC::Reg::RegTensor<bfloat16_t>&)sharedExp,
                                                                    preMaskScale);
}

// 960 Y 计算（YOneRow/YOneLoop/YMultiLoop 共用）：gamma Load 前移；
// hasInputBeta 用 Move(beta)+MulAddDst<ZEROING>，否则 Mul+Mul<ZEROING>
template <typename T_GAMMA, bool hasInputBeta>
__simd_callee__ inline void RmsNormDynMxQuantYGammaBeta960Callee(__ubuf__ T_GAMMA* gammaAddr,
                                                                 __ubuf__ T_GAMMA* betaAddr, RegTensor<float>& gammaReg,
                                                                 RegTensor<float>& betaReg, RegTensor<float>& xRstdReg,
                                                                 RegTensor<float>& xReg, RegTensor<float>& RstdReg,
                                                                 RegTensor<float>& yReg, MaskReg& pregMask,
                                                                 uint32_t gammaElemOffset)
{
    LoadTensorForDtypeT<T_GAMMA>(gammaAddr, gammaReg, pregMask, gammaElemOffset);
    if constexpr (hasInputBeta) {
        LoadTensorForDtypeT<T_GAMMA>(betaAddr, betaReg, pregMask, gammaElemOffset);
        Mul(xRstdReg, xReg, RstdReg, pregMask);
        Move(yReg, betaReg);
        MulAddDst<float, MaskMergeMode::ZEROING>(yReg, xRstdReg, gammaReg, pregMask);
    } else {
        Mul(yReg, xReg, RstdReg, pregMask);
        Mul<float, MaskMergeMode::ZEROING>(yReg, yReg, gammaReg, pregMask);
    }
}

template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode, typename T1, typename T2>
__simd_vf__ inline void RmsNormDynMxQuantDataVF(__ubuf__ T1* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
                                                __ubuf__ int8_t* outLocalAddr, uint16_t loopNum,
                                                uint16_t elementAfterReduce)
{
    AscendC::Reg::MaskReg dataMask1;
    AscendC::Reg::MaskReg dataMask2;
    AscendC::Reg::MaskReg dataMask3;
    AscendC::Reg::MaskReg dataMask4;
    AscendC::Reg::MaskReg dataMask5;
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<uint16_t> halfScaleForMul;
    AscendC::Reg::RegTensor<float> floatScaleForMul;
    AscendC::Reg::RegTensor<T1> vdExp0;
    AscendC::Reg::RegTensor<T1> vdExp1;
    AscendC::Reg::RegTensor<float> vdExp0FP32Zero;
    AscendC::Reg::RegTensor<float> vdExp0FP32One;
    AscendC::Reg::RegTensor<float> vdExp1FP32Zero;
    AscendC::Reg::RegTensor<float> vdExp1FP32One;
    AscendC::Reg::RegTensor<T2> vdExp0FP8Zero;
    AscendC::Reg::RegTensor<T2> vdExp0FP8One;
    AscendC::Reg::RegTensor<T2> vdExp1FP8Zero;
    AscendC::Reg::RegTensor<T2> vdExp1FP8One;
    dataMask1 = AscendC::Reg::CreateMask<T1>();
    dataMask2 = AscendC::Reg::CreateMask<T1>();
    dataMask3 = AscendC::Reg::CreateMask<T1>();
    dataMask4 = AscendC::Reg::CreateMask<T1>();
    dataMask5 = AscendC::Reg::CreateMask<T2>();
    for (uint16_t i = 0; i < loopNum; i++) {
        AscendC::Reg::LoadAlign<T1, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * NUM_TWO);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_E2B_B16>(halfScaleForMul, halfScaleLocalAddr,
                                                                      elementAfterReduce);
        if constexpr (IsSameType<T1, half>::value) {
            AscendC::Reg::Cast<float, T1, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
            AscendC::Reg::Cast<float, T1, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
            AscendC::Reg::Cast<float, bfloat16_t, castTraitZero>(
                floatScaleForMul, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
            AscendC::Reg::Mul(vdExp0FP32Zero, vdExp0FP32Zero, floatScaleForMul, dataMask3);
            AscendC::Reg::Mul(vdExp0FP32One, vdExp0FP32One, floatScaleForMul, dataMask4);

            AscendC::Reg::Cast<float, T1, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask1);
            AscendC::Reg::Cast<float, T1, castTraitOne>(vdExp1FP32One, vdExp1, dataMask1);
            AscendC::Reg::Mul(vdExp1FP32Zero, vdExp1FP32Zero, floatScaleForMul, dataMask3);
            AscendC::Reg::Mul(vdExp1FP32One, vdExp1FP32One, floatScaleForMul, dataMask4);

        } else {
            AscendC::Reg::Mul(vdExp0, vdExp0, (AscendC::Reg::RegTensor<T1>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Mul(vdExp1, vdExp1, (AscendC::Reg::RegTensor<T1>&)halfScaleForMul, dataMask1);

            AscendC::Reg::Cast<float, T1, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
            AscendC::Reg::Cast<float, T1, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
            AscendC::Reg::Cast<float, T1, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask2);
            AscendC::Reg::Cast<float, T1, castTraitOne>(vdExp1FP32One, vdExp1, dataMask2);
        }
        AscendC::Reg::Cast<T2, float, castTrait32to80>(vdExp0FP8Zero, vdExp0FP32Zero, dataMask3);
        AscendC::Reg::Cast<T2, float, castTrait32to82>(vdExp0FP8One, vdExp0FP32One, dataMask3);
        AscendC::Reg::Cast<T2, float, castTrait32to81>(vdExp1FP8Zero, vdExp1FP32Zero, dataMask4);
        AscendC::Reg::Cast<T2, float, castTrait32to83>(vdExp1FP8One, vdExp1FP32One, dataMask4);

        AscendC::Reg::Add((AscendC::Reg::RegTensor<uint8_t>&)vdExp0FP8Zero,
                          (AscendC::Reg::RegTensor<uint8_t>&)vdExp0FP8Zero,
                          (AscendC::Reg::RegTensor<uint8_t>&)vdExp0FP8One, dataMask5);
        AscendC::Reg::Add((AscendC::Reg::RegTensor<uint8_t>&)vdExp0FP8Zero,
                          (AscendC::Reg::RegTensor<uint8_t>&)vdExp0FP8Zero,
                          (AscendC::Reg::RegTensor<uint8_t>&)vdExp1FP8Zero, dataMask5);
        AscendC::Reg::Add((AscendC::Reg::RegTensor<uint8_t>&)vdExp0FP8Zero,
                          (AscendC::Reg::RegTensor<uint8_t>&)vdExp0FP8Zero,
                          (AscendC::Reg::RegTensor<uint8_t>&)vdExp1FP8One, dataMask5);

        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_NORM_B8>(
            outLocalAddr, (AscendC::Reg::RegTensor<int8_t>&)vdExp0FP8Zero, OUT_ALL, dataMask5);
    }
}

template <typename T>
__simd_vf__ inline void RmsNormDynMxQuantMaxExpOCPVF(__ubuf__ T* srcAddr, __ubuf__ uint16_t* maxExpAddr,
                                                     uint32_t totalCountInUB, uint16_t loopNum,
                                                     uint16_t elementAfterReduce)
{
    AscendC::Reg::RegTensor<T> vdExp0;
    AscendC::Reg::RegTensor<T> vdExp1;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16;
    AscendC::Reg::RegTensor<uint16_t> vdExpSelect0;
    AscendC::Reg::RegTensor<uint16_t> vdExpSelect1;
    AscendC::Reg::RegTensor<uint16_t> vdExpExtract0;
    AscendC::Reg::RegTensor<uint16_t> vdExpExtract1;

    AscendC::Reg::RegTensor<uint16_t> expMaskBF16;
    AscendC::Reg::Duplicate(expMaskBF16, MAX_EXP_FOR_BF16);

    AscendC::Reg::RegTensor<uint16_t> invalidMaskFP16;
    AscendC::Reg::Duplicate(invalidMaskFP16, INVALID_FLOAT16);
    AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
    AscendC::Reg::MaskReg scaleMask1;
    AscendC::Reg::MaskReg scaleMask2;
    AscendC::Reg::MaskReg invalidDataMask0;
    AscendC::Reg::MaskReg invalidDataMask1;
    AscendC::Reg::UnalignRegForStore u1;
    for (uint16_t i = 0; i < loopNum; i++) {
        scaleMask1 = AscendC::Reg::UpdateMask<T>(totalCountInUB);
        scaleMask2 = AscendC::Reg::UpdateMask<T>(totalCountInUB);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * NUM_TWO);
        if constexpr (IsSameType<T, half>::value) {
            AscendC::Reg::And(vdExpSelect0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, invalidMaskFP16, scaleMask1);
            AscendC::Reg::And(vdExpSelect1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, invalidMaskFP16, scaleMask1);
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask0, vdExpSelect0, invalidMaskFP16, scaleMask1);
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask1, vdExpSelect1, invalidMaskFP16, scaleMask1);
            AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, scaleMask1);
            AscendC::Reg::Cast<bfloat16_t, T, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, scaleMask1);
            AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0BF16, expMaskBF16, scaleMask1);
            AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1BF16, expMaskBF16, scaleMask1);
            AscendC::Reg::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
            AscendC::Reg::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
        } else {
            AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, expMaskBF16, scaleMask1);
            AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, expMaskBF16, scaleMask1);
        }

        AscendC::Reg::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, scaleMask1);
        AscendC::Reg::ReduceDataBlock<AscendC::Reg::ReduceType::MAX>(vdMaxExp, vdMaxExp, scaleMask1);

        AscendC::Reg::StoreUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(maxExpAddr, vdMaxExp, u1,
                                                                                          elementAfterReduce);
    }
    AscendC::Reg::StoreUnAlignPost(maxExpAddr, u1, 0);
}

template <typename T2>
__simd_vf__ inline void RmsNormDynMxQuantScaleOCPVF(__ubuf__ uint16_t* maxExpAddr, __ubuf__ uint16_t* mxScaleLocalAddr,
                                                    __ubuf__ uint16_t* halfScaleLocalAddr, uint32_t totalScaleInUB,
                                                    uint16_t loopNumScale, uint16_t dtypeEmax)
{
    AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
    AscendC::Reg::MaskReg cmpResult;
    AscendC::Reg::RegTensor<uint16_t> expMask;
    AscendC::Reg::MaskReg zeroMask;
    AscendC::Reg::MaskReg preMaskScale;
    AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_BF16);
    AscendC::Reg::RegTensor<uint16_t> maxExpValue;
    AscendC::Reg::Duplicate(maxExpValue, dtypeEmax);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::Duplicate(maxExpValue, static_cast<uint16_t>(BF16_ONE - dtypeEmax));
#endif
    AscendC::Reg::RegTensor<uint16_t> sharedExp;
    AscendC::Reg::RegTensor<uint16_t> scaleValue;
    AscendC::Reg::RegTensor<uint16_t> scaleBias;
    AscendC::Reg::Duplicate(scaleBias, BF16_EXP_BIAS);
    AscendC::Reg::RegTensor<uint16_t> halfScale;
    AscendC::Reg::RegTensor<uint16_t> fp8NanRegTensor;
    AscendC::Reg::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8);
    AscendC::Reg::RegTensor<uint16_t> zeroRegTensor;
    AscendC::Reg::Duplicate(zeroRegTensor, 0);
    AscendC::Reg::RegTensor<uint16_t> nanRegTensor;
    AscendC::Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION);
    AscendC::Reg::MaskReg invalidDataMask;
    AscendC::Reg::MaskReg specialDataMask;
    AscendC::Reg::RegTensor<uint16_t> specialExpRegTensor;
    AscendC::Reg::Duplicate(specialExpRegTensor, SPECIAL_EXP_THRESHOLD);
    for (uint16_t i = 0; i < loopNumScale; i++) {
        preMaskScale = AscendC::Reg::UpdateMask<uint16_t>(totalScaleInUB);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(vdMaxExp, maxExpAddr, VL_B16);
        AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale); // INF/NAN
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        RmsNormDynMxQuantScaleExp960Callee(sharedExp, vdMaxExp, maxExpValue, scaleValue, preMaskScale);
#else
        AscendC::Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);

        AscendC::Reg::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);

        AscendC::Reg::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
        AscendC::Reg::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);

        AscendC::Reg::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);

#endif
        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B16>(mxScaleLocalAddr, scaleValue, VL_B16 / NUM_TWO,
                                                                         preMaskScale);

        AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, sharedExp, zeroRegTensor, preMaskScale);
        AscendC::Reg::Compare<uint16_t, CMPMODE::EQ>(specialDataMask, sharedExp, scaleBias, preMaskScale);
        AscendC::Reg::Sub(halfScale, scaleBias, sharedExp, preMaskScale);
        AscendC::Reg::Select<uint16_t>(halfScale, halfScale, nanRegTensor, cmpResult);
        AscendC::Reg::Select<uint16_t>(halfScale, halfScale, zeroRegTensor, zeroMask);
        AscendC::Reg::Select<uint16_t>(halfScale, specialExpRegTensor, halfScale, specialDataMask);

        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(halfScaleLocalAddr, halfScale,
                                                                                        VL_B16, preMaskScale);
    }
}

template <typename T>
__simd_vf__ inline void RmsNormDynMxQuantMaxExpCuBLASVF(__ubuf__ T* srcAddr, __ubuf__ uint16_t* maxExpAddr,
                                                        uint32_t totalCountInUB, uint16_t loopNum,
                                                        uint16_t elementAfterReduce)
{
    AscendC::Reg::RegTensor<T> vdExp0;
    AscendC::Reg::RegTensor<T> vdExp1;
    AscendC::Reg::RegTensor<uint16_t> absMask16Bit;
    AscendC::Reg::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
    AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
    AscendC::Reg::MaskReg scaleMask1;
    AscendC::Reg::UnalignRegForStore u1;
    for (uint16_t i = 0; i < loopNum; i++) {
        scaleMask1 = AscendC::Reg::UpdateMask<T>(totalCountInUB);
        AscendC::Reg::LoadAlign<T, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * NUM_TWO);
        AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)vdExp0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0,
                          absMask16Bit, scaleMask1);
        AscendC::Reg::And((AscendC::Reg::RegTensor<uint16_t>&)vdExp1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1,
                          absMask16Bit, scaleMask1);
        AscendC::Reg::Max(vdMaxExp, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0,
                          (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, scaleMask1);
        AscendC::Reg::ReduceDataBlock<AscendC::Reg::ReduceType::MAX>(vdMaxExp, vdMaxExp, scaleMask1);
        AscendC::Reg::StoreUnAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(maxExpAddr, vdMaxExp, u1,
                                                                                          elementAfterReduce);
    }
    AscendC::Reg::StoreUnAlignPost(maxExpAddr, u1, 0);
}

template <typename T1, typename T2>
__simd_vf__ inline void RmsNormDynMxQuantScaleCuBLASVF(__ubuf__ uint16_t* maxExpAddr,
                                                       __ubuf__ uint16_t* mxScaleLocalAddr,
                                                       __ubuf__ uint16_t* halfScaleLocalAddr, uint16_t loopNumScale4NV,
                                                       uint32_t dtypeMax)
{
    constexpr uint32_t zeroForAll = 0x00000000;
    constexpr uint32_t Exp254 = 0x000000fe;
    constexpr uint32_t halfForMan = 0x00400000;

    AscendC::Reg::RegTensor<uint16_t> max16;
    AscendC::Reg::RegTensor<uint16_t> expOut;
    AscendC::Reg::RegTensor<uint16_t> recExpOut;
    AscendC::Reg::RegTensor<uint32_t> max32;
    AscendC::Reg::RegTensor<uint32_t> exp32;
    AscendC::Reg::RegTensor<uint32_t> man32;
    AscendC::Reg::RegTensor<uint32_t> expAddOne32;
    AscendC::Reg::RegTensor<uint32_t> extractExp;
    AscendC::Reg::RegTensor<uint32_t> halfScale;
    AscendC::Reg::RegTensor<uint32_t> invMax;
    AscendC::Reg::RegTensor<uint32_t> manMaskFP32;
    AscendC::Reg::RegTensor<uint32_t> expMask;
    AscendC::Reg::RegTensor<uint32_t> zeroRegTensor32;
    AscendC::Reg::RegTensor<uint32_t> scaleBias;
    AscendC::Reg::RegTensor<uint32_t> nanRegTensor;
    AscendC::Reg::RegTensor<uint32_t> fp8NanRegTensor;

    AscendC::Reg::MaskReg cmpResult;
    AscendC::Reg::MaskReg zeroMask;
    AscendC::Reg::MaskReg p0;
    AscendC::Reg::MaskReg p1;
    AscendC::Reg::MaskReg p2;
    AscendC::Reg::MaskReg preMaskScale;
    AscendC::Reg::MaskReg maskHalf;
    AscendC::Reg::Duplicate(invMax, dtypeMax);
    AscendC::Reg::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
    AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_FP32);
    AscendC::Reg::Duplicate(zeroRegTensor32, 0);
    AscendC::Reg::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
    AscendC::Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
    AscendC::Reg::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);
    preMaskScale = AscendC::Reg::CreateMask<uint32_t>();
    maskHalf = AscendC::Reg::CreateMask<uint16_t>();
    for (uint16_t i = 0; i < loopNumScale4NV; i++) {
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_UNPACK_B16>(max16, maxExpAddr, VL_FP32);

        AscendC::Reg::Cast<float, T1, castTraitHalf2Float>((AscendC::Reg::RegTensor<float>&)max32,
                                                           (AscendC::Reg::RegTensor<T1>&)max16, preMaskScale);
        AscendC::Reg::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
        AscendC::Reg::Compare<uint32_t, CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);

        AscendC::Reg::Mul((AscendC::Reg::RegTensor<float>&)max32, (AscendC::Reg::RegTensor<float>&)max32,
                          (AscendC::Reg::RegTensor<float>&)invMax, preMaskScale);
        AscendC::Reg::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
        AscendC::Reg::And(man32, max32, manMaskFP32, preMaskScale);

        AscendC::Reg::Compares<uint32_t, CMPMODE::GT>(p0, exp32, zeroForAll, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(p1, exp32, Exp254, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::GT>(p2, man32, zeroForAll, preMaskScale);
        AscendC::Reg::And(p0, p0, p1, preMaskScale);
        AscendC::Reg::And(p0, p0, p2, preMaskScale);

        AscendC::Reg::Compares<uint32_t, CMPMODE::EQ>(p1, exp32, zeroForAll, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::GT>(p2, man32, halfForMan, preMaskScale);
        AscendC::Reg::And(p1, p1, p2, preMaskScale);
        AscendC::Reg::Or(p0, p0, p1, preMaskScale);

        AscendC::Reg::Adds(expAddOne32, exp32, 1, preMaskScale);
        AscendC::Reg::Select(extractExp, expAddOne32, exp32, p0);
        AscendC::Reg::Select<uint32_t>(extractExp, extractExp, fp8NanRegTensor, cmpResult);
        AscendC::Reg::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
        AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(expOut, extractExp);

        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B16>(mxScaleLocalAddr, expOut, VL_FP32 / NUM_TWO,
                                                                         maskHalf);

        AscendC::Reg::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
        AscendC::Reg::Sub(halfScale, scaleBias, extractExp, preMaskScale);
        AscendC::Reg::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
        AscendC::Reg::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
        AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(recExpOut, halfScale);

        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE>(halfScaleLocalAddr, recExpOut,
                                                                                        VL_FP32, maskHalf);
    }
}

template <typename T1, typename T2, AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__simd_vf__ inline void RmsNormDynMxQuantDataFP4GeneralVF(__ubuf__ T1* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
                                                          __ubuf__ int8_t* outLocalAddr, uint32_t totalCountInUB,
                                                          uint16_t loopNum)
{
    AscendC::Reg::MaskReg dataMask1;
    AscendC::Reg::RegTensor<uint16_t> halfScaleForMul;
    AscendC::Reg::RegTensor<T1> vdExp0;
    AscendC::Reg::RegTensor<T1> vdExp1;

    AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16;

    AscendC::Reg::RegTensor<T2> vdExp0FP4;
    AscendC::Reg::RegTensor<T2> vdExp1FP4;

    for (uint16_t i = 0; i < loopNum; i++) {
        dataMask1 = AscendC::Reg::UpdateMask<T1>(totalCountInUB);
        AscendC::Reg::LoadAlign<T1, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * NUM_TWO);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_E2B_B16>(halfScaleForMul, halfScaleLocalAddr,
                                                                      VL_BLOCK_NUM);

        if constexpr (IsSameType<T1, half>::value) {
            if constexpr (roundMode == RoundMode::CAST_RINT) {
                FP16Convert<T2>(vdExp0, vdExp0, dataMask1);
                FP16Convert<T2>(vdExp1, vdExp1, dataMask1);
            }
            AscendC::Reg::Cast<bfloat16_t, T1, castTraitHalf2Bf16RM<toBf16RoundMode>>(vdExp0BF16, vdExp0, dataMask1);
            AscendC::Reg::Cast<bfloat16_t, T1, castTraitHalf2Bf16RM<toBf16RoundMode>>(vdExp1BF16, vdExp1, dataMask1);
            AscendC::Reg::Mul(vdExp0BF16, vdExp0BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Mul(vdExp1BF16, vdExp1BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Interleave(vdExp0BF16, vdExp1BF16, vdExp0BF16, vdExp1BF16);
            AscendC::Reg::Cast<T2, bfloat16_t, castTraitRM<roundMode>>(vdExp0FP4, vdExp0BF16, dataMask1);
            AscendC::Reg::Cast<T2, bfloat16_t, castTraitRM<roundMode>>(vdExp1FP4, vdExp1BF16, dataMask1);
        } else {
            AscendC::Reg::Mul(vdExp0, vdExp0, (AscendC::Reg::RegTensor<T1>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Mul(vdExp1, vdExp1, (AscendC::Reg::RegTensor<T1>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
            AscendC::Reg::Cast<T2, T1, castTraitRM<roundMode>>(vdExp0FP4, vdExp0, dataMask1);
            AscendC::Reg::Cast<T2, T1, castTraitRM<roundMode>>(vdExp1FP4, vdExp1, dataMask1);
        }

        Reg::StoreAlign<int8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
            outLocalAddr, (Reg::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
        Reg::StoreAlign<int8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
            outLocalAddr, (Reg::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
    }
}

template <typename T1, typename T2, AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode>
__simd_vf__ inline void RmsNormDynMxQuantDataFP4OptimizeVF(__ubuf__ T1* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
                                                           __ubuf__ int8_t* outLocalAddr, uint32_t totalCountInUB,
                                                           uint16_t loopNum)
{
    AscendC::Reg::MaskReg dataMask1;
    AscendC::Reg::RegTensor<uint16_t> halfScaleForMul;
    AscendC::Reg::RegTensor<T1> vdExp0;
    AscendC::Reg::RegTensor<T1> vdExp1;
    Reg::RegTensor<float> halfScaleForMulFP32;
    Reg::RegTensor<float> vdExp0ZeroFP32;
    Reg::RegTensor<float> vdExp0OneFP32;
    Reg::RegTensor<float> vdExp1ZeroFP32;
    Reg::RegTensor<float> vdExp1OneFP32;
    Reg::RegTensor<bfloat16_t> vdExp0ZeroBF16;
    Reg::RegTensor<bfloat16_t> vdExp0OneBF16;
    Reg::RegTensor<bfloat16_t> vdExp1ZeroBF16;
    Reg::RegTensor<bfloat16_t> vdExp1OneBF16;

    AscendC::Reg::RegTensor<T2> vdExp0FP4;
    AscendC::Reg::RegTensor<T2> vdExp1FP4;

    Reg::MaskReg dataMaskB16 = Reg::CreateMask<half>();
    Reg::MaskReg dataMaskB32 = Reg::CreateMask<float>();

    for (uint16_t i = 0; i < loopNum; i++) {
        dataMask1 = AscendC::Reg::UpdateMask<T1>(totalCountInUB);
        AscendC::Reg::LoadAlign<T1, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * NUM_TWO);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_E2B_B16>(halfScaleForMul, halfScaleLocalAddr,
                                                                      VL_BLOCK_NUM);

        if constexpr (IsSameType<T1, half>::value) {
            Reg::Cast<float, bfloat16_t, castTraitF16toFp32Zero>(
                halfScaleForMulFP32, (Reg::RegTensor<bfloat16_t>&)halfScaleForMul, dataMaskB16);

            // vdExp0
            Reg::Cast<float, T1, castTraitF16toFp32Zero>(vdExp0ZeroFP32, vdExp0, dataMaskB16);
            Reg::Cast<float, T1, castTraitF16toFp32One>(vdExp0OneFP32, vdExp0, dataMaskB16);

            Reg::Mul(vdExp0ZeroFP32, vdExp0ZeroFP32, halfScaleForMulFP32, dataMaskB32);
            Reg::Mul(vdExp0OneFP32, vdExp0OneFP32, halfScaleForMulFP32, dataMaskB32);
            ComputeFP4FromHalf<toBf16RoundMode, roundMode, T2>(vdExp0ZeroFP32);
            ComputeFP4FromHalf<toBf16RoundMode, roundMode, T2>(vdExp0OneFP32);
            AscendC::Reg::Cast<bfloat16_t, float, castTraitFp32toBF16RM<roundMode>>(vdExp0ZeroBF16, vdExp0ZeroFP32,
                                                                                    dataMaskB32);
            AscendC::Reg::Cast<bfloat16_t, float, castTraitFp32toBF16RM<roundMode>>(vdExp0OneBF16, vdExp0OneFP32,
                                                                                    dataMaskB32);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)vdExp0ZeroBF16,
                                                                    (Reg::RegTensor<uint32_t>&)vdExp0ZeroBF16);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)vdExp0OneBF16,
                                                                    (Reg::RegTensor<uint32_t>&)vdExp0OneBF16);
            Reg::Interleave(vdExp0ZeroBF16, vdExp0OneBF16, vdExp0ZeroBF16, vdExp0OneBF16);

            // vdExp1
            Reg::Cast<float, T1, castTraitF16toFp32Zero>(vdExp1ZeroFP32, vdExp1, dataMaskB16);
            Reg::Cast<float, T1, castTraitF16toFp32One>(vdExp1OneFP32, vdExp1, dataMaskB16);

            Reg::Mul(vdExp1ZeroFP32, vdExp1ZeroFP32, halfScaleForMulFP32, dataMaskB32);
            Reg::Mul(vdExp1OneFP32, vdExp1OneFP32, halfScaleForMulFP32, dataMaskB32);
            ComputeFP4FromHalf<toBf16RoundMode, roundMode, T2>(vdExp1ZeroFP32);
            ComputeFP4FromHalf<toBf16RoundMode, roundMode, T2>(vdExp1OneFP32);
            AscendC::Reg::Cast<bfloat16_t, float, castTraitFp32toBF16RM<roundMode>>(vdExp1ZeroBF16, vdExp1ZeroFP32,
                                                                                    dataMaskB32);
            AscendC::Reg::Cast<bfloat16_t, float, castTraitFp32toBF16RM<roundMode>>(vdExp1OneBF16, vdExp1OneFP32,
                                                                                    dataMaskB32);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)vdExp1ZeroBF16,
                                                                    (Reg::RegTensor<uint32_t>&)vdExp1ZeroBF16);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)vdExp1OneBF16,
                                                                    (Reg::RegTensor<uint32_t>&)vdExp1OneBF16);
            Reg::Interleave(vdExp1ZeroBF16, vdExp1OneBF16, vdExp1ZeroBF16, vdExp1OneBF16);

            AscendC::Reg::Interleave(vdExp0ZeroBF16, vdExp1ZeroBF16, vdExp0ZeroBF16, vdExp1ZeroBF16);
            AscendC::Reg::Cast<T2, bfloat16_t, castTraitRM<roundMode>>(vdExp0FP4, vdExp0ZeroBF16, dataMask1);
            AscendC::Reg::Cast<T2, bfloat16_t, castTraitRM<roundMode>>(vdExp1FP4, vdExp1ZeroBF16, dataMask1);
        } else {
            AscendC::Reg::Mul(vdExp0, vdExp0, (AscendC::Reg::RegTensor<T1>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Mul(vdExp1, vdExp1, (AscendC::Reg::RegTensor<T1>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
            AscendC::Reg::Cast<T2, T1, castTraitRM<roundMode>>(vdExp0FP4, vdExp0, dataMask1);
            AscendC::Reg::Cast<T2, T1, castTraitRM<roundMode>>(vdExp1FP4, vdExp1, dataMask1);
        }

        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK4_B32>(
            outLocalAddr, (AscendC::Reg::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK4_B32>(
            outLocalAddr, (AscendC::Reg::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
    }
}

// 从 cache 取出整行结果写入 rstdLocal[rowIndex]
__simd_vf__ inline void RmsNormDynMxQuantCacheToRstdVF(__ubuf__ float* dstPtr, __ubuf__ float* cachePtr,
                                                       int64_t rowIndex)
{
    RegTensor<float> a;
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    LoadAlign<float, LoadDist::DIST_NORM>(a, cachePtr);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr + rowIndex, a, pregOne);
}

template <typename T_X>
__simd_vf__ inline void RmsNormDynMxQuantCastSquareVF(__ubuf__ T_X* xAddr, __ubuf__ float* dstAddr, uint16_t loops,
                                                      uint32_t count)
{
    MaskReg pregMask;
    uint32_t sreg = count;
    RegTensor<float> xReg;
    for (uint16_t i = 0; i < loops; ++i) {
        uint32_t offset = i * VL_FP32;
        pregMask = UpdateMask<float>(sreg);
        LoadTensorForDtypeT(xAddr, xReg, pregMask, i * VL_FP32);
        Mul(xReg, xReg, xReg, pregMask);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(dstAddr + i * VL_FP32, xReg, pregMask);
    }
}

template <typename T_X>
__simd_vf__ inline void RmsNormDynMxQuantFoldBlockVF(__ubuf__ T_X* xInUb, __ubuf__ T_X* xFoldInUb,
                                                     __ubuf__ float* dstBuf, uint16_t loops, uint16_t tailLoops,
                                                     uint32_t tailCount)
{
    RegTensor<float> xReg, xFoldReg, sumReg;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregLoop;
    uint32_t sregTail = tailCount;

    // 有尾块的部分：x^2 + xFold^2
    for (uint16_t i = 0; i < tailLoops; ++i) {
        pregLoop = UpdateMask<float>(sregTail);
        uint32_t offset = i * VL_FP32;
        LoadTensorForDtypeT(xInUb, xReg, pregFull, offset);
        LoadTensorForDtypeT(xFoldInUb, xFoldReg, pregLoop, offset);
        Mul(xReg, xReg, xReg, pregFull);
        Mul(xFoldReg, xFoldReg, xFoldReg, pregLoop);
        Add(sumReg, xReg, xFoldReg, pregLoop);
        Select(sumReg, sumReg, xReg, pregLoop); // 超出尾块范围用 xReg^2
        StoreAlign<float, StoreDist::DIST_NORM_B32>(dstBuf + offset, sumReg, pregFull);
    }
    // 无尾块的部分：只有 x^2
    for (uint16_t i = tailLoops; i < loops; ++i) {
        uint32_t offset = i * VL_FP32;
        LoadTensorForDtypeT(xInUb, xReg, pregFull, offset);
        Mul(xReg, xReg, xReg, pregFull);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(dstBuf + offset, xReg, pregFull);
    }
}

// 树形合并，将 xFp32Tmp 中的局部和累加进 cache[cacheId]
__simd_vf__ inline void RmsNormDynMxQuantUpdateCacheVF(__ubuf__ float* dst, __ubuf__ float* cache, __ubuf__ float* src,
                                                       uint16_t innerLoopTimes, uint32_t innerLoopStride)
{
    RegTensor<float> aReg, bReg;
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

    LoadAlign(aReg, (__ubuf__ float*)src);
    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
        LoadAlign(bReg, dst + j * innerLoopStride);
        Add(aReg, aReg, bReg, pregOne);
    }
    StoreAlign((__ubuf__ float*)cache, aReg, pregOne);
}

// y = x * rstd * gamma [+ beta]
template <typename T_X, typename T_GAMMA, bool hasInputBeta>
__simd_vf__ inline void RmsNormDynMxQuantYOneRowVF(__ubuf__ T_X* xAddr, __ubuf__ T_GAMMA* gammaAddr,
                                                   __ubuf__ T_GAMMA* betaAddr, __ubuf__ float* rstdAddr,
                                                   __ubuf__ T_X* yAddr, uint16_t nloops, uint32_t rstdOffset,
                                                   uint32_t curN)
{
    RegTensor<float> xReg;
    RegTensor<float> RstdReg;
    RegTensor<float> gammaReg;
    RegTensor<float> betaReg;
    RegTensor<float> yReg;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    RegTensor<float> xRstdReg;
#endif
    MaskReg pregMask;
    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();

    uint32_t sreg = curN;
    LoadAlign<float, LoadDist::DIST_BRC_B32>(RstdReg, rstdAddr + rstdOffset);
    for (uint16_t j = 0; j < nloops; ++j) {
        pregMask = UpdateMask<float>(sreg);
        uint32_t off = j * VL_FP32;
        LoadTensorForDtypeT(xAddr, xReg, pregMask, off);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        RmsNormDynMxQuantYGammaBeta960Callee<T_GAMMA, hasInputBeta>(gammaAddr, betaAddr, gammaReg, betaReg, xRstdReg,
                                                                    xReg, RstdReg, yReg, pregMask, off);
#else
        Mul(yReg, xReg, RstdReg, pregMask);
        LoadTensorForDtypeT(gammaAddr, gammaReg, pregMask, off);
        Mul<float, MaskMergeMode::ZEROING>(yReg, yReg, gammaReg, pregMask);
        if constexpr (hasInputBeta) {
            LoadTensorForDtypeT(betaAddr, betaReg, pregMask, off);
            Add<float, MaskMergeMode::ZEROING>(yReg, yReg, betaReg, pregMask);
        }
#endif
        StoreTensorForDtypeT(yAddr, yReg, pregFull, off);
    }
}

// y = x * rstd * gamma [+ beta]
template <typename T_X, typename T_GAMMA, bool hasInputBeta>
__simd_vf__ inline void RmsNormDynMxQuantYOneLoopVF(__ubuf__ T_X* xLocalAddr, __ubuf__ T_GAMMA* gammaLocalUbAddr,
                                                    __ubuf__ T_GAMMA* betaLocalUbAddr, __ubuf__ float* rstdLocalUbAddr,
                                                    __ubuf__ T_X* yLocalUbAddr, uint32_t nNum, uint16_t mloops,
                                                    uint32_t xInputStride)
{
    RegTensor<float> xReg;
    RegTensor<float> RstdReg;
    RegTensor<float> gammaReg;
    RegTensor<float> betaReg;
    RegTensor<float> yReg;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    RegTensor<float> xRstdReg;
#endif

    uint32_t sreg = nNum;
    MaskReg pregMask = UpdateMask<float>(sreg);
    AscendC::Reg::MaskReg pregFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < mloops; i++) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(RstdReg, rstdLocalUbAddr + i);
        uint32_t xElemOffset = i * xInputStride;
        LoadTensorForDtypeT<T_X>(xLocalAddr, xReg, pregMask, xElemOffset);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        RmsNormDynMxQuantYGammaBeta960Callee<T_GAMMA, hasInputBeta>(
            gammaLocalUbAddr, betaLocalUbAddr, gammaReg, betaReg, xRstdReg, xReg, RstdReg, yReg, pregMask, 0);
#else
        Mul(yReg, xReg, RstdReg, pregMask);
        LoadTensorForDtypeT<T_GAMMA>(gammaLocalUbAddr, gammaReg, pregMask, 0);
        // 有效数据后面补0到64对齐
        Mul<float, MaskMergeMode::ZEROING>(yReg, yReg, gammaReg, pregMask);
        if constexpr (hasInputBeta) {
            LoadTensorForDtypeT<T_GAMMA>(betaLocalUbAddr, betaReg, pregMask, 0);
            Add<float, MaskMergeMode::ZEROING>(yReg, yReg, betaReg, pregMask);
        }
#endif

        StoreTensorForDtypeT(yLocalUbAddr, yReg, pregFull, xElemOffset);
    }
}

// y = x * rstd * gamma [+ beta]
template <typename T_X, typename T_GAMMA, bool hasInputBeta>
__simd_vf__ inline void RmsNormDynMxQuantYMultiLoopVF(__ubuf__ T_X* xLocalAddr, __ubuf__ T_GAMMA* gammaLocalUbAddr,
                                                      __ubuf__ T_GAMMA* betaLocalUbAddr,
                                                      __ubuf__ float* rstdLocalUbAddr, __ubuf__ T_X* yLocalUbAddr,
                                                      uint32_t nNum, uint16_t mloops, uint16_t nloops,
                                                      uint32_t xInputStride)
{
    RegTensor<float> xReg;
    RegTensor<float> RstdReg;
    RegTensor<float> gammaReg;
    RegTensor<float> betaReg;
    RegTensor<float> yReg;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    RegTensor<float> xRstdReg;
#endif
    MaskReg pregMask;
    AscendC::Reg::MaskReg pregFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < mloops; i++) {
        uint32_t sreg = nNum;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(RstdReg, rstdLocalUbAddr + i);
        for (uint16_t j = 0; j < nloops; j++) {
            pregMask = UpdateMask<float>(sreg);
            uint32_t gammaElemOffset = j * VL_FP32;
            uint32_t xElemOffset = i * xInputStride + gammaElemOffset;
            LoadTensorForDtypeT<T_X>(xLocalAddr, xReg, pregMask, xElemOffset);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            RmsNormDynMxQuantYGammaBeta960Callee<T_GAMMA, hasInputBeta>(gammaLocalUbAddr, betaLocalUbAddr, gammaReg,
                                                                        betaReg, xRstdReg, xReg, RstdReg, yReg,
                                                                        pregMask, gammaElemOffset);
#else
            Mul(yReg, xReg, RstdReg, pregMask);
            LoadTensorForDtypeT<T_GAMMA>(gammaLocalUbAddr, gammaReg, pregMask, gammaElemOffset);
            // 有效数据后面补0到64对齐
            Mul<float, MaskMergeMode::ZEROING>(yReg, yReg, gammaReg, pregMask);
            if constexpr (hasInputBeta) {
                LoadTensorForDtypeT<T_GAMMA>(betaLocalUbAddr, betaReg, pregMask, gammaElemOffset);
                Add<float, MaskMergeMode::ZEROING>(yReg, yReg, betaReg, pregMask);
            }
#endif

            StoreTensorForDtypeT(yLocalUbAddr, yReg, pregFull, xElemOffset);
        }
    }
}

} // namespace RmsNormDynamicMxQuantNs

#endif // RMS_NORM_DYNAMIC_MX_QUANT_VF_H_
