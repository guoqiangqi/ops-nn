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
 * \file add_rms_norm_dynamic_mx_quant_vf.h
 * \brief AddRmsNormDynamicMxQuant 的 SIMD VF 计算段（__simd_vf__）。
 *
 */

#ifndef ADD_RMS_NORM_DYNAMIC_MX_QUANT_VF_H_
#define ADD_RMS_NORM_DYNAMIC_MX_QUANT_VF_H_

#include "kernel_operator.h"
#include "../add_rms_norm_dynamic_mx_quant_common.h"

namespace AddRmsNormDynamicMxQuant {

// ---------------------------------------------------------------------------
// ==== Ascend960/950 架构融合指令辅助（__simd_callee__ 960Callee）====
// 以下 callee 函数体 = master 原 960 分支内容逐字搬入；
// 调用点保留 #if/#else 结构，950（A5）路径逐字不变
// ---------------------------------------------------------------------------

// 960 ScaleOCP：sharedExp/scaleValue 计算（bf16 乘法指数叠加 + E8m0 cast，
// 替代 950 Compare/Select/Sub/ShiftRights/Select 链）
__simd_callee__ inline void AddRmsNormDynMxQuantScaleExp960Callee(RegTensor<uint16_t>& sharedExp,
                                                                  RegTensor<uint16_t>& vdMaxExp,
                                                                  RegTensor<uint16_t>& maxExpValue,
                                                                  RegTensor<uint16_t>& scaleValue,
                                                                  MaskReg& preMaskScale)
{
    AscendC::Reg::Mul<bfloat16_t>((AscendC::Reg::RegTensor<bfloat16_t>&)sharedExp,
                                  (AscendC::Reg::RegTensor<bfloat16_t>&)vdMaxExp,
                                  (AscendC::Reg::RegTensor<bfloat16_t>&)maxExpValue, preMaskScale);
    AscendC::Reg::Cast<fp8_e8m0_t, bfloat16_t, castTraitBf16ToE8m0>((AscendC::Reg::RegTensor<fp8_e8m0_t>&)scaleValue,
                                                                    (AscendC::Reg::RegTensor<bfloat16_t>&)sharedExp,
                                                                    preMaskScale);
}

// 960 SplitR hasBeta：y = x*rstd*gamma (+ beta)（beta 路径 MulAddDst<ZEROING> 乘加直存）
template <typename T_GAMMA, typename T_X, bool hasBeta>
__simd_callee__ inline void AddRmsNormDynMxQuantSplitRBeta960Callee(__ubuf__ T_GAMMA* betaInUb, __ubuf__ T_X* yInUb,
                                                                    RegTensor<float>& betaRegFp32,
                                                                    RegTensor<float>& xRegFp32,
                                                                    RegTensor<float>& gammaRegFp32, MaskReg& maskReg,
                                                                    uint32_t offset)
{
    if constexpr (hasBeta) {
        LoadTensorForDtypeTIn<T_GAMMA>(betaInUb, betaRegFp32, maskReg, offset);
        AscendC::Reg::MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(betaRegFp32, xRegFp32, gammaRegFp32,
                                                                             maskReg);
        StoreTensorForDtypeTOut<T_X>(yInUb, betaRegFp32, maskReg, offset);
    } else {
        AscendC::Reg::Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
        StoreTensorForDtypeTOut<T_X>(yInUb, xRegFp32, maskReg, offset);
    }
}

// 960 FullLoad 折叠行 mul2 计算：hasBeta 用 Move+2×MulAddDst<ZEROING>，否则 2×Mul
template <typename T_GAMMA, bool hasBeta>
__simd_callee__ inline void AddRmsNormDynMxQuantFullLoadMulBeta960Callee(
    __ubuf__ T_GAMMA* betaInUb, RegTensor<float>& betaReg, RegTensor<float>& mul1Reg, RegTensor<float>& mul1UnrollReg,
    RegTensor<float>& gammaReg, RegTensor<float>& mul2Reg, RegTensor<float>& mul2UnrollReg, MaskReg& regCurLoop,
    uint32_t betaOffset)
{
    if constexpr (hasBeta) {
        LoadTensorForDtypeTIn<T_GAMMA>(betaInUb, betaReg, regCurLoop, betaOffset);
        AscendC::Reg::Move(mul2UnrollReg, betaReg);
        AscendC::Reg::MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(betaReg, mul1Reg, gammaReg, regCurLoop);
        AscendC::Reg::MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(mul2UnrollReg, mul1UnrollReg, gammaReg,
                                                                             regCurLoop);
    } else {
        AscendC::Reg::Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
        AscendC::Reg::Mul(mul2UnrollReg, mul1UnrollReg, gammaReg, regCurLoop);
    }
}

// 960 FullLoad 折叠行 hasBeta 存储：betaReg 落 offset1、mul2UnrollReg 落 offset2
template <typename T_X>
__simd_callee__ inline void AddRmsNormDynMxQuantFullLoadBetaStore960Callee(__ubuf__ T_X* yInUb,
                                                                           RegTensor<float>& betaReg,
                                                                           RegTensor<float>& mul2UnrollReg,
                                                                           MaskReg& regCurLoop, uint32_t offset1,
                                                                           uint32_t offset2)
{
    StoreTensorForDtypeTOut<T_X>(yInUb, betaReg, regCurLoop, offset1);
    StoreTensorForDtypeTOut<T_X>(yInUb, mul2UnrollReg, regCurLoop, offset2);
}

// 960 FullLoad 尾行 hasBeta：y = mul1*gamma (+ beta)，beta 路径 MulAddDst<ZEROING> 直存
template <typename T_GAMMA, typename T_X, bool hasBeta>
__simd_callee__ inline void AddRmsNormDynMxQuantFullLoadLastBeta960Callee(
    __ubuf__ T_GAMMA* betaInUb, __ubuf__ T_X* yInUb, RegTensor<float>& betaReg, RegTensor<float>& mul1Reg,
    RegTensor<float>& gammaReg, RegTensor<float>& mul2Reg, MaskReg& regCurLoop, uint32_t betaOffset, uint32_t yOffset)
{
    if constexpr (hasBeta) {
        LoadTensorForDtypeTIn<T_GAMMA>(betaInUb, betaReg, regCurLoop, betaOffset);
        AscendC::Reg::MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(betaReg, mul1Reg, gammaReg, regCurLoop);
        StoreTensorForDtypeTOut<T_X>(yInUb, betaReg, regCurLoop, yOffset);
    } else {
        AscendC::Reg::Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
        StoreTensorForDtypeTOut<T_X>(yInUb, mul2Reg, regCurLoop, yOffset);
    }
}

template <typename T_X>
__simd_vf__ inline void AddRmsNormDynMxQuantMaxExpOCPVF(__ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr,
                                                        uint16_t loopNum)
{
    AscendC::Reg::RegTensor<T_X> vdExp0;
    AscendC::Reg::RegTensor<T_X> vdExp1;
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
    AscendC::Reg::MaskReg Mask = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::MaskReg invalidDataMask0;
    AscendC::Reg::MaskReg invalidDataMask1;
    AscendC::Reg::UnalignRegForStore u1;
    for (uint16_t i = 0; i < loopNum; i++) {
        AscendC::Reg::LoadAlign<T_X, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
        if constexpr (IsSame<T_X, half>::value) {
            AscendC::Reg::And(vdExpSelect0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, invalidMaskFP16, Mask);
            AscendC::Reg::And(vdExpSelect1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, invalidMaskFP16, Mask);
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask0, vdExpSelect0, invalidMaskFP16, Mask);
            AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(invalidDataMask1, vdExpSelect1, invalidMaskFP16, Mask);
            AscendC::Reg::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp0BF16, vdExp0, Mask);
            AscendC::Reg::Cast<bfloat16_t, T_X, castTraitHalf2Bf16>(vdExp1BF16, vdExp1, Mask);
            AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0BF16, expMaskBF16, Mask);
            AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1BF16, expMaskBF16, Mask);
            AscendC::Reg::Select<uint16_t>(vdExpExtract0, vdExpExtract0, expMaskBF16, invalidDataMask0);
            AscendC::Reg::Select<uint16_t>(vdExpExtract1, vdExpExtract1, expMaskBF16, invalidDataMask1);
        } else {
            AscendC::Reg::And(vdExpExtract0, (AscendC::Reg::RegTensor<uint16_t>&)vdExp0, expMaskBF16, Mask);
            AscendC::Reg::And(vdExpExtract1, (AscendC::Reg::RegTensor<uint16_t>&)vdExp1, expMaskBF16, Mask);
        }
        AscendC::MicroAPI::Max(vdMaxExp, vdExpExtract0, vdExpExtract1, Mask);
        AscendC::MicroAPI::ReduceDataBlock<AscendC::MicroAPI::ReduceType::MAX>(vdMaxExp, vdMaxExp, Mask);
        AscendC::MicroAPI::StoreUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            maxExpAddr, vdMaxExp, u1, ELEMENT_AFTER_REDUCE);
    }
    AscendC::Reg::StoreUnAlignPost(maxExpAddr, u1, 0);
}

template <AscendC::RoundMode roundMode, typename T_X, typename T_Y>
__simd_vf__ inline void AddRmsNormDynMxQuantDataVF(__ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
                                                   __ubuf__ int8_t* outLocalAddr, uint16_t loopNum)
{
    AscendC::Reg::MaskReg dataMask1 = AscendC::Reg::CreateMask<T_X>();
    AscendC::Reg::MaskReg dataMask2 = AscendC::Reg::CreateMask<T_X>();
    AscendC::Reg::MaskReg dataMask3 = AscendC::Reg::CreateMask<T_X>();
    AscendC::Reg::MaskReg dataMask4 = AscendC::Reg::CreateMask<T_X>();
    AscendC::Reg::MaskReg dataMask5 = AscendC::Reg::CreateMask<T_Y>();
    AscendC::Reg::MaskReg maskAll = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::RegTensor<uint16_t> halfScaleForMul;
    AscendC::Reg::RegTensor<float> floatScaleForMul;
    AscendC::Reg::RegTensor<T_X> vdExp0;
    AscendC::Reg::RegTensor<T_X> vdExp1;
    AscendC::Reg::RegTensor<float> vdExp0FP32Zero;
    AscendC::Reg::RegTensor<float> vdExp0FP32One;
    AscendC::Reg::RegTensor<float> vdExp1FP32Zero;
    AscendC::Reg::RegTensor<float> vdExp1FP32One;
    AscendC::Reg::RegTensor<T_Y> vdExp0FP8Zero;
    AscendC::Reg::RegTensor<T_Y> vdExp0FP8One;
    AscendC::Reg::RegTensor<T_Y> vdExp1FP8Zero;
    AscendC::Reg::RegTensor<T_Y> vdExp1FP8One;
    for (uint16_t i = 0; i < loopNum; i++) {
        AscendC::Reg::LoadAlign<T_X, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_E2B_B16>(halfScaleForMul, halfScaleLocalAddr,
                                                                      ELEMENT_AFTER_REDUCE);
        if constexpr (IsSame<T_X, half>::value) {
            AscendC::Reg::Cast<float, T_X, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
            AscendC::Reg::Cast<float, T_X, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
            AscendC::Reg::Cast<float, bfloat16_t, castTraitZero>(
                floatScaleForMul, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul, maskAll);
            AscendC::Reg::Mul(vdExp0FP32Zero, vdExp0FP32Zero, floatScaleForMul, dataMask3);
            AscendC::Reg::Mul(vdExp0FP32One, vdExp0FP32One, floatScaleForMul, dataMask4);
            AscendC::Reg::Cast<float, T_X, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask1);
            AscendC::Reg::Cast<float, T_X, castTraitOne>(vdExp1FP32One, vdExp1, dataMask1);
            AscendC::Reg::Mul(vdExp1FP32Zero, vdExp1FP32Zero, floatScaleForMul, dataMask3);
            AscendC::Reg::Mul(vdExp1FP32One, vdExp1FP32One, floatScaleForMul, dataMask4);
        } else {
            AscendC::Reg::Mul(vdExp0, vdExp0, (AscendC::Reg::RegTensor<T_X>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Mul(vdExp1, vdExp1, (AscendC::Reg::RegTensor<T_X>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Cast<float, T_X, castTraitZero>(vdExp0FP32Zero, vdExp0, dataMask1);
            AscendC::Reg::Cast<float, T_X, castTraitOne>(vdExp0FP32One, vdExp0, dataMask1);
            AscendC::Reg::Cast<float, T_X, castTraitZero>(vdExp1FP32Zero, vdExp1, dataMask2);
            AscendC::Reg::Cast<float, T_X, castTraitOne>(vdExp1FP32One, vdExp1, dataMask2);
        }
        AscendC::Reg::Cast<T_Y, float, castTrait32to80>(vdExp0FP8Zero, vdExp0FP32Zero, dataMask3);
        AscendC::Reg::Cast<T_Y, float, castTrait32to82>(vdExp0FP8One, vdExp0FP32One, dataMask3);
        AscendC::Reg::Cast<T_Y, float, castTrait32to81>(vdExp1FP8Zero, vdExp1FP32Zero, dataMask4);
        AscendC::Reg::Cast<T_Y, float, castTrait32to83>(vdExp1FP8One, vdExp1FP32One, dataMask4);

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

template <AscendC::RoundMode toBf16RoundMode, AscendC::RoundMode roundMode, typename T_X, typename T_Y>
__simd_vf__ inline void AddRmsNormDynMxQuantDataFP4VF(__ubuf__ T_X* srcAddr, __ubuf__ uint16_t* halfScaleLocalAddr,
                                                      __ubuf__ int8_t* outLocalAddr, uint32_t totalCountInUB,
                                                      uint16_t loopNum)
{
    AscendC::Reg::MaskReg dataMask1;
    AscendC::Reg::RegTensor<uint16_t> halfScaleForMul;
    AscendC::Reg::RegTensor<T_X> vdExp0;
    AscendC::Reg::RegTensor<T_X> vdExp1;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp0BF16;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp1BF16;
    AscendC::Reg::RegTensor<T_Y> vdExp0FP4;
    AscendC::Reg::RegTensor<T_Y> vdExp1FP4;
    AscendC::Reg::RegTensor<float> halfScaleForMulFP32;
    AscendC::Reg::RegTensor<float> vdExp0ZeroFP32;
    AscendC::Reg::RegTensor<float> vdExp0OneFP32;
    AscendC::Reg::RegTensor<float> vdExp1ZeroFP32;
    AscendC::Reg::RegTensor<float> vdExp1OneFP32;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp0ZeroBF16;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp0OneBF16;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp1ZeroBF16;
    AscendC::Reg::RegTensor<bfloat16_t> vdExp1OneBF16;
    AscendC::Reg::MaskReg dataMaskB16 = AscendC::Reg::CreateMask<half>();
    AscendC::Reg::MaskReg dataMaskB32 = AscendC::Reg::CreateMask<float>();

    for (uint16_t i = 0; i < loopNum; i++) {
        dataMask1 = AscendC::Reg::UpdateMask<T_X>(totalCountInUB);
        AscendC::Reg::LoadAlign<T_X, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr, VL_B16 * DIGIT_TWO);
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_E2B_B16>(halfScaleForMul, halfScaleLocalAddr,
                                                                      ELEMENT_AFTER_REDUCE);

        if constexpr (IsSame<T_X, half>::value) {
            if constexpr (roundMode == RoundMode::CAST_RINT || roundMode == RoundMode::CAST_ROUND) {
                // tail_axis_optimize_fp16 -> fp4 (rint, round)
                AscendC::Reg::Cast<float, bfloat16_t, castTraitF16toFp32Zero>(
                    halfScaleForMulFP32, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul, dataMaskB16);
                AscendC::Reg::Cast<float, T_X, castTraitF16toFp32Zero>(vdExp0ZeroFP32, vdExp0, dataMaskB16);
                AscendC::Reg::Cast<float, T_X, castTraitF16toFp32One>(vdExp0OneFP32, vdExp0, dataMaskB16);
                AscendC::Reg::Mul(vdExp0ZeroFP32, vdExp0ZeroFP32, halfScaleForMulFP32, dataMaskB32);
                AscendC::Reg::Mul(vdExp0OneFP32, vdExp0OneFP32, halfScaleForMulFP32, dataMaskB32);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp0ZeroFP32);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp0OneFP32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitFp32toBF16RM<roundMode>>(vdExp0ZeroBF16, vdExp0ZeroFP32,
                                                                                        dataMaskB32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitFp32toBF16RM<roundMode>>(vdExp0OneBF16, vdExp0OneFP32,
                                                                                        dataMaskB32);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(
                    (AscendC::Reg::RegTensor<uint16_t>&)vdExp0ZeroBF16,
                    (AscendC::Reg::RegTensor<uint32_t>&)vdExp0ZeroBF16);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(
                    (AscendC::Reg::RegTensor<uint16_t>&)vdExp0OneBF16,
                    (AscendC::Reg::RegTensor<uint32_t>&)vdExp0OneBF16);
                AscendC::Reg::Interleave(vdExp0ZeroBF16, vdExp0OneBF16, vdExp0ZeroBF16, vdExp0OneBF16);
                AscendC::Reg::Cast<float, T_X, castTraitF16toFp32Zero>(vdExp1ZeroFP32, vdExp1, dataMaskB16);
                AscendC::Reg::Cast<float, T_X, castTraitF16toFp32One>(vdExp1OneFP32, vdExp1, dataMaskB16);
                AscendC::Reg::Mul(vdExp1ZeroFP32, vdExp1ZeroFP32, halfScaleForMulFP32, dataMaskB32);
                AscendC::Reg::Mul(vdExp1OneFP32, vdExp1OneFP32, halfScaleForMulFP32, dataMaskB32);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp1ZeroFP32);
                ComputeFP4FromHalf<toBf16RoundMode, roundMode, T_Y>(vdExp1OneFP32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitFp32toBF16RM<roundMode>>(vdExp1ZeroBF16, vdExp1ZeroFP32,
                                                                                        dataMaskB32);
                AscendC::Reg::Cast<bfloat16_t, float, castTraitFp32toBF16RM<roundMode>>(vdExp1OneBF16, vdExp1OneFP32,
                                                                                        dataMaskB32);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(
                    (AscendC::Reg::RegTensor<uint16_t>&)vdExp1ZeroBF16,
                    (AscendC::Reg::RegTensor<uint32_t>&)vdExp1ZeroBF16);
                AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(
                    (AscendC::Reg::RegTensor<uint16_t>&)vdExp1OneBF16,
                    (AscendC::Reg::RegTensor<uint32_t>&)vdExp1OneBF16);
                AscendC::Reg::Interleave(vdExp1ZeroBF16, vdExp1OneBF16, vdExp1ZeroBF16, vdExp1OneBF16);
                AscendC::Reg::Interleave(vdExp0ZeroBF16, vdExp1ZeroBF16, vdExp0ZeroBF16, vdExp1ZeroBF16);
                AscendC::Reg::Cast<T_Y, bfloat16_t, castTraitRM<roundMode>>(vdExp0FP4, vdExp0ZeroBF16, dataMask1);
                AscendC::Reg::Cast<T_Y, bfloat16_t, castTraitRM<roundMode>>(vdExp1FP4, vdExp1ZeroBF16, dataMask1);
            } else {
                // for fp16 -> fp4 (floor)
                AscendC::Reg::Cast<bfloat16_t, T_X, castTraitHalf2Bf16RM<toBf16RoundMode>>(vdExp0BF16, vdExp0,
                                                                                           dataMask1);
                AscendC::Reg::Cast<bfloat16_t, T_X, castTraitHalf2Bf16RM<toBf16RoundMode>>(vdExp1BF16, vdExp1,
                                                                                           dataMask1);
                AscendC::Reg::Mul(vdExp0BF16, vdExp0BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul,
                                  dataMask1);
                AscendC::Reg::Mul(vdExp1BF16, vdExp1BF16, (AscendC::Reg::RegTensor<bfloat16_t>&)halfScaleForMul,
                                  dataMask1);
                AscendC::Reg::Interleave(vdExp0BF16, vdExp1BF16, vdExp0BF16, vdExp1BF16);
                AscendC::Reg::Cast<T_Y, bfloat16_t, castTraitRM<roundMode>>(vdExp0FP4, vdExp0BF16, dataMask1);
                AscendC::Reg::Cast<T_Y, bfloat16_t, castTraitRM<roundMode>>(vdExp1FP4, vdExp1BF16, dataMask1);
            }
        } else {
            // for bf16
            AscendC::Reg::Mul(vdExp0, vdExp0, (AscendC::Reg::RegTensor<T_X>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Mul(vdExp1, vdExp1, (AscendC::Reg::RegTensor<T_X>&)halfScaleForMul, dataMask1);
            AscendC::Reg::Interleave(vdExp0, vdExp1, vdExp0, vdExp1);
            AscendC::Reg::Cast<T_Y, T_X, castTraitRM<roundMode>>(vdExp0FP4, vdExp0, dataMask1);
            AscendC::Reg::Cast<T_Y, T_X, castTraitRM<roundMode>>(vdExp1FP4, vdExp1, dataMask1);
        }

        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK4_B32>(
            outLocalAddr, (AscendC::Reg::RegTensor<int8_t>&)vdExp0FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
        AscendC::Reg::StoreAlign<int8_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK4_B32>(
            outLocalAddr, (AscendC::Reg::RegTensor<int8_t>&)vdExp1FP4, OUT_ELE_NUM_ONE_BLK, dataMask1);
    }
}

} // namespace AddRmsNormDynamicMxQuant

#endif // ADD_RMS_NORM_DYNAMIC_MX_QUANT_VF_H_
