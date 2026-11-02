/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
// 本文件仅供宿主头（*_regbase_*.h / *_base.h）包含，不可直接 include：
// 文件内使用的类型/常量（如 V_LENGTH、MeanVarLocalAddr）定义在宿头及其包含链上。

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
using AscendC::Reg::Mul;
using AscendC::Reg::MulAddDst;

// ==== Ascend960/950 架构融合指令辅助（__simd_callee__ 960Callee）====
// 以下 callee 函数体 = master 原 960 分支内容逐字搬入；
// 调用点保留 #if/#else 结构，950（A5）路径逐字不变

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

} // namespace RmsNormDynamicMxQuantNs

#endif // RMS_NORM_DYNAMIC_MX_QUANT_VF_H_
