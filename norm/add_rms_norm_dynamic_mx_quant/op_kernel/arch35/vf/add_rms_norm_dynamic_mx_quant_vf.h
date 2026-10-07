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

// Fused: compute (x3+x1+x2)² → xFp32Tmp AND write x_out = x3+x1+x2 to GM in one VEC pass
template <typename T_X, bool HAS_X3>
__simd_vf__ inline void AddRmsNormDynMxQuantMainBlockSquareVF(__ubuf__ T_X* x1InUb, __ubuf__ T_X* x2InUb,
                                                              __ubuf__ float* xFp32TmpBuf, __ubuf__ T_X* xOutInUb,
                                                              __ubuf__ T_X* x3InUb, uint16_t loops, uint32_t sreg)
{
    RegTensor<float> x1Reg, x2Reg, xSum, x3Reg;
    MaskReg pregLoop;
    for (uint16_t vi = 0; vi < loops; ++vi) {
        uint32_t offset = vi * VL_F32;
        pregLoop = UpdateMask<float>(sreg);
        LoadTensorForDtypeTIn<T_X>(x1InUb, x1Reg, pregLoop, offset);
        LoadTensorForDtypeTIn<T_X>(x2InUb, x2Reg, pregLoop, offset);
        if constexpr (HAS_X3) {
            LoadTensorForDtypeTIn<T_X>(x3InUb, x3Reg, pregLoop, offset);
            AscendC::MicroAPI::Add(xSum, x3Reg, x1Reg, pregLoop);
            AscendC::MicroAPI::Add(xSum, x2Reg, xSum, pregLoop);
        } else {
            AscendC::MicroAPI::Add(xSum, x1Reg, x2Reg, pregLoop);
        }
        StoreTensorForDtypeTOut<T_X>(xOutInUb, xSum, pregLoop, offset);
        AscendC::MicroAPI::Mul(xSum, xSum, xSum, pregLoop);
        AscendC::MicroAPI::StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32TmpBuf + offset, xSum, pregLoop);
    }
}

// Fused: accumulate (x3+x1+x2)² to xFp32Tmp AND write x_out = x3+x1+x2 to GM in one VEC pass
template <typename T_X, bool HAS_X3>
__simd_vf__ inline void AddRmsNormDynMxQuantFoldBlockSquareVF(__ubuf__ T_X* x1FoldInUb, __ubuf__ T_X* x2FoldInUb,
                                                              __ubuf__ float* xFp32TmpBuf, __ubuf__ T_X* xOutInUb,
                                                              __ubuf__ T_X* x3FoldInUb, uint16_t tailLoops,
                                                              uint32_t sregTail)
{
    RegTensor<float> x1FoldReg, x2FoldReg, foldSquare, mainReg, sum, x3FoldReg;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < tailLoops; ++i) {
        pregLoop = UpdateMask<float>(sregTail);
        uint32_t offset = i * VL_F32;
        LoadTensorForDtypeTIn<T_X>(x1FoldInUb, x1FoldReg, pregLoop, offset);
        LoadTensorForDtypeTIn<T_X>(x2FoldInUb, x2FoldReg, pregLoop, offset);
        if constexpr (HAS_X3) {
            LoadTensorForDtypeTIn<T_X>(x3FoldInUb, x3FoldReg, pregLoop, offset);
            AscendC::MicroAPI::Add(x1FoldReg, x3FoldReg, x1FoldReg, pregLoop);
            AscendC::MicroAPI::Add(x1FoldReg, x2FoldReg, x1FoldReg, pregLoop);
        } else {
            AscendC::MicroAPI::Add(x1FoldReg, x1FoldReg, x2FoldReg, pregLoop);
        }
        StoreTensorForDtypeTOut<T_X>(xOutInUb, x1FoldReg, pregLoop, offset);
        AscendC::MicroAPI::Mul(foldSquare, x1FoldReg, x1FoldReg, pregLoop);
        AscendC::MicroAPI::LoadAlign(mainReg, xFp32TmpBuf + offset);
        AscendC::MicroAPI::Add(sum, mainReg, foldSquare, pregLoop);
        // Select preserves mainReg for inactive (tail) lanes: StoreAlign writes a full VL_F32
        // vector, so inactive lanes must carry the existing buffer value to avoid corruption.
        AscendC::MicroAPI::Select(sum, sum, mainReg, pregLoop);
        AscendC::MicroAPI::StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32TmpBuf + offset, sum, pregLoop);
    }
}

__simd_vf__ inline void AddRmsNormDynMxQuantUpdateCacheVF(__ubuf__ float* dst, __ubuf__ float* cache,
                                                          __ubuf__ float* src, uint16_t innerLoopTimes,
                                                          uint32_t innerLoopStride)
{
    RegTensor<float> aReg, bReg;
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();

    // Each cache slot contains one scalar, not a complete vector register.
    LoadAlign<float, LoadDist::DIST_BRC_B32>(aReg, src);
    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(bReg, dst + j * innerLoopStride);
        AscendC::Reg::Add(aReg, aReg, bReg, pregOne);
    }
    StoreAlign((__ubuf__ float*)cache, aReg, pregOne);
}

template <typename T_X, bool HAS_X3, bool WRITE_XOUT>
__simd_vf__ inline void AddRmsNormDynMxQuantXAddVF(__ubuf__ T_X* x1InUb, __ubuf__ T_X* x2InUb, __ubuf__ T_X* xOutInUb,
                                                   __ubuf__ float* xFp32Tmp, __ubuf__ T_X* x3InUb, uint16_t loopCount,
                                                   uint32_t sreg)
{
    RegTensor<float> x1, x2, xSum, x3;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; ++i) {
        uint32_t offset = i * VL_F32;
        pregLoop = UpdateMask<float>(sreg);
        LoadTensorForDtypeTIn<T_X>(x1InUb, x1, pregLoop, offset);
        LoadTensorForDtypeTIn<T_X>(x2InUb, x2, pregLoop, offset);
        if constexpr (HAS_X3) {
            LoadTensorForDtypeTIn<T_X>(x3InUb, x3, pregLoop, offset);
            AscendC::MicroAPI::Add(xSum, x3, x1, pregLoop);
            AscendC::MicroAPI::Add(xSum, x2, xSum, pregLoop);
        } else {
            AscendC::MicroAPI::Add(xSum, x1, x2, pregLoop);
        }
        if constexpr (WRITE_XOUT) {
            StoreTensorForDtypeTOut<T_X>(xOutInUb, xSum, pregLoop, offset);
        }
        AscendC::MicroAPI::StoreAlign<float, StoreDist::DIST_NORM_B32>(xFp32Tmp + offset, xSum, pregLoop);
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

template <typename T_Y>
__simd_vf__ inline void AddRmsNormDynMxQuantScaleOCPVF(__ubuf__ uint16_t* maxExpAddr,
                                                       __ubuf__ uint16_t* mxScaleLocalAddr,
                                                       __ubuf__ uint16_t* halfScaleLocalAddr, uint32_t totalScaleInUB,
                                                       uint16_t loopNumScale, uint16_t emax)
{
    AscendC::Reg::RegTensor<uint16_t> expMask;
    AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_BF16);
    AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
    AscendC::Reg::MaskReg cmpResult;
    AscendC::Reg::MaskReg zeroMask;
    AscendC::Reg::MaskReg preMaskScale;
    AscendC::Reg::RegTensor<uint16_t> maxExpValue;
    AscendC::Reg::Duplicate(maxExpValue, emax);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::Reg::Duplicate(maxExpValue, static_cast<uint16_t>(BF16_ONE - emax));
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
        AscendC::Reg::Compare<uint16_t, CMPMODE::NE>(cmpResult, vdMaxExp, expMask, preMaskScale);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        AddRmsNormDynMxQuantScaleExp960Callee(sharedExp, vdMaxExp, maxExpValue, scaleValue, preMaskScale);
#else
        AscendC::Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, vdMaxExp, maxExpValue, preMaskScale);
        AscendC::Reg::Select<uint16_t>(vdMaxExp, maxExpValue, vdMaxExp, invalidDataMask);
        AscendC::Reg::Sub(sharedExp, vdMaxExp, maxExpValue, preMaskScale);
        AscendC::Reg::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, preMaskScale);
        AscendC::Reg::Select<uint16_t>(scaleValue, scaleValue, fp8NanRegTensor, cmpResult);
#endif
        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                 AscendC::Reg::StoreDist::DIST_PACK_B16>(mxScaleLocalAddr, scaleValue, VL_F32,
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

template <typename T_X>
__simd_vf__ inline void AddRmsNormDynMxQuantMaxExpCuBLASVF(__ubuf__ T_X* srcAddr, __ubuf__ uint16_t* maxExpAddr,
                                                           uint16_t loopNum)
{
    AscendC::Reg::RegTensor<T_X> vdExp0;
    AscendC::Reg::RegTensor<T_X> vdExp1;
    AscendC::Reg::RegTensor<uint16_t> absMask16Bit;
    AscendC::Reg::Duplicate(absMask16Bit, ABS_MASK_FOR_16BIT);
    AscendC::Reg::RegTensor<uint16_t> vdMaxExp;
    AscendC::Reg::MaskReg Mask = AscendC::Reg::CreateMask<uint16_t, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::UnalignRegForStore u1;
    for (uint16_t i = 0; i < loopNum; i++) {
        AscendC::MicroAPI::LoadAlign<T_X, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE,
                                     AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(vdExp0, vdExp1, srcAddr,
                                                                                   VL_B16 * DIGIT_TWO);
        AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                               (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0, absMask16Bit, Mask);
        AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1,
                               (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, absMask16Bit, Mask);
        AscendC::MicroAPI::Max(vdMaxExp, (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp0,
                               (AscendC::MicroAPI::RegTensor<uint16_t>&)vdExp1, Mask);
        AscendC::MicroAPI::ReduceDataBlock<AscendC::MicroAPI::ReduceType::MAX>(vdMaxExp, vdMaxExp, Mask);
        AscendC::MicroAPI::StoreUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
            maxExpAddr, vdMaxExp, u1, ELEMENT_AFTER_REDUCE);
    }
    AscendC::Reg::StoreUnAlignPost(maxExpAddr, u1, 0);
}

template <typename T_X, typename T_Y>
__simd_vf__ inline void AddRmsNormDynMxQuantScaleCuBLASVF(__ubuf__ uint16_t* maxExpAddr,
                                                          __ubuf__ uint16_t* mxScaleLocalAddr,
                                                          __ubuf__ uint16_t* halfScaleLocalAddr,
                                                          uint16_t loopNumScale4NV, uint32_t dtypeMax)
{
    AscendC::Reg::RegTensor<uint16_t> max16;
    AscendC::Reg::RegTensor<uint32_t> max32;
    AscendC::Reg::RegTensor<uint32_t> exp32;
    AscendC::Reg::RegTensor<uint32_t> man32;
    AscendC::Reg::RegTensor<uint32_t> expAddOne32;
    AscendC::Reg::RegTensor<uint32_t> extractExp;
    AscendC::Reg::RegTensor<uint16_t> expOut;
    AscendC::Reg::RegTensor<uint32_t> halfScale;
    AscendC::Reg::RegTensor<uint16_t> recExpOut;
    AscendC::Reg::RegTensor<uint32_t> invMax;
    AscendC::Reg::Duplicate(invMax, dtypeMax);
    AscendC::Reg::RegTensor<uint32_t> manMaskFP32;
    AscendC::Reg::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
    AscendC::Reg::RegTensor<uint32_t> expMask;
    AscendC::Reg::Duplicate(expMask, MAX_EXP_FOR_FP32);
    AscendC::Reg::RegTensor<uint32_t> zeroRegTensor32;
    AscendC::Reg::Duplicate(zeroRegTensor32, 0);
    AscendC::Reg::RegTensor<uint32_t> scaleBias;
    AscendC::Reg::Duplicate(scaleBias, FP32_EXP_BIAS_CUBLAS);
    AscendC::Reg::RegTensor<uint32_t> nanRegTensor;
    AscendC::Reg::Duplicate(nanRegTensor, NAN_CUSTOMIZATION_PACK);
    AscendC::Reg::RegTensor<uint32_t> fp8NanRegTensor;
    AscendC::Reg::Duplicate(fp8NanRegTensor, MAX_EXP_FOR_FP8_IN_FP32);
    AscendC::Reg::MaskReg cmpResult;
    AscendC::Reg::MaskReg zeroMask;
    AscendC::Reg::MaskReg p0;
    AscendC::Reg::MaskReg p1;
    AscendC::Reg::MaskReg p2;
    AscendC::Reg::MaskReg preMaskScale;
    AscendC::Reg::MaskReg maskHalf;
    // One iteration handles VL_F32 scales; DIST_PACK_B16 halves them on store.
    uint32_t scaleNumPerLoop = VL_F32;
    const uint32_t mxScaleStride = VL_F32 / static_cast<uint32_t>(DIGIT_TWO);
    preMaskScale = AscendC::Reg::CreateMask<uint32_t>();
    maskHalf = AscendC::Reg::UpdateMask<uint16_t>(scaleNumPerLoop);
    for (uint16_t i = 0; i < loopNumScale4NV; i++) {
        AscendC::Reg::LoadAlign<uint16_t, AscendC::Reg::PostLiteral::POST_MODE_UPDATE,
                                AscendC::Reg::LoadDist::DIST_UNPACK_B16>(max16, maxExpAddr, VL_F32);
        AscendC::Reg::Cast<float, T_X, castTraitHalf2Float>((AscendC::Reg::RegTensor<float>&)max32,
                                                            (AscendC::Reg::RegTensor<T_X>&)max16, preMaskScale);
        AscendC::Reg::Compare<uint32_t, CMPMODE::LT>(cmpResult, max32, expMask, preMaskScale);
        AscendC::Reg::Compare<uint32_t, CMPMODE::NE>(zeroMask, max32, zeroRegTensor32, preMaskScale);
        AscendC::Reg::Mul((AscendC::Reg::RegTensor<float>&)max32, (AscendC::Reg::RegTensor<float>&)max32,
                          (AscendC::Reg::RegTensor<float>&)invMax, preMaskScale);
        AscendC::Reg::ShiftRights(exp32, max32, SHR_NUM_FOR_FP32, preMaskScale);
        AscendC::Reg::And(man32, max32, manMaskFP32, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::GT>(p0, exp32, CUBLAS_ZERO_FOR_ALL, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::LT>(p1, exp32, CUBLAS_EXP254, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::GT>(p2, man32, CUBLAS_ZERO_FOR_ALL, preMaskScale);
        AscendC::Reg::And(p0, p0, p1, preMaskScale);
        AscendC::Reg::And(p0, p0, p2, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::EQ>(p1, exp32, CUBLAS_ZERO_FOR_ALL, preMaskScale);
        AscendC::Reg::Compares<uint32_t, CMPMODE::GT>(p2, man32, CUBLAS_HALF_FOR_MAN, preMaskScale);
        AscendC::Reg::And(p1, p1, p2, preMaskScale);
        AscendC::Reg::Or(p0, p0, p1, preMaskScale);
        AscendC::Reg::Adds(expAddOne32, exp32, 1, preMaskScale);
        AscendC::Reg::Select(extractExp, expAddOne32, exp32, p0);
        AscendC::Reg::Select<uint32_t>(extractExp, extractExp, fp8NanRegTensor, cmpResult);
        AscendC::Reg::Select<uint32_t>(extractExp, extractExp, zeroRegTensor32, zeroMask);
        AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(expOut, extractExp);
        AscendC::Reg::StoreAlign<uint16_t, AscendC::Reg::StoreDist::DIST_PACK_B16>(mxScaleLocalAddr + i * mxScaleStride,
                                                                                   expOut, maskHalf);
        AscendC::Reg::ShiftLefts(extractExp, extractExp, SHR_NUM_FOR_BF16, preMaskScale);
        AscendC::Reg::Sub(halfScale, scaleBias, extractExp, preMaskScale);
        AscendC::Reg::Select<uint32_t>(halfScale, halfScale, nanRegTensor, cmpResult);
        AscendC::Reg::Select<uint32_t>(halfScale, halfScale, zeroRegTensor32, zeroMask);
        AscendC::Reg::Pack<uint16_t, uint32_t, AscendC::Reg::HighLowPart::LOWEST>(recExpOut, halfScale);
        AscendC::Reg::StoreAlign<uint16_t>(halfScaleLocalAddr + i * VL_F32, recExpOut, maskHalf);
    }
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

// 从 cache 取出整行结果写入 rstdLocal[rowIndex]
__simd_vf__ inline void AddRmsNormDynMxQuantCacheToRstdVF(__ubuf__ float* dstPtr, __ubuf__ float* cachePtr,
                                                          uint32_t rowIndex)
{
    RegTensor<float> a;
    MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
    LoadAlign<float, LoadDist::DIST_BRC_B32>(a, cachePtr);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dstPtr + rowIndex, a, pregOne);
}

// y = x * rstd * gamma (+ beta)
template <typename T_X, typename T_GAMMA, bool hasBeta>
__simd_vf__ inline void AddRmsNormDynMxQuantSplitRYVF(__ubuf__ float* xFp32Tmp, __ubuf__ T_GAMMA* gammaInUb,
                                                      __ubuf__ T_X* yInUb, __ubuf__ float* rstdInUb,
                                                      __ubuf__ T_GAMMA* betaInUb, uint16_t loopCols, uint32_t curN,
                                                      uint32_t rowIdx)
{
    RegTensor<float> xRegFp32, gammaRegFp32, rstdReg, betaRegFp32;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    RegTensor<float> yRegFp32;
#endif
    MaskReg maskReg;

    AscendC::MicroAPI::LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdInUb + rowIdx);
    uint32_t sregCount = curN;
    for (uint16_t r = 0; r < loopCols; ++r) {
        uint32_t offset = r * VL_F32;
        maskReg = UpdateMask<float>(sregCount);
        LoadTensorForDtypeTIn<float>(xFp32Tmp, xRegFp32, maskReg, offset);
        LoadTensorForDtypeTIn<T_GAMMA>(gammaInUb, gammaRegFp32, maskReg, offset);
        AscendC::MicroAPI::Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        AddRmsNormDynMxQuantSplitRBeta960Callee<T_GAMMA, T_X, hasBeta>(betaInUb, yInUb, betaRegFp32, xRegFp32,
                                                                       gammaRegFp32, maskReg, offset);
#else
        AscendC::MicroAPI::Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
        if constexpr (hasBeta) {
            LoadTensorForDtypeTIn<T_GAMMA>(betaInUb, betaRegFp32, maskReg, offset);
            AscendC::MicroAPI::Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
        }
        StoreTensorForDtypeTOut<T_X>(yInUb, xRegFp32, maskReg, offset);
#endif
    }
}

// y = x * rstd * gamma (+ beta)，双行展开 + 尾行
template <typename T_X, typename T_GAMMA, bool hasBeta>
__simd_vf__ inline void AddRmsNormDynMxQuantFullLoadYVF(__ubuf__ float* xFp32Tmp, __ubuf__ T_GAMMA* gammaInUb,
                                                        __ubuf__ T_X* yInUb, __ubuf__ float* rstdInUb,
                                                        __ubuf__ T_GAMMA* betaInUb, uint32_t numCol,
                                                        uint32_t numColAlign, uint16_t loopCols, uint16_t loopRowsFold,
                                                        uint16_t loopRowsHasLast)
{
    RegTensor<float> x1Reg, x2Reg, gammaReg, betaReg, rstd1Reg, rstd2Reg, mul1Reg, mul1UnrollReg, mul2Reg,
        mul2UnrollReg;

    for (uint16_t i = 0; i < loopRowsFold; ++i) {
        uint32_t sregCount = numCol;
        AscendC::MicroAPI::LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd1Reg, rstdInUb + DIGIT_TWO * i);
        AscendC::MicroAPI::LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd2Reg, rstdInUb + (DIGIT_TWO * i + 1));
        for (uint16_t r = 0; r < loopCols; ++r) {
            uint32_t offset1 = (DIGIT_TWO * i) * numColAlign + r * VL_F32;
            uint32_t offset2 = (DIGIT_TWO * i + 1) * numColAlign + r * VL_F32;
            MaskReg regCurLoop = UpdateMask<float>(sregCount);
            LoadTensorForDtypeTIn<float>(xFp32Tmp, x1Reg, regCurLoop, offset1);
            LoadTensorForDtypeTIn<float>(xFp32Tmp, x2Reg, regCurLoop, offset2);
            AscendC::MicroAPI::Mul(mul1Reg, x1Reg, rstd1Reg, regCurLoop);
            AscendC::MicroAPI::Mul(mul1UnrollReg, x2Reg, rstd2Reg, regCurLoop);
            LoadTensorForDtypeTIn<T_GAMMA>(gammaInUb, gammaReg, regCurLoop, r * VL_F32);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            AddRmsNormDynMxQuantFullLoadMulBeta960Callee<T_GAMMA, hasBeta>(
                betaInUb, betaReg, mul1Reg, mul1UnrollReg, gammaReg, mul2Reg, mul2UnrollReg, regCurLoop, r * VL_F32);
#else
            AscendC::MicroAPI::Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
            AscendC::MicroAPI::Mul(mul2UnrollReg, mul1UnrollReg, gammaReg, regCurLoop);
            if constexpr (hasBeta) {
                LoadTensorForDtypeTIn<T_GAMMA>(betaInUb, betaReg, regCurLoop, r * VL_F32);
                AscendC::MicroAPI::Add(mul2Reg, mul2Reg, betaReg, regCurLoop);
                AscendC::MicroAPI::Add(mul2UnrollReg, mul2UnrollReg, betaReg, regCurLoop);
            }
#endif
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (hasBeta) {
                AddRmsNormDynMxQuantFullLoadBetaStore960Callee<T_X>(yInUb, betaReg, mul2UnrollReg, regCurLoop, offset1,
                                                                    offset2);
            } else
#endif
            {
                StoreTensorForDtypeTOut<T_X>(yInUb, mul2Reg, regCurLoop, offset1);
                StoreTensorForDtypeTOut<T_X>(yInUb, mul2UnrollReg, regCurLoop, offset2);
            }
        }
    }
    for (uint16_t i = 0; i < loopRowsHasLast; ++i) {
        uint32_t sregCount = numCol;
        AscendC::MicroAPI::LoadAlign<float, LoadDist::DIST_BRC_B32>(rstd1Reg, rstdInUb + DIGIT_TWO * loopRowsFold);
        for (uint16_t r = 0; r < loopCols; ++r) {
            uint32_t offset = (DIGIT_TWO * loopRowsFold) * numColAlign + r * VL_F32;
            MaskReg regCurLoop = UpdateMask<float>(sregCount);
            LoadTensorForDtypeTIn<float>(xFp32Tmp, x1Reg, regCurLoop, offset);
            AscendC::MicroAPI::Mul(mul1Reg, x1Reg, rstd1Reg, regCurLoop);
            LoadTensorForDtypeTIn<T_GAMMA>(gammaInUb, gammaReg, regCurLoop, r * VL_F32);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            AddRmsNormDynMxQuantFullLoadLastBeta960Callee<T_GAMMA, T_X, hasBeta>(
                betaInUb, yInUb, betaReg, mul1Reg, gammaReg, mul2Reg, regCurLoop, r * VL_F32, offset);
#else
            AscendC::MicroAPI::Mul(mul2Reg, mul1Reg, gammaReg, regCurLoop);
            if constexpr (hasBeta) {
                LoadTensorForDtypeTIn<T_GAMMA>(betaInUb, betaReg, regCurLoop, r * VL_F32);
                AscendC::MicroAPI::Add(mul2Reg, mul2Reg, betaReg, regCurLoop);
            }
            StoreTensorForDtypeTOut<T_X>(yInUb, mul2Reg, regCurLoop, offset);
#endif
        }
    }
}

} // namespace AddRmsNormDynamicMxQuant

#endif // ADD_RMS_NORM_DYNAMIC_MX_QUANT_VF_H_
