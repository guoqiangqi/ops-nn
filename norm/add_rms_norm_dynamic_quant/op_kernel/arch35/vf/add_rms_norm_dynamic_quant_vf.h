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
 * \file add_rms_norm_dynamic_quant_vf.h
 * \brief AddRmsNormDynamicQuant 的 SIMD VF 计算段（__simd_vf__）。
 *
 */

#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_VF_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_VF_H_

#include "kernel_operator.h"
#include "../add_rms_norm_dynamic_quant_regbase_common.h"

namespace AddRmsNormDynamicQuant {

template <typename T_X, typename T_GAMMA, typename T_SMOOTH_SCALE, bool HAS_SMOOTH_SCALE, bool HAS_BETA, typename T_Y,
          bool Y3_MODE, bool Y4_MODE>
__simd_vf__ inline void AddRmsNormDynQuantYScaleVF(__ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                   __ubuf__ T_GAMMA* gammaAddr,
                                                   __ubuf__ T_SMOOTH_SCALE* smoothScaleAddr, __ubuf__ T_GAMMA* betaAddr,
                                                   __ubuf__ float* scaleAddr, __ubuf__ float* yTmpAddr,
                                                   __ubuf__ float* y3Addr, __ubuf__ T_GAMMA* y4Addr,
                                                   uint32_t rstdScaleOffset, uint32_t calCount, uint16_t repeatTimes)
{
    // VF0. Calc scale
    RegTensor<float> rstdReg, scaleReg;
    RegTensor<float> xRegFp32, yRegFp32, gammaRegFp32, betaRegFp32, smoothScaleRegFp32;
    MaskReg maskRegFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg maskReg;

    Duplicate(scaleReg, static_cast<float>(-INFINITY), maskRegFull); // Abs before reducemax, scaleReg >= 0
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdScaleOffset);
    for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
        maskReg = UpdateMask<float>(calCount);
        NormCommon::LoadCastRegVFCallee(xRegFp32, xAddr, idx, maskReg);
        NormCommon::LoadCastRegVFCallee(gammaRegFp32, gammaAddr, idx, maskReg);
        if constexpr (HAS_SMOOTH_SCALE) {
            NormCommon::LoadCastRegVFCallee(smoothScaleRegFp32, smoothScaleAddr, idx, maskReg);
        }
        if constexpr (HAS_BETA) {
            NormCommon::LoadCastRegVFCallee(betaRegFp32, betaAddr, idx, maskReg);
        }
        ComputeYAndAbsMaxVF<T_GAMMA, Y3_MODE, Y4_MODE, HAS_BETA, HAS_SMOOTH_SCALE>(
            xRegFp32, yRegFp32, rstdReg, gammaRegFp32, betaRegFp32, smoothScaleRegFp32, scaleReg, maskReg, maskRegFull,
            yTmpAddr, y3Addr, y4Addr, idx);
    }
    Reduce<AscendC::Reg::ReduceType::MAX>(scaleReg, scaleReg, maskRegFull);
    if constexpr (IsSameType<T_Y, int8_t>::value) {
        Muls(scaleReg, scaleReg, DIV_FACTOR_INT8, maskRegOne);
    } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
        Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E4M3FN, maskRegOne);
    } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
        Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E5M2, maskRegOne);
    } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
        Muls(scaleReg, scaleReg, DIV_FACTOR_HIFP8, maskRegOne);
    } else if constexpr (IsSameType<T_Y, int4b_t>::value) {
        Muls(scaleReg, scaleReg, DIV_FACTOR_INT4, maskRegOne);
    }
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + rstdScaleOffset, scaleReg, maskRegOne);
}

template <typename T_Y>
__simd_vf__ inline void AddRmsNormDynQuantYQuantVF(__ubuf__ YCopyDtype<T_Y>* yAddr, __ubuf__ float* scaleAddr,
                                                   __ubuf__ float* yTmpAddr, uint32_t rstdScaleOffset,
                                                   uint32_t calCount, uint16_t repeatTimes2)
{
    using TyCopy = YCopyDtype<T_Y>;
    // VF1. Calc y
    RegTensor<float> yRegFp32, yRegFp32Tmp, scaleReg;
    RegTensor<half> yRegHalf;
    RegTensor<TyCopy> yReg;
    MaskReg maskReg;

    LoadAlign<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleAddr + rstdScaleOffset);
    for (uint16_t idx = 0; idx < (uint16_t)repeatTimes2; idx++) {
        maskReg = UpdateMask<float>(calCount);
        LoadAlign<float>(yRegFp32, yTmpAddr + idx * V_LENGTH);
        Div(yRegFp32, yRegFp32, scaleReg, maskReg);
        if constexpr (IsSameType<T_Y, int8_t>::value) {
            Truncate<float, RoundMode::CAST_RINT>(yRegFp32Tmp, yRegFp32, maskReg);
            Cast<half, float, castTraitFp322Fp16>(yRegHalf, yRegFp32Tmp, maskReg);
            Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegHalf, maskReg);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH, yReg, maskReg);
        } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
            Cast<T_Y, float, castTraitFp322Fp8>(yReg, yRegFp32, maskReg);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH, yReg, maskReg);
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            Cast<T_Y, float, castTraitFp322Hifp8>(yReg, yRegFp32, maskReg);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH, yReg, maskReg);
        } else if constexpr (IsSameType<T_Y, int4b_t>::value) {
            RegTensor<int16_t> vregInt16Y;
            RegTensor<uint16_t> vregTmp1Y;
            RegTensor<uint8_t> vregTmp2Y;
            MaskReg mask4Int4 = CreateMask<float, MaskPattern::H>();
            Cast<int16_t, float, castTraitFp322Int16>(vregInt16Y, yRegFp32, maskReg);
            Cast<half, int16_t, castTraitInt162Half>(yRegHalf, vregInt16Y, maskReg);
            Pack(vregTmp1Y, (RegTensor<uint32_t>&)yRegHalf);
            Cast<int4x2_t, half, castTraitF162I8>((RegTensor<int4x2_t>&)vregTmp2Y, (RegTensor<half>&)vregTmp1Y,
                                                  maskReg);
            StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH / 2, vregTmp2Y, mask4Int4);
        }
    }
}

template <typename T_X, typename T_GAMMA, typename T_SMOOTH_SCALE, bool HAS_SMOOTH_SCALE, bool HAS_BETA, bool Y3_MODE,
          bool Y4_MODE>
__simd_vf__ inline void AddRmsNormDynQuantReduceMaxVF(__ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                      __ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_GAMMA* betaAddr,
                                                      __ubuf__ T_SMOOTH_SCALE* smoothScaleAddr,
                                                      __ubuf__ float* scaleAddr, __ubuf__ float* yTmpAddr,
                                                      __ubuf__ float* y3Addr, __ubuf__ T_GAMMA* y4Addr,
                                                      uint32_t rstdScaleOffset, uint32_t calCount, uint16_t repeatTimes)
{
    RegTensor<float> rstdReg, scaleReg, scaleLastReg;
    RegTensor<float> xRegFp32, yRegFp32, gammaRegFp32, betaRegFp32, smoothScaleRegFp32;
    MaskReg maskRegFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg maskReg;

    Duplicate(scaleReg, static_cast<float>(-INFINITY), maskRegFull); // Abs before reducemax, scaleReg >= 0
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdScaleOffset);
    LoadAlign<float>(scaleLastReg, scaleAddr + rstdScaleOffset);
    for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
        maskReg = UpdateMask<float>(calCount);
        NormCommon::LoadCastRegVFCallee(xRegFp32, xAddr, idx, maskReg);
        NormCommon::LoadCastRegVFCallee(gammaRegFp32, gammaAddr, idx, maskReg);
        if constexpr (HAS_BETA) {
            NormCommon::LoadCastRegVFCallee(betaRegFp32, betaAddr, idx, maskReg);
        }
        if constexpr (HAS_SMOOTH_SCALE) {
            NormCommon::LoadCastRegVFCallee(smoothScaleRegFp32, smoothScaleAddr, idx, maskReg);
        }
        ComputeYAndAbsMaxVF<T_GAMMA, Y3_MODE, Y4_MODE, HAS_BETA, HAS_SMOOTH_SCALE>(
            xRegFp32, yRegFp32, rstdReg, gammaRegFp32, betaRegFp32, smoothScaleRegFp32, scaleReg, maskReg, maskRegFull,
            yTmpAddr, y3Addr, y4Addr, idx);
    }
    Reduce<AscendC::Reg::ReduceType::MAX>(scaleReg, scaleReg, maskRegFull);
    Max(scaleReg, scaleReg, scaleLastReg, maskRegOne);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + rstdScaleOffset, scaleReg, maskRegOne);
}

template <typename T_Y>
__simd_vf__ inline void AddRmsNormDynQuantScaleVF(__ubuf__ float* scaleAddr, uint32_t rstdScaleOffset)
{
    RegTensor<float> scaleReg;
    MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();

    LoadAlign<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleAddr + rstdScaleOffset);
    if constexpr (IsSameType<T_Y, int8_t>::value) {
        Muls(scaleReg, scaleReg, DIV_FACTOR_INT8, maskRegOne);
    } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value) {
        Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E4M3FN, maskRegOne);
    } else if constexpr (IsSameType<T_Y, fp8_e5m2_t>::value) {
        Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E5M2, maskRegOne);
    } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
        Muls(scaleReg, scaleReg, DIV_FACTOR_HIFP8, maskRegOne);
    } else if constexpr (IsSameType<T_Y, int4b_t>::value) {
        Muls(scaleReg, scaleReg, DIV_FACTOR_INT4, maskRegOne);
    }
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + rstdScaleOffset, scaleReg, maskRegOne);
}

template <typename T_Y>
__simd_vf__ inline void AddRmsNormDynQuantYVF(__ubuf__ YCopyDtype<T_Y>* yAddr, __ubuf__ float* scaleAddr,
                                              __ubuf__ float* xAddr, uint32_t rstdScaleOffset, uint32_t calCount,
                                              uint16_t repeatTimes)
{
    using TyCopy = YCopyDtype<T_Y>;
    RegTensor<float> yRegFp32, yRegFp32Tmp, scaleReg;
    RegTensor<half> yRegHalf;
    RegTensor<TyCopy> yReg;
    MaskReg maskReg;

    LoadAlign<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleAddr + rstdScaleOffset);
    for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
        maskReg = UpdateMask<float>(calCount);
        LoadAlign<float>(yRegFp32, xAddr + idx * V_LENGTH);
        Div(yRegFp32, yRegFp32, scaleReg, maskReg);
        if constexpr (IsSameType<T_Y, int8_t>::value) {
            Truncate<float, RoundMode::CAST_RINT>(yRegFp32Tmp, yRegFp32, maskReg);
            Cast<half, float, castTraitFp322Fp16>(yRegHalf, yRegFp32Tmp, maskReg);
            Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegHalf, maskReg);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH, yReg, maskReg);
        } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
            Cast<T_Y, float, castTraitFp322Fp8>(yReg, yRegFp32, maskReg);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH, yReg, maskReg);
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            Cast<T_Y, float, castTraitFp322Hifp8>(yReg, yRegFp32, maskReg);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH, yReg, maskReg);
        } else if constexpr (IsSameType<T_Y, int4b_t>::value) {
            RegTensor<int16_t> vregInt16Y;
            RegTensor<uint16_t> vregTmp1Y;
            RegTensor<uint8_t> vregTmp2Y;
            MaskReg mask4Int4 = CreateMask<float, MaskPattern::H>();
            Cast<int16_t, float, castTraitFp322Int16>(vregInt16Y, yRegFp32, maskReg);
            Cast<half, int16_t, castTraitInt162Half>(yRegHalf, vregInt16Y, maskReg);
            Pack(vregTmp1Y, (RegTensor<uint32_t>&)yRegHalf);
            Cast<int4x2_t, half, castTraitF162I8>((RegTensor<int4x2_t>&)vregTmp2Y, (RegTensor<half>&)vregTmp1Y,
                                                  maskReg);
            StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(yAddr + idx * V_LENGTH / 2, vregTmp2Y, mask4Int4);
        }
    }
}

template <typename T_X>
__simd_vf__ inline void AddRmsNormDynQuantXAddVF(__ubuf__ T_X* x1InUb, __ubuf__ T_X* x2InUb, __ubuf__ T_X* xOutInUb,
                                                 __ubuf__ float* xOutTmp, uint32_t sreg, uint16_t loopCount)
{
    RegTensor<float> x1;
    RegTensor<float> xSum;
    RegTensor<float> x2;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; ++i) {
        uint32_t offset = i * V_LENGTH;
        pregLoop = UpdateMask<float>(sreg);
        NormCommon::LoadRegForDtypeCallee<T_X>(x1InUb, x1, pregLoop, offset);
        NormCommon::LoadRegForDtypeCallee<T_X>(x2InUb, x2, pregLoop, offset);
        Add(xSum, x1, x2, pregLoop);
        NormCommon::StoreRegForDtypeCallee<T_X>(xOutInUb, xSum, pregLoop, offset);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(xOutTmp + offset, xSum, pregLoop);
    }
}

template <typename T_X, typename T_XPF32, typename T_GAMMA, typename T_SMOOTHSCALE, bool HAS_SMOOTH_SCALE,
          bool HAS_BETA, typename T_YB8, bool Y3_MODE, bool Y4_MODE>
__simd_vf__ inline void AddRmsNormDynQuantMultiScaleVF(
    __ubuf__ T_XPF32* xAddr, __ubuf__ float* rstdAddr, __ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_GAMMA* betaAddr,
    __ubuf__ T_SMOOTHSCALE* smoothScaleAddr, __ubuf__ float* scaleAddr, __ubuf__ float* yTmpAddr,
    __ubuf__ float* y3Addr, __ubuf__ T_X* y4Addr, uint16_t repeatTimes, uint32_t remainderM, uint16_t remainderLoop,
    uint16_t headLoops, uint32_t mStride, uint32_t m32Stride, uint32_t calCount)
{
    // VF0. Calc scale
    RegTensor<float> rstdReg, scaleReg, rstdReg1, scaleReg1;
    RegTensor<float> xRegFp32, yRegFp32, gammaRegFp32, betaRegFp32, smoothScaleRegFp32;
    RegTensor<float> xRegFp32One, yRegFp32One;
    MaskReg maskRegFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg maskReg;

    for (uint16_t curA = 0; curA < headLoops; curA++) {
        Duplicate(scaleReg, static_cast<float>(-INFINITY), maskRegFull);  // Abs before reducemax, scaleReg >= 0
        Duplicate(scaleReg1, static_cast<float>(-INFINITY), maskRegFull); // Abs before reducemax, scaleReg >= 0
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + curA * NUM_TWO);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg1, rstdAddr + NUM_ONE + curA * NUM_TWO);
        uint32_t sregElewiseNum = calCount;
        for (uint16_t idx = 0; idx < repeatTimes; idx++) {
            maskReg = UpdateMask<float>(sregElewiseNum);
            NormCommon::LoadCastRegVFCallee(xRegFp32, xAddr + curA * NUM_TWO * mStride, idx, maskReg);
            NormCommon::LoadCastRegVFCallee(xRegFp32One, xAddr + (curA * NUM_TWO + NUM_ONE) * mStride, idx, maskReg);
            NormCommon::LoadCastRegVFCallee(gammaRegFp32, gammaAddr, idx, maskReg);
            if constexpr (HAS_BETA) {
                NormCommon::LoadCastRegVFCallee(betaRegFp32, betaAddr, idx, maskReg);
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                NormCommon::LoadCastRegVFCallee(smoothScaleRegFp32, smoothScaleAddr, idx, maskReg);
            }
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
            Mul(xRegFp32One, xRegFp32One, rstdReg1, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (HAS_BETA && !Y3_MODE && !Y4_MODE) {
                MulDstAdd<float, MaskMergeMode::ZEROING>(xRegFp32, gammaRegFp32, betaRegFp32, maskReg);
                MulDstAdd<float, MaskMergeMode::ZEROING>(xRegFp32One, gammaRegFp32, betaRegFp32, maskReg);
            } else
#endif
            {
                Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                Mul(xRegFp32One, xRegFp32One, gammaRegFp32, maskReg);
                if constexpr (Y3_MODE) {
                    NormCommon::StoreRegForDtypeCallee<float>(y3Addr + curA * NUM_TWO * m32Stride, xRegFp32, maskReg,
                                                              idx * V_LENGTH);
                    NormCommon::StoreRegForDtypeCallee<float>(y3Addr + (curA * NUM_TWO + NUM_ONE) * m32Stride,
                                                              xRegFp32One, maskReg, idx * V_LENGTH);
                }
                if constexpr (Y4_MODE) {
                    NormCommon::StoreRegForDtypeCallee<T_X>(y4Addr + curA * NUM_TWO * mStride, xRegFp32, maskReg,
                                                            idx * V_LENGTH);
                    NormCommon::StoreRegForDtypeCallee<T_X>(y4Addr + (curA * NUM_TWO + NUM_ONE) * mStride, xRegFp32One,
                                                            maskReg, idx * V_LENGTH);
                }
                if constexpr (HAS_BETA) {
                    Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
                    Add(xRegFp32One, xRegFp32One, betaRegFp32, maskReg);
                }
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                Mul(yRegFp32, xRegFp32, smoothScaleRegFp32, maskReg);
                Mul(yRegFp32One, xRegFp32One, smoothScaleRegFp32, maskReg);
                StoreAlign<float>(yTmpAddr + curA * NUM_TWO * m32Stride + idx * V_LENGTH, yRegFp32, maskReg);
                StoreAlign<float>(yTmpAddr + (curA * NUM_TWO + NUM_ONE) * m32Stride + idx * V_LENGTH, yRegFp32One,
                                  maskReg);
                Abs(yRegFp32, yRegFp32, maskReg);                    // VF abs is zeroing mode
                Abs(yRegFp32One, yRegFp32One, maskReg);              // VF abs is zeroing mode
                Max(scaleReg, scaleReg, yRegFp32, maskRegFull);      // Using full mask
                Max(scaleReg1, scaleReg1, yRegFp32One, maskRegFull); // Using full mask
            } else {
                StoreAlign<float>(yTmpAddr + curA * NUM_TWO * m32Stride + idx * V_LENGTH, xRegFp32, maskReg);
                StoreAlign<float>(yTmpAddr + (curA * NUM_TWO + NUM_ONE) * m32Stride + idx * V_LENGTH, xRegFp32One,
                                  maskReg);
                Abs(yRegFp32, xRegFp32, maskReg);                    // VF abs is zeroing mode
                Abs(yRegFp32One, xRegFp32One, maskReg);              // VF abs is zeroing mode
                Max(scaleReg, scaleReg, yRegFp32, maskRegFull);      // Using full mask
                Max(scaleReg1, scaleReg1, yRegFp32One, maskRegFull); // Using full mask
            }
        }
        Reduce<AscendC::Reg::ReduceType::MAX>(scaleReg, scaleReg, maskRegFull);
        Reduce<AscendC::Reg::ReduceType::MAX>(scaleReg1, scaleReg1, maskRegFull);
        if constexpr (IsSameType<T_YB8, int8_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_INT8, maskRegOne);
            Muls(scaleReg1, scaleReg1, DIV_FACTOR_INT8, maskRegOne);
        } else if constexpr (IsSameType<T_YB8, fp8_e4m3fn_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E4M3FN, maskRegOne);
            Muls(scaleReg1, scaleReg1, DIV_FACTOR_FP8E4M3FN, maskRegOne);
        } else if constexpr (IsSameType<T_YB8, fp8_e5m2_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E5M2, maskRegOne);
            Muls(scaleReg1, scaleReg1, DIV_FACTOR_FP8E5M2, maskRegOne);
        } else if constexpr (IsSameType<T_YB8, hifloat8_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_HIFP8, maskRegOne);
            Muls(scaleReg1, scaleReg1, DIV_FACTOR_HIFP8, maskRegOne);
        } else if constexpr (IsSameType<T_YB8, int4b_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_INT4, maskRegOne);
            Muls(scaleReg1, scaleReg1, DIV_FACTOR_INT4, maskRegOne);
        }
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + curA * NUM_TWO, scaleReg, maskRegOne);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + curA * NUM_TWO + NUM_ONE, scaleReg1,
                                                             maskRegOne);
    }
    for (uint16_t curA = 0; curA < remainderLoop; curA++) {
        Duplicate(scaleReg, static_cast<float>(-INFINITY), maskRegFull); // Abs before reducemax, scaleReg >= 0
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + remainderM);
        uint32_t sregElewiseNum = calCount;
        for (uint16_t idx = 0; idx < repeatTimes; idx++) {
            maskReg = UpdateMask<float>(sregElewiseNum);
            NormCommon::LoadCastRegVFCallee(xRegFp32, xAddr + remainderM * mStride, idx, maskReg);
            NormCommon::LoadCastRegVFCallee(gammaRegFp32, gammaAddr, idx, maskReg);
            if constexpr (HAS_BETA) {
                NormCommon::LoadCastRegVFCallee(betaRegFp32, betaAddr, idx, maskReg);
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                NormCommon::LoadCastRegVFCallee(smoothScaleRegFp32, smoothScaleAddr, idx, maskReg);
            }
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (HAS_BETA && !Y3_MODE && !Y4_MODE) {
                MulDstAdd<float, MaskMergeMode::ZEROING>(xRegFp32, gammaRegFp32, betaRegFp32, maskReg);
            } else
#endif
            {
                Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                if constexpr (Y3_MODE) {
                    NormCommon::StoreRegForDtypeCallee<float>(y3Addr + remainderM * m32Stride, xRegFp32, maskReg,
                                                              idx * V_LENGTH);
                }
                if constexpr (Y4_MODE) {
                    NormCommon::StoreRegForDtypeCallee<T_X>(y4Addr + remainderM * mStride, xRegFp32, maskReg,
                                                            idx * V_LENGTH);
                }
                if constexpr (HAS_BETA) {
                    Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
                }
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                Mul(yRegFp32, xRegFp32, smoothScaleRegFp32, maskReg);
                StoreAlign<float>(yTmpAddr + remainderM * m32Stride + idx * V_LENGTH, yRegFp32, maskReg);
                Abs(yRegFp32, yRegFp32, maskReg);               // VF abs is zeroing mode
                Max(scaleReg, scaleReg, yRegFp32, maskRegFull); // Using full mask
            } else {
                StoreAlign<float>(yTmpAddr + remainderM * m32Stride + idx * V_LENGTH, xRegFp32, maskReg);
                Abs(yRegFp32, xRegFp32, maskReg);               // VF abs is zeroing mode
                Max(scaleReg, scaleReg, yRegFp32, maskRegFull); // Using full mask
            }
        }
        Reduce<AscendC::Reg::ReduceType::MAX>(scaleReg, scaleReg, maskRegFull);
        if constexpr (IsSameType<T_YB8, int8_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_INT8, maskRegOne);
        } else if constexpr (IsSameType<T_YB8, fp8_e4m3fn_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E4M3FN, maskRegOne);
        } else if constexpr (IsSameType<T_YB8, fp8_e5m2_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_FP8E5M2, maskRegOne);
        } else if constexpr (IsSameType<T_YB8, hifloat8_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_HIFP8, maskRegOne);
        } else if constexpr (IsSameType<T_YB8, int4b_t>::value) {
            Muls(scaleReg, scaleReg, DIV_FACTOR_INT4, maskRegOne);
        }
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + remainderM, scaleReg, maskRegOne);
    }
}

template <typename T_Y>
__simd_vf__ inline void AddRmsNormDynQuantMultiYVF(__ubuf__ YCopyDtype<T_Y>* yAddr, __ubuf__ float* scaleAddr,
                                                   __ubuf__ float* yTmpAddr, uint32_t calCount, uint16_t repeatTimes,
                                                   uint16_t curAloops, uint64_t baseNB32Align_, uint64_t baseNB8Align_)
{
    using yCopyDtype = YCopyDtype<T_Y>;
    // VF1. Calc y
    RegTensor<float> yRegFp32, yRegFp32Tmp, scaleReg;
    RegTensor<half> yRegHalf;
    RegTensor<yCopyDtype> yReg;
    MaskReg maskReg;
    for (uint16_t curA = 0; curA < curAloops; curA++) {
        uint32_t sregElewiseNum = calCount;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleAddr + curA);
        for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
            maskReg = UpdateMask<float>(sregElewiseNum);
            LoadAlign<float>(yRegFp32, yTmpAddr + curA * baseNB32Align_ + idx * V_LENGTH);
            Div(yRegFp32, yRegFp32, scaleReg, maskReg);
            if constexpr (IsSameType<T_Y, int8_t>::value) {
                Truncate<float, RoundMode::CAST_RINT>(yRegFp32Tmp, yRegFp32, maskReg);
                Cast<half, float, castTraitFp322Fp16>(yRegHalf, yRegFp32Tmp, maskReg);
                Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegHalf, maskReg);
                StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + curA * baseNB8Align_ + idx * V_LENGTH, yReg,
                                                           maskReg);
            } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
                Cast<T_Y, float, castTraitFp322Fp8>(yReg, yRegFp32, maskReg);
                StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + curA * baseNB8Align_ + idx * V_LENGTH, yReg,
                                                           maskReg);
            } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                Cast<T_Y, float, castTraitFp322Hifp8>(yReg, yRegFp32, maskReg);
                StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + curA * baseNB8Align_ + idx * V_LENGTH, yReg,
                                                           maskReg);
            } else if constexpr (IsSameType<T_Y, int4b_t>::value) {
                RegTensor<int16_t> vregInt16Y;
                RegTensor<uint16_t> vregTmp1Y;
                RegTensor<uint8_t> vregTmp2Y;
                MaskReg mask4Int4 = CreateMask<float, MaskPattern::H>();
                Cast<int16_t, float, castTraitFp322Int16>(vregInt16Y, yRegFp32, maskReg);
                Cast<half, int16_t, castTraitInt162Half>(yRegHalf, vregInt16Y, maskReg);
                Pack(vregTmp1Y, (RegTensor<uint32_t>&)yRegHalf);
                Cast<int4x2_t, half, castTraitF162I8>((RegTensor<int4x2_t>&)vregTmp2Y, (RegTensor<half>&)vregTmp1Y,
                                                      maskReg);
                StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(yAddr + curA * baseNB8Align_ + idx * V_LENGTH / 2,
                                                               vregTmp2Y, mask4Int4);
            }
        }
    }
}

template <typename T_Y>
__simd_vf__ inline void AddRmsNormDynQuantRoundQuantVF(__ubuf__ YCopyDtype<T_Y>* dstAddr, __ubuf__ float* srcAddr,
                                                       uint16_t repeatTimes, uint32_t count)
{
    using yCopyDtype = YCopyDtype<T_Y>;
    RegTensor<float> srcReg;
    RegTensor<float> tmpReg;
    RegTensor<half> yRegHalf;
    RegTensor<yCopyDtype> dstReg;
    MaskReg maskReg;

    for (uint16_t idx = 0; idx < repeatTimes; idx++) {
        maskReg = UpdateMask<float>(count);
        LoadAlign<float>(srcReg, srcAddr + idx * V_LENGTH);

        if constexpr (IsSameType<T_Y, int8_t>::value) {
            Truncate<float, RoundMode::CAST_RINT>(tmpReg, srcReg, maskReg);
            Cast<half, float, castTraitFp322Fp16>(yRegHalf, tmpReg, maskReg);
            Cast<T_Y, half, castTraitFp162Int8>(dstReg, yRegHalf, maskReg);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(dstAddr + idx * V_LENGTH, dstReg, maskReg);
        } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
            Cast<T_Y, float, castTraitFp322Fp8>(dstReg, srcReg, maskReg);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(dstAddr + idx * V_LENGTH, dstReg, maskReg);
        } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
            Cast<T_Y, float, castTraitFp322Hifp8>(dstReg, srcReg, maskReg);
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(dstAddr + idx * V_LENGTH, dstReg, maskReg);
        } else if constexpr (IsSameType<T_Y, int4b_t>::value) {
            RegTensor<int16_t> vregInt16Y;
            RegTensor<uint16_t> vregTmp1Y;
            RegTensor<uint8_t> vregTmp2Y;
            MaskReg mask4Int4 = CreateMask<float, MaskPattern::H>();
            Truncate<float, RoundMode::CAST_RINT>(tmpReg, srcReg, maskReg);
            Cast<int16_t, float, castTraitFp322Int16>(vregInt16Y, tmpReg, maskReg);
            Cast<half, int16_t, castTraitInt162Half>(yRegHalf, vregInt16Y, maskReg);
            Pack(vregTmp1Y, (RegTensor<uint32_t>&)yRegHalf);
            Cast<int4x2_t, half, castTraitF162I8>((RegTensor<int4x2_t>&)vregTmp2Y, (RegTensor<half>&)vregTmp1Y,
                                                  maskReg);
            StoreAlign<uint8_t, StoreDist::DIST_PACK4_B32>(dstAddr + idx * V_LENGTH / 2, vregTmp2Y, mask4Int4);
        }
    }
}

} // namespace AddRmsNormDynamicQuant

#endif // ADD_RMS_NORM_DYNAMIC_QUANT_VF_H_
