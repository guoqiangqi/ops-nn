/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR
 * A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */

/*!
 * \file add_rms_norm_dynamic_quant_vf.h
 * \brief AddRmsNormDynamicQuant 的 SIMD VF 计算段（__simd_vf__）。
 *
 */

#ifndef ADD_RMS_NORM_DYNAMIC_QUANT_VF_H_
#define ADD_RMS_NORM_DYNAMIC_QUANT_VF_H_

#include "../add_rms_norm_dynamic_quant_regbase_common.h"
#include "kernel_operator.h"
namespace AddRmsNormDynamicQuant {
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::MulDstAdd;
using AscendC::Reg::Reduce;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::UpdateMask;

template <typename T_X, typename T_GAMMA, typename T_SMOOTH_SCALE, bool HAS_SMOOTH_SCALE, bool HAS_BETA, typename T_Y,
          bool Y3_MODE, bool Y4_MODE>
__simd_vf__ inline void AddRmsNormDynQuantYScaleVF(__ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                   __ubuf__ T_GAMMA* gammaAddr,
                                                   __ubuf__ T_SMOOTH_SCALE* smoothScaleAddr, __ubuf__ T_GAMMA* betaAddr,
                                                   __ubuf__ float* scaleAddr, __ubuf__ float* yTmpAddr,
                                                   __ubuf__ float* y3Addr, __ubuf__ T_GAMMA* y4Addr,
                                                   uint32_t rstdScaleOffset, uint32_t calCount, uint16_t repeatTimes)
{
    RegTensor<float> rstdReg, scaleReg;
    RegTensor<float> xRegFp32, yRegFp32, gammaRegFp32, betaRegFp32, smoothScaleRegFp32;
    MaskReg maskRegFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg maskReg;

    Duplicate(scaleReg, static_cast<float>(-INFINITY),
              maskRegFull); // Abs before reducemax, scaleReg >= 0
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdScaleOffset);
    for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
        maskReg = UpdateMask<float>(calCount);
        NormCommon::LoadCastRegVFAddrRegCallee(xRegFp32, xAddr, AscendC::Reg::CreateAddrReg<T_X>(idx, V_LENGTH),
                                               maskReg);
        NormCommon::LoadCastRegVFAddrRegCallee(gammaRegFp32, gammaAddr,
                                               AscendC::Reg::CreateAddrReg<T_GAMMA>(idx, V_LENGTH), maskReg);
        if constexpr (HAS_SMOOTH_SCALE) {
            NormCommon::LoadCastRegVFAddrRegCallee(smoothScaleRegFp32, smoothScaleAddr,
                                                   AscendC::Reg::CreateAddrReg<T_SMOOTH_SCALE>(idx, V_LENGTH), maskReg);
        }
        if constexpr (HAS_BETA) {
            NormCommon::LoadCastRegVFAddrRegCallee(betaRegFp32, betaAddr,
                                                   AscendC::Reg::CreateAddrReg<T_GAMMA>(idx, V_LENGTH), maskReg);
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

    Duplicate(scaleReg, static_cast<float>(-INFINITY),
              maskRegFull); // Abs before reducemax, scaleReg >= 0
    LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdScaleOffset);
    LoadAlign<float>(scaleLastReg, scaleAddr + rstdScaleOffset);
    for (uint16_t idx = 0; idx < (uint16_t)repeatTimes; idx++) {
        maskReg = UpdateMask<float>(calCount);
        NormCommon::LoadCastRegVFAddrRegCallee(xRegFp32, xAddr, AscendC::Reg::CreateAddrReg<T_X>(idx, V_LENGTH),
                                               maskReg);
        NormCommon::LoadCastRegVFAddrRegCallee(gammaRegFp32, gammaAddr,
                                               AscendC::Reg::CreateAddrReg<T_GAMMA>(idx, V_LENGTH), maskReg);
        if constexpr (HAS_BETA) {
            NormCommon::LoadCastRegVFAddrRegCallee(betaRegFp32, betaAddr,
                                                   AscendC::Reg::CreateAddrReg<T_GAMMA>(idx, V_LENGTH), maskReg);
        }
        if constexpr (HAS_SMOOTH_SCALE) {
            NormCommon::LoadCastRegVFAddrRegCallee(smoothScaleRegFp32, smoothScaleAddr,
                                                   AscendC::Reg::CreateAddrReg<T_SMOOTH_SCALE>(idx, V_LENGTH), maskReg);
        }
        ComputeYAndAbsMaxVF<T_GAMMA, Y3_MODE, Y4_MODE, HAS_BETA, HAS_SMOOTH_SCALE>(
            xRegFp32, yRegFp32, rstdReg, gammaRegFp32, betaRegFp32, smoothScaleRegFp32, scaleReg, maskReg, maskRegFull,
            yTmpAddr, y3Addr, y4Addr, idx);
    }
    Reduce<AscendC::Reg::ReduceType::MAX>(scaleReg, scaleReg, maskRegFull);
    Max(scaleReg, scaleReg, scaleLastReg, maskRegOne);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + rstdScaleOffset, scaleReg, maskRegOne);
}

template <typename T_X, typename T_XPF32, typename T_GAMMA, typename T_SMOOTHSCALE, bool HAS_SMOOTH_SCALE,
          bool HAS_BETA, typename T_YB8, bool Y3_MODE, bool Y4_MODE>
__simd_vf__ inline void AddRmsNormDynQuantMultiScaleVF(
    __ubuf__ T_XPF32* xAddr, __ubuf__ float* rstdAddr, __ubuf__ T_GAMMA* gammaAddr, __ubuf__ T_GAMMA* betaAddr,
    __ubuf__ T_SMOOTHSCALE* smoothScaleAddr, __ubuf__ float* scaleAddr, __ubuf__ float* yTmpAddr,
    __ubuf__ float* y3Addr, __ubuf__ T_X* y4Addr, uint16_t repeatTimes, uint32_t remainderM, uint16_t remainderLoop,
    uint16_t headLoops, uint32_t mStride, uint32_t m32Stride, uint32_t calCount)
{
    RegTensor<float> rstdReg, scaleReg, rstdReg1, scaleReg1;
    RegTensor<float> xRegFp32, yRegFp32, gammaRegFp32, betaRegFp32, smoothScaleRegFp32;
    RegTensor<float> xRegFp32One, yRegFp32One;
    MaskReg maskRegFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskRegOne = CreateMask<float, MaskPattern::VL1>();
    MaskReg maskReg;

    for (uint16_t curA = 0; curA < headLoops; curA++) {
        Duplicate(scaleReg, static_cast<float>(-INFINITY),
                  maskRegFull); // Abs before reducemax, scaleReg >= 0
        Duplicate(scaleReg1, static_cast<float>(-INFINITY),
                  maskRegFull); // Abs before reducemax, scaleReg >= 0
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(curA, NUM_TWO);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr, arOff0);
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg1, rstdAddr + static_cast<uint32_t>(NUM_ONE + curA * NUM_TWO));
        uint32_t sregElewiseNum = calCount;
        uint32_t strideXM = NUM_TWO * mStride;
        uint32_t strideXM32 = NUM_TWO * m32Stride;
        for (uint16_t idx = 0; idx < repeatTimes; idx++) {
            maskReg = UpdateMask<float>(sregElewiseNum);
            AddrReg xOff = CreateAddrReg<T_XPF32>(curA, strideXM, idx, V_LENGTH);
            AddrReg xOffOne = CreateAddrReg<T_XPF32>(curA, strideXM, idx, V_LENGTH);
            NormCommon::LoadCastRegVFAddrRegCallee(xRegFp32, xAddr, xOff, maskReg);
            NormCommon::LoadCastRegVFAddrRegCallee(xRegFp32One, xAddr + mStride, xOffOne, maskReg);
            NormCommon::LoadCastRegVFAddrRegCallee(gammaRegFp32, gammaAddr,
                                                   AscendC::Reg::CreateAddrReg<T_GAMMA>(idx, V_LENGTH), maskReg);
            if constexpr (HAS_BETA) {
                NormCommon::LoadCastRegVFAddrRegCallee(betaRegFp32, betaAddr,
                                                       AscendC::Reg::CreateAddrReg<T_GAMMA>(idx, V_LENGTH), maskReg);
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                NormCommon::LoadCastRegVFAddrRegCallee(smoothScaleRegFp32, smoothScaleAddr,
                                                       AscendC::Reg::CreateAddrReg<T_SMOOTHSCALE>(idx, V_LENGTH),
                                                       maskReg);
            }
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
            Mul(xRegFp32One, xRegFp32One, rstdReg1, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (HAS_BETA && !Y3_MODE && !Y4_MODE) {
                MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(xRegFp32, gammaRegFp32, betaRegFp32, maskReg);
                MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(xRegFp32One, gammaRegFp32, betaRegFp32, maskReg);
            } else
#endif
            {
                Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                Mul(xRegFp32One, xRegFp32One, gammaRegFp32, maskReg);
                if constexpr (Y3_MODE) {
                    AddrReg y3Off = CreateAddrReg<float>(curA, strideXM32, idx, V_LENGTH);
                    AddrReg y3OffOne = CreateAddrReg<float>(curA, strideXM32, idx, V_LENGTH);
                    NormCommon::StoreRegForDtypeAddrRegCallee<float>(y3Addr, xRegFp32, maskReg, y3Off);
                    NormCommon::StoreRegForDtypeAddrRegCallee<float>(y3Addr + m32Stride, xRegFp32One, maskReg,
                                                                     y3OffOne);
                }
                if constexpr (Y4_MODE) {
                    AddrReg y4Off = CreateAddrReg<T_X>(curA, strideXM, idx, V_LENGTH);
                    AddrReg y4OffOne = CreateAddrReg<T_X>(curA, strideXM, idx, V_LENGTH);
                    NormCommon::StoreRegForDtypeAddrRegCallee<T_X>(y4Addr, xRegFp32, maskReg, y4Off);
                    NormCommon::StoreRegForDtypeAddrRegCallee<T_X>(y4Addr + mStride, xRegFp32One, maskReg, y4OffOne);
                }
                if constexpr (HAS_BETA) {
                    Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
                    Add(xRegFp32One, xRegFp32One, betaRegFp32, maskReg);
                }
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                Mul(yRegFp32, xRegFp32, smoothScaleRegFp32, maskReg);
                Mul(yRegFp32One, xRegFp32One, smoothScaleRegFp32, maskReg);
                AddrReg yTmpOff = CreateAddrReg<float>(curA, strideXM32, idx, V_LENGTH);
                AddrReg yTmpOffOne = CreateAddrReg<float>(curA, strideXM32, idx, V_LENGTH);
                StoreAlign<float>(yTmpAddr, yRegFp32, yTmpOff, maskReg);
                StoreAlign<float>(yTmpAddr + m32Stride, yRegFp32One, yTmpOffOne, maskReg);
                Abs(yRegFp32, yRegFp32, maskReg);                    // VF abs is zeroing mode
                Abs(yRegFp32One, yRegFp32One, maskReg);              // VF abs is zeroing mode
                Max(scaleReg, scaleReg, yRegFp32, maskRegFull);      // Using full mask
                Max(scaleReg1, scaleReg1, yRegFp32One, maskRegFull); // Using full mask
            } else {
                AddrReg yTmpOff = CreateAddrReg<float>(curA, strideXM32, idx, V_LENGTH);
                AddrReg yTmpOffOne = CreateAddrReg<float>(curA, strideXM32, idx, V_LENGTH);
                StoreAlign<float>(yTmpAddr, xRegFp32, yTmpOff, maskReg);
                StoreAlign<float>(yTmpAddr + m32Stride, xRegFp32One, yTmpOffOne, maskReg);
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
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(curA, NUM_TWO);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr, scaleReg, arOff1, maskRegOne);

        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(curA, NUM_TWO);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(scaleAddr + NUM_ONE, scaleReg1, arOff2, maskRegOne);
    }
    for (uint16_t curA = 0; curA < remainderLoop; curA++) {
        Duplicate(scaleReg, static_cast<float>(-INFINITY),
                  maskRegFull); // Abs before reducemax, scaleReg >= 0
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + remainderM);
        uint32_t sregElewiseNum = calCount;
        for (uint16_t idx = 0; idx < repeatTimes; idx++) {
            maskReg = UpdateMask<float>(sregElewiseNum);
            NormCommon::LoadCastRegVFAddrRegCallee(xRegFp32, xAddr + remainderM * mStride,
                                                   AscendC::Reg::CreateAddrReg<T_X>(idx, V_LENGTH), maskReg);
            NormCommon::LoadCastRegVFAddrRegCallee(gammaRegFp32, gammaAddr,
                                                   AscendC::Reg::CreateAddrReg<T_GAMMA>(idx, V_LENGTH), maskReg);
            if constexpr (HAS_BETA) {
                NormCommon::LoadCastRegVFAddrRegCallee(betaRegFp32, betaAddr,
                                                       AscendC::Reg::CreateAddrReg<T_GAMMA>(idx, V_LENGTH), maskReg);
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                NormCommon::LoadCastRegVFAddrRegCallee(smoothScaleRegFp32, smoothScaleAddr,
                                                       AscendC::Reg::CreateAddrReg<T_SMOOTHSCALE>(idx, V_LENGTH),
                                                       maskReg);
            }
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (HAS_BETA && !Y3_MODE && !Y4_MODE) {
                MulDstAdd<float, AscendC::Reg::MaskMergeMode::ZEROING>(xRegFp32, gammaRegFp32, betaRegFp32, maskReg);
            } else
#endif
            {
                Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                if constexpr (Y3_MODE) {
                    NormCommon::StoreRegForDtypeAddrRegCallee<float>(y3Addr + remainderM * m32Stride, xRegFp32, maskReg,
                                                                     AscendC::Reg::CreateAddrReg<float>(idx, V_LENGTH));
                }
                if constexpr (Y4_MODE) {
                    NormCommon::StoreRegForDtypeAddrRegCallee<T_X>(y4Addr + remainderM * mStride, xRegFp32, maskReg,
                                                                   AscendC::Reg::CreateAddrReg<T_X>(idx, V_LENGTH));
                }
                if constexpr (HAS_BETA) {
                    Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
                }
            }
            if constexpr (HAS_SMOOTH_SCALE) {
                Mul(yRegFp32, xRegFp32, smoothScaleRegFp32, maskReg);
                StoreAlign<float>(yTmpAddr + static_cast<uint32_t>(remainderM * m32Stride + idx * V_LENGTH), yRegFp32,
                                  maskReg);
                Abs(yRegFp32, yRegFp32, maskReg);               // VF abs is zeroing mode
                Max(scaleReg, scaleReg, yRegFp32, maskRegFull); // Using full mask
            } else {
                StoreAlign<float>(yTmpAddr + static_cast<uint32_t>(remainderM * m32Stride + idx * V_LENGTH), xRegFp32,
                                  maskReg);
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

} // namespace AddRmsNormDynamicQuant

#endif // ADD_RMS_NORM_DYNAMIC_QUANT_VF_H_
