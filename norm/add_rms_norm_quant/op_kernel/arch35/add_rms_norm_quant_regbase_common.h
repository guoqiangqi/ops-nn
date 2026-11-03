/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file add_rms_norm_quant_regbase_common.h
 * \brief
 */
#ifndef ADD_RMS_NORM_QUANT_REGBASE_COMMON_H_
#define ADD_RMS_NORM_QUANT_REGBASE_COMMON_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "../../rms_norm/arch35/rms_norm_regbase_common.h"

namespace AddRmsNormQuant {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;
using RmsNorm::castTraitFp322Fp8;
using RmsNorm::castTraitFp322Hifp8;
using RmsNorm::CopyInX;
using RmsNorm::CopyOutX;
using RmsNorm::CopyOutY;
using RmsNorm::GetOverflowMode;
using RmsNorm::SetOverflowMode;
using RmsNorm::YCopyOutImpl;

constexpr int32_t CONST_FACTOR_2 = 2;
constexpr uint32_t SUM_COUNT = 2;

constexpr int32_t VL_SIZE = GetVRegSize();
constexpr int32_t V_LENGTH = (VL_SIZE / sizeof(float));
constexpr uint64_t UB_BLOCK_SIZE = platform::GetUbBlockSize();
constexpr uint64_t ALIGN_512_FACTOR = 512;
constexpr uint64_t ALIGN_32_FACTOR = UB_BLOCK_SIZE;
constexpr uint64_t BLOCK_SIZE = UB_BLOCK_SIZE;
constexpr uint64_t B32_BLOCK_NUM = UB_BLOCK_SIZE / sizeof(float);
constexpr uint64_t B8_BLOCK_NUM = UB_BLOCK_SIZE / sizeof(int8_t);
// NormCommon::ReduceSumRstd 以 2 个 fp32 vreg 为一个 repeat（见 norm_common/op_kernel/
// reduce_common_regbase.h 中 remainRepeats / masterRepeats 的算法），reduceBuf 定长须同口径
constexpr uint64_t REDUCE_VREG_PER_REPEAT = 2;

__simd_callee__ inline void QuantDiv(RegTensor<float>& dst, RegTensor<float>& numerator, RegTensor<float>& denominator,
                                     MaskReg& mask)
{
    RegTensor<float> numeratorAbs, denominatorAbs, minNormal;
    RegTensor<float> numeratorScaled, denominatorScaled, numeratorSafe, denominatorSafe;
    MaskReg numeratorSmall, denominatorSmall, eitherSmall;
    Duplicate(minNormal, 0x1p-126f, mask);
    Abs(numeratorAbs, numerator, mask);
    Abs(denominatorAbs, denominator, mask);
    Compare<float, CMPMODE::LT>(numeratorSmall, numeratorAbs, minNormal, mask);
    Compare<float, CMPMODE::LT>(denominatorSmall, denominatorAbs, minNormal, mask);
    Or(eitherSmall, numeratorSmall, denominatorSmall, mask);
    // Scale both operands exactly so nonzero subnormals reach the normal range.
    // Overflow of the other operand only occurs when the original quotient
    // already overflows or underflows FP32. Normal input pairs stay unchanged.
    Muls(numeratorScaled, numerator, 0x1p24f, eitherSmall);
    Muls(denominatorScaled, denominator, 0x1p24f, eitherSmall);
    Select(numeratorSafe, numeratorScaled, numerator, eitherSmall);
    Select(denominatorSafe, denominatorScaled, denominator, eitherSmall);
    Div(dst, numeratorSafe, denominatorSafe, mask);
}

constexpr AscendC::Reg::CastTrait castTraitF162F32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
constexpr AscendC::Reg::CastTrait castTraitFp322Int32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait castTraitInt322Fp32 = {
    AscendC::Reg::RegLayout::UNKNOWN,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait castTraitFp322Fp16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait castTraitFp162Int8 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_TRUNC,
};

} // namespace AddRmsNormQuant

// VF 定义依赖上方声明的 CastTrait 常量与 using 声明
namespace AddRmsNormQuant {

// ---------------------------------------------------------------------------
// __simd_callee__ 辅助函数（自 KernelAddRmsNormQuantRegbasePerf 的私有成员迁出为自由函数，
// 仅被下方 VF 体内调用）
// ---------------------------------------------------------------------------

template <typename T_IN>
__simd_callee__ inline void LoadTensorForDtypeTIn(__ubuf__ T_IN* src, RegTensor<float>& dst, MaskReg& preg,
                                                  uint32_t offset)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        LoadAlign<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else if constexpr (IsSameType<T_IN, int32_t>::value) {
        RegTensor<T_IN> xIn;
        LoadAlign<int32_t, LoadDist::DIST_NORM>(xIn, src + offset);
        Cast<float, T_IN, castTraitInt322Fp32>(dst, xIn, preg);
    } else {
        RegTensor<T_IN> xIn;
        LoadAlign<T_IN, LoadDist::DIST_UNPACK_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitF162F32>(dst, xIn, preg);
    }
}

template <typename T_OUT>
__simd_callee__ inline void StoreTensorForDtypeTOut(__ubuf__ T_OUT* dst, RegTensor<float>& xRegFp32, MaskReg& preg,
                                                    uint32_t offset)
{
    if constexpr (IsSameType<T_OUT, float>::value) {
        StoreAlign<T_OUT, StoreDist::DIST_NORM>(dst + offset, xRegFp32, preg);
    } else if constexpr (IsSameType<T_OUT, int8_t>::value) {
        RegTensor<T_OUT> xOut;
        RegTensor<half> xRegFp16;
        RegTensor<int32_t> xRegInt32;
        Cast<int32_t, float, castTraitFp322Int32>(xRegInt32, xRegFp32, preg);
        Cast<float, int32_t, castTraitInt322Fp32>(xRegFp32, xRegInt32, preg);
        Cast<half, float, castTraitFp322Fp16>(xRegFp16, xRegFp32, preg);
        Cast<T_OUT, half, castTraitFp162Int8>(xOut, xRegFp16, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK4_B32>(dst + offset, xOut, preg);
    } else if constexpr (IsSameType<T_OUT, fp8_e4m3fn_t>::value || IsSameType<T_OUT, fp8_e5m2_t>::value) {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitFp322Fp8>(xOut, xRegFp32, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK4_B32>(dst + offset, xOut, preg);
    } else if constexpr (IsSameType<T_OUT, hifloat8_t>::value) {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitFp322Hifp8>(xOut, xRegFp32, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK4_B32>(dst + offset, xOut, preg);
    } else {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitB322B16>(xOut, xRegFp32, preg);
        StoreAlign<T_OUT, StoreDist::DIST_PACK_B32>(dst + offset, xOut, preg);
    }
}

// ---------------------------------------------------------------------------
// VF 体（__simd_vf__），由宿主薄包装经 asc_vf_call 启动
// ---------------------------------------------------------------------------

// （if constexpr 分支结构原样保留）：y = round2Int8(x * rstd * gamma * scales + zeropoints)
template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, bool HAS_SCALES, bool HAS_ZEROPOINTS,
          bool HAS_BETA, bool DIV_MODE, bool HAS_RESOUT, bool COMPUTE_FP32_SUM_ON_THE_FLY>
__simd_vf__ inline void AddRmsNormQuantComputeYVF(__ubuf__ T_X* xAddr, __ubuf__ float* rstdAddr,
                                                  __ubuf__ T_X* gammaAddr, __ubuf__ T_X* betaAddr,
                                                  __ubuf__ T_SCALES* scalesAddr, __ubuf__ T_ZEROPOINTS* zeroPointsAddr,
                                                  __ubuf__ T_Y* yAddr, __ubuf__ T_X* resOutAddr,
                                                  __ubuf__ float* xOutFp32Addr, __ubuf__ T_X* x2Addr,
                                                  uint32_t rstdOffset, uint32_t sreg, uint16_t repeatTimes)
{
    if constexpr (IsSameType<T_X, float>::value) {
        RegTensor<float> xReg, rstdReg, gammaReg, betaReg, scalesReg, zeroPointsReg;
        RegTensor<int32_t> yRegInt32;
        RegTensor<half> yRegFp16;
        RegTensor<T_Y> yReg;
        MaskReg maskReg;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            if constexpr (COMPUTE_FP32_SUM_ON_THE_FLY) {
                RegTensor<float> x1Fp32Reg, x2Fp32Reg;
                LoadAlign(x1Fp32Reg, xAddr + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign(x2Fp32Reg, x2Addr + static_cast<uint32_t>(i * V_LENGTH));
                Add(xReg, x1Fp32Reg, x2Fp32Reg, maskReg);
            } else {
                LoadAlign(xReg, xOutFp32Addr + static_cast<uint32_t>(i * V_LENGTH));
            }
            LoadAlign(gammaReg, gammaAddr + static_cast<uint32_t>(i * V_LENGTH));
            if constexpr (HAS_BETA) {
                LoadAlign(betaReg, betaAddr + static_cast<uint32_t>(i * V_LENGTH));
            }
            if constexpr (HAS_SCALES) {
                LoadAlign(scalesReg, scalesAddr + static_cast<uint32_t>(i * V_LENGTH));
            }
            if constexpr (HAS_ZEROPOINTS) {
                LoadAlign(zeroPointsReg, zeroPointsAddr + static_cast<uint32_t>(i * V_LENGTH));
            }
            Mul(xReg, xReg, rstdReg, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (!HAS_SCALES && HAS_ZEROPOINTS && !HAS_RESOUT && !HAS_BETA) {
                MulDstAdd<float, MaskMergeMode::ZEROING>(xReg, gammaReg, zeroPointsReg, maskReg);
            } else
#endif
            {
                Mul(xReg, xReg, gammaReg, maskReg);
                if constexpr (HAS_RESOUT) {
                    StoreAlign<float>(resOutAddr + static_cast<uint32_t>(i * V_LENGTH), xReg, maskReg);
                }
                if constexpr (HAS_BETA) {
                    Add(xReg, xReg, betaReg, maskReg);
                }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                if constexpr (HAS_SCALES && HAS_ZEROPOINTS && !DIV_MODE) {
                    MulDstAdd<float, MaskMergeMode::ZEROING>(xReg, scalesReg, zeroPointsReg, maskReg);
                } else
#endif
                {
                    if constexpr (HAS_SCALES) {
                        if constexpr (DIV_MODE) {
                            QuantDiv(xReg, xReg, scalesReg, maskReg);
                        } else {
                            Mul(xReg, xReg, scalesReg, maskReg);
                        }
                    }
                    if constexpr (HAS_ZEROPOINTS) {
                        Add(xReg, xReg, zeroPointsReg, maskReg);
                    }
                }
            }
            if constexpr (IsSameType<T_Y, int8_t>::value) {
                Cast<int32_t, float, castTraitFp322Int32>(yRegInt32, xReg, maskReg);
                Cast<float, int32_t, castTraitInt322Fp32>(xReg, yRegInt32, maskReg);
                Cast<half, float, castTraitFp322Fp16>(yRegFp16, xReg, maskReg);
                Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
            } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
                Cast<T_Y, float, castTraitFp322Fp8>(yReg, xReg, maskReg);
            } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                Cast<T_Y, float, castTraitFp322Hifp8>(yReg, xReg, maskReg);
            }

            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + static_cast<uint32_t>(i * V_LENGTH), yReg, maskReg);
        }
    } else {
        RegTensor<T_X> gammaReg, betaReg;
        RegTensor<T_SCALES> scalesReg;
        RegTensor<T_ZEROPOINTS> zeroPointsReg;
        RegTensor<float> rstdReg;
        RegTensor<float> xRegFp32, gammaRegFp32, betaRegFp32, scalesRegFp32, zeroPointsRegFp32;
        RegTensor<int32_t> yRegInt32;
        RegTensor<half> yRegFp16;
        RegTensor<T_Y> yReg;
        MaskReg maskReg;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + rstdOffset);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; i++) {
            maskReg = UpdateMask<float>(sreg);
            LoadAlign<T_X, LoadDist::DIST_UNPACK_B16>(gammaReg, gammaAddr + static_cast<uint32_t>(i * V_LENGTH));
            if constexpr (HAS_BETA) {
                LoadAlign<T_X, LoadDist::DIST_UNPACK_B16>(betaReg, betaAddr + static_cast<uint32_t>(i * V_LENGTH));
            }
            if constexpr (HAS_SCALES) {
                if constexpr (IsSameType<T_SCALES, float>::value) {
                    LoadAlign(scalesRegFp32, scalesAddr + static_cast<uint32_t>(i * V_LENGTH));
                } else {
                    LoadAlign<T_SCALES, LoadDist::DIST_UNPACK_B16>(scalesReg,
                                                                   scalesAddr + static_cast<uint32_t>(i * V_LENGTH));
                }
            }
            if constexpr (HAS_ZEROPOINTS) {
                if constexpr (IsSameType<T_ZEROPOINTS, float>::value) {
                    LoadAlign(zeroPointsRegFp32, zeroPointsAddr + static_cast<uint32_t>(i * V_LENGTH));
                } else if constexpr (IsSameType<T_ZEROPOINTS, int32_t>::value) {
                    LoadAlign(zeroPointsReg, zeroPointsAddr + static_cast<uint32_t>(i * V_LENGTH));
                } else {
                    LoadAlign<T_ZEROPOINTS, LoadDist::DIST_UNPACK_B16>(
                        zeroPointsReg, zeroPointsAddr + static_cast<uint32_t>(i * V_LENGTH));
                }
            }
            Cast<float, T_X, NormCommon::castTraitB162B32>(gammaRegFp32, gammaReg, maskReg);
            if constexpr (HAS_BETA) {
                Cast<float, T_X, NormCommon::castTraitB162B32>(betaRegFp32, betaReg, maskReg);
            }
            if constexpr (!IsSameType<T_SCALES, float>::value && HAS_SCALES) {
                Cast<float, T_SCALES, NormCommon::castTraitB162B32>(scalesRegFp32, scalesReg, maskReg);
            }
            if constexpr (HAS_ZEROPOINTS) {
                if constexpr (IsSameType<T_ZEROPOINTS, int32_t>::value) {
                    Cast<float, T_ZEROPOINTS, castTraitInt322Fp32>(zeroPointsRegFp32, zeroPointsReg, maskReg);
                } else {
                    Cast<float, T_ZEROPOINTS, NormCommon::castTraitB162B32>(zeroPointsRegFp32, zeroPointsReg, maskReg);
                }
            }
            if constexpr (COMPUTE_FP32_SUM_ON_THE_FLY) {
                RegTensor<T_X> x1Reg, x2Reg;
                RegTensor<float> x1Fp32Reg, x2Fp32Reg;
                LoadAlign<T_X, LoadDist::DIST_UNPACK_B16>(x1Reg, xAddr + static_cast<uint32_t>(i * V_LENGTH));
                LoadAlign<T_X, LoadDist::DIST_UNPACK_B16>(x2Reg, x2Addr + static_cast<uint32_t>(i * V_LENGTH));
                Cast<float, T_X, NormCommon::castTraitB162B32>(x1Fp32Reg, x1Reg, maskReg);
                Cast<float, T_X, NormCommon::castTraitB162B32>(x2Fp32Reg, x2Reg, maskReg);
                Add(xRegFp32, x1Fp32Reg, x2Fp32Reg, maskReg);
            } else {
                LoadAlign<float>(xRegFp32, xOutFp32Addr + static_cast<uint32_t>(i * V_LENGTH));
            }
            Mul(xRegFp32, xRegFp32, rstdReg, maskReg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (!HAS_SCALES && HAS_ZEROPOINTS && !HAS_RESOUT && !HAS_BETA) {
                MulDstAdd<float, MaskMergeMode::ZEROING>(xRegFp32, gammaRegFp32, zeroPointsRegFp32, maskReg);
            } else
#endif
            {
                Mul(xRegFp32, xRegFp32, gammaRegFp32, maskReg);
                if constexpr (HAS_RESOUT) {
                    RegTensor<T_X> resOutReg;
                    Cast<T_X, float, NormCommon::castTraitB322B16>(resOutReg, xRegFp32, maskReg);
                    StoreAlign<T_X, StoreDist::DIST_PACK_B32>(resOutAddr + static_cast<uint32_t>(i * V_LENGTH),
                                                              resOutReg, maskReg);
                }
                if constexpr (HAS_BETA) {
                    Add(xRegFp32, xRegFp32, betaRegFp32, maskReg);
                }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                if constexpr (HAS_SCALES && HAS_ZEROPOINTS && !DIV_MODE) {
                    MulDstAdd<float, MaskMergeMode::ZEROING>(xRegFp32, scalesRegFp32, zeroPointsRegFp32, maskReg);
                } else
#endif
                {
                    if constexpr (HAS_SCALES) {
                        if constexpr (DIV_MODE) {
                            QuantDiv(xRegFp32, xRegFp32, scalesRegFp32, maskReg);
                        } else {
                            Mul(xRegFp32, xRegFp32, scalesRegFp32, maskReg);
                        }
                    }
                    if constexpr (HAS_ZEROPOINTS) {
                        Add(xRegFp32, xRegFp32, zeroPointsRegFp32, maskReg);
                    }
                }
            }
            if constexpr (IsSameType<T_Y, int8_t>::value) {
                Cast<int32_t, float, castTraitFp322Int32>(yRegInt32, xRegFp32, maskReg);
                Cast<float, int32_t, castTraitInt322Fp32>(xRegFp32, yRegInt32, maskReg);
                Cast<half, float, castTraitFp322Fp16>(yRegFp16, xRegFp32, maskReg);
                Cast<T_Y, half, castTraitFp162Int8>(yReg, yRegFp16, maskReg);
            } else if constexpr (IsSameType<T_Y, fp8_e4m3fn_t>::value || IsSameType<T_Y, fp8_e5m2_t>::value) {
                Cast<T_Y, float, castTraitFp322Fp8>(yReg, xRegFp32, maskReg);
            } else if constexpr (IsSameType<T_Y, hifloat8_t>::value) {
                Cast<T_Y, float, castTraitFp322Hifp8>(yReg, xRegFp32, maskReg);
            }
            StoreAlign<T_Y, StoreDist::DIST_PACK4_B32>(yAddr + static_cast<uint32_t>(i * V_LENGTH), yReg, maskReg);
        }
    }
}

template <typename T_X>
__simd_vf__ inline void AddRmsNormQuantXAddVF(__ubuf__ T_X* x1InUb, __ubuf__ T_X* x2InUb, __ubuf__ T_X* xOutInUb,
                                              __ubuf__ float* xOutTmp, uint32_t sreg, uint16_t loopCount)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> xSum;
    MaskReg pregLoop;
    for (uint16_t i = 0; i < loopCount; ++i) {
        uint32_t offset = i * V_LENGTH;
        pregLoop = UpdateMask<float>(sreg);
        LoadTensorForDtypeTIn<T_X>(x1InUb, x1, pregLoop, offset);
        LoadTensorForDtypeTIn<T_X>(x2InUb, x2, pregLoop, offset);
        Add(xSum, x1, x2, pregLoop);
        StoreTensorForDtypeTOut<T_X>(xOutInUb, xSum, pregLoop, offset);
        StoreAlign<float, StoreDist::DIST_NORM_B32>(xOutTmp + offset, xSum, pregLoop);
    }
}

// y = cast((x * rstd * gamma) */ scales + zeropints)
template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, uint64_t TILING_KEY>
__simd_vf__ inline void AddRmsNormQuantCalculateQuantVF(
    __ubuf__ float* xAddr, __ubuf__ float* rstdAddr, __ubuf__ T_X* gammaAddr, __ubuf__ T_SCALES* scales1Addr,
    __ubuf__ T_SCALES* scales2Addr, __ubuf__ T_ZEROPOINTS* zeroPoints1Addr, __ubuf__ T_ZEROPOINTS* zeroPoints2Addr,
    __ubuf__ T_X* betaAddr, __ubuf__ T_Y* y1Addr, __ubuf__ T_Y* y2Addr, __ubuf__ T_X* resOutAddr, uint16_t loopsA,
    uint16_t loopsR, int64_t baseN, uint32_t sregxGammaAlign, uint32_t sregyAlign, uint32_t vectorLenB32, bool divMode)
{
    // 与 KernelAddRmsNormQuantRegbasePerf 类内 HAS_* 宏完全一致的编译期开关
    constexpr bool HAS_BETA = (((TILING_KEY % 1000) / 100) == 1);
    constexpr bool HAS_RESOUT = ((TILING_KEY / 1000) == 2);
    constexpr uint64_t INPUT_KEY = ((TILING_KEY % 100) / 10);
    constexpr bool HAS_ZEROPOINTS1 = ((INPUT_KEY >> 2) % 2 == 1);
    constexpr bool HAS_SCALE2 = ((INPUT_KEY >> 1) % 2 == 1);
    constexpr bool HAS_ZEROPOINTS2 = (INPUT_KEY % 2 == 1);
    constexpr bool HAS_Y2 = (HAS_SCALE2 || HAS_ZEROPOINTS2);

    RegTensor<float> xReg, rstdReg, gammaReg, betaReg;
    RegTensor<float> scales1Reg, zeroPoints1Reg, scales2Reg, zeroPoints2Reg;
    RegTensor<float> mul1Reg, mul2Reg;
    RegTensor<float> scales1ResultReg, scales2ResultReg;
    // ld scales and zeropoints
    for (uint16_t i = 0; i < loopsA; i++) {
        // ld rstd
        uint32_t sregElewiseNum = baseN;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + i);
        for (uint16_t j = 0; j < loopsR; j++) {
            MaskReg pregCurLoop = UpdateMask<float>(sregElewiseNum);
            LoadTensorForDtypeTIn(xAddr, xReg, pregCurLoop,
                                  static_cast<uint32_t>(i * sregxGammaAlign + j * vectorLenB32));
            Mul(mul1Reg, xReg, rstdReg, pregCurLoop);
            LoadTensorForDtypeTIn(gammaAddr, gammaReg, pregCurLoop, static_cast<uint32_t>(j * vectorLenB32));
            Mul(mul2Reg, gammaReg, mul1Reg, pregCurLoop);
            if constexpr (HAS_RESOUT) {
                StoreTensorForDtypeTOut<T_X>(resOutAddr, mul2Reg, pregCurLoop,
                                             static_cast<uint32_t>(i * sregxGammaAlign + j * vectorLenB32));
            }
            if constexpr (HAS_BETA) {
                LoadTensorForDtypeTIn(betaAddr, betaReg, pregCurLoop, static_cast<uint32_t>(j * vectorLenB32));
                Add(mul2Reg, mul2Reg, betaReg, pregCurLoop);
            }
            LoadTensorForDtypeTIn(scales1Addr, scales1Reg, pregCurLoop, static_cast<uint32_t>(j * vectorLenB32));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            if constexpr (HAS_ZEROPOINTS1) {
                LoadTensorForDtypeTIn(zeroPoints1Addr, zeroPoints1Reg, pregCurLoop,
                                      static_cast<uint32_t>(j * vectorLenB32));
                if (!divMode) {
                    MulDstAdd<float, MaskMergeMode::ZEROING>(scales1Reg, mul2Reg, zeroPoints1Reg, pregCurLoop);
                    StoreTensorForDtypeTOut(y1Addr, scales1Reg, pregCurLoop,
                                            static_cast<uint32_t>(i * sregyAlign + j * vectorLenB32));
                } else {
                    QuantDiv(scales1ResultReg, mul2Reg, scales1Reg, pregCurLoop);
                    Add(scales1ResultReg, scales1ResultReg, zeroPoints1Reg, pregCurLoop);
                    StoreTensorForDtypeTOut(y1Addr, scales1ResultReg, pregCurLoop,
                                            static_cast<uint32_t>(i * sregyAlign + j * vectorLenB32));
                }
            } else
#endif
            {
                if (divMode) {
                    QuantDiv(scales1ResultReg, mul2Reg, scales1Reg, pregCurLoop);
                } else {
                    Mul(scales1ResultReg, mul2Reg, scales1Reg, pregCurLoop);
                }

                if constexpr (HAS_ZEROPOINTS1) {
                    LoadTensorForDtypeTIn(zeroPoints1Addr, zeroPoints1Reg, pregCurLoop,
                                          static_cast<uint32_t>(j * vectorLenB32));
                    Add(scales1ResultReg, scales1ResultReg, zeroPoints1Reg, pregCurLoop);
                }

                StoreTensorForDtypeTOut(y1Addr, scales1ResultReg, pregCurLoop,
                                        static_cast<uint32_t>(i * sregyAlign + j * vectorLenB32));
            }

            if constexpr (HAS_Y2) {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
                if constexpr (HAS_ZEROPOINTS2) {
                    LoadTensorForDtypeTIn(zeroPoints2Addr, zeroPoints2Reg, pregCurLoop,
                                          static_cast<uint32_t>(j * vectorLenB32));
                    if constexpr (HAS_SCALE2) {
                        LoadTensorForDtypeTIn(scales2Addr, scales2Reg, pregCurLoop,
                                              static_cast<uint32_t>(j * vectorLenB32));
                        if (!divMode) {
                            MulDstAdd<float>(scales2Reg, mul2Reg, zeroPoints2Reg, pregCurLoop);
                            StoreTensorForDtypeTOut(y2Addr, scales2Reg, pregCurLoop,
                                                    static_cast<uint32_t>(i * sregyAlign + j * vectorLenB32));
                        } else {
                            QuantDiv(scales2ResultReg, mul2Reg, scales2Reg, pregCurLoop);
                            Add(scales2ResultReg, scales2ResultReg, zeroPoints2Reg, pregCurLoop);
                            StoreTensorForDtypeTOut(y2Addr, scales2ResultReg, pregCurLoop,
                                                    static_cast<uint32_t>(i * sregyAlign + j * vectorLenB32));
                        }
                    } else {
                        Axpy(zeroPoints2Reg, mul2Reg, float(1.0), pregCurLoop);
                        StoreTensorForDtypeTOut(y2Addr, zeroPoints2Reg, pregCurLoop,
                                                static_cast<uint32_t>(i * sregyAlign + j * vectorLenB32));
                    }
                } else
#endif
                {
                    if constexpr (HAS_SCALE2) {
                        LoadTensorForDtypeTIn(scales2Addr, scales2Reg, pregCurLoop,
                                              static_cast<uint32_t>(j * vectorLenB32));
                        if (divMode) {
                            QuantDiv(scales2ResultReg, mul2Reg, scales2Reg, pregCurLoop);
                        } else {
                            Mul(scales2ResultReg, mul2Reg, scales2Reg, pregCurLoop);
                        }
                    } else {
                        Muls(scales2ResultReg, mul2Reg, float(1.0), pregCurLoop);
                    }
                    if constexpr (HAS_ZEROPOINTS2) {
                        LoadTensorForDtypeTIn(zeroPoints2Addr, zeroPoints2Reg, pregCurLoop,
                                              static_cast<uint32_t>(j * vectorLenB32));
                        Add(scales2ResultReg, scales2ResultReg, zeroPoints2Reg, pregCurLoop);
                    }
                    StoreTensorForDtypeTOut(y2Addr, scales2ResultReg, pregCurLoop,
                                            static_cast<uint32_t>(i * sregyAlign + j * vectorLenB32));
                }
            }
        }
    }
}

} // namespace AddRmsNormQuant
namespace AddRmsNormQuant {

template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, uint64_t TILING_KEY>
__aicore__ inline void SetQuantGlobalBuffers(
    GlobalTensor<T_X>& x1Gm, GlobalTensor<T_X>& x2Gm, GlobalTensor<T_X>& gammaGm, GlobalTensor<T_X>& betaGm,
    GlobalTensor<T_SCALES>& scales1Gm, GlobalTensor<T_SCALES>& scales2Gm, GlobalTensor<T_ZEROPOINTS>& zeroPoints1Gm,
    GlobalTensor<T_ZEROPOINTS>& zeroPoints2Gm, GlobalTensor<T_Y>& y1Gm, GlobalTensor<T_Y>& y2Gm, GlobalTensor<T_X>& xGm,
    GlobalTensor<T_X>& resOutGm, GM_ADDR x1, GM_ADDR x2, GM_ADDR gamma, GM_ADDR scales1, GM_ADDR scales2,
    GM_ADDR zeroPoints1, GM_ADDR zeroPoints2, GM_ADDR beta, GM_ADDR y1, GM_ADDR y2, GM_ADDR x, GM_ADDR res_out,
    uint64_t blockIdx, uint64_t mPerCore, uint64_t mCore, uint64_t numN)
{
    constexpr bool HAS_BETA = (((TILING_KEY % 1000) / 100) == 1);
    constexpr bool HAS_RESOUT = ((TILING_KEY / 1000) == 2);
    constexpr uint64_t INPUT_KEY = ((TILING_KEY % 100) / 10);
    constexpr bool HAS_ZEROPOINTS1 = ((INPUT_KEY >> 2) % 2 == 1);
    constexpr bool HAS_SCALE2 = ((INPUT_KEY >> 1) % 2 == 1);
    constexpr bool HAS_ZEROPOINTS2 = (INPUT_KEY % 2 == 1);

    uint64_t gmOffset = blockIdx * mPerCore * numN;
    uint64_t gmLen = mCore * numN;
    x1Gm.SetGlobalBuffer((__gm__ T_X*)x1 + gmOffset, gmLen);
    x2Gm.SetGlobalBuffer((__gm__ T_X*)x2 + gmOffset, gmLen);
    gammaGm.SetGlobalBuffer((__gm__ T_X*)gamma, numN);
    if constexpr (HAS_BETA) {
        betaGm.SetGlobalBuffer((__gm__ T_X*)beta, numN);
    }
    scales1Gm.SetGlobalBuffer((__gm__ T_SCALES*)scales1, numN);
    y1Gm.SetGlobalBuffer((__gm__ T_Y*)y1 + gmOffset, gmLen);
    y2Gm.SetGlobalBuffer((__gm__ T_Y*)y2 + gmOffset, gmLen);
    xGm.SetGlobalBuffer((__gm__ T_X*)x + gmOffset, gmLen);
    if constexpr (HAS_RESOUT) {
        resOutGm.SetGlobalBuffer((__gm__ T_X*)res_out + gmOffset, gmLen);
    }
    if constexpr (HAS_SCALE2) {
        scales2Gm.SetGlobalBuffer((__gm__ T_SCALES*)scales2, numN);
    }
    if constexpr (HAS_ZEROPOINTS1) {
        zeroPoints1Gm.SetGlobalBuffer((__gm__ T_ZEROPOINTS*)zeroPoints1, numN);
    }
    if constexpr (HAS_ZEROPOINTS2) {
        zeroPoints2Gm.SetGlobalBuffer((__gm__ T_ZEROPOINTS*)zeroPoints2, numN);
    }
}

template <typename T_X, typename T_Y, typename T_SCALES, typename T_ZEROPOINTS, uint64_t TILING_KEY,
          bool ALLOC_XOUT_FP32 = true>
__aicore__ inline void InitQuantPipeBuffers(
    TPipe* pipe, TQue<QuePosition::VECIN, 1>& inQueueX1, TQue<QuePosition::VECIN, 1>& inQueueX2,
    TQue<QuePosition::VECOUT, 1>& outQueueX, TQue<QuePosition::VECIN, 1>& inQueueGamma,
    TQue<QuePosition::VECIN, 1>& inQueueBeta, TQue<QuePosition::VECIN, 1>& inQueueScales1,
    TQue<QuePosition::VECIN, 1>& inQueueScales2, TQue<QuePosition::VECIN, 1>& inQueueZeroPoints1,
    TQue<QuePosition::VECIN, 1>& inQueueZeroPoints2, TQue<QuePosition::VECOUT, 1>& outQueueY1,
    TQue<QuePosition::VECOUT, 1>& outQueueY2, TQue<QuePosition::VECOUT, 1>& outQueueResOut,
    TBuf<TPosition::VECCALC>& rstdBuf, TBuf<TPosition::VECCALC>& xOutFp32Buf, TBuf<TPosition::VECCALC>& reduceBuf,
    uint64_t baseNReduceAlign, uint64_t baseNDtypeAlign, uint64_t baseNB8Align, uint64_t baseN, uint64_t reduceBufAlign)
{
    constexpr bool HAS_BETA = (((TILING_KEY % 1000) / 100) == 1);
    constexpr bool HAS_RESOUT = ((TILING_KEY / 1000) == 2);
    constexpr uint64_t INPUT_KEY = ((TILING_KEY % 100) / 10);
    constexpr bool HAS_ZEROPOINTS1 = ((INPUT_KEY >> 2) % 2 == 1);
    constexpr bool HAS_SCALE2 = ((INPUT_KEY >> 1) % 2 == 1);
    constexpr bool HAS_ZEROPOINTS2 = (INPUT_KEY % 2 == 1);
    constexpr bool HAS_Y2 = (HAS_SCALE2 || HAS_ZEROPOINTS2);

    uint64_t ubFactorQuant = CeilAlign(baseN, BLOCK_SIZE / sizeof(T_SCALES));
    uint64_t ubFactorRstd = B32_BLOCK_NUM;
    pipe->InitBuffer(inQueueX1, 1, baseNReduceAlign * sizeof(T_X));
    pipe->InitBuffer(inQueueX2, 1, baseNReduceAlign * sizeof(T_X));
    pipe->InitBuffer(outQueueX, 1, baseNReduceAlign * sizeof(T_X));
    if constexpr (ALLOC_XOUT_FP32) {
        pipe->InitBuffer(xOutFp32Buf, baseNReduceAlign * sizeof(float));
    }
    pipe->InitBuffer(inQueueGamma, 1, baseNDtypeAlign * sizeof(T_X));
    if constexpr (HAS_BETA) {
        pipe->InitBuffer(inQueueBeta, 1, baseNDtypeAlign * sizeof(T_X));
    }
    pipe->InitBuffer(inQueueScales1, 1, ubFactorQuant * sizeof(T_SCALES));
    pipe->InitBuffer(outQueueY1, 1, baseNB8Align * sizeof(T_Y));
    if constexpr (HAS_SCALE2) {
        pipe->InitBuffer(inQueueScales2, 1, ubFactorQuant * sizeof(T_SCALES));
    }
    if constexpr (HAS_ZEROPOINTS1) {
        pipe->InitBuffer(inQueueZeroPoints1, 1, ubFactorQuant * sizeof(T_ZEROPOINTS));
    }
    if constexpr (HAS_ZEROPOINTS2) {
        pipe->InitBuffer(inQueueZeroPoints2, 1, ubFactorQuant * sizeof(T_ZEROPOINTS));
    }
    if constexpr (HAS_Y2) {
        pipe->InitBuffer(outQueueY2, 1, baseNB8Align * sizeof(T_Y));
    }
    if constexpr (HAS_RESOUT) {
        pipe->InitBuffer(outQueueResOut, 1, baseNReduceAlign * sizeof(T_X));
    }
    pipe->InitBuffer(rstdBuf, ubFactorRstd * sizeof(float));
    pipe->InitBuffer(reduceBuf, reduceBufAlign * sizeof(float));
}

/**
 * @brief y = round2Int8(x * rstd * gamma * scales + zeropoints)
 *        Use muti cast(float32->int32->float32->half->int8) to round
 *        Use float32 VL_LENGTH
 */
template <typename T_X, typename T_Y, typename T_SCALES = float, typename T_ZEROPOINTS = float, bool HAS_SCALES = true,
          bool HAS_ZEROPOINTS = false, bool HAS_BETA = false, bool DIV_MODE = true, bool HAS_RESOUT = false,
          bool COMPUTE_FP32_SUM_ON_THE_FLY = false>
__aicore__ inline void ComputeY(LocalTensor<T_Y>& yLocal, LocalTensor<T_X>& xLocal, LocalTensor<float>& rstdLocal,
                                LocalTensor<T_X>& gammaLocal, LocalTensor<T_X>& betaLocal,
                                LocalTensor<T_SCALES>& scalesLocal, LocalTensor<T_ZEROPOINTS>& zeroPointsLocal,
                                uint32_t rstdOffset, uint32_t count, __ubuf__ T_X* resOutAddr = nullptr,
                                __ubuf__ float* xOutFp32Addr = nullptr, __ubuf__ T_X* x2Addr = nullptr)
{
    uint32_t sreg = (uint32_t)count;
    uint16_t repeatTimes = CeilDivision(count, V_LENGTH);

    __ubuf__ T_X* xAddr = (__ubuf__ T_X*)xLocal.GetPhyAddr();
    __ubuf__ float* rstdAddr = (__ubuf__ float*)rstdLocal.GetPhyAddr();
    __ubuf__ T_X* gammaAddr = (__ubuf__ T_X*)gammaLocal.GetPhyAddr();
    __ubuf__ T_X* betaAddr;
    if constexpr (HAS_BETA) {
        betaAddr = (__ubuf__ T_X*)betaLocal.GetPhyAddr();
    }
    __ubuf__ T_SCALES* scalesAddr = (__ubuf__ T_SCALES*)scalesLocal.GetPhyAddr();
    __ubuf__ T_ZEROPOINTS* zeroPointsAddr = (__ubuf__ T_ZEROPOINTS*)zeroPointsLocal.GetPhyAddr();
    __ubuf__ T_Y* yAddr = (__ubuf__ T_Y*)yLocal.GetPhyAddr();

    asc_vf_call<AddRmsNormQuantComputeYVF<T_X, T_Y, T_SCALES, T_ZEROPOINTS, HAS_SCALES, HAS_ZEROPOINTS, HAS_BETA,
                                          DIV_MODE, HAS_RESOUT, COMPUTE_FP32_SUM_ON_THE_FLY>>(
        xAddr, rstdAddr, gammaAddr, betaAddr, scalesAddr, zeroPointsAddr, yAddr, resOutAddr, xOutFp32Addr, x2Addr,
        rstdOffset, sreg, repeatTimes);
}

} // namespace AddRmsNormQuant
#endif // _ADD_RMS_NORM_QUANT_REGBASE_COMMON_H_
