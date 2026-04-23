/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file context_rms_norm_mx_quant_common.h
 * \brief MX quantization utility functions for the fused RmsNorm+MxQuant kernel.
 *        Patterns adapted from dynamic_mx_quant_common.h and rms_norm_quant_v2.
 */
#ifndef RMS_NORM_S_DYNAMIC_MX_QUANT_COMMON_H
#define RMS_NORM_S_DYNAMIC_MX_QUANT_COMMON_H

#include "kernel_operator.h"

namespace ContextRmsNormMxQuant {
using namespace AscendC;
using namespace AscendC::MicroAPI;

// ======================== Norm-phase common constants / helpers ========================
// (mirrors rms_norm_quant_v2_regbase_common.h)
constexpr int32_t NUM_ONE = 1;
constexpr int32_t NUM_TWO = 2;
constexpr uint32_t BLK_B32 = 8;  // = 32B / sizeof(float); hardcoded to avoid reverse dep

// ComputeRstd Inf/Zero fallbacks (verbatim from rms_norm_quant_v2_regbase_full_load.h)
constexpr float RMS_POS_INF = 3.40282366920938E+38;
constexpr float RMS_ZERO = 0.0f;

// CastTraits (mirrors v2 naming)
constexpr CastTrait castTraitF162F32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castTraitF322F16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// VL_FP32 is defined in full_load.h; forward-declared usage is OK because
// LoadTensorForDtypeTIn / StoreTensorForDtypeTOut / ComputeRstd are only
// instantiated from full_load.h where VL_FP32 is already visible.

// ---------- Load fp32/bf16/fp16 → fp32 reg ----------
template <typename T_IN>
__aicore__ inline void LoadTensorForDtypeTIn(
    __local_mem__ T_IN* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        DataCopy<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        RegTensor<T_IN> xIn;
        DataCopy<T_IN, LoadDist::DIST_UNPACK_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitF162F32>(dst, xIn, preg);
    }
}

// ---------- Store fp32 reg → fp32/bf16/fp16 UB ----------
template <typename T_OUT>
__aicore__ inline void StoreTensorForDtypeTOut(
    __local_mem__ T_OUT* dst, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T_OUT, float>::value) {
        DataCopy<float, StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitF322F16>(xOut, src, preg);
        DataCopy<T_OUT, StoreDist::DIST_PACK_B32>(dst + offset, xOut, preg);
    }
}

// ---------- ComputeRstd (Newton refinement) ----------
// adapted to take raw __local_mem__ pointers and explicit VL (= VL_FP32).
// Input and output buffers may alias (in-place is supported).
template <uint32_t VL>
__aicore__ inline void ComputeRstd(
    __local_mem__ float* xReduceTmpLocalUbAddr,
    __local_mem__ float* rstdLocalUbAddr,
    int64_t curUbFactor, float epsilon, float avgFactor)
{
    uint16_t aLoop = static_cast<uint16_t>((curUbFactor + VL - 1) / VL);
    __VEC_SCOPE__
    {
        MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
        RegTensor<float> var;
        RegTensor<float> one;
        RegTensor<float> r;
        RegTensor<float> y;
        RegTensor<float> s;
        RegTensor<float> t;
        RegTensor<float> scalar1;
        RegTensor<float> scalarInf;
        RegTensor<float> scalarZero;
        RegTensor<float> t1;
        RegTensor<float> t3;
        RegTensor<float> t4;
        RegTensor<float> rstd;

        MaskReg cmpRegZero;
        MaskReg cmpRegInf;
        MaskReg pregLoop;

        Duplicate(one, 1.0, pregMain);
        uint32_t sreg0 = static_cast<uint32_t>(curUbFactor);
        for (uint16_t a = 0; a < aLoop; a++) {
            pregLoop = UpdateMask<float>(sreg0);
            Duplicate(scalar1, float(0.5), pregLoop);
            Duplicate(scalarInf, RMS_POS_INF, pregLoop);
            Duplicate(scalarZero, RMS_ZERO, pregLoop);
            Duplicate(t1, float(1.5), pregLoop);
            Duplicate(s, float(1.0), pregLoop);

            // rstd
            DataCopy(var, xReduceTmpLocalUbAddr + a * VL);
            Muls(var, var, avgFactor, pregLoop);
            Adds(var, var, epsilon, pregLoop);
            Div(r, one, var, pregLoop);
            Sqrt(y, r, pregLoop);
            Muls(t, var, float(-0.5), pregLoop);
            Mul(t, t, y, pregLoop);                // -0.5 * x * y
            Mula(t1, t, y, pregLoop);              // 1.5 + (-0.5 * x * y) * y
            Mul(rstd, y, t1, pregLoop);            // y = y * (1.5 - 0.5 * x * y)
            Muls(t3, var, float(-1.0), pregLoop);  // -1 * x
            Mula(s, t3, r, pregLoop);              // 1 + (-1) * x * r
            Muls(t4, rstd, float(-1.0), pregLoop); // (-1) * y
            Mula(r, t4, rstd, pregLoop);           // r + (-1) * y * y
            Mula(s, var, r, pregLoop);             // s + x * t
            Mul(s, s, rstd, pregLoop);             // e * y
            Mula(rstd, s, scalar1, pregLoop);      // y + y * e * 0.5
            CompareScalar(cmpRegZero, var, RMS_POS_INF, pregLoop);
            Select(rstd, scalarZero, rstd, cmpRegZero);
            CompareScalar(cmpRegInf, var, RMS_ZERO, pregLoop);
            Select(rstd, scalarInf, rstd, cmpRegInf);
            DataCopy(rstdLocalUbAddr + a * VL, rstd, pregLoop);
        }
    }
}

// ======================== MX Quant Constants ========================
// BF16-domain constants (used in ComputeMaxExp/ComputeScale)
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;
constexpr uint16_t MAX_EXP_FOR_BF16 = 0x7f80;
constexpr uint16_t MAX_EXP_FOR_FP8 = 0x00ff;
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040;
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;
constexpr uint16_t FP8_E4M3_MAX_EXP = 0x0400;
constexpr uint16_t FP8_E5M2_MAX_EXP = 0x0780;
constexpr uint16_t ABS_MASK_FOR_16BIT = 0x7fff;
constexpr uint16_t INVALID_FLOAT16 = 0x7c00;

// FP32-domain constants
constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;

// cuBLAS mode constants
constexpr uint32_t MAN_MASK_FLOAT = 0x007fffff;
constexpr uint32_t FP32_EXP_BIAS_CUBLAS = 0x00007f00;
constexpr uint32_t NAN_CUSTOMIZATION_PACK = 0x00007f81;
constexpr uint32_t FP8_E4M3_MAX = 0x3b124925;   // float32 of 1/448
constexpr uint32_t FP8_E5M2_MAX = 0x37924925;   // float32 of 1/57344

// ======================== DeletePadDataBytes ========================
// Copies `rowNum` rows from padded-stride source to tight destination.
__aicore__ inline void DeletePadDataBytes(
    __ubuf__ int8_t* outAddr, __ubuf__ int8_t* inAddr,
    uint16_t rowNum, uint32_t colNum, uint32_t colStride)
{
    constexpr uint32_t vl_b8 = 256;
    if (colNum == 0 || rowNum == 0) return;
    uint16_t nloops = static_cast<uint16_t>((colNum + vl_b8 - 1) / vl_b8);
    uint32_t remain = colNum - (nloops - 1) * vl_b8;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::UnalignReg uIn;
        AscendC::MicroAPI::UnalignReg uOut;
        AscendC::MicroAPI::RegTensor<int8_t> inputRegTensor;

        for (uint16_t i = 0; i < rowNum; i++) {
            __ubuf__ int8_t* currInAddr = inAddr + i * colStride;
            __ubuf__ int8_t* currOutAddr = outAddr + i * colNum;
            for (uint16_t j = 0; j < static_cast<uint16_t>(nloops - 1); j++) {
                AscendC::MicroAPI::DataCopyUnAlignPre(uIn, currInAddr);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    inputRegTensor, uIn, currInAddr, vl_b8);
                AscendC::MicroAPI::DataCopyUnAlign<int8_t,
                    AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                    currOutAddr, inputRegTensor, uOut, vl_b8);
                AscendC::MicroAPI::DataCopyUnAlignPost(currOutAddr, uOut, 0);
            }
            AscendC::MicroAPI::DataCopyUnAlignPre(uIn, currInAddr);
            AscendC::MicroAPI::DataCopyUnAlign<int8_t,
                AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                inputRegTensor, uIn, currInAddr, remain);
            AscendC::MicroAPI::DataCopyUnAlign<int8_t,
                AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                currOutAddr, inputRegTensor, uOut, remain);
            AscendC::MicroAPI::DataCopyUnAlignPost(currOutAddr, uOut, 0);
        }
    }
}

}  // namespace ContextRmsNormMxQuant
#endif  // RMS_NORM_S_DYNAMIC_MX_QUANT_COMMON_H
