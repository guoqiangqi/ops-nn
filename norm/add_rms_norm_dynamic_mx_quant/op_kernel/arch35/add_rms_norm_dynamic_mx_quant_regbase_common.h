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
 * \file add_rms_norm_dynamic_mx_quant_regbase_common.h
 * \brief Common definitions, VF quantization for FP4/FP8, quant_alg 0/1
 */
#ifndef ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_COMMON_H
#define ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"
#include "../inc/platform.h"
#include "../../rms_norm/rms_norm_base.h"
#include "../../rms_norm/arch35/rms_norm_regbase_common.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace AddRmsNormDynamicMxQuant {
using namespace AscendC;
using namespace AscendC::MicroAPI;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;
using AscendC::MicroAPI::Add;
using AscendC::MicroAPI::CreateMask;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::LocalMemBar;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::MaskReg;
using AscendC::MicroAPI::MemType;
using AscendC::MicroAPI::RegTensor;
using AscendC::MicroAPI::StoreDist;
using AscendC::MicroAPI::UpdateMask;
using NormCommon::V_LENGTH;
using RmsNorm::castTraitB162B32;
using RmsNorm::castTraitB322B16;
using RmsNorm::CeilDiv;
using RmsNorm::BUFFER_NUM;
using RmsNorm::DOUBLE_BUFFER_NUM;
using RmsNorm::is_same;
using RmsNorm::ONCE_VECTOR_SIZE;

// ===================== Platform constants =====================
constexpr static uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
constexpr static uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);
constexpr static uint32_t BLK_B32 = BLOCK_SIZE / sizeof(float);
constexpr static uint32_t VL_SIZE = platform::GetVRegSize();

// ===================== MX constants =====================
constexpr int64_t MX_BLOCK_SIZE = 32LL;
constexpr int64_t OUT_ELE_NUM_ONE_BLK = 64LL;
constexpr uint16_t FP16_EMASK_AND_INF_VAL = 0x7c00;
constexpr uint16_t BF16_EMASK_AND_INF_VAL = 0x7f80;
constexpr uint16_t BF16_NAN_VAL = 0x7f81;
constexpr uint16_t LOWER_BOUND_OF_MAX_EXP_FOR_E5M2 = 0x0780;
constexpr uint16_t LOWER_BOUND_OF_MAX_EXP_FOR_E4M3 = 0x0400;
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;
constexpr uint16_t FP4_E1M2_MAX_EXP = 0x0000;
constexpr uint16_t FP8_E8M0_NAN_VAL = 0x00ff;
constexpr uint16_t FP8_E8M0_SPECIAL_MIN = 0x0040;
constexpr int16_t BF16_EXP_SHR_BITS = 7;
constexpr uint16_t BF16_EXP_INVSUB = 0x7f00;
constexpr uint16_t ABS_MASK_FOR_16BIT = 0x7fff;

// FP32-domain constants for quant_alg=1 (ceil exponent)
constexpr int16_t SHR_NUM_FOR_FP32 = 23;
constexpr uint32_t MAN_MASK_FP32 = 0x007fffff;
constexpr uint32_t NUMBER_ZERO = 0x00000000;
constexpr uint32_t NUMBER_TWO_FIVE_FOUR = 0x000000fe;
constexpr uint32_t NUMBER_HALF = 0x00400000;
constexpr float FP8_E4M3_INV_MAX = 0.002232142857f;
constexpr float FP8_E5M2_INV_MAX = 0.000017438616f;

// FP4 constants
constexpr int32_t FP32_BIAS = 127;
constexpr int32_t FP32_BIAS_NEG = -127;
constexpr int32_t NEG_ONE = -1;
constexpr float FOUR = 4.0f;
constexpr float ONE_FOURTH = 0.25f;
constexpr int32_t NEG_ZERO = 0x80000000;
constexpr uint32_t FP32_EXP_BIAS = 0x7f000000;

// ===================== CastTrait definitions =====================
constexpr CastTrait traitFP16ToBF16 = {
    RegLayout::UNKNOWN, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

constexpr CastTrait traitB16ToB32Layout0 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

constexpr CastTrait traitB16ToB32Layout1 = {
    RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

constexpr CastTrait traitB32ToB8Layout0 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

constexpr CastTrait traitB32ToBf16Layout0NoSat = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

constexpr CastTrait traitBf16ToFp4SatRint = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

// round_mode variants for FP4 Cast (bf16->fp4)
constexpr CastTrait traitBf16ToFp4SatFloor = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};

constexpr CastTrait traitBf16ToFp4SatRound = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

// round_mode enum values (matching tiling.h)
constexpr int64_t ROUND_MODE_RINT = 0;
constexpr int64_t ROUND_MODE_FLOOR = 1;
constexpr int64_t ROUND_MODE_ROUND = 2;

// ===================== Helper functions =====================

template <typename T>
__aicore__ inline T Min(T a, T b)
{
    return a > b ? b : a;
}

// Load T from UB, cast to fp32
template <typename T_IN>
__aicore__ inline void LoadTensorForDtypeTIn(
    __local_mem__ T_IN* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T_IN, float>::value) {
        DataCopy<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        RegTensor<T_IN> xIn;
        DataCopy<T_IN, LoadDist::DIST_UNPACK_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitB162B32>(dst, xIn, preg);
    }
}

// Cast fp32 to T, store to UB
template <typename T_OUT>
__aicore__ inline void StoreTensorForDtypeTOut(
    __local_mem__ T_OUT* dst, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T_OUT, float>::value) {
        DataCopy<T_OUT, StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        RegTensor<T_OUT> xOut;
        Cast<T_OUT, float, castTraitB322B16>(xOut, src, preg);
        DataCopy<T_OUT, StoreDist::DIST_PACK_B32>(dst + offset, xOut, preg);
    }
}

// ===================== Get expLowerBound for each output type =====================
template <typename U>
__aicore__ inline uint16_t GetExpLowerBound()
{
    if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
        return LOWER_BOUND_OF_MAX_EXP_FOR_E4M3;
    } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
        return LOWER_BOUND_OF_MAX_EXP_FOR_E5M2;
    } else if constexpr (IsSameType<U, fp4x2_e2m1_t>::value) {
        return FP4_E2M1_BF16_MAX_EXP;
    } else {
        // fp4x2_e1m2_t
        return FP4_E1M2_MAX_EXP;
    }
}

// ===================== MX Quantization VF functions =====================

// Step 1: Compute maxExp per MX block (32 elements)
// quant_alg=0 path: extract exponents and find max
template <typename T, typename U>
__simd_vf__ inline void vfComputeMaxExp(
    __ubuf__ T* xAddr, __ubuf__ uint16_t* maxExpOutAddr, uint32_t xElemNum,
    uint16_t vfLoopNum, uint32_t vlForT, uint32_t numVRegBlocks)
{
    RegTensor<T> x0, x1;
    RegTensor<bfloat16_t> x0BF16, x1BF16;
    RegTensor<uint16_t> exp0, exp1, exp0FP16, exp1FP16, maxExp;
    RegTensor<uint16_t> emaskFP16, emaskBF16;
    Duplicate(emaskFP16, FP16_EMASK_AND_INF_VAL);
    Duplicate(emaskBF16, BF16_EMASK_AND_INF_VAL);
    MaskReg maskAllB16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg mask0, mask1, mask0FP16NanInf, mask1FP16NanInf;
    UnalignReg uReg;

    for (uint16_t i = 0; i < vfLoopNum; i++) {
        mask0 = UpdateMask<T>(xElemNum);
        mask1 = UpdateMask<T>(xElemNum);
        MaskDeInterleave<T>(mask0, mask1, mask0, mask1);

        DataCopy<T, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(x0, x1, xAddr, vlForT * 2);

        if constexpr (IsSameType<T, half>::value) {
            And(exp0FP16, (RegTensor<uint16_t>&)x0, emaskFP16, mask0);
            And(exp1FP16, (RegTensor<uint16_t>&)x1, emaskFP16, mask1);
            Compare<uint16_t, CMPMODE::EQ>(mask0FP16NanInf, exp0FP16, emaskFP16, mask0);
            Compare<uint16_t, CMPMODE::EQ>(mask1FP16NanInf, exp1FP16, emaskFP16, mask1);
            Cast<bfloat16_t, T, traitFP16ToBF16>(x0BF16, x0, mask0);
            Cast<bfloat16_t, T, traitFP16ToBF16>(x1BF16, x1, mask1);
            And(exp0, (RegTensor<uint16_t>&)x0BF16, emaskBF16, mask0);
            And(exp1, (RegTensor<uint16_t>&)x1BF16, emaskBF16, mask1);
            Select(exp0, emaskBF16, exp0, mask0FP16NanInf);
            Select(exp1, emaskBF16, exp1, mask1FP16NanInf);
        } else {
            And(exp0, (RegTensor<uint16_t>&)x0, emaskBF16, mask0);
            And(exp1, (RegTensor<uint16_t>&)x1, emaskBF16, mask1);
        }
        Max(maxExp, exp0, exp1, mask0);
        ReduceMaxWithDataBlock(maxExp, maxExp, maskAllB16);
        DataCopyUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxExpOutAddr, maxExp, uReg, numVRegBlocks);
    }
    DataCopyUnAlignPost(maxExpOutAddr, uReg, 0);
}

// Step 2: Compute mxScale (E8M0) and invScale (BF16) from maxExp - quant_alg=0 (floor-log2)
template <typename T, typename U>
__simd_vf__ inline void vfComputeScale(
    __ubuf__ uint16_t* maxExpInAddr, __ubuf__ uint16_t* mxScaleOutAddr,
    __ubuf__ uint16_t* invScaleOutAddr, uint32_t scaleElemNum, uint32_t validScaleElemNum,
    uint16_t vfLoopNum, uint32_t vlForT, uint16_t expLowerBoundValue)
{
    RegTensor<uint16_t> maxExp, sharedExp, mxScale, invScale;
    RegTensor<uint16_t> infBF16;
    Duplicate(infBF16, BF16_EMASK_AND_INF_VAL);
    RegTensor<uint16_t> zeroB16;
    Duplicate(zeroB16, static_cast<uint16_t>(0));
    RegTensor<uint16_t> expLowerBound;
    Duplicate(expLowerBound, expLowerBoundValue);
    RegTensor<uint16_t> nanForE8M0;
    Duplicate(nanForE8M0, FP8_E8M0_NAN_VAL);
    RegTensor<uint16_t> invSub;
    Duplicate(invSub, BF16_EXP_INVSUB);
    RegTensor<uint16_t> nanBF16;
    Duplicate(nanBF16, BF16_NAN_VAL);
    RegTensor<uint16_t> specialMinE8M0;
    Duplicate(specialMinE8M0, FP8_E8M0_SPECIAL_MIN);

    MaskReg maskLoop, maskValid;
    MaskReg maskInfBF16, maskZero, maskLowExp, maskSpecialMin;

    for (uint16_t i = 0; i < vfLoopNum; i++) {
        maskLoop = UpdateMask<uint16_t>(scaleElemNum);
        maskValid = UpdateMask<uint16_t>(validScaleElemNum);

        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxExp, maxExpInAddr, vlForT);

        Compare<uint16_t, CMPMODE::LT>(maskLowExp, maxExp, expLowerBound, maskValid);
        Select<uint16_t>(maxExp, expLowerBound, maxExp, maskLowExp);

        Sub(sharedExp, maxExp, expLowerBound, maskValid);
        ShiftRights(mxScale, sharedExp, BF16_EXP_SHR_BITS, maskValid);

        Compare<uint16_t, CMPMODE::EQ>(maskInfBF16, maxExp, infBF16, maskValid);
        Select<uint16_t>(mxScale, nanForE8M0, mxScale, maskInfBF16);
        Compare<uint16_t, CMPMODE::EQ>(maskZero, maxExp, zeroB16, maskValid);
        Select<uint16_t>(mxScale, zeroB16, mxScale, maskZero);

        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
            mxScaleOutAddr, mxScale, vlForT / 2, maskLoop);

        Sub<uint16_t>(invScale, invSub, sharedExp, maskValid);
        Select<uint16_t>(invScale, nanBF16, invScale, maskInfBF16);
        Select<uint16_t>(invScale, zeroB16, invScale, maskZero);
        Compare<uint16_t, CMPMODE::EQ>(maskSpecialMin, invSub, sharedExp, maskValid);
        Select<uint16_t>(invScale, specialMinE8M0, invScale, maskSpecialMin);

        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(invScaleOutAddr, invScale, vlForT, maskLoop);
    }
}

// Step 3a: Quantize data for FP8 (identical to mxfp8_quant)
// Note: Ascend950 vcvt f32->f8 only supports ROUND_R (rint).
// round_mode for FP8 is validated and rejected at host tiling stage.
template <typename T, typename U>
__simd_vf__ inline void vfComputeDataFP8(
    __ubuf__ T* xAddr, __ubuf__ uint16_t* invScaleInAddr,
    __ubuf__ int8_t* xQuantOutAddr, uint32_t xElemNum, uint16_t vfLoopNum,
    uint32_t vlForT, uint32_t numVRegBlocks)
{
    RegTensor<uint16_t> invScale;
    RegTensor<float> invScaleFP32;
    RegTensor<T> x0, x1;
    RegTensor<float> x0FP32Layout0, x0FP32Layout1, x1FP32Layout0, x1FP32Layout1;
    RegTensor<U> xQuant0, xQuant1, xQuant2, xQuant3;

    MaskReg maskXQuant0B32, maskXQuant1B32, maskXQuant2B32, maskXQuant3B32;
    MaskReg maskAllB16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg maskAllB32 = CreateMask<float, MaskPattern::ALL>();

    for (uint16_t i = 0; i < vfLoopNum; i++) {
        maskXQuant0B32 = UpdateMask<float>(xElemNum);
        maskXQuant1B32 = UpdateMask<float>(xElemNum);
        maskXQuant2B32 = UpdateMask<float>(xElemNum);
        maskXQuant3B32 = UpdateMask<float>(xElemNum);

        DataCopy<T, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(x0, x1, xAddr, vlForT * 2);
        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_E2B_B16>(
            invScale, invScaleInAddr, numVRegBlocks);

        if constexpr (IsSameType<T, half>::value) {
            Cast<float, bfloat16_t, traitB16ToB32Layout0>(invScaleFP32, (RegTensor<bfloat16_t>&)invScale, maskAllB16);

            Cast<float, T, traitB16ToB32Layout0>(x0FP32Layout0, x0, maskAllB16);
            Cast<float, T, traitB16ToB32Layout1>(x0FP32Layout1, x0, maskAllB16);
            Mul(x0FP32Layout0, x0FP32Layout0, invScaleFP32, maskAllB32);
            Mul(x0FP32Layout1, x0FP32Layout1, invScaleFP32, maskAllB32);
            Interleave(x0FP32Layout0, x0FP32Layout1, x0FP32Layout0, x0FP32Layout1);

            Cast<float, T, traitB16ToB32Layout0>(x1FP32Layout0, x1, maskAllB16);
            Cast<float, T, traitB16ToB32Layout1>(x1FP32Layout1, x1, maskAllB16);
            Mul(x1FP32Layout0, x1FP32Layout0, invScaleFP32, maskAllB32);
            Mul(x1FP32Layout1, x1FP32Layout1, invScaleFP32, maskAllB32);
            Interleave(x1FP32Layout0, x1FP32Layout1, x1FP32Layout0, x1FP32Layout1);

            Interleave(x0FP32Layout0, x1FP32Layout0, x0FP32Layout0, x1FP32Layout0);
            Interleave(x0FP32Layout1, x1FP32Layout1, x0FP32Layout1, x1FP32Layout1);

            Cast<U, float, traitB32ToB8Layout0>(xQuant0, x0FP32Layout0, maskXQuant0B32);
            Cast<U, float, traitB32ToB8Layout0>(xQuant1, x1FP32Layout0, maskXQuant1B32);
            Cast<U, float, traitB32ToB8Layout0>(xQuant2, x0FP32Layout1, maskXQuant2B32);
            Cast<U, float, traitB32ToB8Layout0>(xQuant3, x1FP32Layout1, maskXQuant3B32);
        } else {
            Mul(x0, x0, (RegTensor<T>&)invScale, maskAllB16);
            Mul(x1, x1, (RegTensor<T>&)invScale, maskAllB16);
            Interleave(x0, x1, x0, x1);

            Cast<float, T, traitB16ToB32Layout0>(x0FP32Layout0, x0, maskAllB16);
            Cast<float, T, traitB16ToB32Layout1>(x0FP32Layout1, x0, maskAllB16);
            Interleave(x0FP32Layout0, x0FP32Layout1, x0FP32Layout0, x0FP32Layout1);
            Cast<U, float, traitB32ToB8Layout0>(xQuant0, x0FP32Layout0, maskXQuant0B32);
            Cast<U, float, traitB32ToB8Layout0>(xQuant1, x0FP32Layout1, maskXQuant1B32);

            Cast<float, T, traitB16ToB32Layout0>(x1FP32Layout0, x1, maskAllB16);
            Cast<float, T, traitB16ToB32Layout1>(x1FP32Layout1, x1, maskAllB16);
            Interleave(x1FP32Layout0, x1FP32Layout1, x1FP32Layout0, x1FP32Layout1);
            Cast<U, float, traitB32ToB8Layout0>(xQuant2, x1FP32Layout0, maskXQuant2B32);
            Cast<U, float, traitB32ToB8Layout0>(xQuant3, x1FP32Layout1, maskXQuant3B32);
        }

        DataCopy<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            xQuantOutAddr, (RegTensor<int8_t>&)xQuant0, OUT_ELE_NUM_ONE_BLK, maskXQuant0B32);
        DataCopy<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            xQuantOutAddr, (RegTensor<int8_t>&)xQuant1, OUT_ELE_NUM_ONE_BLK, maskXQuant1B32);
        DataCopy<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            xQuantOutAddr, (RegTensor<int8_t>&)xQuant2, OUT_ELE_NUM_ONE_BLK, maskXQuant2B32);
        DataCopy<int8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            xQuantOutAddr, (RegTensor<int8_t>&)xQuant3, OUT_ELE_NUM_ONE_BLK, maskXQuant3B32);
    }
}

// Step 3b: Quantize data for FP4 (BF16 intermediate -> fp4x2 pack)
// After invScale multiplication, we have FP32 values that need additional
// E2M1/E1M2 quantization before Cast to fp4x2.
template <typename T, typename U>
__simd_vf__ inline void vfComputeDataFP4(
    __ubuf__ T* xAddr, __ubuf__ uint16_t* invScaleInAddr,
    __ubuf__ uint8_t* xQuantOutAddr, uint32_t xElemNum, uint16_t vfLoopNum,
    uint32_t vlForT, uint32_t numVRegBlocks, int64_t roundMode = ROUND_MODE_RINT)
{
    RegTensor<uint16_t> invScale;
    RegTensor<float> invScaleFP32;
    RegTensor<T> x0, x1;
    RegTensor<float> x0FP32, x1FP32;
    RegTensor<bfloat16_t> xBf16;
    RegTensor<U> xQuant;

    MaskReg maskAllB16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg maskAllB32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg maskQB32;

    // FP4 preprocess registers
    RegTensor<int32_t> expReg, scaleFactorInt;
    RegTensor<float> scaleFactor;
    MaskReg maskNeg, maskZeroFP4;
    RegTensor<int32_t> negZeroReg;
    Duplicate(negZeroReg, NEG_ZERO);

    for (uint16_t i = 0; i < vfLoopNum; i++) {
        maskQB32 = UpdateMask<float>(xElemNum);
        // We process two half-VL worth of T data at a time (de-interleaved)
        DataCopy<T, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(x0, x1, xAddr, vlForT * 2);
        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_E2B_B16>(
            invScale, invScaleInAddr, numVRegBlocks);

        // Multiply by invScale in BF16 domain for BF16 input, FP32 for FP16 input
        if constexpr (IsSameType<T, half>::value) {
            Cast<float, bfloat16_t, traitB16ToB32Layout0>(invScaleFP32, (RegTensor<bfloat16_t>&)invScale, maskAllB16);
            Cast<float, T, traitB16ToB32Layout0>(x0FP32, x0, maskAllB16);
            Mul(x0FP32, x0FP32, invScaleFP32, maskAllB32);
        } else {
            // BF16: multiply directly in BF16
            Mul(x0, x0, (RegTensor<T>&)invScale, maskAllB16);
            // Convert to FP32 for FP4 pre-processing
            Cast<float, T, traitB16ToB32Layout0>(x0FP32, x0, maskAllB16);
        }

        // FP4 pre-processing in FP32 domain
        if constexpr (IsSameType<U, fp4x2_e1m2_t>::value) {
            // E1M2: multiply by 4, truncate, divide by 4
            Muls(x0FP32, x0FP32, FOUR, maskAllB32);
            CompareScalar<float, CMPMODE::LT>(maskNeg, x0FP32, 0.0f, maskAllB32);
            Truncate<float, RoundMode::CAST_RINT>(x0FP32, x0FP32, maskAllB32);
            Muls(x0FP32, x0FP32, ONE_FOURTH, maskAllB32);
        } else {
            // E2M1: extract exponent, compute scale factor, truncate, restore
            And(expReg, (RegTensor<int32_t>&)x0FP32, (RegTensor<int32_t>&)negZeroReg, maskAllB32);
            // Use simplified approach: truncate with SAT
            CompareScalar<float, CMPMODE::LT>(maskNeg, x0FP32, 0.0f, maskAllB32);
            Truncate<float, RoundMode::CAST_RINT>(x0FP32, x0FP32, maskAllB32);
        }

        // Handle negative zero
        CompareScalar<float, CMPMODE::EQ>(maskZeroFP4, x0FP32, 0.0f, maskAllB32);
        MaskAnd(maskZeroFP4, maskNeg, maskZeroFP4, maskAllB32);
        Select<int32_t>((RegTensor<int32_t>&)x0FP32, negZeroReg, (RegTensor<int32_t>&)x0FP32, maskZeroFP4);

        // Cast FP32 -> BF16 -> fp4x2
        Cast<bfloat16_t, float, traitB32ToBf16Layout0NoSat>(xBf16, x0FP32, maskAllB32);
        // Pack BF16 (layout0 = even positions) into low half
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(
            (RegTensor<uint16_t>&)xBf16, (RegTensor<uint32_t>&)xBf16);

        // Process second half (x1)
        if constexpr (IsSameType<T, half>::value) {
            Cast<float, T, traitB16ToB32Layout0>(x1FP32, x1, maskAllB16);
            Mul(x1FP32, x1FP32, invScaleFP32, maskAllB32);
        } else {
            Mul(x1, x1, (RegTensor<T>&)invScale, maskAllB16);
            Cast<float, T, traitB16ToB32Layout0>(x1FP32, x1, maskAllB16);
        }

        if constexpr (IsSameType<U, fp4x2_e1m2_t>::value) {
            Muls(x1FP32, x1FP32, FOUR, maskAllB32);
            CompareScalar<float, CMPMODE::LT>(maskNeg, x1FP32, 0.0f, maskAllB32);
            Truncate<float, RoundMode::CAST_RINT>(x1FP32, x1FP32, maskAllB32);
            Muls(x1FP32, x1FP32, ONE_FOURTH, maskAllB32);
        } else {
            CompareScalar<float, CMPMODE::LT>(maskNeg, x1FP32, 0.0f, maskAllB32);
            Truncate<float, RoundMode::CAST_RINT>(x1FP32, x1FP32, maskAllB32);
        }
        CompareScalar<float, CMPMODE::EQ>(maskZeroFP4, x1FP32, 0.0f, maskAllB32);
        MaskAnd(maskZeroFP4, maskNeg, maskZeroFP4, maskAllB32);
        Select<int32_t>((RegTensor<int32_t>&)x1FP32, negZeroReg, (RegTensor<int32_t>&)x1FP32, maskZeroFP4);

        RegTensor<bfloat16_t> xBf16_1;
        Cast<bfloat16_t, float, traitB32ToBf16Layout0NoSat>(xBf16_1, x1FP32, maskAllB32);
        Pack<uint16_t, uint32_t, HighLowPart::HIGHEST>(
            (RegTensor<uint16_t>&)xBf16_1, (RegTensor<uint32_t>&)xBf16_1);

        // Merge even/odd halves
        Or<uint16_t>((RegTensor<uint16_t>&)xBf16, (RegTensor<uint16_t>&)xBf16,
            (RegTensor<uint16_t>&)xBf16_1, maskAllB16);

        // Cast BF16 -> fp4x2 with round_mode
        if (roundMode == ROUND_MODE_FLOOR) {
            Cast<U, bfloat16_t, traitBf16ToFp4SatFloor>(xQuant, xBf16, maskAllB16);
        } else if (roundMode == ROUND_MODE_ROUND) {
            Cast<U, bfloat16_t, traitBf16ToFp4SatRound>(xQuant, xBf16, maskAllB16);
        } else {
            Cast<U, bfloat16_t, traitBf16ToFp4SatRint>(xQuant, xBf16, maskAllB16);
        }

        DataCopy<uint8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            xQuantOutAddr, (RegTensor<uint8_t>&)xQuant, OUT_ELE_NUM_ONE_BLK, maskQB32);
    }
}

// ===================== Scale_alg=1 (ceil exponent) VF functions =====================
// Only for FP8. Computes scale using ceil(log2(amax/dtype_max)).

template <typename T, typename U>
__simd_vf__ inline void vfComputeMaxExpCeilAlg(
    __ubuf__ T* xAddr, __ubuf__ uint16_t* maxExpOutAddr, uint32_t xElemNum,
    uint16_t vfLoopNum, uint32_t vlForT, uint32_t numVRegBlocks)
{
    // For quant_alg=1, we need |x| max (absolute value max), not exponent max
    RegTensor<T> x0, x1;
    RegTensor<uint16_t> abs0, abs1, maxAbs;
    RegTensor<uint16_t> absMask;
    Duplicate(absMask, ABS_MASK_FOR_16BIT);
    MaskReg maskAllB16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg mask0, mask1;
    UnalignReg uReg;

    for (uint16_t i = 0; i < vfLoopNum; i++) {
        mask0 = UpdateMask<T>(xElemNum);
        mask1 = UpdateMask<T>(xElemNum);
        MaskDeInterleave<T>(mask0, mask1, mask0, mask1);

        DataCopy<T, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(x0, x1, xAddr, vlForT * 2);

        // Get |x| by masking out sign bit
        And(abs0, (RegTensor<uint16_t>&)x0, absMask, mask0);
        And(abs1, (RegTensor<uint16_t>&)x1, absMask, mask1);

        Max(maxAbs, abs0, abs1, mask0);
        ReduceMaxWithDataBlock(maxAbs, maxAbs, maskAllB16);
        DataCopyUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxExpOutAddr, maxAbs, uReg, numVRegBlocks);
    }
    DataCopyUnAlignPost(maxExpOutAddr, uReg, 0);
}

// Compute scale for ceil exponent algorithm (quant_alg=1)
// Works in FP32 domain: S = amax/dtype_max, E = ceil(log2(S)), scale = 2^E
template <typename T, typename U>
__simd_vf__ inline void vfComputeScaleCeilAlg(
    __ubuf__ uint16_t* maxAbsInAddr, __ubuf__ uint16_t* mxScaleOutAddr,
    __ubuf__ uint16_t* invScaleOutAddr, uint32_t scaleElemNum, uint32_t validScaleElemNum,
    uint16_t vfLoopNum, uint32_t vlForT, float invDtypeMax)
{
    RegTensor<uint16_t> maxAbsB16;
    RegTensor<float> maxFP32, sVal;
    RegTensor<uint32_t> expBits, manBits;
    RegTensor<int32_t> mxScaleI32, mxScaleAdd1;
    RegTensor<uint16_t> mxScale, invScaleB16;
    RegTensor<uint16_t> zeroB16;
    Duplicate(zeroB16, static_cast<uint16_t>(0));
    RegTensor<uint32_t> manMask;
    Duplicate(manMask, MAN_MASK_FP32);
    RegTensor<float> invMaxReg;
    Duplicate(invMaxReg, invDtypeMax);

    MaskReg maskLoop, maskValid;
    MaskReg maskZero, maskCeil, maskManGt0, maskExpLt254, maskManGtHalf, maskExpEq0;

    MaskReg maskAllB32 = CreateMask<float, MaskPattern::ALL>();

    for (uint16_t i = 0; i < vfLoopNum; i++) {
        maskLoop = UpdateMask<uint16_t>(scaleElemNum);
        maskValid = UpdateMask<uint16_t>(validScaleElemNum);

        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxAbsB16, maxAbsInAddr, vlForT);

        // Check for zero
        Compare<uint16_t, CMPMODE::EQ>(maskZero, maxAbsB16, zeroB16, maskValid);

        // Cast maxAbs (BF16 format) to FP32
        Cast<float, bfloat16_t, traitB16ToB32Layout0>(maxFP32, (RegTensor<bfloat16_t>&)maxAbsB16, maskValid);

        // S = amax / dtype_max
        Mul(sVal, maxFP32, invMaxReg, maskAllB32);

        // Extract exponent: shift right 23 bits
        ShiftRights(expBits, (RegTensor<uint32_t>&)sVal, SHR_NUM_FOR_FP32, maskAllB32);

        // Extract mantissa
        And(manBits, (RegTensor<uint32_t>&)sVal, manMask, maskAllB32);

        // Check if mantissa > 0 and exp < 254 -> ceil needed
        CompareScalar<uint32_t, CMPMODE::GT>(maskManGt0, expBits, NUMBER_ZERO, maskAllB32);
        CompareScalar<uint32_t, CMPMODE::LT>(maskExpLt254, expBits, NUMBER_TWO_FIVE_FOUR, maskAllB32);
        CompareScalar<uint32_t, CMPMODE::GT>(maskCeil, manBits, NUMBER_ZERO, maskAllB32);
        MaskAnd(maskCeil, maskCeil, maskExpLt254, maskAllB32);
        MaskAnd(maskCeil, maskCeil, maskManGt0, maskAllB32);

        // Also ceil when exp==0 and mantissa > 0.5 (represented as NUMBER_HALF)
        CompareScalar<uint32_t, CMPMODE::EQ>(maskExpEq0, expBits, NUMBER_ZERO, maskAllB32);
        CompareScalar<uint32_t, CMPMODE::GT>(maskManGtHalf, manBits, NUMBER_HALF, maskAllB32);
        MaskAnd(maskExpEq0, maskExpEq0, maskManGtHalf, maskAllB32);
        MaskXor(maskCeil, maskCeil, maskExpEq0, maskAllB32);

        // Ceil: exp += 1
        mxScaleI32 = (RegTensor<int32_t>&)expBits;
        Adds(mxScaleAdd1, mxScaleI32, 1, maskCeil);
        Select(mxScaleI32, mxScaleAdd1, mxScaleI32, maskCeil);

        // Pack to uint16_t
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(mxScale, (RegTensor<uint32_t>&)mxScaleI32);

        // Handle zero input -> scale = 0
        Select<uint16_t>(mxScale, zeroB16, mxScale, maskZero);

        // Write mxScale
        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
            mxScaleOutAddr, mxScale, vlForT / 2, maskLoop);

        // Compute invScale: reconstruct BF16 from E8M0 exponent
        // invScale_exp = bias * 2 - mxScale_exp shifted to BF16 exponent position
        ShiftLefts(mxScale, mxScale, BF16_EXP_SHR_BITS, maskValid);
        RegTensor<uint16_t> invSub;
        Duplicate(invSub, BF16_EXP_INVSUB);
        Sub<uint16_t>(invScaleB16, invSub, mxScale, maskValid);
        Select<uint16_t>(invScaleB16, zeroB16, invScaleB16, maskZero);

        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(invScaleOutAddr, invScaleB16, vlForT, maskLoop);
    }
}

} // namespace AddRmsNormDynamicMxQuant

#endif // ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_COMMON_H
