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
 * \brief Common definitions, VF quantization for FP4/FP8, scale_alg 0/1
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

// Map input dtype T to normOut storage dtype:
//   T = half       → NormT = half       (preserves fp16 precision, VF takes fp32 multiply path)
//   T = bfloat16_t → NormT = bfloat16_t (unchanged)
//   T = float      → NormT = bfloat16_t (VF needs 16-bit input, downcast to bf16)
template <typename T>
struct NormOutTypeMap { using type = bfloat16_t; };
template <>
struct NormOutTypeMap<half> { using type = half; };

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

// FP32-domain constants for scale_alg=1 (ceil exponent)
constexpr int16_t SHR_NUM_FOR_FP32 = 23;
constexpr uint32_t MAN_MASK_FP32 = 0x007fffff;
constexpr uint32_t NUMBER_ZERO = 0x00000000;
constexpr uint32_t NUMBER_TWO_FIVE_FOUR = 0x000000fe;
constexpr uint32_t NUMBER_HALF = 0x00400000;
constexpr float FP8_E4M3_INV_MAX = 0.002232142857f;
constexpr float FP8_E5M2_INV_MAX = 0.000017438616f;

// Round mode constants (must match tiling.h)
constexpr int64_t ROUND_MODE_RINT = 0;
constexpr int64_t ROUND_MODE_FLOOR = 1;
constexpr int64_t ROUND_MODE_ROUND = 2;

// FP32-domain constants for ComputeFP4FromHalf
constexpr int32_t FP32_BIAS = 127;
constexpr int32_t FP32_BIAS_NEG = -127;
constexpr int32_t NEG_ONE = -1;
constexpr float FOUR = 4.0f;
constexpr float ONE_FOURTH = 0.25f;
constexpr int32_t NEG_ZERO_I32 = static_cast<int32_t>(0x80000000);  // -0.0f in IEEE 754
constexpr int32_t MAX_EXP_FOR_FP32 = static_cast<int32_t>(0x7f800000);  // FP32 exponent mask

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

constexpr CastTrait traitBf16ToFp4 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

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
// scale_alg=0 path: extract exponents and find max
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
    // mask0: covers valid positions of x0 after DIST_DINTLV_B16 (first xElemNum/2 positions)
    // mask1: covers valid positions of x1 after DIST_DINTLV_B16 (next xElemNum/2 positions)
    // Using MaskDeInterleave (same pattern as vfComputeMaxExpCeilAlg) to create per-half masks
    // that exclude stale deinterleaved data in positions xElemNum/2..xElemNum-1.
    MaskReg mask0, mask1, mask0FP16NanInf, mask1FP16NanInf;
    UnalignReg uReg;

    for (uint16_t i = 0; i < vfLoopNum; i++) {
        // Consume two UpdateMask entries (matching the DataCopy load stride of vlForT*2),
        // then split into per-half masks via MaskDeInterleave.
        // After DIST_DINTLV_B16, x0[0..xElemNum/2-1] hold even-indexed valid data and
        // x1[0..xElemNum/2-1] hold odd-indexed valid data.  MaskDeInterleave produces
        // mask0 covering positions 0..xElemNum/2-1 and mask1 covering the same range
        // but offset appropriately, so Max/ReduceMaxWithDataBlock only see valid elements.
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
            // BF16 path: use per-half masks to avoid stale deinterleaved positions.
            And(exp0, (RegTensor<uint16_t>&)x0, emaskBF16, mask0);
            And(exp1, (RegTensor<uint16_t>&)x1, emaskBF16, mask1);
        }
        // Max and ReduceMax use mask0 (covers valid half): stale positions are not included.
        Max(maxExp, exp0, exp1, mask0);
        ReduceMaxWithDataBlock(maxExp, maxExp, mask0);
        DataCopyUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxExpOutAddr, maxExp, uReg, numVRegBlocks);
    }
    DataCopyUnAlignPost(maxExpOutAddr, uReg, 0);
}

// Step 2: Compute mxScale (E8M0) and invScale (BF16) from maxExp - scale_alg=0 (floor-log2)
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

    // Use a single mask per loop iteration (matching reference dynamic_mx_quant).
    // Two consecutive UpdateMask calls exhaust the internal counter, leaving
    // the second mask empty. Padding positions have maxExp=0, so the maskZero
    // check will correctly zero them out in the mxScale output.
    MaskReg mask;
    MaskReg maskInfBF16, maskZero, maskLowExp, maskSpecialMin;

    for (uint16_t i = 0; i < vfLoopNum; i++) {
        mask = UpdateMask<uint16_t>(scaleElemNum);

        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxExp, maxExpInAddr, vlForT);

        Compare<uint16_t, CMPMODE::LE>(maskLowExp, maxExp, expLowerBound, mask);
        Select<uint16_t>(maxExp, expLowerBound, maxExp, maskLowExp);

        Sub(sharedExp, maxExp, expLowerBound, mask);
        ShiftRights(mxScale, sharedExp, BF16_EXP_SHR_BITS, mask);

        Compare<uint16_t, CMPMODE::EQ>(maskInfBF16, maxExp, infBF16, mask);
        Select<uint16_t>(mxScale, nanForE8M0, mxScale, maskInfBF16);
        Compare<uint16_t, CMPMODE::EQ>(maskZero, maxExp, zeroB16, mask);
        Select<uint16_t>(mxScale, zeroB16, mxScale, maskZero);

        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
            mxScaleOutAddr, mxScale, vlForT / 2, mask);

        Sub<uint16_t>(invScale, invSub, sharedExp, mask);
        Select<uint16_t>(invScale, nanBF16, invScale, maskInfBF16);
        Select<uint16_t>(invScale, zeroB16, invScale, maskZero);
        Compare<uint16_t, CMPMODE::EQ>(maskSpecialMin, invSub, sharedExp, mask);
        Select<uint16_t>(invScale, specialMinE8M0, invScale, maskSpecialMin);

        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(invScaleOutAddr, invScale, vlForT, mask);
    }
}

// Step 3a: Quantize data for FP8 (identical to mxfp8_quant)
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

// ComputeFP4FromHalf: FP32-domain rounding normalization for FP4 quantization
// For E2M1: extract exponent -> shift mantissa to truncation boundary -> truncate -> re-exponentiate
// For E1M2: multiply by 4 -> truncate -> divide by 4
// Handles -0 preservation via mask logic
// Ref: dynamic_mx_quant_tail_axis_optimize_fp16.h ComputeFP4FromHalf (lines 782-825)
template <typename U>
__simd_callee__ inline void vfComputeFP4FromHalf(RegTensor<float>& reg, int64_t roundMode = 0)
{
    MaskReg pregAll32 = CreateMask<uint32_t, MaskPattern::ALL>();
    MaskReg zeroMask;
    MaskReg specialMask;
    MaskReg negInfMask;

    RegTensor<int32_t> negZero;
    RegTensor<int32_t> maxExpFP32;
    RegTensor<int32_t> exp0FP32;
    RegTensor<int32_t> exp1FP32;

    Duplicate(negZero, NEG_ZERO_I32);
    Compare<int32_t, CMPMODE::EQ>(negInfMask, (RegTensor<int32_t>&)reg, negZero, pregAll32);

    if constexpr (IsSameType<U, fp4x2_e1m2_t>::value) {
        // E1M2: simple scaling — x4 -> truncate -> x0.25
        Muls(reg, reg, FOUR, pregAll32);
        CompareScalar<float, CMPMODE::LT>(specialMask, reg, 0.0f, pregAll32);
        if (roundMode == ROUND_MODE_FLOOR) {
            Truncate<float, RoundMode::CAST_FLOOR>(reg, reg, pregAll32);
        } else {
            Truncate<float, RoundMode::CAST_RINT>(reg, reg, pregAll32);
        }
        Muls(reg, reg, ONE_FOURTH, pregAll32);
    } else {
        // E2M1: exponent extraction and bit-manipulation
        Duplicate(maxExpFP32, MAX_EXP_FOR_FP32);
        And(exp0FP32, (RegTensor<int32_t>&)reg, maxExpFP32, pregAll32);
        ShiftRights(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
        Adds(exp0FP32, exp0FP32, FP32_BIAS_NEG, pregAll32);
        Maxs(exp0FP32, exp0FP32, static_cast<int32_t>(0), pregAll32);
        Adds(exp0FP32, exp0FP32, NEG_ONE, pregAll32);
        Muls(exp1FP32, exp0FP32, NEG_ONE, pregAll32);
        Adds(exp1FP32, exp1FP32, FP32_BIAS, pregAll32);
        ShiftLefts(exp1FP32, exp1FP32, SHR_NUM_FOR_FP32, pregAll32);

        Mul(reg, reg, (RegTensor<float>&)exp1FP32, pregAll32);
        Adds(exp0FP32, exp0FP32, FP32_BIAS, pregAll32);
        ShiftLefts(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
        CompareScalar<float, CMPMODE::LT>(specialMask, reg, 0.0f, pregAll32);
        if (roundMode == ROUND_MODE_FLOOR) {
            Truncate<float, RoundMode::CAST_FLOOR>(reg, reg, pregAll32);
        } else {
            Truncate<float, RoundMode::CAST_RINT>(reg, reg, pregAll32);
        }
        Mul(reg, reg, (RegTensor<float>&)exp0FP32, pregAll32);
    }

    CompareScalar<float, CMPMODE::EQ>(zeroMask, reg, 0.0f, pregAll32);
    MaskAnd(zeroMask, specialMask, zeroMask, pregAll32);
    MaskOr(zeroMask, negInfMask, zeroMask, pregAll32);
    Select<int32_t>((RegTensor<int32_t>&)reg, negZero, (RegTensor<int32_t>&)reg, zeroMask);
}

// Step 3b: Quantize data for FP4 (FP32 optimized for fp16, BF16 domain for bf16)
// fp16: fp16->fp32(Layout0/1) -> Mul fp32 -> ComputeFP4FromHalf -> fp32->bf16 -> Pack -> Interleave -> Cast bf16->fp4
// bf16: Mul invScale(bf16) -> Interleave -> Cast bf16->fp4
// Ref: dynamic_mx_quant_tail_axis_optimize_fp16.h ComputeData (lines 472-514)
template <typename T, typename U>
__simd_vf__ inline void vfComputeDataFP4(
    __ubuf__ T* xAddr, __ubuf__ uint16_t* invScaleInAddr,
    __ubuf__ uint8_t* xQuantOutAddr, uint32_t xElemNum, uint16_t vfLoopNum,
    uint32_t vlForT, uint32_t numVRegBlocks, int64_t roundMode)
{
    RegTensor<uint16_t> invScale;
    RegTensor<T> x0, x1;
    RegTensor<U> xQuant0, xQuant1;

    MaskReg maskData;

    for (uint16_t i = 0; i < vfLoopNum; i++) {
        maskData = UpdateMask<T>(xElemNum);

        DataCopy<T, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(x0, x1, xAddr, vlForT * 2);
        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_E2B_B16>(
            invScale, invScaleInAddr, numVRegBlocks);

        if constexpr (IsSameType<T, half>::value) {
            // FP32-domain optimized path (matches optimize_fp16.h ComputeData)
            RegTensor<float> invScaleFP32;
            RegTensor<float> x0FP32Zero, x0FP32One, x1FP32Zero, x1FP32One;
            RegTensor<bfloat16_t> x0ZeroBF16, x0OneBF16, x1ZeroBF16, x1OneBF16;
            MaskReg maskAllB16 = CreateMask<uint16_t, MaskPattern::ALL>();
            MaskReg maskAllB32 = CreateMask<float, MaskPattern::ALL>();

            // invScale bf16->fp32
            Cast<float, bfloat16_t, traitB16ToB32Layout0>(
                invScaleFP32, (RegTensor<bfloat16_t>&)invScale, maskAllB16);

            // x0: fp16->fp32 (two layouts) -> Mul -> ComputeFP4FromHalf
            Cast<float, T, traitB16ToB32Layout0>(x0FP32Zero, x0, maskAllB16);
            Cast<float, T, traitB16ToB32Layout1>(x0FP32One, x0, maskAllB16);
            Mul(x0FP32Zero, x0FP32Zero, invScaleFP32, maskAllB32);
            Mul(x0FP32One, x0FP32One, invScaleFP32, maskAllB32);
            vfComputeFP4FromHalf<U>(x0FP32Zero, roundMode);
            vfComputeFP4FromHalf<U>(x0FP32One, roundMode);

            // x0: fp32->bf16 -> Pack -> Interleave(Layout0, Layout1)
            Cast<bfloat16_t, float, traitB32ToBf16Layout0NoSat>(x0ZeroBF16, x0FP32Zero, maskAllB32);
            Cast<bfloat16_t, float, traitB32ToBf16Layout0NoSat>(x0OneBF16, x0FP32One, maskAllB32);
            Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(
                (RegTensor<uint16_t>&)x0ZeroBF16, (RegTensor<uint32_t>&)x0ZeroBF16);
            Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(
                (RegTensor<uint16_t>&)x0OneBF16, (RegTensor<uint32_t>&)x0OneBF16);
            Interleave(x0ZeroBF16, x0OneBF16, x0ZeroBF16, x0OneBF16);

            // x1: fp16->fp32 -> Mul -> ComputeFP4FromHalf -> fp32->bf16 -> Pack -> Interleave
            Cast<float, T, traitB16ToB32Layout0>(x1FP32Zero, x1, maskAllB16);
            Cast<float, T, traitB16ToB32Layout1>(x1FP32One, x1, maskAllB16);
            Mul(x1FP32Zero, x1FP32Zero, invScaleFP32, maskAllB32);
            Mul(x1FP32One, x1FP32One, invScaleFP32, maskAllB32);
            vfComputeFP4FromHalf<U>(x1FP32Zero, roundMode);
            vfComputeFP4FromHalf<U>(x1FP32One, roundMode);
            Cast<bfloat16_t, float, traitB32ToBf16Layout0NoSat>(x1ZeroBF16, x1FP32Zero, maskAllB32);
            Cast<bfloat16_t, float, traitB32ToBf16Layout0NoSat>(x1OneBF16, x1FP32One, maskAllB32);
            Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(
                (RegTensor<uint16_t>&)x1ZeroBF16, (RegTensor<uint32_t>&)x1ZeroBF16);
            Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(
                (RegTensor<uint16_t>&)x1OneBF16, (RegTensor<uint32_t>&)x1OneBF16);
            Interleave(x1ZeroBF16, x1OneBF16, x1ZeroBF16, x1OneBF16);

            // Final: Interleave x0/x1 -> Cast bf16->fp4
            Interleave(x0ZeroBF16, x1ZeroBF16, x0ZeroBF16, x1ZeroBF16);
            Cast<U, bfloat16_t, traitBf16ToFp4>(xQuant0, x0ZeroBF16, maskData);
            Cast<U, bfloat16_t, traitBf16ToFp4>(xQuant1, x1ZeroBF16, maskData);
        } else {
            // BF16 path: Mul -> Interleave -> Cast
            Mul(x0, x0, (RegTensor<T>&)invScale, maskData);
            Mul(x1, x1, (RegTensor<T>&)invScale, maskData);
            Interleave(x0, x1, x0, x1);
            Cast<U, T, traitBf16ToFp4>(xQuant0, x0, maskData);
            Cast<U, T, traitBf16ToFp4>(xQuant1, x1, maskData);
        }

        DataCopy<uint8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            xQuantOutAddr, (RegTensor<uint8_t>&)xQuant0, OUT_ELE_NUM_ONE_BLK, maskData);
        DataCopy<uint8_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
            xQuantOutAddr, (RegTensor<uint8_t>&)xQuant1, OUT_ELE_NUM_ONE_BLK, maskData);
    }
}

// ===================== Scale_alg=1 (ceil exponent) VF functions =====================
// Only for FP8. Computes scale using ceil(log2(amax/dtype_max)).

template <typename T, typename U>
__simd_vf__ inline void vfComputeMaxExpCeilAlg(
    __ubuf__ T* xAddr, __ubuf__ uint16_t* maxExpOutAddr, uint32_t xElemNum,
    uint16_t vfLoopNum, uint32_t vlForT, uint32_t numVRegBlocks)
{
    // For scale_alg=1, we need |x| max (absolute value max), not exponent max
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

        if constexpr (IsSameType<T, half>::value) {
            // FP16 path: convert to BF16 first so vfComputeScaleCeilAlg (BF16-domain) works correctly.
            // Without this, fp16 bit patterns would be misinterpreted as BF16.
            RegTensor<bfloat16_t> x0BF16, x1BF16;
            Cast<bfloat16_t, T, traitFP16ToBF16>(x0BF16, x0, mask0);
            Cast<bfloat16_t, T, traitFP16ToBF16>(x1BF16, x1, mask1);
            And(abs0, (RegTensor<uint16_t>&)x0BF16, absMask, mask0);
            And(abs1, (RegTensor<uint16_t>&)x1BF16, absMask, mask1);
        } else {
            // BF16 path: get |x| by masking out sign bit directly
            And(abs0, (RegTensor<uint16_t>&)x0, absMask, mask0);
            And(abs1, (RegTensor<uint16_t>&)x1, absMask, mask1);
        }

        Max(maxAbs, abs0, abs1, mask0);
        ReduceMaxWithDataBlock(maxAbs, maxAbs, maskAllB16);
        DataCopyUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxExpOutAddr, maxAbs, uReg, numVRegBlocks);
    }
    DataCopyUnAlignPost(maxExpOutAddr, uReg, 0);
}

// Compute scale for ceil exponent algorithm (scale_alg=1)
// BF16-domain implementation: S = amax * invDtypeMax in BF16, then extract exponent/mantissa
// from BF16 bit layout (1 sign + 8 exp + 7 mantissa). Since BF16 has the same 8-bit exponent
// as FP32, the exponent extraction gives identical results. All operations on 128 B16 elements
// avoids the Layout0/Layout1 split problem that occurs with FP32-domain processing.
template <typename T, typename U>
__simd_vf__ inline void vfComputeScaleCeilAlg(
    __ubuf__ uint16_t* maxAbsInAddr, __ubuf__ uint16_t* mxScaleOutAddr,
    __ubuf__ uint16_t* invScaleOutAddr, uint32_t scaleElemNum, uint32_t validScaleElemNum,
    uint16_t vfLoopNum, uint32_t vlForT, float invDtypeMax)
{
    RegTensor<uint16_t> maxAbsB16, sB16, expBits, manBits;
    RegTensor<uint16_t> mxScale, mxScaleP1, invScaleB16;

    // Constants (B16 domain)
    RegTensor<uint16_t> zeroB16;
    Duplicate(zeroB16, static_cast<uint16_t>(0));
    RegTensor<uint16_t> manMaskBF16;
    Duplicate(manMaskBF16, static_cast<uint16_t>(0x007F));   // BF16 7-bit mantissa mask
    RegTensor<uint16_t> const254;
    Duplicate(const254, static_cast<uint16_t>(254));
    RegTensor<uint16_t> constHalfBF16;
    Duplicate(constHalfBF16, static_cast<uint16_t>(0x0040)); // half of BF16 mantissa range (2^6)
    RegTensor<uint16_t> negOneB16;
    Duplicate(negOneB16, static_cast<uint16_t>(0xFFFF));     // -1 in uint16 for +1 via Sub

    // Convert invDtypeMax (float) to BF16 bit pattern: BF16 = upper 16 bits of FP32
    union { float f; uint32_t u; } fconv;
    fconv.f = invDtypeMax;
    uint16_t invMaxBF16Bits = static_cast<uint16_t>(fconv.u >> 16);
    RegTensor<uint16_t> invMaxBF16;
    Duplicate(invMaxBF16, invMaxBF16Bits);

    MaskReg mask;
    MaskReg maskZero, maskCeil, maskExpGt0, maskExpLt254, maskManGtHalf, maskExpEq0;

    for (uint16_t i = 0; i < vfLoopNum; i++) {
        mask = UpdateMask<uint16_t>(scaleElemNum);

        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(maxAbsB16, maxAbsInAddr, vlForT);

        // Check for zero input (B16 domain, covers all 128 elements)
        Compare<uint16_t, CMPMODE::EQ>(maskZero, maxAbsB16, zeroB16, mask);

        // S = maxAbs * invDtypeMax (BF16 multiply, all 128 elements)
        Mul((RegTensor<bfloat16_t>&)sB16, (RegTensor<bfloat16_t>&)maxAbsB16,
            (RegTensor<bfloat16_t>&)invMaxBF16, mask);

        // Extract BF16 exponent: bits[14:7] (sign=0 since maxAbs is positive)
        ShiftRights(expBits, sB16, BF16_EXP_SHR_BITS, mask);
        // Extract BF16 mantissa: bits[6:0]
        And(manBits, sB16, manMaskBF16, mask);

        // Ceil logic: if mantissa > 0 and 0 < exponent < 254, apply ceil (exponent + 1)
        Compare<uint16_t, CMPMODE::GT>(maskExpGt0, expBits, zeroB16, mask);
        Compare<uint16_t, CMPMODE::LT>(maskExpLt254, expBits, const254, mask);
        Compare<uint16_t, CMPMODE::GT>(maskCeil, manBits, zeroB16, mask);
        MaskAnd(maskCeil, maskCeil, maskExpLt254, mask);
        MaskAnd(maskCeil, maskCeil, maskExpGt0, mask);

        // Subnormal case: exp==0 and mantissa > half → ceil
        Compare<uint16_t, CMPMODE::EQ>(maskExpEq0, expBits, zeroB16, mask);
        Compare<uint16_t, CMPMODE::GT>(maskManGtHalf, manBits, constHalfBF16, mask);
        MaskAnd(maskExpEq0, maskExpEq0, maskManGtHalf, mask);
        MaskOr(maskCeil, maskCeil, maskExpEq0, mask);

        // mxScale = expBits + (1 if ceil else 0)
        // Use Sub(x, negOne) = x - (-1) = x + 1 to avoid potential Adds type issues
        mxScale = expBits;
        Sub(mxScaleP1, mxScale, negOneB16, maskCeil);
        Select(mxScale, mxScaleP1, mxScale, maskCeil);

        // Handle zero input -> scale = 0
        Select<uint16_t>(mxScale, zeroB16, mxScale, maskZero);

        // Write mxScale (all 128 B16 positions valid — no Layout0/Layout1 issue)
        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK_B16>(
            mxScaleOutAddr, mxScale, vlForT / 2, mask);

        // Compute invScale: reconstruct BF16 from E8M0 exponent
        ShiftLefts(mxScale, mxScale, BF16_EXP_SHR_BITS, mask);
        RegTensor<uint16_t> invSub;
        Duplicate(invSub, BF16_EXP_INVSUB);
        Sub<uint16_t>(invScaleB16, invSub, mxScale, mask);
        Select<uint16_t>(invScaleB16, zeroB16, invScaleB16, maskZero);

        DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE>(invScaleOutAddr, invScaleB16, vlForT, mask);
    }
}

} // namespace AddRmsNormDynamicMxQuant

#endif // ADD_RMS_NORM_DYNAMIC_MX_QUANT_REGBASE_COMMON_H
