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
 * \file add_rms_norm_mxfp8_quant_regbase_common.h
 * \brief AddRmsNormMxfp8Quant regbase common definitions
 */
#ifndef ADD_RMS_NORM_MXFP8_QUANT_REGBASE_COMMON_H
#define ADD_RMS_NORM_MXFP8_QUANT_REGBASE_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"
#include "../inc/platform.h"
#include "../../rms_norm/rms_norm_base.h"
#include "../../rms_norm/arch35/rms_norm_regbase_common.h"
#include "../../norm_common/reduce_common_regbase.h"

namespace AddRmsNormMxfp8Quant {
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

// ===================== MXFP8 constants =====================
constexpr int64_t MX_BLOCK_SIZE = 32LL;
constexpr int64_t OUT_ELE_NUM_ONE_BLK = 64LL;
constexpr uint16_t FP16_EMASK_AND_INF_VAL = 0x7c00;
constexpr uint16_t BF16_EMASK_AND_INF_VAL = 0x7f80;
constexpr uint16_t BF16_NAN_VAL = 0x7f81;
constexpr uint16_t LOWER_BOUND_OF_MAX_EXP_FOR_E5M2 = 0x0780;
constexpr uint16_t LOWER_BOUND_OF_MAX_EXP_FOR_E4M3 = 0x0400;
constexpr uint16_t FP8_E8M0_NAN_VAL = 0x00ff;
constexpr uint16_t FP8_E8M0_SPECIAL_MIN = 0x0040;
constexpr int16_t BF16_EXP_SHR_BITS = 7;
constexpr uint16_t BF16_EXP_INVSUB = 0x7f00;

// ===================== CastTrait definitions =====================
constexpr CastTrait traitFP16ToBF16 = {
    RegLayout::UNKNOWN, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};

constexpr CastTrait traitB16ToB32Layout0 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

constexpr CastTrait traitB16ToB32Layout1 = {
    RegLayout::ONE, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};

constexpr CastTrait traitB32ToB8Layout0 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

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

// ===================== MXFP8 Quantization VF functions =====================

// Step 1: Compute maxExp per MX block (32 elements)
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

// Step 2: Compute mxScale (float8_e8m0) and invScale (bf16) from maxExp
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

// Step 3: Quantize x * invScale -> fp8
template <typename T, typename U>
__simd_vf__ inline void vfComputeData(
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

} // namespace AddRmsNormMxfp8Quant

#endif // ADD_RMS_NORM_MXFP8_QUANT_REGBASE_COMMON_H
