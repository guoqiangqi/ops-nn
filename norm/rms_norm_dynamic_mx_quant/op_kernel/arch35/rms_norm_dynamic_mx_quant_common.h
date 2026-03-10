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
 * \file rms_norm_dynamic_mx_quant_common.h
 * \brief Common utilities for RmsNormDynamicMxQuant kernel (arch35)
 */

#ifndef RMS_NORM_DYNAMIC_MX_QUANT_COMMON_H
#define RMS_NORM_DYNAMIC_MX_QUANT_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

namespace RmsNormDynamicMxQuantNs {

using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t VF_LEN_FP32 = 64;
constexpr uint32_t E8M0_NAN_VAL = 0xFF;

constexpr int32_t FP32_BIAS = 127;
constexpr int32_t FP32_BIAS_NEG = -127;
constexpr int32_t NEG_ONE = -1;
constexpr int32_t NEG_ZERO = 0x80000000;
constexpr float FOUR = 4.0f;
constexpr float ONE_FOURTH = 0.25f;

constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr uint32_t FP4_E2M1_FP32_MAX_EXP = 0x01000000;
constexpr uint32_t MAX_EXP_FOR_FP8_IN_FP32 = 0x000000ff;
constexpr uint32_t FP32_EXP_BIAS = 0x7f000000;
constexpr uint32_t NAN_CUSTOMIZATION_FP32 = 0x7f810000;
constexpr uint32_t SPECIAL_EXP_THRESHOLD_FP32 = 0x00400000;
constexpr uint32_t MAN_MASK_FP32 = 0x007fffff;

constexpr int16_t SHR_NUM_FOR_FP32 = 23;

constexpr int64_t DST_TYPE_FP4_E2M1 = 40;
constexpr int64_t DST_TYPE_FP4_E1M2 = 41;
constexpr int64_t DST_TYPE_FP8_E4M3 = 42;
constexpr int64_t DST_TYPE_FP8_E5M2 = 43;

constexpr int64_t MODE_ROUND = 0;
constexpr int64_t MODE_FLOOR = 1;
constexpr int64_t MODE_RINT = 4;

constexpr static CastTrait CAST_B16_TO_B32 = {
    RegLayout::ZERO,
    SatMode::UNKNOWN,
    MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

constexpr static CastTrait CAST_B32_TO_B16 = {
    RegLayout::ZERO,
    SatMode::NO_SAT,
    MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

template <AscendC::RoundMode roundMode, typename outType>
__aicore__ inline void CalcMxQuantElement(RegTensor<float>& in, RegTensor<int32_t>& maxEle, MaskReg mask)
{
    RegTensor<float> y1;
    MaskReg negValueMask;
    MaskReg zeroMask;
    MaskReg negZeroMask;
    MaskReg zeroNegMask;
    RegTensor<int32_t> negZero;
    Duplicate(negZero, NEG_ZERO);
    CompareScalar<int32_t, CMPMODE::EQ>(zeroNegMask, (RegTensor<int32_t>&)in, NEG_ZERO, mask);

    if constexpr (IsSameType<outType, fp4x2_e2m1_t>::value) {
        RegTensor<int32_t> exp1;
        RegTensor<int32_t> exp2;
        And(exp1, (RegTensor<int32_t>&)in, maxEle, mask);
        ShiftRights(exp1, exp1, SHR_NUM_FOR_FP32, mask);
        Adds(exp1, exp1, FP32_BIAS_NEG, mask);
        Maxs(exp1, exp1, 0, mask);
        Adds(exp1, exp1, NEG_ONE, mask);
        Muls(exp2, exp1, NEG_ONE, mask);
        Adds(exp2, exp2, FP32_BIAS, mask);
        ShiftLefts(exp2, exp2, SHR_NUM_FOR_FP32, mask);

        Mul(y1, in, (RegTensor<float>&)exp2, mask);
        Adds(exp1, exp1, FP32_BIAS, mask);
        ShiftLefts(exp1, exp1, SHR_NUM_FOR_FP32, mask);
        CompareScalar<float, CMPMODE::LT>(negValueMask, y1, 0, mask);
        Truncate<float, roundMode>(y1, y1, mask);
        Mul(in, y1, (RegTensor<float>&)exp1, mask);
    } else {
        Muls(y1, in, FOUR, mask);
        CompareScalar<float, CMPMODE::LT>(negValueMask, y1, 0, mask);
        Truncate<float, roundMode>(y1, y1, mask);
        Muls(in, y1, ONE_FOURTH, mask);
    }
    CompareScalar<float, CMPMODE::EQ>(zeroMask, in, 0, mask);
    MaskAnd(negZeroMask, zeroMask, negValueMask, mask);
    MaskOr(zeroMask, negZeroMask, zeroNegMask, mask);
    Copy((RegTensor<int32_t>&)in, negZero, zeroMask);
}

template <AscendC::RoundMode roundMode, typename outType>
__aicore__ inline void CalcMxQuantElementWithScale(
    RegTensor<float>& in, RegTensor<int32_t>& scaleReprocal, RegTensor<int32_t>& maxEle, RegTensor<uint8_t>& out,
    MaskReg mask)
{
    constexpr static CastTrait castTrait = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, roundMode};
    constexpr static CastTrait castTraitFp32ToBf16 = {
        RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, roundMode};
    constexpr static CastTrait castTraitFp32ToFp8 = {
        RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

    RegTensor<bfloat16_t> valueRegTensor;
    RegTensor<outType> y;
    RegTensor<uint16_t> yRegTensor;

    Mul(in, in, (RegTensor<float>&)scaleReprocal, mask);

    if constexpr (IsSameType<outType, fp8_e4m3fn_t>::value || IsSameType<outType, fp8_e5m2_t>::value) {
        Cast<outType, float, castTraitFp32ToFp8>(y, in, mask);
    } else {
        CalcMxQuantElement<roundMode, outType>(in, maxEle, mask);
        Cast<bfloat16_t, float, castTraitFp32ToBf16>(valueRegTensor, in, mask);
        Pack((RegTensor<uint16_t>&)valueRegTensor, (RegTensor<uint32_t>&)valueRegTensor);
        Cast<outType, bfloat16_t, castTrait>(y, valueRegTensor, mask);
    }

    Pack(yRegTensor, (RegTensor<uint32_t>&)y);
    Pack(out, yRegTensor);
}

template <AscendC::RoundMode roundMode, typename outType>
__aicore__ inline void ComputeMxQuantBlock(
    __local_mem__ float* xNormAddr, __local_mem__ uint8_t* yQuantAddr, __local_mem__ uint8_t* mxscaleAddr,
    uint32_t blockSize, uint32_t dataOffset)
{
    RegTensor<float> xRegTensor;
    RegTensor<int32_t> expRegTensor;
    RegTensor<int32_t> expMaxRegTensor;
    RegTensor<int32_t> maxEleRegTensor;
    RegTensor<int32_t> fp4MaxExpRegTensor;
    RegTensor<int32_t> fp8NanRegTensor;
    RegTensor<int32_t> mxScaleRegTensor;
    RegTensor<uint8_t> mxScale;
    RegTensor<int32_t> scaleReprocal;
    RegTensor<int32_t> specialExpRegTensor;
    RegTensor<int32_t> biasRegTensor;
    RegTensor<int32_t> zeroRegTensor;
    RegTensor<int32_t> nanRegTensor;
    RegTensor<uint8_t> out;
    UnalignReg u1;
    MaskReg infMask;
    MaskReg zeroMask;
    MaskReg invalidDataMask;
    MaskReg specialDataMask;

    Duplicate(maxEleRegTensor, static_cast<int32_t>(MAX_EXP_FOR_FP32));
    Duplicate(fp4MaxExpRegTensor, static_cast<int32_t>(FP4_E2M1_FP32_MAX_EXP));
    Duplicate(fp8NanRegTensor, static_cast<int32_t>(MAX_EXP_FOR_FP8_IN_FP32));
    Duplicate(biasRegTensor, static_cast<int32_t>(FP32_EXP_BIAS));
    Duplicate(zeroRegTensor, 0);
    Duplicate(nanRegTensor, static_cast<int32_t>(NAN_CUSTOMIZATION_FP32));
    Duplicate(specialExpRegTensor, static_cast<int32_t>(SPECIAL_EXP_THRESHOLD_FP32));

    uint16_t regLoop = static_cast<uint16_t>(blockSize / VF_LEN_FP32);
    uint16_t tailVfLen = static_cast<uint16_t>(blockSize % VF_LEN_FP32);

    for (uint16_t i = 0; i < regLoop; i++) {
        uint32_t pnum = VF_LEN_FP32;
        MaskReg p0 = UpdateMask<int32_t>(pnum);

        DataCopy(xRegTensor, xNormAddr + dataOffset + i * VF_LEN_FP32);
        And(expMaxRegTensor, (RegTensor<int32_t>&)xRegTensor, maxEleRegTensor, p0);

        And(expRegTensor, (RegTensor<int32_t>&)xRegTensor, maxEleRegTensor, p0);
        Max(expMaxRegTensor, expMaxRegTensor, expRegTensor, p0);

        Compare<int32_t, CMPMODE::NE>(infMask, expMaxRegTensor, maxEleRegTensor, p0);
        Compare<int32_t, CMPMODE::NE>(zeroMask, expMaxRegTensor, zeroRegTensor, p0);

        if constexpr (IsSameType<outType, fp4x2_e2m1_t>::value) {
            Compare<int32_t, CMPMODE::LE>(invalidDataMask, expMaxRegTensor, fp4MaxExpRegTensor, p0);
            Select<int32_t>(expMaxRegTensor, fp4MaxExpRegTensor, expMaxRegTensor, invalidDataMask);
            Sub(expMaxRegTensor, expMaxRegTensor, fp4MaxExpRegTensor, p0);
        }

        ShiftRights(mxScaleRegTensor, expMaxRegTensor, SHR_NUM_FOR_FP32, p0);
        Select<int32_t>(mxScaleRegTensor, mxScaleRegTensor, fp8NanRegTensor, infMask);
        Select<int32_t>(mxScaleRegTensor, mxScaleRegTensor, zeroRegTensor, zeroMask);

        Pack(mxScale, (RegTensor<uint16_t>&)mxScaleRegTensor);

        if (i == 0) {
            DataCopyUnAlign(mxscaleAddr, mxScale, u1, VF_LEN_FP32);
            DataCopyUnAlignPost(mxscaleAddr, u1, 0);
        }

        Compare<int32_t, CMPMODE::EQ>(specialDataMask, expMaxRegTensor, biasRegTensor, p0);
        Sub(scaleReprocal, biasRegTensor, expMaxRegTensor, p0);
        Select<int32_t>(scaleReprocal, scaleReprocal, nanRegTensor, infMask);
        Select<int32_t>(scaleReprocal, scaleReprocal, zeroRegTensor, zeroMask);
        Select<int32_t>(scaleReprocal, specialExpRegTensor, scaleReprocal, specialDataMask);

        DataCopy(xRegTensor, xNormAddr + dataOffset + i * VF_LEN_FP32);
        CalcMxQuantElementWithScale<roundMode, outType>(xRegTensor, scaleReprocal, maxEleRegTensor, out, p0);
        auto addr = yQuantAddr + (dataOffset + i * VF_LEN_FP32) / 2;
        DataCopyUnAlign(addr, out, u1, VF_LEN_FP32 / 2);
        DataCopyUnAlignPost(addr, u1, 0);
    }

    if (tailVfLen != 0) {
        uint32_t tailPnum = tailVfLen;
        MaskReg p1 = UpdateMask<int32_t>(tailPnum);

        DataCopy(xRegTensor, xNormAddr + dataOffset + regLoop * VF_LEN_FP32);
        And(expMaxRegTensor, (RegTensor<int32_t>&)xRegTensor, maxEleRegTensor, p1);

        And(expRegTensor, (RegTensor<int32_t>&)xRegTensor, maxEleRegTensor, p1);
        Max(expMaxRegTensor, expMaxRegTensor, expRegTensor, p1);

        Compare<int32_t, CMPMODE::NE>(infMask, expMaxRegTensor, maxEleRegTensor, p1);
        Compare<int32_t, CMPMODE::NE>(zeroMask, expMaxRegTensor, zeroRegTensor, p1);

        if constexpr (IsSameType<outType, fp4x2_e2m1_t>::value) {
            Compare<int32_t, CMPMODE::LE>(invalidDataMask, expMaxRegTensor, fp4MaxExpRegTensor, p1);
            Select<int32_t>(expMaxRegTensor, fp4MaxExpRegTensor, expMaxRegTensor, invalidDataMask);
            Sub(expMaxRegTensor, expMaxRegTensor, fp4MaxExpRegTensor, p1);
        }

        ShiftRights(mxScaleRegTensor, expMaxRegTensor, SHR_NUM_FOR_FP32, p1);
        Select<int32_t>(mxScaleRegTensor, mxScaleRegTensor, fp8NanRegTensor, infMask);
        Select<int32_t>(mxScaleRegTensor, mxScaleRegTensor, zeroRegTensor, zeroMask);

        Pack(mxScale, (RegTensor<uint16_t>&)mxScaleRegTensor);

        if (regLoop == 0) {
            DataCopyUnAlign(mxscaleAddr, mxScale, u1, tailVfLen);
            DataCopyUnAlignPost(mxscaleAddr, u1, 0);
        }

        Compare<int32_t, CMPMODE::EQ>(specialDataMask, expMaxRegTensor, biasRegTensor, p1);
        Sub(scaleReprocal, biasRegTensor, expMaxRegTensor, p1);
        Select<int32_t>(scaleReprocal, specialExpRegTensor, scaleReprocal, specialDataMask);
        Select<int32_t>(scaleReprocal, scaleReprocal, nanRegTensor, infMask);
        Select<int32_t>(scaleReprocal, scaleReprocal, zeroRegTensor, zeroMask);

        DataCopy(xRegTensor, xNormAddr + dataOffset + regLoop * VF_LEN_FP32);
        CalcMxQuantElementWithScale<roundMode, outType>(xRegTensor, scaleReprocal, maxEleRegTensor, out, p1);
        auto addr = yQuantAddr + (dataOffset + regLoop * VF_LEN_FP32) / 2;
        DataCopyUnAlign(addr, out, u1, tailVfLen / 2);
        DataCopyUnAlignPost(addr, u1, 0);
    }
}

template <AscendC::RoundMode roundMode, typename outType>
__aicore__ inline void ComputeMxQuantVectorized(
    __local_mem__ float* xNormAddr, __local_mem__ uint8_t* yQuantAddr, __local_mem__ uint8_t* mxscaleAddr,
    uint32_t numN)
{
    uint32_t numBlocks = (numN + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (uint32_t block = 0; block < numBlocks; ++block) {
        uint32_t blockStart = block * BLOCK_SIZE;
        uint32_t blockEnd = (blockStart + BLOCK_SIZE) > numN ? numN : (blockStart + BLOCK_SIZE);
        uint32_t curBlockSize = blockEnd - blockStart;

        ComputeMxQuantBlock<roundMode, outType>(xNormAddr, yQuantAddr, mxscaleAddr + block, curBlockSize, blockStart);
    }
}

} // namespace RmsNormDynamicMxQuantNs

#endif // RMS_NORM_DYNAMIC_MX_QUANT_COMMON_H
