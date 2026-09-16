/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * Licensed under the CANN Open Software License Agreement Version 2.0.
 */
#ifndef OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_AXIS2_H
#define OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_AXIS2_H

#include "../../swiglu_group_quant/arch35/swiglu_group_quant_base.h"

namespace SwigluGroupQuantWithDualAxisKernel {
using namespace AscendC;
using namespace AscendC::Reg;
constexpr CastTrait kRoute2F32ToFp8 = {
    RegLayout::ZERO, SatMode::SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

template <typename T0, typename TW, bool hasWeight>
__simd_callee__ inline void LoadWeightedActivation(RegTensor<float>& value, RegTensor<float>& weight,
                                                    RegTensor<TW>& weightPacked, __ubuf__ T0* activationAddr,
                                                    __ubuf__ TW* weightAddr, MaskReg& all, uint32_t valueOffset,
                                                    uint16_t row)
{
    SwigluGroupQuant::LoadInputData<T0>(value, activationAddr, all, valueOffset);
    if constexpr (hasWeight) {
        if constexpr (IsSameType<TW, float>::value) {
            LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, weightAddr + row);
        } else {
            LoadAlign<TW, LoadDist::DIST_BRC_B16>(weightPacked, weightAddr + row);
            Cast<float, TW, SwigluGroupQuant::traitB16ToB32Layout0>(weight, weightPacked, all);
        }
        Mul(value, value, weight, all);
        SwigluGroupQuantWithAttrs::RoundToInput<T0>(value, all);
    }
}

template <typename T0, typename T1, typename TW, bool hasWeight>
__simd_callee__ inline void QuantizeRoute1SegmentAndUpdateMax(RegTensor<float>& value, RegTensor<float>& invScale,
                                                              RegTensor<float>& absValue, RegTensor<float>& maxValue,
                                                              RegTensor<float>& weight, RegTensor<TW>& weightPacked,
                                                              __ubuf__ T0* activationAddr,
                                                              __ubuf__ float* invScaleAddr, __ubuf__ TW* weightAddr,
                                                              __ubuf__ T1* yAddr, MaskReg& all,
                                                              uint32_t activationOffset, uint32_t invScaleOffset,
                                                              uint32_t yOffset, uint16_t row)
{
    LoadWeightedActivation<T0, TW, hasWeight>(value, weight, weightPacked, activationAddr, weightAddr, all,
                                              activationOffset, row);
    Abs(absValue, value, all);
    Max(maxValue, maxValue, absValue, all);
    LoadAlign<float, LoadDist::DIST_E2B_B32>(invScale, invScaleAddr + invScaleOffset);
    Mul(value, value, invScale, all);
    SwigluGroupQuant::StoreOutputData<T1>(yAddr, value, all, yOffset);
}

template <typename T0, typename T1, typename TW, bool hasWeight, uint16_t segmentCount>
__simd_vf__ inline void QuantizeRoute1AndCollectAxis2MaxVf(
    __ubuf__ T1* yAddr, __ubuf__ T0* activationAddr, __ubuf__ float* invScaleAddr,
    __ubuf__ float* axis2MaxAddr, __ubuf__ TW* weightAddr, uint16_t rows, uint32_t activationStride,
    uint32_t yStride, uint32_t invScaleStride, uint16_t firstRoute2Rows)
{
    RegTensor<float> value;
    RegTensor<float> invScale;
    RegTensor<float> absValue;
    RegTensor<float> firstHalfMax;
    RegTensor<float> secondHalfMax;
    RegTensor<float> weight;
    RegTensor<TW> weightPacked;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();

    // segmentCount is selected outside the VF. Keep every segment's Max chain in
    // row order so the result is bit-identical for both 128- and 256-column tiles.
    for (uint16_t segment = 0; segment < segmentCount; ++segment) {
        Duplicate(firstHalfMax, 0.0f, all);
        Duplicate(secondHalfMax, 0.0f, all);
        const uint32_t valueOffset = segment * SwigluGroupQuant::VL_FP32;
        const uint32_t scaleOffset = segment * 8;
        for (uint16_t row = 0; row < firstRoute2Rows; ++row) {
            QuantizeRoute1SegmentAndUpdateMax<T0, T1, TW, hasWeight>(
                value, invScale, absValue, firstHalfMax, weight, weightPacked, activationAddr, invScaleAddr,
                weightAddr, yAddr, all, row * activationStride + valueOffset,
                row * invScaleStride + scaleOffset, row * yStride + valueOffset, row);
        }
        for (uint16_t row = firstRoute2Rows; row < rows; ++row) {
            QuantizeRoute1SegmentAndUpdateMax<T0, T1, TW, hasWeight>(
                value, invScale, absValue, secondHalfMax, weight, weightPacked, activationAddr, invScaleAddr,
                weightAddr, yAddr, all, row * activationStride + valueOffset,
                row * invScaleStride + scaleOffset, row * yStride + valueOffset, row);
        }
        SwigluGroupQuant::StoreOutputData<float>(axis2MaxAddr, firstHalfMax, all, valueOffset);
        SwigluGroupQuant::StoreOutputData<float>(axis2MaxAddr, secondHalfMax, all,
                                                 activationStride + valueOffset);
    }
}

template <typename T0, typename T1, typename TW, bool hasWeight>
__aicore__ inline void QuantizeRoute1AndCollectAxis2Max(
    const LocalTensor<T1>& y, const LocalTensor<T0>& activation, const LocalTensor<float>& invScale,
    const LocalTensor<float>& axis2Max, const LocalTensor<TW>& weight, uint16_t rows, uint32_t cols,
    uint16_t firstRoute2Rows)
{
    const uint32_t activationStride = SwigluGroupQuant::RoundUp<T0>(cols);
    const uint32_t yStride = SwigluGroupQuant::RoundUp<T1>(cols);
    const uint32_t invScaleStride = SwigluGroupQuant::RoundUp<float>(SwigluGroupQuant::CeilDiv(cols, 8));
    if (cols == 256) {
        AscendC::VF_CALL<QuantizeRoute1AndCollectAxis2MaxVf<T0, T1, TW, hasWeight, 4>>(
            (__ubuf__ T1*)y.GetPhyAddr(), (__ubuf__ T0*)activation.GetPhyAddr(),
            (__ubuf__ float*)invScale.GetPhyAddr(), (__ubuf__ float*)axis2Max.GetPhyAddr(),
            hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, rows, activationStride, yStride,
            invScaleStride, firstRoute2Rows);
    } else {
        AscendC::VF_CALL<QuantizeRoute1AndCollectAxis2MaxVf<T0, T1, TW, hasWeight, 2>>(
            (__ubuf__ T1*)y.GetPhyAddr(), (__ubuf__ T0*)activation.GetPhyAddr(),
            (__ubuf__ float*)invScale.GetPhyAddr(), (__ubuf__ float*)axis2Max.GetPhyAddr(),
            hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, rows, activationStride, yStride,
            invScaleStride, firstRoute2Rows);
    }
}

template <typename T0, typename T1, typename TW, bool hasWeight, bool shortRows>
__simd_vf__ inline void PrepareScale2FromMaxAndQuantizeVf(
    __ubuf__ T0* activationAddr, __ubuf__ T1* yAddr, __ubuf__ uint8_t* scaleAddr,
    __ubuf__ float* axis2MaxAddr, __ubuf__ TW* weightAddr, uint16_t rows, uint32_t cols,
    uint32_t activationStride, uint32_t yStride)
{
    RegTensor<float> value;
    RegTensor<float> weight;
    RegTensor<TW> weightPacked;
    RegTensor<float> max0;
    RegTensor<float> max1;
    RegTensor<float> scaled;
    RegTensor<uint32_t> exponent;
    RegTensor<uint32_t> mantissa;
    RegTensor<uint32_t> roundedExponent;
    RegTensor<uint32_t> plusOne;
    RegTensor<uint32_t> zero;
    RegTensor<uint32_t> mantissaMask;
    RegTensor<uint32_t> exponentMask;
    RegTensor<uint32_t> invMax;
    RegTensor<uint32_t> reciprocalBits;
    RegTensor<uint32_t> reciprocal0;
    RegTensor<uint32_t> reciprocal1;
    RegTensor<uint32_t> bias254;
    RegTensor<uint32_t> nanCode;
    RegTensor<uint16_t> scale16;
    RegTensor<uint8_t> scale0;
    RegTensor<uint8_t> scale1;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg allU8 = CreateMask<uint8_t, MaskPattern::ALL>();
    MaskReg nonZeroMantissa;
    MaskReg normalExponent;
    MaskReg subnormalRound;
    MaskReg roundUp;
    MaskReg zeroMax;
    MaskReg nonFinite;
    Duplicate(zero, static_cast<uint32_t>(0), all);
    Duplicate(mantissaMask, SwigluGroupQuantWithAttrs::kFp32MantissaMask, all);
    Duplicate(exponentMask, SwigluGroupQuantWithAttrs::kFp32ExponentMask, all);
    constexpr uint32_t invMaxValue = IsSameType<T1, fp8_e5m2_t>::value ? SwigluGroupQuant::INV_FP8_E5M2_MAX_VALUE :
                                                                         SwigluGroupQuant::INV_FP8_E4M3_MAX_VALUE;
    Duplicate(invMax, invMaxValue, all);
    Duplicate(bias254, static_cast<uint32_t>(254), all);

    const uint32_t loops = SwigluGroupQuant::CeilDiv(cols, SwigluGroupQuant::VL_FP32);
    for (uint32_t loop = 0; loop < loops; ++loop) {
        SwigluGroupQuant::LoadInputData<float>(max0, axis2MaxAddr, all, loop * SwigluGroupQuant::VL_FP32);

        Mul(scaled, max0, (RegTensor<float>&)invMax, all);
        ShiftRights(exponent, (RegTensor<uint32_t>&)scaled, static_cast<int16_t>(23), all);
        And(mantissa, (RegTensor<uint32_t>&)scaled, mantissaMask, all);
        Compares<uint32_t, CMPMODE::GT>(normalExponent, exponent, static_cast<uint32_t>(0), all);
        Compares<uint32_t, CMPMODE::LT>(normalExponent, exponent, SwigluGroupQuantWithAttrs::kExponent254,
                                        normalExponent);
        Compares<uint32_t, CMPMODE::GT>(nonZeroMantissa, mantissa, static_cast<uint32_t>(0), normalExponent);
        Compares<uint32_t, CMPMODE::EQ>(subnormalRound, exponent, static_cast<uint32_t>(0), all);
        Compares<uint32_t, CMPMODE::GT>(subnormalRound, mantissa, SwigluGroupQuantWithAttrs::kHalfMantissa,
                                        subnormalRound);
        Or(roundUp, nonZeroMantissa, subnormalRound, all);
        Adds(plusOne, exponent, 1, all);
        Select(roundedExponent, plusOne, exponent, roundUp);
        Compare<uint32_t, CMPMODE::EQ>(zeroMax, (RegTensor<uint32_t>&)max0, zero, all);
        Compare<uint32_t, CMPMODE::GE>(nonFinite, (RegTensor<uint32_t>&)max0, exponentMask, all);
        Select(roundedExponent, zero, roundedExponent, zeroMax);
        Duplicate(nanCode, SwigluGroupQuantWithAttrs::kExponent255, all);
        Select(roundedExponent, nanCode, roundedExponent, nonFinite);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(scale16, roundedExponent);
        Pack<uint8_t, uint16_t, HighLowPart::LOWEST>(scale0, scale16);
        if constexpr (shortRows) {
            // A short row-pair has no second 32-row half. Rebuild the reciprocal after loading and rounding the
            // weighted activation so it is not live across the weight Cast's register peak.
            Duplicate(scale1, static_cast<uint8_t>(0), allU8);
            StoreAlign<uint8_t, StoreDist::DIST_INTLV_B8>(scaleAddr + 2 * loop * SwigluGroupQuant::VL_FP32, scale0,
                                                          scale1, allU8);
            for (uint16_t row = 0; row < rows; ++row) {
                LoadWeightedActivation<T0, TW, hasWeight>(
                    value, weight, weightPacked, activationAddr, weightAddr, all,
                    row * activationStride + loop * SwigluGroupQuant::VL_FP32, row);
                Sub(reciprocalBits, bias254, roundedExponent, all);
                ShiftLefts(reciprocalBits, reciprocalBits, static_cast<int16_t>(23), all);
                Select(reciprocalBits, zero, reciprocalBits, zeroMax);
                Mul(value, value, (RegTensor<float>&)reciprocalBits, all);
                SwigluGroupQuant::StoreOutputData<T1>(
                    yAddr, value, all, row * yStride + loop * SwigluGroupQuant::VL_FP32);
            }
            continue;
        }

        Sub(reciprocalBits, bias254, roundedExponent, all);
        ShiftLefts(reciprocalBits, reciprocalBits, static_cast<int16_t>(23), all);
        Select(reciprocalBits, zero, reciprocalBits, zeroMax);
        Or(reciprocal0, reciprocalBits, zero, all);

        SwigluGroupQuant::LoadInputData<float>(max1, axis2MaxAddr, all,
                                               activationStride + loop * SwigluGroupQuant::VL_FP32);
        Mul(scaled, max1, (RegTensor<float>&)invMax, all);
        ShiftRights(exponent, (RegTensor<uint32_t>&)scaled, static_cast<int16_t>(23), all);
        And(mantissa, (RegTensor<uint32_t>&)scaled, mantissaMask, all);
        Compares<uint32_t, CMPMODE::GT>(normalExponent, exponent, static_cast<uint32_t>(0), all);
        Compares<uint32_t, CMPMODE::LT>(normalExponent, exponent, SwigluGroupQuantWithAttrs::kExponent254,
                                        normalExponent);
        Compares<uint32_t, CMPMODE::GT>(nonZeroMantissa, mantissa, static_cast<uint32_t>(0), normalExponent);
        Compares<uint32_t, CMPMODE::EQ>(subnormalRound, exponent, static_cast<uint32_t>(0), all);
        Compares<uint32_t, CMPMODE::GT>(subnormalRound, mantissa, SwigluGroupQuantWithAttrs::kHalfMantissa,
                                        subnormalRound);
        Or(roundUp, nonZeroMantissa, subnormalRound, all);
        Adds(plusOne, exponent, 1, all);
        Select(roundedExponent, plusOne, exponent, roundUp);
        Compare<uint32_t, CMPMODE::EQ>(zeroMax, (RegTensor<uint32_t>&)max1, zero, all);
        Compare<uint32_t, CMPMODE::GE>(nonFinite, (RegTensor<uint32_t>&)max1, exponentMask, all);
        Select(roundedExponent, zero, roundedExponent, zeroMax);
        Select(roundedExponent, nanCode, roundedExponent, nonFinite);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(scale16, roundedExponent);
        Pack<uint8_t, uint16_t, HighLowPart::LOWEST>(scale1, scale16);
        Sub(reciprocalBits, bias254, roundedExponent, all);
        ShiftLefts(reciprocalBits, reciprocalBits, static_cast<int16_t>(23), all);
        Select(reciprocalBits, zero, reciprocalBits, zeroMax);
        Or(reciprocal1, reciprocalBits, zero, all);
        StoreAlign<uint8_t, StoreDist::DIST_INTLV_B8>(scaleAddr + 2 * loop * SwigluGroupQuant::VL_FP32, scale0, scale1,
                                                      allU8);
        for (uint16_t row = 0; row < 32; ++row) {
            LoadWeightedActivation<T0, TW, hasWeight>(
                value, weight, weightPacked, activationAddr, weightAddr, all,
                row * activationStride + loop * SwigluGroupQuant::VL_FP32, row);
            Mul(value, value, (RegTensor<float>&)reciprocal0, all);
            SwigluGroupQuant::StoreOutputData<T1>(yAddr, value, all, row * yStride + loop * SwigluGroupQuant::VL_FP32);
        }
        for (uint16_t row = 32; row < rows; ++row) {
            LoadWeightedActivation<T0, TW, hasWeight>(
                value, weight, weightPacked, activationAddr, weightAddr, all,
                row * activationStride + loop * SwigluGroupQuant::VL_FP32, row);
            Mul(value, value, (RegTensor<float>&)reciprocal1, all);
            SwigluGroupQuant::StoreOutputData<T1>(yAddr, value, all, row * yStride + loop * SwigluGroupQuant::VL_FP32);
        }
    }
}

template <typename T0, typename T1, typename TW, bool hasWeight>
__simd_vf__ inline void PrepareScale2ShortRowsAndQuantizeVf(
    __ubuf__ T0* activationAddr, __ubuf__ T1* yAddr, __ubuf__ uint8_t* scaleAddr,
    __ubuf__ float* axis2MaxAddr, __ubuf__ TW* weightAddr, uint16_t rows, uint32_t cols,
    uint32_t activationStride, uint32_t yStride)
{
    RegTensor<float> value;
    RegTensor<float> weight;
    RegTensor<TW> weightPacked;
    RegTensor<float> max0;
    RegTensor<float> scaled;
    RegTensor<uint32_t> exponent;
    RegTensor<uint32_t> mantissa;
    RegTensor<uint32_t> roundedExponent;
    RegTensor<uint32_t> plusOne;
    RegTensor<uint32_t> zero;
    RegTensor<uint32_t> mantissaMask;
    RegTensor<uint32_t> exponentMask;
    RegTensor<uint32_t> invMax;
    RegTensor<uint32_t> reciprocal;
    RegTensor<uint32_t> bias254;
    RegTensor<uint32_t> nanCode;
    RegTensor<uint16_t> scale16;
    RegTensor<uint8_t> scale0;
    RegTensor<uint8_t> scale1;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg allU8 = CreateMask<uint8_t, MaskPattern::ALL>();
    MaskReg nonZeroMantissa;
    MaskReg normalExponent;
    MaskReg subnormalRound;
    MaskReg roundUp;
    MaskReg zeroMax;
    MaskReg nonFinite;
    Duplicate(zero, static_cast<uint32_t>(0), all);
    Duplicate(mantissaMask, SwigluGroupQuantWithAttrs::kFp32MantissaMask, all);
    Duplicate(exponentMask, SwigluGroupQuantWithAttrs::kFp32ExponentMask, all);
    constexpr uint32_t invMaxValue = IsSameType<T1, fp8_e5m2_t>::value ? SwigluGroupQuant::INV_FP8_E5M2_MAX_VALUE :
                                                                         SwigluGroupQuant::INV_FP8_E4M3_MAX_VALUE;
    Duplicate(invMax, invMaxValue, all);
    Duplicate(bias254, static_cast<uint32_t>(254), all);
    Duplicate(nanCode, SwigluGroupQuantWithAttrs::kExponent255, all);
    Duplicate(scale1, static_cast<uint8_t>(0), allU8);

    const uint32_t loops = SwigluGroupQuant::CeilDiv(cols, SwigluGroupQuant::VL_FP32);
    for (uint32_t loop = 0; loop < loops; ++loop) {
        SwigluGroupQuant::LoadInputData<float>(max0, axis2MaxAddr, all, loop * SwigluGroupQuant::VL_FP32);
        Mul(scaled, max0, (RegTensor<float>&)invMax, all);
        ShiftRights(exponent, (RegTensor<uint32_t>&)scaled, static_cast<int16_t>(23), all);
        And(mantissa, (RegTensor<uint32_t>&)scaled, mantissaMask, all);
        Compares<uint32_t, CMPMODE::GT>(normalExponent, exponent, static_cast<uint32_t>(0), all);
        Compares<uint32_t, CMPMODE::LT>(normalExponent, exponent, SwigluGroupQuantWithAttrs::kExponent254,
                                        normalExponent);
        Compares<uint32_t, CMPMODE::GT>(nonZeroMantissa, mantissa, static_cast<uint32_t>(0), normalExponent);
        Compares<uint32_t, CMPMODE::EQ>(subnormalRound, exponent, static_cast<uint32_t>(0), all);
        Compares<uint32_t, CMPMODE::GT>(subnormalRound, mantissa, SwigluGroupQuantWithAttrs::kHalfMantissa,
                                        subnormalRound);
        Or(roundUp, nonZeroMantissa, subnormalRound, all);
        Adds(plusOne, exponent, 1, all);
        Select(roundedExponent, plusOne, exponent, roundUp);
        Compare<uint32_t, CMPMODE::EQ>(zeroMax, (RegTensor<uint32_t>&)max0, zero, all);
        Compare<uint32_t, CMPMODE::GE>(nonFinite, (RegTensor<uint32_t>&)max0, exponentMask, all);
        Select(roundedExponent, zero, roundedExponent, zeroMax);
        Select(roundedExponent, nanCode, roundedExponent, nonFinite);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(scale16, roundedExponent);
        Pack<uint8_t, uint16_t, HighLowPart::LOWEST>(scale0, scale16);
        StoreAlign<uint8_t, StoreDist::DIST_INTLV_B8>(scaleAddr + 2 * loop * SwigluGroupQuant::VL_FP32, scale0,
                                                      scale1, allU8);
        Sub(reciprocal, bias254, roundedExponent, all);
        ShiftLefts(reciprocal, reciprocal, static_cast<int16_t>(23), all);
        Select(reciprocal, zero, reciprocal, zeroMax);
        // The weighted activation path has a high register peak (especially for FP16 F plus FP32 weight). Do not
        // keep the reciprocal live across LoadWeightedActivation: use the now-consumed max slot as scratch.
        SwigluGroupQuant::StoreOutputData<float>(
            axis2MaxAddr, (RegTensor<float>&)reciprocal, all, loop * SwigluGroupQuant::VL_FP32);
    }
    for (uint32_t loop = 0; loop < loops; ++loop) {
        for (uint16_t row = 0; row < rows; ++row) {
            LoadWeightedActivation<T0, TW, hasWeight>(
                value, weight, weightPacked, activationAddr, weightAddr, all,
                row * activationStride + loop * SwigluGroupQuant::VL_FP32, row);
            SwigluGroupQuant::LoadInputData<float>(
                (RegTensor<float>&)reciprocal, axis2MaxAddr, all, loop * SwigluGroupQuant::VL_FP32);
            Mul(value, value, (RegTensor<float>&)reciprocal, all);
            SwigluGroupQuant::StoreOutputData<T1>(
                yAddr, value, all, row * yStride + loop * SwigluGroupQuant::VL_FP32);
        }
    }
}

template <typename T1>
__simd_callee__ inline void EncodeScale2AndReciprocal(
    RegTensor<uint8_t>& encodedScale, RegTensor<uint32_t>& reciprocalBits, RegTensor<float>& maxValue,
    RegTensor<uint32_t>& invMax, RegTensor<uint32_t>& zero, RegTensor<uint32_t>& mantissaMask,
    RegTensor<uint32_t>& exponentMask, RegTensor<uint32_t>& e8m0Nan, RegTensor<uint32_t>& fp32Bias,
    RegTensor<uint32_t>& fp32Nan, RegTensor<uint32_t>& fp32Subnormal, MaskReg& all)
{
    RegTensor<float> scaled;
    RegTensor<uint32_t> exponent;
    RegTensor<uint32_t> mantissa;
    RegTensor<uint32_t> roundedExponent;
    RegTensor<uint32_t> plusOne;
    RegTensor<uint16_t> scale16;
    MaskReg nonZeroMantissa;
    MaskReg normalExponent;
    MaskReg subnormalRound;
    MaskReg roundUp;
    MaskReg zeroMax;
    MaskReg nonFinite;
    MaskReg reciprocalSubnormal;

    Mul(scaled, maxValue, (RegTensor<float>&)invMax, all);
    ShiftRights(exponent, (RegTensor<uint32_t>&)scaled, static_cast<int16_t>(23), all);
    And(mantissa, (RegTensor<uint32_t>&)scaled, mantissaMask, all);
    Compares<uint32_t, CMPMODE::GT>(normalExponent, exponent, static_cast<uint32_t>(0), all);
    Compares<uint32_t, CMPMODE::LT>(normalExponent, exponent, SwigluGroupQuantWithAttrs::kExponent254,
                                    normalExponent);
    Compares<uint32_t, CMPMODE::GT>(nonZeroMantissa, mantissa, static_cast<uint32_t>(0), normalExponent);
    Compares<uint32_t, CMPMODE::EQ>(subnormalRound, exponent, static_cast<uint32_t>(0), all);
    Compares<uint32_t, CMPMODE::GT>(subnormalRound, mantissa, SwigluGroupQuantWithAttrs::kHalfMantissa,
                                    subnormalRound);
    Or(roundUp, nonZeroMantissa, subnormalRound, all);
    Adds(plusOne, exponent, 1, all);
    Select(roundedExponent, plusOne, exponent, roundUp);
    Compare<uint32_t, CMPMODE::EQ>(zeroMax, (RegTensor<uint32_t>&)maxValue, zero, all);
    Compare<uint32_t, CMPMODE::GE>(nonFinite, (RegTensor<uint32_t>&)maxValue, exponentMask, all);
    Select(roundedExponent, zero, roundedExponent, zeroMax);
    Select(roundedExponent, e8m0Nan, roundedExponent, nonFinite);
    Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(scale16, roundedExponent);
    Pack<uint8_t, uint16_t, HighLowPart::LOWEST>(encodedScale, scale16);

    // The reciprocal is always an exact power of two. Materialize it as FP32 in the consumed max buffer so the
    // quantization VF can reload it after the input/weight casts without keeping it live across their register peak.
    Compares<uint32_t, CMPMODE::EQ>(reciprocalSubnormal, roundedExponent,
                                    SwigluGroupQuantWithAttrs::kExponent254, all);
    Sub(reciprocalBits, fp32Bias, roundedExponent, all);
    ShiftLefts(reciprocalBits, reciprocalBits, static_cast<int16_t>(23), all);
    Select(reciprocalBits, fp32Nan, reciprocalBits, nonFinite);
    Select(reciprocalBits, fp32Subnormal, reciprocalBits, reciprocalSubnormal);
    Select(reciprocalBits, zero, reciprocalBits, zeroMax);
}

template <typename T1>
__simd_vf__ inline void PrepareScale2ReciprocalVf(__ubuf__ uint8_t* scaleAddr, __ubuf__ float* axis2MaxAddr,
                                                   uint32_t cols, uint32_t maxStride)
{
    RegTensor<float> maxValue;
    RegTensor<uint32_t> invMax;
    RegTensor<uint32_t> zero;
    RegTensor<uint32_t> mantissaMask;
    RegTensor<uint32_t> exponentMask;
    RegTensor<uint32_t> e8m0Nan;
    RegTensor<uint32_t> fp32Bias;
    RegTensor<uint32_t> fp32Nan;
    RegTensor<uint32_t> fp32Subnormal;
    RegTensor<uint32_t> reciprocalBits;
    RegTensor<uint32_t> reciprocalB16Bits;
    RegTensor<uint16_t> reciprocalB16;
    RegTensor<uint8_t> scale0;
    RegTensor<uint8_t> scale1;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg allU8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t reciprocalMaskLength = SwigluGroupQuant::VL_FP32;
    MaskReg reciprocalMask = UpdateMask<uint16_t>(reciprocalMaskLength);
    Duplicate(zero, static_cast<uint32_t>(0), all);
    Duplicate(mantissaMask, SwigluGroupQuantWithAttrs::kFp32MantissaMask, all);
    Duplicate(exponentMask, SwigluGroupQuantWithAttrs::kFp32ExponentMask, all);
    Duplicate(e8m0Nan, SwigluGroupQuantWithAttrs::kExponent255, all);
    constexpr uint32_t invMaxValue = IsSameType<T1, fp8_e5m2_t>::value ? SwigluGroupQuant::INV_FP8_E5M2_MAX_VALUE :
                                                                         SwigluGroupQuant::INV_FP8_E4M3_MAX_VALUE;
    Duplicate(invMax, invMaxValue, all);
    Duplicate(fp32Bias, static_cast<uint32_t>(254U), all);
    Duplicate(fp32Nan, static_cast<uint32_t>(0x7FC00000U), all);
    Duplicate(fp32Subnormal, static_cast<uint32_t>(0x00400000U), all);

    const uint32_t loops = SwigluGroupQuant::CeilDiv(cols, SwigluGroupQuant::VL_FP32);
    for (uint32_t loop = 0; loop < loops; ++loop) {
        const uint32_t valueOffset = loop * SwigluGroupQuant::VL_FP32;
        SwigluGroupQuant::LoadInputData<float>(maxValue, axis2MaxAddr, all, valueOffset);
        EncodeScale2AndReciprocal<T1>(scale0, reciprocalBits, maxValue, invMax, zero, mantissaMask, exponentMask,
                                      e8m0Nan, fp32Bias, fp32Nan, fp32Subnormal, all);
        ShiftRights(reciprocalB16Bits, reciprocalBits, static_cast<int16_t>(16), all);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(reciprocalB16, reciprocalB16Bits);
        DataCopy<uint16_t, StoreDist::DIST_NORM>(
            reinterpret_cast<__ubuf__ uint16_t*>(axis2MaxAddr) + valueOffset, reciprocalB16, reciprocalMask);

        SwigluGroupQuant::LoadInputData<float>(maxValue, axis2MaxAddr, all, maxStride + valueOffset);
        EncodeScale2AndReciprocal<T1>(scale1, reciprocalBits, maxValue, invMax, zero, mantissaMask, exponentMask,
                                      e8m0Nan, fp32Bias, fp32Nan, fp32Subnormal, all);
        ShiftRights(reciprocalB16Bits, reciprocalBits, static_cast<int16_t>(16), all);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(reciprocalB16, reciprocalB16Bits);
        DataCopy<uint16_t, StoreDist::DIST_NORM>(
            reinterpret_cast<__ubuf__ uint16_t*>(axis2MaxAddr) + 2 * maxStride + valueOffset, reciprocalB16,
            reciprocalMask);
        StoreAlign<uint8_t, StoreDist::DIST_INTLV_B8>(scaleAddr + 2 * valueOffset, scale0, scale1, allU8);
    }
}

template <typename T0, typename T1>
__simd_vf__ inline void QuantizeRoute2FromReciprocalVf(
    __ubuf__ T0* activationAddr, __ubuf__ T1* yAddr, __ubuf__ bfloat16_t* reciprocalAddr, uint16_t rows,
    uint32_t cols, uint32_t activationStride, uint32_t yStride)
{
    RegTensor<T0> input;
    RegTensor<bfloat16_t> reciprocal;
    RegTensor<bfloat16_t> scaledB16;
    RegTensor<float> value0;
    RegTensor<float> value1;
    RegTensor<float> reciprocal0;
    RegTensor<float> reciprocal1;
    RegTensor<float> interleaved0;
    RegTensor<float> interleaved1;
    RegTensor<T1> fp8;
    RegTensor<uint16_t> packed16;
    RegTensor<uint8_t> packed8;
    uint32_t dataMaskLength = SwigluGroupQuant::VL_FP32;
    uint32_t outputMaskLength = SwigluGroupQuant::VL_FP32;
    MaskReg dataMask = UpdateMask<T0>(dataMaskLength);
    MaskReg allB16 = CreateMask<uint16_t, MaskPattern::ALL>();
    MaskReg outputMask = UpdateMask<uint8_t>(outputMaskLength);
    const uint16_t firstHalfRows = rows < 32 ? rows : 32;
    const uint32_t loops = SwigluGroupQuant::CeilDiv(cols, SwigluGroupQuant::VL_FP32);
    for (uint32_t loop = 0; loop < loops; ++loop) {
        const uint32_t valueOffset = loop * SwigluGroupQuant::VL_FP32;
        LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(reciprocal, reciprocalAddr + valueOffset);
        Cast<float, bfloat16_t, SwigluGroupQuant::traitB16ToB32Layout0>(
            reciprocal0, reciprocal, dataMask);
        Cast<float, bfloat16_t, SwigluGroupQuant::traitB16ToB32Layout1>(
            reciprocal1, reciprocal, dataMask);
        for (uint16_t row = 0; row < firstHalfRows; ++row) {
            LoadAlign<T0, LoadDist::DIST_NORM>(input, activationAddr + row * activationStride + valueOffset);
            Cast<float, T0, SwigluGroupQuant::traitB16ToB32Layout0>(value0, input, dataMask);
            Cast<float, T0, SwigluGroupQuant::traitB16ToB32Layout1>(value1, input, dataMask);
            Interleave(interleaved0, interleaved1, value0, value1);
            Cast<T1, float, kRoute2F32ToFp8>(fp8, interleaved0, allB16);
            Pack(packed16, (RegTensor<uint32_t>&)fp8);
            Pack(packed8, packed16);
            DataCopy<uint8_t, StoreDist::DIST_NORM>(
                reinterpret_cast<__ubuf__ uint8_t*>(yAddr) + row * yStride + valueOffset, packed8, outputMask);
        }
        LoadAlign<bfloat16_t, LoadDist::DIST_NORM>(reciprocal, reciprocalAddr + 2 * activationStride + valueOffset);
        Cast<float, bfloat16_t, SwigluGroupQuant::traitB16ToB32Layout0>(
            reciprocal0, reciprocal, dataMask);
        Cast<float, bfloat16_t, SwigluGroupQuant::traitB16ToB32Layout1>(
            reciprocal1, reciprocal, dataMask);
        for (uint16_t row = 32; row < rows; ++row) {
            LoadAlign<T0, LoadDist::DIST_NORM>(input, activationAddr + row * activationStride + valueOffset);
            Cast<float, T0, SwigluGroupQuant::traitB16ToB32Layout0>(value0, input, dataMask);
            Cast<float, T0, SwigluGroupQuant::traitB16ToB32Layout1>(value1, input, dataMask);
            Interleave(interleaved0, interleaved1, value0, value1);
            Cast<T1, float, kRoute2F32ToFp8>(fp8, interleaved0, allB16);
            Pack(packed16, (RegTensor<uint32_t>&)fp8);
            Pack(packed8, packed16);
            DataCopy<uint8_t, StoreDist::DIST_NORM>(
                reinterpret_cast<__ubuf__ uint8_t*>(yAddr) + row * yStride + valueOffset, packed8, outputMask);
        }
    }
}

template <typename TSrc, typename TDst, typename TW, bool hasWeight>
__simd_vf__ inline void MaterializeRoute2InputVf(
    __ubuf__ TDst* dstAddr, __ubuf__ TSrc* srcAddr, __ubuf__ TW* weightAddr, uint16_t rows, uint32_t cols,
    uint32_t srcStride, uint32_t dstStride)
{
    RegTensor<float> value;
    RegTensor<float> value1;
    RegTensor<float> weight;
    RegTensor<TW> weightPacked;
    RegTensor<TSrc> inputPacked;
    RegTensor<float> interleaved0;
    RegTensor<float> interleaved1;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    uint32_t inputMaskLength = SwigluGroupQuant::VL_FP32;
    MaskReg inputMask = UpdateMask<TSrc>(inputMaskLength);
    const uint32_t loops = SwigluGroupQuant::CeilDiv(cols, SwigluGroupQuant::VL_FP32);
    for (uint16_t row = 0; row < rows; ++row) {
        if constexpr (hasWeight) {
            if constexpr (IsSameType<TW, float>::value) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, weightAddr + row);
            } else {
                LoadAlign<TW, LoadDist::DIST_BRC_B16>(weightPacked, weightAddr + row);
                Cast<float, TW, SwigluGroupQuant::traitB16ToB32Layout0>(weight, weightPacked, all);
            }
        }
        for (uint32_t loop = 0; loop < loops; ++loop) {
            const uint32_t valueOffset = loop * SwigluGroupQuant::VL_FP32;
            LoadAlign<TSrc, LoadDist::DIST_NORM>(inputPacked, srcAddr + row * srcStride + valueOffset);
            Cast<float, TSrc, SwigluGroupQuant::traitB16ToB32Layout0>(value, inputPacked, inputMask);
            Cast<float, TSrc, SwigluGroupQuant::traitB16ToB32Layout1>(value1, inputPacked, inputMask);
            if constexpr (hasWeight) {
                Mul(value, value, weight, all);
                Mul(value1, value1, weight, all);
                SwigluGroupQuantWithAttrs::RoundToInput<TDst>(value, all);
                SwigluGroupQuantWithAttrs::RoundToInput<TDst>(value1, all);
            }
            Interleave(interleaved0, interleaved1, value, value1);
            SwigluGroupQuant::StoreOutputData<TDst>(dstAddr, interleaved0, all, row * dstStride + valueOffset);
        }
    }
}

template <typename TSrc, typename TDst, typename TW, bool hasWeight>
__aicore__ inline void MaterializeRoute2Input(
    const LocalTensor<TDst>& dst, const LocalTensor<TSrc>& src, const LocalTensor<TW>& weight, uint16_t rows,
    uint32_t cols)
{
    const uint32_t srcStride = SwigluGroupQuant::RoundUp<TSrc>(cols);
    const uint32_t dstStride = SwigluGroupQuant::RoundUp<TDst>(cols);
    AscendC::VF_CALL<MaterializeRoute2InputVf<TSrc, TDst, TW, hasWeight>>(
        (__ubuf__ TDst*)dst.GetPhyAddr(), (__ubuf__ TSrc*)src.GetPhyAddr(),
        hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, rows, cols, srcStride, dstStride);
}

template <typename T0, typename T1, typename TW, bool hasWeight, bool shortRows, bool secondSlot = false>
__simd_vf__ inline void QuantizeRoute2FusedVf(
    __ubuf__ T0* activationAddr, __ubuf__ T1* yAddr, __ubuf__ uint8_t* scaleAddr,
    __ubuf__ float* axis2MaxAddr, __ubuf__ TW* weightAddr, uint16_t rows, uint32_t cols,
    uint32_t activationStride, uint32_t yStride)
{
    RegTensor<float> maxValue;
    RegTensor<float> value;
    RegTensor<float> weight;
    RegTensor<TW> weightPacked;
    RegTensor<uint32_t> invMax;
    RegTensor<uint32_t> zero;
    RegTensor<uint32_t> mantissaMask;
    RegTensor<uint32_t> exponentMask;
    RegTensor<uint32_t> e8m0Nan;
    RegTensor<uint32_t> fp32Bias;
    RegTensor<uint32_t> fp32Nan;
    RegTensor<uint32_t> fp32Subnormal;
    RegTensor<uint32_t> reciprocal0;
    RegTensor<uint32_t> reciprocal1;
    RegTensor<uint8_t> scale0;
    RegTensor<uint8_t> scale1;
    RegTensor<uint8_t> interleavedScale;
    RegTensor<uint8_t> unusedScale;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg allU8 = CreateMask<uint8_t, MaskPattern::ALL>();
    uint32_t scaleMaskLength = 2 * SwigluGroupQuant::VL_FP32;
    MaskReg scaleMask = UpdateMask<uint8_t>(scaleMaskLength);
    Duplicate(zero, static_cast<uint32_t>(0), all);
    Duplicate(mantissaMask, SwigluGroupQuantWithAttrs::kFp32MantissaMask, all);
    Duplicate(exponentMask, SwigluGroupQuantWithAttrs::kFp32ExponentMask, all);
    Duplicate(e8m0Nan, SwigluGroupQuantWithAttrs::kExponent255, all);
    constexpr uint32_t invMaxValue = IsSameType<T1, fp8_e5m2_t>::value ? SwigluGroupQuant::INV_FP8_E5M2_MAX_VALUE :
                                                                         SwigluGroupQuant::INV_FP8_E4M3_MAX_VALUE;
    Duplicate(invMax, invMaxValue, all);
    Duplicate(fp32Bias, static_cast<uint32_t>(254U), all);
    Duplicate(fp32Nan, static_cast<uint32_t>(0x7FC00000U), all);
    Duplicate(fp32Subnormal, static_cast<uint32_t>(0x00400000U), all);
    const uint32_t loops = SwigluGroupQuant::CeilDiv(cols, SwigluGroupQuant::VL_FP32);
    for (uint32_t loop = 0; loop < loops; ++loop) {
        const uint32_t valueOffset = loop * SwigluGroupQuant::VL_FP32;
        SwigluGroupQuant::LoadInputData<float>(maxValue, axis2MaxAddr, all, valueOffset);
        EncodeScale2AndReciprocal<T1>(scale0, reciprocal0, maxValue, invMax, zero, mantissaMask, exponentMask,
                                      e8m0Nan, fp32Bias, fp32Nan, fp32Subnormal, all);
        if constexpr (shortRows) {
            Duplicate(scale1, static_cast<uint8_t>(0), allU8);
        } else {
            SwigluGroupQuant::LoadInputData<float>(maxValue, axis2MaxAddr, all, activationStride + valueOffset);
            EncodeScale2AndReciprocal<T1>(scale1, reciprocal1, maxValue, invMax, zero, mantissaMask, exponentMask,
                                          e8m0Nan, fp32Bias, fp32Nan, fp32Subnormal, all);
        }
        if constexpr (shortRows && secondSlot) {
            Interleave(interleavedScale, unusedScale, scale1, scale0);
        } else {
            Interleave(interleavedScale, unusedScale, scale0, scale1);
        }
        DataCopy<uint8_t, StoreDist::DIST_NORM>(scaleAddr + 2 * valueOffset, interleavedScale, scaleMask);
        const uint16_t firstHalfRows = shortRows ? rows : 32;
        for (uint16_t row = 0; row < firstHalfRows; ++row) {
            LoadWeightedActivation<T0, TW, hasWeight>(value, weight, weightPacked, activationAddr, weightAddr,
                                                       all, row * activationStride + valueOffset, row);
            Mul(value, value, (RegTensor<float>&)reciprocal0, all);
            SwigluGroupQuant::StoreOutputData<T1>(yAddr, value, all, row * yStride + valueOffset);
        }
        if constexpr (!shortRows) {
            for (uint16_t row = 32; row < rows; ++row) {
                LoadWeightedActivation<T0, TW, hasWeight>(value, weight, weightPacked, activationAddr, weightAddr,
                                                           all, row * activationStride + valueOffset, row);
                Mul(value, value, (RegTensor<float>&)reciprocal1, all);
                SwigluGroupQuant::StoreOutputData<T1>(yAddr, value, all, row * yStride + valueOffset);
            }
        }
    }
}

template <typename T0, typename T1, typename TW, bool hasWeight>
__aicore__ inline void PrepareScale2FromMaxAndQuantize(
    const LocalTensor<T0>& activation, const LocalTensor<T1>& y, const LocalTensor<uint8_t>& scale,
    const LocalTensor<float>& axis2Max, const LocalTensor<TW>& weight, uint16_t rows, uint32_t cols,
    bool secondSlot = false)
{
    const uint32_t activationStride = SwigluGroupQuant::RoundUp<T0>(cols);
    const uint32_t yStride = SwigluGroupQuant::RoundUp<T1>(cols);
    if (rows <= 32) {
        if (secondSlot) {
            AscendC::VF_CALL<QuantizeRoute2FusedVf<T0, T1, TW, hasWeight, true, true>>(
                (__ubuf__ T0*)activation.GetPhyAddr(), (__ubuf__ T1*)y.GetPhyAddr(),
                (__ubuf__ uint8_t*)scale.GetPhyAddr(), (__ubuf__ float*)axis2Max.GetPhyAddr(),
                hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, rows, cols, activationStride, yStride);
        } else {
            AscendC::VF_CALL<QuantizeRoute2FusedVf<T0, T1, TW, hasWeight, true, false>>(
                (__ubuf__ T0*)activation.GetPhyAddr(), (__ubuf__ T1*)y.GetPhyAddr(),
                (__ubuf__ uint8_t*)scale.GetPhyAddr(), (__ubuf__ float*)axis2Max.GetPhyAddr(),
                hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, rows, cols, activationStride, yStride);
        }
    } else {
        AscendC::VF_CALL<QuantizeRoute2FusedVf<T0, T1, TW, hasWeight, false>>(
            (__ubuf__ T0*)activation.GetPhyAddr(), (__ubuf__ T1*)y.GetPhyAddr(),
            (__ubuf__ uint8_t*)scale.GetPhyAddr(), (__ubuf__ float*)axis2Max.GetPhyAddr(),
            hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, rows, cols, activationStride, yStride);
    }
}
} // namespace SwigluGroupQuantWithDualAxisKernel

#endif
