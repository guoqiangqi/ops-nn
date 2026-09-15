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
        if constexpr (IsSameType<T0, TW>::value) {
            SwigluGroupQuantWithAttrs::RoundToInput<T0>(value, all);
        }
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
    uint32_t yStride, uint32_t invScaleStride)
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
    const uint16_t firstHalfRows = rows < 32 ? rows : 32;
    for (uint16_t segment = 0; segment < segmentCount; ++segment) {
        Duplicate(firstHalfMax, 0.0f, all);
        Duplicate(secondHalfMax, 0.0f, all);
        const uint32_t valueOffset = segment * SwigluGroupQuant::VL_FP32;
        const uint32_t scaleOffset = segment * 8;
        for (uint16_t row = 0; row < firstHalfRows; ++row) {
            QuantizeRoute1SegmentAndUpdateMax<T0, T1, TW, hasWeight>(
                value, invScale, absValue, firstHalfMax, weight, weightPacked, activationAddr, invScaleAddr,
                weightAddr, yAddr, all, row * activationStride + valueOffset,
                row * invScaleStride + scaleOffset, row * yStride + valueOffset, row);
        }
        for (uint16_t row = 32; row < rows; ++row) {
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
    const LocalTensor<float>& axis2Max, const LocalTensor<TW>& weight, uint16_t rows, uint32_t cols)
{
    const uint32_t activationStride = SwigluGroupQuant::RoundUp<T0>(cols);
    const uint32_t yStride = SwigluGroupQuant::RoundUp<T1>(cols);
    const uint32_t invScaleStride = SwigluGroupQuant::RoundUp<float>(SwigluGroupQuant::CeilDiv(cols, 8));
    if (cols == 256) {
        AscendC::VF_CALL<QuantizeRoute1AndCollectAxis2MaxVf<T0, T1, TW, hasWeight, 4>>(
            (__ubuf__ T1*)y.GetPhyAddr(), (__ubuf__ T0*)activation.GetPhyAddr(),
            (__ubuf__ float*)invScale.GetPhyAddr(), (__ubuf__ float*)axis2Max.GetPhyAddr(),
            hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, rows, activationStride, yStride,
            invScaleStride);
    } else {
        AscendC::VF_CALL<QuantizeRoute1AndCollectAxis2MaxVf<T0, T1, TW, hasWeight, 2>>(
            (__ubuf__ T1*)y.GetPhyAddr(), (__ubuf__ T0*)activation.GetPhyAddr(),
            (__ubuf__ float*)invScale.GetPhyAddr(), (__ubuf__ float*)axis2Max.GetPhyAddr(),
            hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, rows, activationStride, yStride,
            invScaleStride);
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
        Sub(reciprocalBits, bias254, roundedExponent, all);
        ShiftLefts(reciprocalBits, reciprocalBits, static_cast<int16_t>(23), all);
        Select(reciprocalBits, zero, reciprocalBits, zeroMax);
        Or(reciprocal0, reciprocalBits, zero, all);

        if constexpr (shortRows) {
            // A short final row-pair has no second 32-row half.  Quantize the real half while reciprocal0 is live
            // and materialize the unused scale lane as zero; carrying reciprocal0 across the full max1 path made
            // single-row group tails intermittently consume the zero reciprocal intended for the absent half.
            Duplicate(scale1, static_cast<uint8_t>(0), allU8);
            StoreAlign<uint8_t, StoreDist::DIST_INTLV_B8>(scaleAddr + 2 * loop * SwigluGroupQuant::VL_FP32, scale0,
                                                          scale1, allU8);
            for (uint16_t row = 0; row < rows; ++row) {
                LoadWeightedActivation<T0, TW, hasWeight>(
                    value, weight, weightPacked, activationAddr, weightAddr, all,
                    row * activationStride + loop * SwigluGroupQuant::VL_FP32, row);
                Mul(value, value, (RegTensor<float>&)reciprocal0, all);
                SwigluGroupQuant::StoreOutputData<T1>(yAddr, value, all,
                                                      row * yStride + loop * SwigluGroupQuant::VL_FP32);
            }
            continue;
        }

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
__aicore__ inline void PrepareScale2FromMaxAndQuantize(
    const LocalTensor<T0>& activation, const LocalTensor<T1>& y, const LocalTensor<uint8_t>& scale,
    const LocalTensor<float>& axis2Max, const LocalTensor<TW>& weight, uint16_t rows, uint32_t cols)
{
    const uint32_t activationStride = SwigluGroupQuant::RoundUp<T0>(cols);
    const uint32_t yStride = SwigluGroupQuant::RoundUp<T1>(cols);
    if (rows <= 32) {
        AscendC::VF_CALL<PrepareScale2FromMaxAndQuantizeVf<T0, T1, TW, hasWeight, true>>(
            (__ubuf__ T0*)activation.GetPhyAddr(), (__ubuf__ T1*)y.GetPhyAddr(),
            (__ubuf__ uint8_t*)scale.GetPhyAddr(), (__ubuf__ float*)axis2Max.GetPhyAddr(),
            hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, rows, cols, activationStride, yStride);
    } else {
        AscendC::VF_CALL<PrepareScale2FromMaxAndQuantizeVf<T0, T1, TW, hasWeight, false>>(
            (__ubuf__ T0*)activation.GetPhyAddr(), (__ubuf__ T1*)y.GetPhyAddr(),
            (__ubuf__ uint8_t*)scale.GetPhyAddr(), (__ubuf__ float*)axis2Max.GetPhyAddr(),
            hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, rows, cols, activationStride, yStride);
    }
}
} // namespace SwigluGroupQuantWithDualAxisKernel

#endif
