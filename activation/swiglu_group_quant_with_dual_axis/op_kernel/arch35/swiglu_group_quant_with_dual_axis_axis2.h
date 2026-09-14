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
template <typename T1>
__simd_callee__ inline void QuantizeRoute1SegmentAndUpdateMax(RegTensor<float>& value, RegTensor<float>& invScale,
                                                              RegTensor<float>& absValue, RegTensor<float>& maxValue,
                                                              __ubuf__ float* uAddr, __ubuf__ float* invScaleAddr,
                                                              __ubuf__ T1* yAddr, MaskReg& all, uint32_t uOffset,
                                                              uint32_t invScaleOffset, uint32_t yOffset)
{
    SwigluGroupQuant::LoadInputData<float>(value, uAddr, all, uOffset);
    Abs(absValue, value, all);
    Max(maxValue, maxValue, absValue, all);
    LoadAlign<float, LoadDist::DIST_E2B_B32>(invScale, invScaleAddr + invScaleOffset);
    Mul(value, value, invScale, all);
    SwigluGroupQuant::StoreOutputData<T1>(yAddr, value, all, yOffset);
}

template <typename T1>
__simd_vf__ inline void QuantizeRoute1AndCollectAxis2MaxVf(__ubuf__ T1* yAddr, __ubuf__ float* uAddr,
                                                           __ubuf__ float* invScaleAndMaxAddr, uint16_t rows,
                                                           uint32_t uStride, uint32_t yStride, uint32_t invScaleStride)
{
    RegTensor<float> value;
    RegTensor<float> invScale;
    RegTensor<float> absValue;
    RegTensor<float> firstHalfMax0;
    RegTensor<float> firstHalfMax1;
    RegTensor<float> secondHalfMax0;
    RegTensor<float> secondHalfMax1;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    Duplicate(firstHalfMax0, 0.0f, all);
    Duplicate(firstHalfMax1, 0.0f, all);
    Duplicate(secondHalfMax0, 0.0f, all);
    Duplicate(secondHalfMax1, 0.0f, all);

    // The dual-axis host plan fixes a tile at two FP32 vector segments (128 columns).
    // Keep each segment's Max chain in row order so its result is bit-identical to
    // the former standalone axis-2 scan. Abs writes a separate register; U remains
    // intact for route 2.
    const uint16_t firstHalfRows = rows < 32 ? rows : 32;
    for (uint16_t row = 0; row < firstHalfRows; ++row) {
        QuantizeRoute1SegmentAndUpdateMax<T1>(value, invScale, absValue, firstHalfMax0, uAddr, invScaleAndMaxAddr,
                                              yAddr, all, row * uStride, row * invScaleStride, row * yStride);
        QuantizeRoute1SegmentAndUpdateMax<T1>(value, invScale, absValue, firstHalfMax1, uAddr, invScaleAndMaxAddr,
                                              yAddr, all, row * uStride + SwigluGroupQuant::VL_FP32,
                                              row * invScaleStride + 8, row * yStride + SwigluGroupQuant::VL_FP32);
    }
    for (uint16_t row = 32; row < rows; ++row) {
        QuantizeRoute1SegmentAndUpdateMax<T1>(value, invScale, absValue, secondHalfMax0, uAddr, invScaleAndMaxAddr,
                                              yAddr, all, row * uStride, row * invScaleStride, row * yStride);
        QuantizeRoute1SegmentAndUpdateMax<T1>(value, invScale, absValue, secondHalfMax1, uAddr, invScaleAndMaxAddr,
                                              yAddr, all, row * uStride + SwigluGroupQuant::VL_FP32,
                                              row * invScaleStride + 8, row * yStride + SwigluGroupQuant::VL_FP32);
    }

    // Every route-1 inv-scale has been consumed. Reuse that dead buffer as two
    // contiguous [uStride] max rows for the two 32-row halves.
    LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
    SwigluGroupQuant::StoreOutputData<float>(invScaleAndMaxAddr, firstHalfMax0, all, 0);
    SwigluGroupQuant::StoreOutputData<float>(invScaleAndMaxAddr, secondHalfMax0, all, uStride);
    SwigluGroupQuant::StoreOutputData<float>(invScaleAndMaxAddr, firstHalfMax1, all, SwigluGroupQuant::VL_FP32);
    SwigluGroupQuant::StoreOutputData<float>(invScaleAndMaxAddr, secondHalfMax1, all,
                                             uStride + SwigluGroupQuant::VL_FP32);
}

template <typename T1>
__aicore__ inline void QuantizeRoute1AndCollectAxis2Max(const LocalTensor<T1>& y, const LocalTensor<float>& u,
                                                        const LocalTensor<float>& invScaleAndMax, uint16_t rows,
                                                        uint32_t cols)
{
    const uint32_t uStride = SwigluGroupQuant::RoundUp<float>(cols);
    const uint32_t yStride = SwigluGroupQuant::RoundUp<T1>(cols);
    const uint32_t invScaleStride = SwigluGroupQuant::RoundUp<float>(SwigluGroupQuant::CeilDiv(cols, 8));
    AscendC::VF_CALL<QuantizeRoute1AndCollectAxis2MaxVf<T1>>(
        (__ubuf__ T1*)y.GetPhyAddr(), (__ubuf__ float*)u.GetPhyAddr(), (__ubuf__ float*)invScaleAndMax.GetPhyAddr(),
        rows, uStride, yStride, invScaleStride);
}

template <typename T1, bool shortRows>
__simd_vf__ inline void PrepareScale2FromMaxAndQuantizeVf(__ubuf__ float* uAddr, __ubuf__ T1* yAddr,
                                                          __ubuf__ uint8_t* scaleAddr, __ubuf__ float* axis2MaxAddr,
                                                          uint16_t rows, uint32_t cols, uint32_t uStride,
                                                          uint32_t yStride)
{
    RegTensor<float> value;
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
                SwigluGroupQuant::LoadInputData<float>(value, uAddr, all,
                                                       row * uStride + loop * SwigluGroupQuant::VL_FP32);
                Mul(value, value, (RegTensor<float>&)reciprocal0, all);
                SwigluGroupQuant::StoreOutputData<T1>(yAddr, value, all,
                                                      row * yStride + loop * SwigluGroupQuant::VL_FP32);
            }
            continue;
        }

        SwigluGroupQuant::LoadInputData<float>(max1, axis2MaxAddr, all, uStride + loop * SwigluGroupQuant::VL_FP32);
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
            SwigluGroupQuant::LoadInputData<float>(value, uAddr, all, row * uStride + loop * SwigluGroupQuant::VL_FP32);
            Mul(value, value, (RegTensor<float>&)reciprocal0, all);
            SwigluGroupQuant::StoreOutputData<T1>(yAddr, value, all, row * yStride + loop * SwigluGroupQuant::VL_FP32);
        }
        for (uint16_t row = 32; row < rows; ++row) {
            SwigluGroupQuant::LoadInputData<float>(value, uAddr, all, row * uStride + loop * SwigluGroupQuant::VL_FP32);
            Mul(value, value, (RegTensor<float>&)reciprocal1, all);
            SwigluGroupQuant::StoreOutputData<T1>(yAddr, value, all, row * yStride + loop * SwigluGroupQuant::VL_FP32);
        }
    }
}

template <typename T1>
__aicore__ inline void PrepareScale2FromMaxAndQuantize(const LocalTensor<float>& u, const LocalTensor<T1>& y,
                                                       const LocalTensor<uint8_t>& scale,
                                                       const LocalTensor<float>& axis2Max, uint16_t rows, uint32_t cols)
{
    const uint32_t uStride = SwigluGroupQuant::RoundUp<float>(cols);
    const uint32_t yStride = SwigluGroupQuant::RoundUp<T1>(cols);
    if (rows <= 32) {
        AscendC::VF_CALL<PrepareScale2FromMaxAndQuantizeVf<T1, true>>(
            (__ubuf__ float*)u.GetPhyAddr(), (__ubuf__ T1*)y.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
            (__ubuf__ float*)axis2Max.GetPhyAddr(), rows, cols, uStride, yStride);
    } else {
        AscendC::VF_CALL<PrepareScale2FromMaxAndQuantizeVf<T1, false>>(
            (__ubuf__ float*)u.GetPhyAddr(), (__ubuf__ T1*)y.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
            (__ubuf__ float*)axis2Max.GetPhyAddr(), rows, cols, uStride, yStride);
    }
}
} // namespace SwigluGroupQuantWithDualAxisKernel

#endif
