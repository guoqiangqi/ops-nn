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
 * \file swiglu_group_quant_with_dual_axis_common.h
 * \brief Scheduling helpers used by the dual-axis kernel stages.
 */
#ifndef OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_COMMON_H
#define OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_COMMON_H

#include "kernel_operator.h"
#include "../../inc/swiglu_group_quant_axis1_common.h"

namespace SwigluGroupQuant {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;

// ---- element geometry and MX scale constants ----
constexpr int32_t BLOCK_SIZE = 32;
constexpr int32_t VL_FP32 = 64;
constexpr uint32_t INV_FP8_E5M2_MAX_VALUE = 0x37924925;
constexpr uint32_t INV_FP8_E4M3_MAX_VALUE = 0x3b124925;
constexpr uint32_t FAST_LOG_AND_VALUE1 = 0xFF;
constexpr uint32_t FAST_LOG_AND_VALUE2 = (((uint32_t)1 << (uint32_t)23) - (uint32_t)1);
constexpr uint32_t REPEAT_SIZE = 256;

// ---- integer helpers ----
__aicore__ inline int32_t CeilDiv(int32_t a, int b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

__aicore__ inline int32_t CeilAlign(int32_t a, int b) { return CeilDiv(a, b) * b; }

template <typename T>
__aicore__ inline int32_t RoundUp(int32_t num)
{
    int32_t elemNum = BLOCK_SIZE / sizeof(T);
    return CeilAlign(num, elemNum);
}

// ---- cast traits ----
constexpr AscendC::Reg::CastTrait castTraitB162B32Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::Reg::CastTrait castTraitB322B16Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::Reg::CastTrait castTraitF32toFp8Even = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};
constexpr AscendC::Reg::CastTrait traitB16ToB32Layout0 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::Reg::CastTrait traitB16ToB32Layout1 = {
    AscendC::Reg::RegLayout::ONE,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

// ---- tile load / store ----
template <typename T>
__simd_callee__ inline void LoadInputData(RegTensor<float>& dst, __ubuf__ T* src, MaskReg pregLoop, uint32_t srcOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(dst, src + srcOffset);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> tmp;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmp, src + srcOffset);
        Cast<float, T, castTraitB162B32Even>(dst, tmp, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void StoreOutputData(__ubuf__ T* dst, RegTensor<float>& src, MaskReg pregLoop,
                                            uint32_t dstOffset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign(dst + dstOffset, src, pregLoop);
    } else if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
        RegTensor<T> tmp;
        Cast<T, float, castTraitB322B16Even>(tmp, src, pregLoop);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + dstOffset, tmp, pregLoop);
    } else if constexpr (IsSameType<T, fp8_e4m3fn_t>::value || IsSameType<T, fp8_e5m2_t>::value) {
        RegTensor<T> tmp;
        Cast<T, float, castTraitF32toFp8Even>(tmp, src, pregLoop);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK4_B32>(dst + dstOffset, tmp, pregLoop);
    }
}

// ---- global <-> local copy ----
template <typename T>
__aicore__ inline void CopyIn(const GlobalTensor<T>& inputGm, const LocalTensor<T>& inputTensor, const uint16_t nBurst,
                              const uint32_t copyLen, uint32_t srcStride = 0)
{
    DataCopyPadExtParams<T> dataCopyPadExtParams;
    dataCopyPadExtParams.isPad = false;
    dataCopyPadExtParams.leftPadding = 0;
    dataCopyPadExtParams.rightPadding = 0;
    dataCopyPadExtParams.paddingValue = 0;

    DataCopyExtParams dataCoptExtParams;
    dataCoptExtParams.blockCount = nBurst;
    dataCoptExtParams.blockLen = copyLen * sizeof(T);
    dataCoptExtParams.srcStride = srcStride * sizeof(T);
    dataCoptExtParams.dstStride = 0;
    DataCopyPad(inputTensor, inputGm, dataCoptExtParams, dataCopyPadExtParams);
}

template <typename T, AscendC::PaddingMode mode = AscendC::PaddingMode::Normal>
__aicore__ inline void CopyOut(const LocalTensor<T>& outputTensor, const GlobalTensor<T>& outputGm,
                               const uint16_t nBurst, const uint32_t copyLen, uint32_t dstStride = 0)
{
    DataCopyExtParams dataCopyParams;
    dataCopyParams.blockCount = nBurst;
    dataCopyParams.blockLen = copyLen * sizeof(T);
    dataCopyParams.srcStride = 0;
    dataCopyParams.dstStride = dstStride * sizeof(T);
    DataCopyPad<T, mode>(outputGm, outputTensor, dataCopyParams);
}

} // namespace SwigluGroupQuant

namespace SwigluGroupQuantWithAttrs {
using namespace AscendC;
using namespace AscendC::Reg;
using SwigluGroupQuantAxis1::ActivationWithAttrs;
using SwigluGroupQuantAxis1::ApplyWeight;
using SwigluGroupQuantAxis1::EncodeMxScale;
using SwigluGroupQuantAxis1::LoadInput;
using SwigluGroupQuantAxis1::LoadWeight;
using SwigluGroupQuantAxis1::QuantizeAndStore;
using SwigluGroupQuantAxis1::ReduceMxAmax;
using SwigluGroupQuantAxis1::RoundToInput;
using SwigluGroupQuantAxis1::StoreInput;

// Keep the route-2 names local while sourcing their values from the shared
// axis-1 contract. Route 2 remains an operator-specific implementation.
constexpr uint32_t kFp32ExponentMask = SwigluGroupQuantAxis1::FP32_EXPONENT_MASK;
constexpr uint32_t kFp32MantissaMask = SwigluGroupQuantAxis1::FP32_MANTISSA_MASK;
constexpr uint32_t kHalfMantissa = SwigluGroupQuantAxis1::FP32_HALF_MANTISSA;
constexpr uint32_t kExponent254 = SwigluGroupQuantAxis1::E8M0_EXPONENT_BIAS_SUM;
constexpr uint32_t kExponent255 = SwigluGroupQuantAxis1::E8M0_NAN;

// ---- padded strided copies ----
template <typename T>
__aicore__ inline void CopyInPaddedRows(const GlobalTensor<T>& input, const LocalTensor<T>& local, int64_t rowStride,
                                        uint16_t rows, uint32_t validCols, uint32_t storageCols)
{
    const uint32_t localStride = SwigluGroupQuant::RoundUp<T>(storageCols);
    // Full aligned rows have no UB gaps: the existing copy helper supports
    // one strided multi-row DMA. Keep the established padding path for tails.
    const int64_t sourceGap = rowStride - validCols;
    if (validCols == localStride && sourceGap >= 0 && sourceGap <= 0xFFFFFFFFU / sizeof(T)) {
        SwigluGroupQuant::CopyIn(input, local, rows, validCols, static_cast<uint32_t>(sourceGap));
        return;
    }
    // Tail tile: zero the whole buffer first, then overwrite [0, validCols) of each
    // row with a single strided DMA. The row padding past validCols stays zero.
    const int64_t localGapBytes = static_cast<int64_t>(localStride - validCols) * static_cast<int64_t>(sizeof(T));
    const int64_t blockLenBytes = static_cast<int64_t>(validCols) * static_cast<int64_t>(sizeof(T));
    const bool stridedDma = sourceGap >= 0 && sourceGap <= 0xFFFFFFFFU / sizeof(T) && localGapBytes % 32 == 0 &&
                            blockLenBytes % 32 == 0 && localGapBytes / 32 <= 0xFFFFFFFFLL;
    if (stridedDma) {
        Duplicate<T>(local, static_cast<T>(0), rows * localStride);
        const event_t vToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(vToMte2);
        WaitFlag<HardEvent::V_MTE2>(vToMte2);
        DataCopyExtParams copyParams;
        copyParams.blockCount = rows;
        copyParams.blockLen = static_cast<uint32_t>(blockLenBytes);
        copyParams.srcStride = static_cast<uint32_t>(static_cast<int64_t>(sourceGap) * sizeof(T));
        copyParams.dstStride = static_cast<uint32_t>(localGapBytes / 32);
        copyParams.rsv = 0;
        DataCopyPadExtParams<T> padParams = {false, 0, 0, static_cast<T>(0)};
        DataCopyPad(local, input, copyParams, padParams);
        return;
    }
    if (validCols < storageCols) {
        Duplicate<T>(local, static_cast<T>(0), rows * localStride);
        const event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventId);
        WaitFlag<HardEvent::V_MTE2>(eventId);
    }
    for (uint16_t row = 0; row < rows; ++row) {
        SwigluGroupQuant::CopyIn(input[row * rowStride], local[row * localStride], 1, validCols);
    }
    if (validCols < storageCols) {
        const uint32_t alignedCols = SwigluGroupQuant::RoundUp<T>(validCols);
        const event_t mte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(mte2ToS);
        WaitFlag<HardEvent::MTE2_S>(mte2ToS);
        for (uint16_t row = 0; row < rows; ++row) {
            for (uint32_t col = validCols; col < alignedCols; ++col) {
                local.SetValue(row * localStride + col, static_cast<T>(0));
            }
        }
        const event_t sToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(sToV);
        WaitFlag<HardEvent::S_V>(sToV);
        if (alignedCols < storageCols) {
            for (uint16_t row = 0; row < rows; ++row) {
                Duplicate<T>(local[row * localStride + alignedCols], static_cast<T>(0), storageCols - alignedCols);
            }
        }
    }
}

template <typename T>
__aicore__ inline void CopyOutStridedRows(const LocalTensor<T>& local, const GlobalTensor<T>& output, uint16_t rows,
                                          uint32_t validCols, uint32_t storageCols, uint32_t outputStride)
{
    DataCopyExtParams params;
    params.blockCount = rows;
    params.blockLen = validCols * sizeof(T);
    params.srcStride = (storageCols - validCols) * sizeof(T) / 32;
    params.dstStride = (outputStride - validCols) * sizeof(T);
    DataCopyPad(output, local, params);
}

// ---- fused activation + scale1 preparation ----
template <typename T0, typename T1, typename TW, bool hasClamp, bool hasWeight, bool prepareScale1 = true,
          bool outputOrigin = false, bool batchScale = false>
__simd_vf__ inline void PrepareUAndScale1Vf(__ubuf__ float* uAddr, __ubuf__ uint8_t* scaleAddr,
                                            __ubuf__ float* invScaleAddr, __ubuf__ T0* aAddr, __ubuf__ T0* bAddr,
                                            __ubuf__ TW* weightAddr, float clampLimit, float alpha, float bias,
                                            uint16_t rows, uint16_t loopCount, uint32_t colAlignT,
                                            uint32_t colAlignFloat, uint32_t invScaleAlign, uint16_t vlLen,
                                            uint32_t scaleStoreCount, __ubuf__ T0* originAddr)
{
    RegTensor<float> weight;
    RegTensor<TW> weightPacked;
    RegTensor<T0> aPacked;
    RegTensor<T0> bPacked;
    RegTensor<float> a0;
    RegTensor<float> a1;
    RegTensor<float> b0;
    RegTensor<float> b1;
    RegTensor<float> y0Layout;
    RegTensor<float> y1Layout;
    RegTensor<float> y0;
    RegTensor<float> y1;
    RegTensor<float> scale;
    RegTensor<float> invScale;
    RegTensor<float> invScale0;
    RegTensor<float> invScale1;
    RegTensor<float> tmp;
    RegTensor<uint32_t> coeff;
    RegTensor<uint32_t> exp;
    RegTensor<uint32_t> mantissa;
    RegTensor<uint32_t> increment;
    RegTensor<uint32_t> oneU32;
    RegTensor<uint32_t> zeroU32;
    RegTensor<uint32_t> mantissaMask;
    RegTensor<uint32_t> exponentMask;
    RegTensor<int32_t> unbiased;
    RegTensor<int32_t> encoded;
    RegTensor<int32_t> bias127;
    RegTensor<uint8_t> encodedU8;
    RegTensor<uint16_t> encodedU16;
    MaskReg allF32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg allB16 = CreateMask<T0, MaskPattern::ALL>();
    uint32_t scaleMaskLength = (SwigluGroupQuant::REPEAT_SIZE / sizeof(T0)) / 32;
    uint32_t invMaskLength = 4 * (SwigluGroupQuant::REPEAT_SIZE / sizeof(T0)) / 32;
    MaskReg scaleMask = UpdateMask<float>(scaleMaskLength);
    MaskReg invMask = UpdateMask<float>(invMaskLength);
    MaskReg hasMantissa;
    UnalignRegForStore unaligned;
    __ubuf__ float* maxAddr = reinterpret_cast<__ubuf__ float*>(scaleAddr);
    if constexpr (prepareScale1) {
        if constexpr (IsSameType<T1, fp8_e5m2_t>::value) {
            Duplicate(coeff, SwigluGroupQuant::INV_FP8_E5M2_MAX_VALUE, allF32);
        } else {
            Duplicate(coeff, SwigluGroupQuant::INV_FP8_E4M3_MAX_VALUE, allF32);
        }
        Duplicate(oneU32, static_cast<uint32_t>(1), allF32);
        Duplicate(zeroU32, static_cast<uint32_t>(0), allF32);
        Duplicate(mantissaMask, SwigluGroupQuant::FAST_LOG_AND_VALUE2, scaleMask);
        Duplicate(exponentMask, SwigluGroupQuant::FAST_LOG_AND_VALUE1, scaleMask);
        Duplicate(bias127, static_cast<int32_t>(127), scaleMask);
    }

    for (uint16_t row = 0; row < rows; ++row) {
        if constexpr (hasWeight) {
            LoadWeight<TW>(weight, weightPacked, weightAddr + row, allF32);
        }
        for (uint16_t loop = 0; loop < loopCount; ++loop) {
            LoadInput<T0>(aPacked, a0, a1, aAddr + row * colAlignT + loop * vlLen, allB16);
            LoadInput<T0>(bPacked, b0, b1, bAddr + row * colAlignT + loop * vlLen, allB16);
            ActivationWithAttrs<T0, hasClamp>(y0Layout, a0, b0, tmp, allF32, clampLimit, alpha, bias);
            ActivationWithAttrs<T0, hasClamp>(y1Layout, a1, b1, tmp, allF32, clampLimit, alpha, bias);
            // yOrigin is the activation result before applying the row weight.
            if constexpr (outputOrigin) {
                Interleave(y0, y1, y0Layout, y1Layout);
                StoreInput<T0>(originAddr, y0, allF32,
                               row * colAlignT + 2 * loop * SwigluGroupQuant::VL_FP32);
                StoreInput<T0>(originAddr, y1, allF32,
                               row * colAlignT + (2 * loop + 1) * SwigluGroupQuant::VL_FP32);
            }
            if constexpr (hasWeight) {
                ApplyWeight<T0, true>(y0Layout, weight, allF32);
                ApplyWeight<T0, true>(y1Layout, weight, allF32);
            }
            Interleave(y0, y1, y0Layout, y1Layout);
            SwigluGroupQuant::StoreOutputData<float>(uAddr, y0, allF32,
                                                     row * colAlignFloat + 2 * loop * SwigluGroupQuant::VL_FP32);
            SwigluGroupQuant::StoreOutputData<float>(uAddr, y1, allF32,
                                                     row * colAlignFloat + (2 * loop + 1) * SwigluGroupQuant::VL_FP32);

            if constexpr (prepareScale1) {
                ReduceMxAmax(scale, y0Layout, y1Layout, allF32, scaleMask);
                if constexpr (batchScale) {
                    // Collect compact maxima, then process 64 scales per VF iteration.
                    StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(maxAddr, scale, unaligned, 4);
                } else {
                    EncodeMxScale((RegTensor<uint32_t>&)encoded, (RegTensor<uint32_t>&)invScale,
                                  scale, coeff, scaleMask);
                    Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(encodedU16, (RegTensor<uint32_t>&)encoded);
                    Pack<uint8_t, uint16_t, HighLowPart::LOWEST>(encodedU8, encodedU16);
                    StoreUnAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(scaleAddr, encodedU8, unaligned,
                                                                         loop + 1 == loopCount ? scaleStoreCount : 4);

                    Interleave(invScale0, invScale1, invScale, invScale);
                    Interleave(invScale1, invScale, invScale0, invScale0);
                    SwigluGroupQuant::StoreOutputData<float>(invScaleAddr, invScale1, invMask,
                                                             row * invScaleAlign + loop * 16);
                }
            }
        }
        if constexpr (prepareScale1) {
            if constexpr (batchScale) {
                StoreUnAlignPost(maxAddr, unaligned, 0);
            } else {
                StoreUnAlignPost(scaleAddr, unaligned, 0);
            }
        }
    }
}

__simd_vf__ inline void BatchScaleVf(__ubuf__ float* maxAddr, __ubuf__ uint8_t* scaleAddr,
                                   __ubuf__ float* invAddr, uint32_t count, uint32_t coefficient)
{
    RegTensor<float> value;
    RegTensor<uint32_t> coeff;
    RegTensor<uint32_t> exponent;
    RegTensor<uint32_t> mantissa;
    RegTensor<uint32_t> one;
    RegTensor<uint32_t> zero;
    RegTensor<uint32_t> mantissaMask;
    RegTensor<uint32_t> increment;
    RegTensor<uint32_t> encoded;
    RegTensor<uint32_t> inverse;
    RegTensor<uint32_t> bias254;
    RegTensor<uint32_t> exponentMask;
    RegTensor<uint8_t> packed8;
    RegTensor<uint16_t> packed16;
    RegTensor<float> inv0;
    RegTensor<float> inv1;
    RegTensor<float> expanded0;
    RegTensor<float> expanded1;
    RegTensor<float> expanded2;
    RegTensor<float> expanded3;
    MaskReg all = CreateMask<float, MaskPattern::ALL>();
    MaskReg nonzero;
    UnalignRegForStore output;
    Duplicate(coeff, coefficient, all);
    Duplicate(one, static_cast<uint32_t>(1), all);
    Duplicate(zero, static_cast<uint32_t>(0), all);
    Duplicate(mantissaMask, static_cast<uint32_t>(0x007fffff), all);
    Duplicate(bias254, static_cast<uint32_t>(254), all);
    Duplicate(exponentMask, static_cast<uint32_t>(0xff), all);
    uint32_t remaining = count;
    uint32_t remainingInv = count * 4;
    const uint16_t loops = (count + 63) / 64;
    for (uint16_t loop = 0; loop < loops; ++loop) {
        const uint32_t valid = remaining < 64 ? remaining : 64;
        MaskReg mask = UpdateMask<float>(remaining);
        LoadAlign(value, maxAddr + loop * 64);
        // Input is compact float maxima, output contracts to bytes at the same base.
        // Flush the load before overwriting any part of that source region.
        LocalMemBar<MemType::VEC_LOAD, MemType::VEC_STORE>();
        EncodeMxScale(encoded, inverse, value, coeff, mask);
        Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(packed16, encoded);
        Pack<uint8_t, uint16_t, HighLowPart::LOWEST>(packed8, packed16);
        StoreUnAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(scaleAddr, packed8, output, valid);
        Interleave(inv0, inv1, (RegTensor<float>&)inverse, (RegTensor<float>&)inverse);
        Interleave(expanded0, expanded1, inv0, inv0);
        Interleave(expanded2, expanded3, inv1, inv1);
        MaskReg m0 = UpdateMask<float>(remainingInv);
        MaskReg m1 = UpdateMask<float>(remainingInv);
        MaskReg m2 = UpdateMask<float>(remainingInv);
        MaskReg m3 = UpdateMask<float>(remainingInv);
        StoreAlign(invAddr + loop * 256, expanded0, m0);
        StoreAlign(invAddr + loop * 256 + 64, expanded1, m1);
        StoreAlign(invAddr + loop * 256 + 128, expanded2, m2);
        StoreAlign(invAddr + loop * 256 + 192, expanded3, m3);
    }
    StoreUnAlignPost(scaleAddr, output, 0);
}

template <typename T0, typename T1, typename TW, bool hasClamp, bool hasWeight, bool prepareScale1 = true,
          bool outputOrigin = false>
__aicore__ inline void PrepareUAndScale1(const LocalTensor<float>& u, const LocalTensor<uint8_t>& scale,
                                         const LocalTensor<float>& invScale, const LocalTensor<T0>& a,
                                         const LocalTensor<T0>& b, const LocalTensor<TW>& weight, float clampLimit,
                                         float alpha, float bias, uint16_t rows, uint32_t storageCols,
                                         uint32_t validCols, __ubuf__ T0* originAddr = nullptr)
{
    const uint16_t vlLen = SwigluGroupQuant::REPEAT_SIZE / sizeof(T0);
    // Only valid vector segments produce U/scale data.  The final unaligned
    // store count is local to the tail segment, rather than the whole tile.
    const uint16_t loops = SwigluGroupQuant::CeilDiv(validCols, vlLen);
    const uint32_t colAlignT = SwigluGroupQuant::RoundUp<T0>(storageCols);
    const uint32_t colAlignFloat = SwigluGroupQuant::RoundUp<float>(storageCols);
    const uint32_t invScaleAlign = SwigluGroupQuant::RoundUp<float>(SwigluGroupQuant::CeilDiv(storageCols, 8));
    const uint32_t tailCols = validCols - static_cast<uint32_t>(loops - 1) * vlLen;
    const uint32_t scaleStoreCount = 2 * SwigluGroupQuant::CeilDiv(tailCols, 64);
    if constexpr (prepareScale1) {
        if (validCols == storageCols) {
            AscendC::VF_CALL<PrepareUAndScale1Vf<T0, T1, TW, hasClamp, hasWeight, true, outputOrigin, true>>(
                (__ubuf__ float*)u.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
                (__ubuf__ float*)invScale.GetPhyAddr(), (__ubuf__ T0*)a.GetPhyAddr(), (__ubuf__ T0*)b.GetPhyAddr(),
                hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, clampLimit, alpha, bias, rows, loops,
                colAlignT, colAlignFloat, invScaleAlign, vlLen, scaleStoreCount, originAddr);
            constexpr uint32_t coefficient = IsSameType<T1, fp8_e5m2_t>::value ?
                SwigluGroupQuant::INV_FP8_E5M2_MAX_VALUE : SwigluGroupQuant::INV_FP8_E4M3_MAX_VALUE;
            AscendC::VF_CALL<BatchScaleVf>((__ubuf__ float*)scale.GetPhyAddr(),
                (__ubuf__ uint8_t*)scale.GetPhyAddr(), (__ubuf__ float*)invScale.GetPhyAddr(),
                rows * storageCols / 32, coefficient);
            return;
        }
    }
    AscendC::VF_CALL<PrepareUAndScale1Vf<T0, T1, TW, hasClamp, hasWeight, prepareScale1, outputOrigin, false>>(
        (__ubuf__ float*)u.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(), (__ubuf__ float*)invScale.GetPhyAddr(),
        (__ubuf__ T0*)a.GetPhyAddr(), (__ubuf__ T0*)b.GetPhyAddr(),
        hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, clampLimit, alpha, bias, rows, loops, colAlignT,
        colAlignFloat, invScaleAlign, vlLen, scaleStoreCount, originAddr);
}

} // namespace SwigluGroupQuantWithAttrs

#endif // OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_COMMON_H
