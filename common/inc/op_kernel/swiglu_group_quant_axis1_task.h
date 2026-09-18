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
 * \file swiglu_group_quant_axis1_task.h
 * \brief Shared first-axis tile task for single-axis mode 5 and dual-axis route 1.
 */

#ifndef OPS_NN_SWIGLU_GROUP_QUANT_AXIS1_TASK_H
#define OPS_NN_SWIGLU_GROUP_QUANT_AXIS1_TASK_H

#include "swiglu_group_quant_axis1_common.h"

namespace SwigluGroupQuantAxis1 {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr uint32_t AXIS1_BLOCK_SIZE = 32;
constexpr uint32_t AXIS1_REPEAT_SIZE = 256;
constexpr uint32_t AXIS1_VL_FP32 = 64;
constexpr uint32_t INV_FP8_E5M2_MAX_VALUE = 0x37924925U;
constexpr uint32_t INV_FP8_E4M3_MAX_VALUE = 0x3b124925U;

template <typename T>
__aicore__ inline uint32_t RoundUp(uint32_t value)
{
    constexpr uint32_t elementsPerBlock = AXIS1_BLOCK_SIZE / sizeof(T);
    return (value + elementsPerBlock - 1) / elementsPerBlock * elementsPerBlock;
}

__aicore__ inline uint32_t CeilDiv(uint32_t value, uint32_t divisor)
{
    return (value + divisor - 1) / divisor;
}

template <typename T0, typename T1, typename TW, bool hasClamp, bool hasWeight, bool outputOrigin, bool batchScale>
__simd_vf__ inline void PrepareUAndScaleVf(
    __ubuf__ float* uAddr, __ubuf__ uint8_t* scaleAddr, __ubuf__ float* invScaleAddr, __ubuf__ T0* aAddr,
    __ubuf__ T0* bAddr, __ubuf__ TW* weightAddr, __ubuf__ T0* originAddr, float clampLimit, float alpha, float bias,
    uint16_t rows, uint16_t loopCount, uint32_t colAlignT, uint32_t colAlignFloat, uint32_t invScaleAlign,
    uint16_t vlLen, uint32_t scaleStoreCount)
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
    RegTensor<uint32_t> encoded;
    RegTensor<uint8_t> encodedU8;
    RegTensor<uint16_t> encodedU16;
    MaskReg allF32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg allB16 = CreateMask<T0, MaskPattern::ALL>();
    uint32_t scaleMaskLength = (AXIS1_REPEAT_SIZE / sizeof(T0)) / 32;
    uint32_t invMaskLength = 4 * scaleMaskLength;
    MaskReg scaleMask = UpdateMask<float>(scaleMaskLength);
    MaskReg invMask = UpdateMask<float>(invMaskLength);
    UnalignRegForStore unaligned;
    __ubuf__ float* maxAddr = reinterpret_cast<__ubuf__ float*>(scaleAddr);
    if constexpr (IsSameType<T1, fp8_e5m2_t>::value) {
        Duplicate(coeff, INV_FP8_E5M2_MAX_VALUE, allF32);
    } else {
        Duplicate(coeff, INV_FP8_E4M3_MAX_VALUE, allF32);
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
            if constexpr (outputOrigin) {
                Interleave(y0, y1, y0Layout, y1Layout);
                StoreInput<T0>(originAddr, y0, allF32, row * colAlignT + 2 * loop * AXIS1_VL_FP32);
                StoreInput<T0>(originAddr, y1, allF32, row * colAlignT + (2 * loop + 1) * AXIS1_VL_FP32);
            }
            ApplyWeight<T0, hasWeight>(y0Layout, weight, allF32);
            ApplyWeight<T0, hasWeight>(y1Layout, weight, allF32);
            Interleave(y0, y1, y0Layout, y1Layout);
            StoreAlign(uAddr + row * colAlignFloat + 2 * loop * AXIS1_VL_FP32, y0, allF32);
            StoreAlign(uAddr + row * colAlignFloat + (2 * loop + 1) * AXIS1_VL_FP32, y1, allF32);

            ReduceMxAmax(scale, y0Layout, y1Layout, allF32, scaleMask);
            if constexpr (batchScale) {
                StoreUnAlign<float, PostLiteral::POST_MODE_UPDATE>(maxAddr, scale, unaligned, 4);
            } else {
                EncodeMxScale(encoded, (RegTensor<uint32_t>&)invScale, scale, coeff, scaleMask);
                Pack<uint16_t, uint32_t, HighLowPart::LOWEST>(encodedU16, encoded);
                Pack<uint8_t, uint16_t, HighLowPart::LOWEST>(encodedU8, encodedU16);
                StoreUnAlign<uint8_t, PostLiteral::POST_MODE_UPDATE>(
                    scaleAddr, encodedU8, unaligned, loop + 1 == loopCount ? scaleStoreCount : 4);
                Interleave(invScale0, invScale1, invScale, invScale);
                Interleave(invScale1, invScale, invScale0, invScale0);
                StoreAlign(invScaleAddr + row * invScaleAlign + loop * 16, invScale1, invMask);
            }
        }
        if constexpr (batchScale) {
            StoreUnAlignPost(maxAddr, unaligned, 0);
        } else {
            StoreUnAlignPost(scaleAddr, unaligned, 0);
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

template <typename T0, typename T1, typename TW, bool hasClamp, bool hasWeight, bool outputOrigin = false>
__aicore__ inline void PrepareUAndScale(
    const LocalTensor<float>& u, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
    const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<TW>& weight, float clampLimit, float alpha,
    float bias, uint16_t rows, uint32_t storageCols, uint32_t validCols, __ubuf__ T0* originAddr = nullptr)
{
    const uint16_t vlLen = AXIS1_REPEAT_SIZE / sizeof(T0);
    const uint16_t loops = CeilDiv(validCols, vlLen);
    const uint32_t colAlignT = RoundUp<T0>(storageCols);
    const uint32_t colAlignFloat = RoundUp<float>(storageCols);
    const uint32_t invScaleAlign = RoundUp<float>(CeilDiv(storageCols, 8));
    const uint32_t tailCols = validCols - static_cast<uint32_t>(loops - 1) * vlLen;
    const uint32_t scaleStoreCount = 2 * CeilDiv(tailCols, 64);
    if (validCols == storageCols) {
        AscendC::VF_CALL<PrepareUAndScaleVf<T0, T1, TW, hasClamp, hasWeight, outputOrigin, true>>(
            (__ubuf__ float*)u.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
            (__ubuf__ float*)invScale.GetPhyAddr(), (__ubuf__ T0*)a.GetPhyAddr(), (__ubuf__ T0*)b.GetPhyAddr(),
            hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr,
            outputOrigin ? originAddr : nullptr, clampLimit, alpha, bias, rows, loops,
            colAlignT, colAlignFloat, invScaleAlign, vlLen, scaleStoreCount);
        constexpr uint32_t coefficient = IsSameType<T1, fp8_e5m2_t>::value ? INV_FP8_E5M2_MAX_VALUE :
                                                                              INV_FP8_E4M3_MAX_VALUE;
        AscendC::VF_CALL<BatchScaleVf>((__ubuf__ float*)scale.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
                                      (__ubuf__ float*)invScale.GetPhyAddr(), rows * storageCols / 32, coefficient);
        return;
    }
    AscendC::VF_CALL<PrepareUAndScaleVf<T0, T1, TW, hasClamp, hasWeight, outputOrigin, false>>(
        (__ubuf__ float*)u.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
        (__ubuf__ float*)invScale.GetPhyAddr(), (__ubuf__ T0*)a.GetPhyAddr(), (__ubuf__ T0*)b.GetPhyAddr(),
        hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr,
        outputOrigin ? originAddr : nullptr, clampLimit, alpha, bias, rows, loops,
        colAlignT, colAlignFloat, invScaleAlign, vlLen, scaleStoreCount);
}

} // namespace SwigluGroupQuantAxis1

#endif // OPS_NN_SWIGLU_GROUP_QUANT_AXIS1_TASK_H
