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
 * \file swiglu_group_quant_with_dual_axis_prepare.h
 * \brief ClippedSwiGLU activation and route 1 scale preparation for the dual-axis kernel.
 */

#ifndef OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_PREPARE_H
#define OPS_NN_SWIGLU_GROUP_QUANT_WITH_DUAL_AXIS_PREPARE_H

#include "swiglu_group_quant_with_dual_axis_common.h"

namespace SwigluGroupQuantWithDualAxisKernel {
using namespace AscendC;
using namespace AscendC::Reg;
using namespace SwigluGroupQuantWithAttrs;

template <typename T0, typename T1, typename TW, bool hasClamp, bool hasWeight, bool batchScale,
          bool storeQuantInput>
__simd_vf__ inline void PrepareActivationAndScale1Vf(
    __ubuf__ T0* activationAddr, __ubuf__ uint8_t* scaleAddr, __ubuf__ float* invScaleAddr,
    __ubuf__ T0* aAddr, __ubuf__ T0* bAddr, __ubuf__ TW* weightAddr, float clampLimit, float alpha, float bias,
    uint16_t rows, uint16_t loopCount, uint32_t colAlignT, uint32_t invScaleAlign, uint16_t vlLen,
    uint32_t scaleStoreCount)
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
    RegTensor<float> max0;
    RegTensor<float> max1;
    RegTensor<float> maxLayout0;
    RegTensor<float> maxLayout1;
    RegTensor<float> scale;
    RegTensor<float> invScale;
    RegTensor<float> invScale0;
    RegTensor<float> invScale1;
    RegTensor<float> one;
    RegTensor<float> tmp;
    RegTensor<uint32_t> coeff;
    RegTensor<uint32_t> encoded;
    RegTensor<uint8_t> encodedU8;
    RegTensor<uint16_t> encodedU16;
    MaskReg allF32 = CreateMask<float, MaskPattern::ALL>();
    MaskReg allB16 = CreateMask<T0, MaskPattern::ALL>();
    uint32_t scaleMaskLength = (SwigluGroupQuant::REPEAT_SIZE / sizeof(T0)) / 32;
    uint32_t invMaskLength = 4 * scaleMaskLength;
    MaskReg scaleMask = UpdateMask<float>(scaleMaskLength);
    MaskReg invMask = UpdateMask<float>(invMaskLength);
    UnalignRegForStore unaligned;
    __ubuf__ float* maxAddr = reinterpret_cast<__ubuf__ float*>(scaleAddr);
    Duplicate(one, 1.0f, allF32);
    if constexpr (IsSameType<T1, fp8_e5m2_t>::value) {
        Duplicate(coeff, SwigluGroupQuant::INV_FP8_E5M2_MAX_VALUE, allF32);
    } else {
        Duplicate(coeff, SwigluGroupQuant::INV_FP8_E4M3_MAX_VALUE, allF32);
    }

    for (uint16_t row = 0; row < rows; ++row) {
        if constexpr (hasWeight) {
            if constexpr (IsSameType<TW, float>::value) {
                LoadAlign<float, LoadDist::DIST_BRC_B32>(weight, weightAddr + row);
            } else {
                LoadAlign<TW, LoadDist::DIST_BRC_B16>(weightPacked, weightAddr + row);
                Cast<float, TW, SwigluGroupQuant::traitB16ToB32Layout0>(weight, weightPacked, allF32);
            }
        }
        for (uint16_t loop = 0; loop < loopCount; ++loop) {
            LoadAlign(aPacked, aAddr + row * colAlignT + loop * vlLen);
            LoadAlign(bPacked, bAddr + row * colAlignT + loop * vlLen);
            Cast<float, T0, SwigluGroupQuant::traitB16ToB32Layout0>(a0, aPacked, allB16);
            Cast<float, T0, SwigluGroupQuant::traitB16ToB32Layout1>(a1, aPacked, allB16);
            Cast<float, T0, SwigluGroupQuant::traitB16ToB32Layout0>(b0, bPacked, allB16);
            Cast<float, T0, SwigluGroupQuant::traitB16ToB32Layout1>(b1, bPacked, allB16);
            ActivationWithAttrs<T0, hasClamp>(y0Layout, a0, b0, tmp, one, allF32, clampLimit, alpha, bias);
            ActivationWithAttrs<T0, hasClamp>(y1Layout, a1, b1, tmp, one, allF32, clampLimit, alpha, bias);
            if constexpr (!storeQuantInput) {
                Interleave(y0, y1, y0Layout, y1Layout);
                SwigluGroupQuant::StoreOutputData<T0>(activationAddr, y0, allF32,
                    row * colAlignT + 2 * loop * SwigluGroupQuant::VL_FP32);
                SwigluGroupQuant::StoreOutputData<T0>(activationAddr, y1, allF32,
                    row * colAlignT + (2 * loop + 1) * SwigluGroupQuant::VL_FP32);
            }
            if constexpr (hasWeight) {
                Mul(y0Layout, y0Layout, weight, allF32);
                Mul(y1Layout, y1Layout, weight, allF32);
                RoundToInput<T0>(y0Layout, allF32);
                RoundToInput<T0>(y1Layout, allF32);
            }
            if constexpr (storeQuantInput) {
                Interleave(y0, y1, y0Layout, y1Layout);
                SwigluGroupQuant::StoreOutputData<T0>(activationAddr, y0, allF32,
                    row * colAlignT + 2 * loop * SwigluGroupQuant::VL_FP32);
                SwigluGroupQuant::StoreOutputData<T0>(activationAddr, y1, allF32,
                    row * colAlignT + (2 * loop + 1) * SwigluGroupQuant::VL_FP32);
            }
            Abs(y0Layout, y0Layout, allF32);
            Abs(y1Layout, y1Layout, allF32);
            Max(max0, y0Layout, y1Layout, allF32);
            ReduceDataBlock<ReduceType::MAX>(max1, max0, allF32);
            DeInterleave(maxLayout0, maxLayout1, max1, max1);
            Max(scale, maxLayout0, maxLayout1, scaleMask);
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
                SwigluGroupQuant::StoreOutputData<float>(invScaleAddr, invScale1, invMask,
                                                         row * invScaleAlign + loop * 16);
            }
        }
        if constexpr (batchScale) {
            StoreUnAlignPost(maxAddr, unaligned, 0);
        } else {
            StoreUnAlignPost(scaleAddr, unaligned, 0);
        }
    }
}

template <typename T0, typename T1, typename TW, bool hasClamp, bool hasWeight, bool storeQuantInput = false>
__aicore__ inline void PrepareActivationAndScale1(
    const LocalTensor<T0>& activation, const LocalTensor<uint8_t>& scale, const LocalTensor<float>& invScale,
    const LocalTensor<T0>& a, const LocalTensor<T0>& b, const LocalTensor<TW>& weight, float clampLimit, float alpha,
    float bias, uint16_t rows, uint32_t storageCols, uint32_t validCols)
{
    const uint16_t vlLen = SwigluGroupQuant::REPEAT_SIZE / sizeof(T0);
    const uint16_t loops = SwigluGroupQuant::CeilDiv(validCols, vlLen);
    const uint32_t colAlignT = SwigluGroupQuant::RoundUp<T0>(storageCols);
    const uint32_t invScaleAlign = SwigluGroupQuant::RoundUp<float>(SwigluGroupQuant::CeilDiv(storageCols, 8));
    const uint32_t tailCols = validCols - static_cast<uint32_t>(loops - 1) * vlLen;
    const uint32_t scaleStoreCount = 2 * SwigluGroupQuant::CeilDiv(tailCols, 64);
    if (validCols == storageCols) {
        AscendC::VF_CALL<PrepareActivationAndScale1Vf<T0, T1, TW, hasClamp, hasWeight, true, storeQuantInput>>(
            (__ubuf__ T0*)activation.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
            (__ubuf__ float*)invScale.GetPhyAddr(), (__ubuf__ T0*)a.GetPhyAddr(), (__ubuf__ T0*)b.GetPhyAddr(),
            hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, clampLimit, alpha, bias, rows, loops, colAlignT,
            invScaleAlign, vlLen, scaleStoreCount);
        constexpr uint32_t coefficient = IsSameType<T1, fp8_e5m2_t>::value ?
            SwigluGroupQuant::INV_FP8_E5M2_MAX_VALUE : SwigluGroupQuant::INV_FP8_E4M3_MAX_VALUE;
        AscendC::VF_CALL<BatchScaleVf>((__ubuf__ float*)scale.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
                                      (__ubuf__ float*)invScale.GetPhyAddr(), rows * storageCols / 32, coefficient);
        return;
    }
    AscendC::VF_CALL<PrepareActivationAndScale1Vf<T0, T1, TW, hasClamp, hasWeight, false, storeQuantInput>>(
        (__ubuf__ T0*)activation.GetPhyAddr(), (__ubuf__ uint8_t*)scale.GetPhyAddr(),
        (__ubuf__ float*)invScale.GetPhyAddr(), (__ubuf__ T0*)a.GetPhyAddr(), (__ubuf__ T0*)b.GetPhyAddr(),
        hasWeight ? (__ubuf__ TW*)weight.GetPhyAddr() : nullptr, clampLimit, alpha, bias, rows, loops, colAlignT,
        invScaleAlign, vlLen, scaleStoreCount);
}
} // namespace SwigluGroupQuantWithDualAxisKernel

#endif
