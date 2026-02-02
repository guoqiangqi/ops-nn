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
 * \file ada_layer_norm_common.h
 * \brief
 */
#ifndef ADA_LAYER_NORM_COMMON_H
#define ADA_LAYER_NORM_COMMON_H

#include "../ada_layer_norm_util.h"

namespace AdaLayerNormNS {
using namespace AscendC;
using namespace AscendC::MicroAPI;

constexpr int32_t DOUBLE_BUFFER = 2;
constexpr int32_t WELFORD_COUNT = 5120;
constexpr uint16_t V_LENGTH = VECTOR_REG_WIDTH / sizeof(float);
constexpr uint16_t TWO_V_LENGTH = V_LENGTH << 1;
constexpr float FACTOR_FP8_E5M2 = 1.0f / 57344.0f;
constexpr float FACTOR_FP8_E4M3FN = 1.0f / 448.0f;
constexpr float FACTOR_HIFLOAT8 = 1.0f / 32768.0f;

constexpr CastTrait castTraitB16ToB32 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr CastTrait castTraitB32ToB16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait castTraitF32ToI16 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait castTraitI16ToF16 = {
    RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};
constexpr CastTrait castTraitF16ToI8 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_TRUNC};
constexpr CastTrait castTraitF32Tofp8 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr CastTrait castTraitF32Toh8 = {
    RegLayout::ZERO, SatMode::NO_SAT, MaskMergeMode::ZEROING, RoundMode::CAST_ROUND};

constexpr LayerNormConfig hasGammaBetaConfig = {false, false, false};
constexpr LayerNormConfig hasGammaNoBetaConfig = {true, false, false};
constexpr LayerNormConfig noGammaHasBetaConfig = {false, true, false};
constexpr LayerNormConfig noGammaNoBetaConfig = {true, true, false};

constexpr NormalizeConfig hasGammaBetaNormalizeConfig = {ReducePattern::AR, -1, false, false, false};
constexpr NormalizeConfig hasGammaNoBetaNormalizeConfig = {ReducePattern::AR, -1, true, false, false};
constexpr NormalizeConfig noGammaHasBetaNormalizeConfig = {ReducePattern::AR, -1, false, true, false};
constexpr NormalizeConfig noGammaNoBetaNormalizeConfig = {ReducePattern::AR, -1, true, true, false};

template <typename T>
__simd_callee__ inline void LoadTensor(RegTensor<float>& dst, __ubuf__ T* srcAddr, MaskReg& pregLoop)
{
    if constexpr (std::is_same_v<T, float>) {
        DataCopy(dst, srcAddr);
    } else {
        RegTensor<T> tmpFp16;
        DataCopy<T, LoadDist::DIST_UNPACK_B16>(tmpFp16, srcAddr);
        Cast<float, T, castTraitB16ToB32>(dst, tmpFp16, pregLoop);
    }
}

template <typename T>
__simd_callee__ inline void CopyToTensor(__ubuf__ T* dstAddr, RegTensor<float>& src, MaskReg& pregLoop)
{
    if constexpr (std::is_same_v<T, float>) {
        DataCopy(dstAddr, src, pregLoop);
    } else {
        RegTensor<T> tmpFp16;
        Cast<T, float, castTraitB32ToB16>(tmpFp16, src, pregLoop);
        DataCopy<T, StoreDist::DIST_PACK_B32>(dstAddr, tmpFp16, pregLoop);
    }
}

template <typename T>
__aicore__ inline float GetQuantFactor()
{
    if constexpr (std::is_same_v<T, hifloat8_t>) {
        return FACTOR_HIFLOAT8;
    } else if constexpr (std::is_same_v<T, fp8_e4m3fn_t>) {
        return FACTOR_FP8_E4M3FN;
    } else if constexpr (std::is_same_v<T, fp8_e5m2_t>) {
        return FACTOR_FP8_E5M2;
    } else {
        return FACTOR_INT8;
    }
}

template <typename T, typename OUT_DTYPE, uint8_t OP_CODE, bool hasSmooth>
__simd_vf__ inline void WelfordAdaptionVF(uint16_t colLoopTimes, uint16_t tailLoopTimes, uint32_t rightLength,
    __ubuf__ float* normAddr, __ubuf__ T* scaleAddr, __ubuf__ T* shiftAddr, __ubuf__ T* smoothAddr,
    __ubuf__ float* maxTmpAddr, __ubuf__ OUT_DTYPE* outAddr)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> scale1;
    RegTensor<float> scale2;
    RegTensor<float> shift1;
    RegTensor<float> shift2;
    RegTensor<float> tmpMax;

    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;
    if constexpr (OP_CODE == QUANT_OP_CODE) {
        DataCopy<float, LoadDist::DIST_BRC_B32>(tmpMax, maxTmpAddr);
    }
    for (uint16_t j = 0; j < colLoopTimes;j ++) {
        pregLoop = UpdateMask<float>(rightLength);
        DataCopy(x1, normAddr + j * TWO_V_LENGTH);
        DataCopy(x2, normAddr + j * TWO_V_LENGTH + V_LENGTH);
        LoadTensor(scale1, scaleAddr + j * TWO_V_LENGTH, pregFull);
        LoadTensor(scale2, scaleAddr + j * TWO_V_LENGTH + V_LENGTH, pregLoop);
        LoadTensor(shift1, shiftAddr + j * TWO_V_LENGTH, pregFull);
        LoadTensor(shift2, shiftAddr + j * TWO_V_LENGTH + V_LENGTH, pregLoop);
        Adds(scale1, scale1, 1.0f, pregFull);
        Adds(scale2, scale2, 1.0f, pregLoop);
        FusedMulDstAdd(x1, scale1, shift1, pregFull);
        FusedMulDstAdd(x2, scale2, shift2, pregLoop);
        if constexpr (OP_CODE == QUANT_OP_CODE) {
            if constexpr (hasSmooth) {
                RegTensor<float> smooth1;
                RegTensor<float> smooth2;
                LoadTensor(smooth1, smoothAddr + j * TWO_V_LENGTH, pregFull);
                LoadTensor(smooth2, smoothAddr + j * TWO_V_LENGTH + V_LENGTH, pregLoop);
                Mul(x1, x1, smooth1, pregFull);
                Mul(x2, x2, smooth2, pregLoop);
            }
            CopyToTensor(outAddr + j * TWO_V_LENGTH, x1, pregFull);
            CopyToTensor(outAddr + j * TWO_V_LENGTH + V_LENGTH, x2, pregLoop);
            Abs(x1, x1, pregFull);
            Abs(x2, x2, pregLoop);
            Max(x1, x1, x2, pregFull);
            Max(tmpMax, tmpMax, x1, pregFull);
        } else {
            CopyToTensor(outAddr + j * TWO_V_LENGTH, x1, pregFull);
            CopyToTensor(outAddr + j * TWO_V_LENGTH + V_LENGTH, x2, pregLoop);
        }
    }
    for (uint16_t j = 0; j < tailLoopTimes; j ++) {
        pregLoop = UpdateMask<float>(rightLength);
        DataCopy(x1, normAddr + colLoopTimes * TWO_V_LENGTH);
        LoadTensor(scale1, scaleAddr + colLoopTimes * TWO_V_LENGTH, pregLoop);
        LoadTensor(shift1, shiftAddr + colLoopTimes * TWO_V_LENGTH, pregLoop);
        Adds(scale1, scale1, 1.0f, pregLoop);
        FusedMulDstAdd(x1, scale1, shift1, pregLoop);
        if constexpr (OP_CODE == QUANT_OP_CODE) {
            if constexpr (hasSmooth) {
                RegTensor<float> smooth1;
                LoadTensor(smooth1, smoothAddr + colLoopTimes * TWO_V_LENGTH, pregLoop);
                Mul(x1, x1, smooth1, pregLoop);
            }
            CopyToTensor(outAddr + colLoopTimes * TWO_V_LENGTH, x1, pregLoop);
            Abs(x1, x1, pregLoop);
            Max(tmpMax, tmpMax, x1, pregFull);
        } else {
            CopyToTensor(outAddr + colLoopTimes * TWO_V_LENGTH, x1, pregLoop);
        }
    }
    if constexpr (OP_CODE == QUANT_OP_CODE) {
        ReduceMax(tmpMax, tmpMax, pregFull);
        DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(maxTmpAddr, tmpMax, pregMerge);
    }
}

template <typename T, typename OUT_DTYPE, uint8_t OP_CODE, bool hasSmooth>
__simd_vf__ inline void AdaptionVF(uint16_t rowLoopTimes, uint16_t tailLoopTimes, uint16_t colLoopTimes, uint32_t hiddenDim, 
    uint32_t hiddenDimCeil, float quantFactor, __ubuf__ float* normAddr, __ubuf__ T* scaleAddr, __ubuf__ T* shiftAddr, 
    __ubuf__ T* smoothAddr, __ubuf__ OUT_DTYPE* outAddr, __ubuf__ float* quantScaleAddr)
{
    __ubuf__ float* normAddr2 = normAddr + rowLoopTimes * hiddenDimCeil;
    __ubuf__ OUT_DTYPE* outAddr2 = outAddr + rowLoopTimes * hiddenDimCeil;
    __ubuf__ T* scaleAddr2 = scaleAddr + rowLoopTimes * hiddenDimCeil;
    __ubuf__ T* shiftAddr2 = shiftAddr + rowLoopTimes * hiddenDimCeil;

    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> scale1;
    RegTensor<float> scale2;
    RegTensor<float> shift1;
    RegTensor<float> shift2;
    RegTensor<float> tmpMax1;
    RegTensor<float> tmpMax2;
    RegTensor<float> quantScale1;
    RegTensor<float> quantScale2;

    MaskReg pregFull = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    MaskReg pregLoop;
    for (uint16_t i = 0; i < rowLoopTimes; i++) {
        uint32_t sreg = hiddenDim;
        if constexpr (OP_CODE == QUANT_OP_CODE) {
            Duplicate(tmpMax1, 0.0f, pregFull);
            Duplicate(tmpMax2, 0.0f, pregFull);
        }
        for (uint16_t j = 0; j < colLoopTimes;j ++) {
            pregLoop = UpdateMask<float>(sreg);
            DataCopy(x1, normAddr + j * V_LENGTH);
            DataCopy(x2, normAddr2 + j * V_LENGTH);
            LoadTensor(scale1, scaleAddr + j * V_LENGTH, pregLoop);
            LoadTensor(scale2, scaleAddr2 + j * V_LENGTH, pregLoop);
            LoadTensor(shift1, shiftAddr + j * V_LENGTH, pregLoop);
            LoadTensor(shift2, shiftAddr2 + j * V_LENGTH, pregLoop);
            Adds(scale1, scale1, 1.0f, pregLoop);
            Adds(scale2, scale2, 1.0f, pregLoop);
            FusedMulDstAdd(x1, scale1, shift1, pregLoop);
            FusedMulDstAdd(x2, scale2, shift2, pregLoop);
            if constexpr (OP_CODE == BASE_V2_OP_CODE) {
                CopyToTensor(outAddr + j * V_LENGTH, x1, pregLoop);
                CopyToTensor(outAddr2 + j * V_LENGTH, x2, pregLoop);
            } else {
                if constexpr (hasSmooth) {
                    RegTensor<float> smooth;
                    LoadTensor(smooth, smoothAddr + j * V_LENGTH, pregLoop);
                    Mul(x1, x1, smooth, pregLoop);
                    Mul(x2, x2, smooth, pregLoop);
                }
                CopyToTensor(outAddr + j * V_LENGTH, x1, pregLoop);
                CopyToTensor(outAddr2 + j * V_LENGTH, x2, pregLoop);
                Abs(x1, x1, pregLoop);
                Abs(x2, x2, pregLoop);
                Max(tmpMax1, tmpMax1, x1, pregFull);
                Max(tmpMax2, tmpMax2, x2, pregFull);
            }
            normAddr += hiddenDimCeil;
            normAddr2 += hiddenDimCeil;
            scaleAddr += hiddenDimCeil;
            scaleAddr2 += hiddenDimCeil;
            shiftAddr += hiddenDimCeil;
            shiftAddr2 += hiddenDimCeil;
            outAddr += hiddenDimCeil;
            outAddr2 += hiddenDimCeil;
        }
        if constexpr (OP_CODE == QUANT_OP_CODE) {
            ReduceMax(quantScale1, tmpMax1, pregFull);
            ReduceMax(quantScale2, tmpMax2, pregFull);
            Muls(quantScale1, quantScale1, quantFactor, pregMerge);
            Muls(quantScale2, quantScale2, quantFactor, pregMerge);
            // 拷出量化系数
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(quantScaleAddr + i, quantScale1, pregMerge);
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(quantScaleAddr + i + rowLoopTimes, quantScale2, pregMerge);
        }
    }

    for (uint16_t i = 0; i < tailLoopTimes; i++) {
        uint32_t sreg = hiddenDim;
        if constexpr (OP_CODE == QUANT_OP_CODE) {
            Duplicate(tmpMax1, 0.0f, pregFull);
        }
        for (uint16_t j = 0; j < colLoopTimes;j ++) {
            pregLoop = UpdateMask<float>(sreg);
            DataCopy(x1, normAddr2 + j * V_LENGTH);
            LoadTensor(scale1, scaleAddr2 + j * V_LENGTH, pregLoop);
            LoadTensor(shift1, shiftAddr2 + j * V_LENGTH, pregLoop);
            Adds(scale1, scale1, 1.0f, pregLoop);
            FusedMulDstAdd(x1, scale1, shift1, pregLoop);
            if constexpr (OP_CODE == BASE_V2_OP_CODE) {
                CopyToTensor(outAddr2 + j * V_LENGTH, x1, pregLoop);
            } else {
                if constexpr (hasSmooth) {
                    RegTensor<float> smooth;
                    LoadTensor(smooth, smoothAddr + j * V_LENGTH, pregLoop);
                    Mul(x1, x1, smooth, pregLoop);
                }
                CopyToTensor(outAddr2 + j * V_LENGTH, x1, pregLoop);
                Abs(x1, x1, pregLoop);
                Max(tmpMax1, tmpMax1, x1, pregFull);
            }
        }
        if constexpr (OP_CODE == QUANT_OP_CODE) {
            ReduceMax(quantScale1, tmpMax1, pregFull);
            Muls(quantScale1, quantScale1, quantFactor, pregMerge);
            // 拷出量化系数
            DataCopy<float, StoreDist::DIST_FIRST_ELEMENT_B32>(quantScaleAddr + rowLoopTimes + rowLoopTimes, quantScale1, pregMerge);
        }
    }
}

template <typename OUT_DTYPE, typename Y>
__simd_vf__ inline void QuantVF(uint16_t rowLoopTimes, uint16_t tailLoopTimes, uint16_t colLoopTimes, uint32_t hiddenDim, 
    uint32_t hiddenDimCeil, uint32_t outIntCeil, __ubuf__ OUT_DTYPE* outAddr, __ubuf__ Y* quantOutAddr, __ubuf__ float* quantScaleAddr)
{
    __ubuf__ OUT_DTYPE* outAddr2 = outAddr + rowLoopTimes * hiddenDimCeil;
    __ubuf__ Y* quantOutAddr2 = quantOutAddr + rowLoopTimes * outIntCeil;

    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> quantScale1;
    RegTensor<float> quantScale2;
    RegTensor<int16_t> y1Int16;
    RegTensor<int16_t> y2Int16;
    RegTensor<half> y1Fp16;
    RegTensor<half> y2Fp16;
    RegTensor<Y> y1;
    RegTensor<Y> y2;

    MaskReg pregLoop;
    for (uint16_t i = 0; i < rowLoopTimes; i++) {
        DataCopy<float, LoadDist::DIST_BRC_B32>(quantScale1, quantScaleAddr + i);
        DataCopy<float, LoadDist::DIST_BRC_B32>(quantScale2, quantScaleAddr + i + rowLoopTimes);
        uint32_t sreg = hiddenDim;
        for (uint16_t j = 0; j < colLoopTimes;j ++) {
            pregLoop = UpdateMask<float>(sreg);
            DataCopy(x1, outAddr + j * V_LENGTH);
            DataCopy(x2, outAddr2 + j * V_LENGTH);
            Div(x1, x1, quantScale1, pregLoop);
            Div(x2, x2, quantScale2, pregLoop);
            if constexpr (std::is_same_v<Y, hifloat8_t>) {
                Cast<Y, float, castTraitF32Toh8>(y1, x1, pregLoop);
                Cast<Y, float, castTraitF32Toh8>(y2, x2, pregLoop);
            } else if constexpr (std::is_same_v<Y, int8_t>) {
                Cast<int16_t, float, castTraitF32ToI16>(y1Int16, x1, pregLoop);
                Cast<int16_t, float, castTraitF32ToI16>(y2Int16, x2, pregLoop);
                Cast<half, int16_t, castTraitI16ToF16>(y1Fp16, y1Int16, pregLoop);
                Cast<half, int16_t, castTraitI16ToF16>(y2Fp16, y2Int16, pregLoop);
                Cast<Y, half, castTraitF16ToI8>(y1, y1Fp16, pregLoop);
                Cast<Y, half, castTraitF16ToI8>(y2, y2Fp16, pregLoop);
            } else {
                Cast<Y, float, castTraitF32Tofp8>(y1, x1, pregLoop);
                Cast<Y, float, castTraitF32Tofp8>(y2, x2, pregLoop);
            }
            DataCopy<Y, StoreDist::DIST_PACK4_B32>(quantOutAddr + j * V_LENGTH, y1, pregLoop);
            DataCopy<Y, StoreDist::DIST_PACK4_B32>(quantOutAddr2 + j * V_LENGTH, y2, pregLoop);
        }
        outAddr += hiddenDimCeil;
        outAddr2 += hiddenDimCeil;
        quantOutAddr += outIntCeil;
        quantOutAddr2 += outIntCeil;
    }

    for (uint16_t i = 0; i < tailLoopTimes; i++) {
        DataCopy<float, LoadDist::DIST_BRC_B32>(quantScale1, quantScaleAddr + rowLoopTimes + rowLoopTimes);
        uint32_t sreg = hiddenDim;
        for (uint16_t j = 0; j < colLoopTimes;j ++) {
            pregLoop = UpdateMask<float>(sreg);
            DataCopy(x1, outAddr2 + j * V_LENGTH);
            Div(x1, x1, quantScale1, pregLoop);
            if constexpr (std::is_same_v<Y, hifloat8_t>) {
                Cast<Y, float, castTraitF32Toh8>(y1, x1, pregLoop);
            } else if constexpr (std::is_same_v<Y, int8_t>) {
                Cast<int16_t, float, castTraitF32ToI16>(y1Int16, x1, pregLoop);
                Cast<half, int16_t, castTraitI16ToF16>(y1Fp16, y1Int16, pregLoop);
                Cast<Y, half, castTraitF16ToI8>(y1, y1Fp16, pregLoop);
            } else {
                Cast<Y, float, castTraitF32Tofp8>(y1, x1, pregLoop);
            }
            DataCopy<Y, StoreDist::DIST_PACK4_B32>(quantOutAddr2 + j * V_LENGTH, y1, pregLoop);
        }
    }
}

} // namespace AdaLayerNormNS

#endif // ADA_LAYER_NORM_COMMON_H
