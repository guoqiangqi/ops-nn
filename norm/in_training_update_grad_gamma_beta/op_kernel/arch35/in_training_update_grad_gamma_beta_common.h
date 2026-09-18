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
 * \file in_training_update_grad_gamma_beta_common.h
 * \brief RegBase helpers for stable FP32 axis-zero reduction.
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_COMMON_H_
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_COMMON_H_

#include "kernel_operator.h"

namespace NsINTrainingUpdateGradGammaBeta {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr uint32_t VL_FP32 = AscendC::VECTOR_REG_WIDTH / sizeof(float);
constexpr float MAX_FINITE_FP32 = 3.402823466e+38F;

__simd_vf__ inline void ZeroReductionState(__ubuf__ float* accumulator, __ubuf__ float* compensation,
                                           __ubuf__ float* magnitude, uint32_t count)
{
    const uint16_t loopCount = static_cast<uint16_t>((count + VL_FP32 - 1U) / VL_FP32);
    RegTensor<float> zero;
    MaskReg mask;
    uint32_t remaining = count;
    for (uint16_t index = 0U; index < loopCount; ++index) {
        mask = UpdateMask<float>(remaining);
        Duplicate(zero, 0.0F, mask);
        const uint32_t offset = static_cast<uint32_t>(index) * VL_FP32;
        StoreAlign(accumulator + offset, zero, mask);
        StoreAlign(compensation + offset, zero, mask);
        StoreAlign(magnitude + offset, zero, mask);
    }
}

__simd_vf__ inline void UpdateMagnitudeRows(const __ubuf__ float* input, __ubuf__ float* magnitude, uint32_t count,
                                            uint32_t rowPitchElements, uint16_t rowCount)
{
    const uint16_t loopCount = static_cast<uint16_t>((count + VL_FP32 - 1U) / VL_FP32);
    RegTensor<float> maxAbs;
    RegTensor<float> value;
    RegTensor<float> absValue;
    MaskReg mask;
    uint32_t remaining = count;
    __ubuf__ float* readableInput = const_cast<__ubuf__ float*>(input);
    for (uint16_t index = 0U; index < loopCount; ++index) {
        mask = UpdateMask<float>(remaining);
        const uint32_t offset = static_cast<uint32_t>(index) * VL_FP32;
        LoadAlign(maxAbs, magnitude + offset);
        for (uint16_t row = 0U; row < rowCount; ++row) {
            LoadAlign(value, readableInput + static_cast<uint32_t>(row) * rowPitchElements + offset);
            Abs(absValue, value, mask);
            Max(maxAbs, maxAbs, absValue, mask);
        }
        StoreAlign(magnitude + offset, maxAbs, mask);
    }
}

__simd_vf__ inline void AccumulateScaledRows(const __ubuf__ float* input, __ubuf__ float* accumulator,
                                             __ubuf__ float* compensation, const __ubuf__ float* magnitude,
                                             uint32_t count, uint32_t rowPitchElements, uint16_t rowCount,
                                             float safeMagnitude, float inputScale)
{
    const uint16_t loopCount = static_cast<uint16_t>((count + VL_FP32 - 1U) / VL_FP32);
    RegTensor<float> sum;
    RegTensor<float> comp;
    RegTensor<float> maxAbs;
    RegTensor<float> value;
    RegTensor<float> scaledValue;
    RegTensor<float> valueToAdd;
    RegTensor<float> updated;
    RegTensor<float> absSum;
    RegTensor<float> absValue;
    RegTensor<float> correctionFromSum;
    RegTensor<float> correctionFromValue;
    RegTensor<float> correction;
    RegTensor<float> zero;
    RegTensor<float> maxFinite;
    RegTensor<float> absComp;
    MaskReg mask;
    MaskReg safeMask;
    MaskReg sumDominatesMask;
    MaskReg finiteCompMask;
    uint32_t remaining = count;
    __ubuf__ float* readableInput = const_cast<__ubuf__ float*>(input);
    __ubuf__ float* readableMagnitude = const_cast<__ubuf__ float*>(magnitude);
    for (uint16_t index = 0U; index < loopCount; ++index) {
        mask = UpdateMask<float>(remaining);
        Duplicate(zero, 0.0F, mask);
        Duplicate(maxFinite, MAX_FINITE_FP32, mask);
        const uint32_t offset = static_cast<uint32_t>(index) * VL_FP32;
        LoadAlign(sum, accumulator + offset);
        LoadAlign(comp, compensation + offset);
        LoadAlign(maxAbs, readableMagnitude + offset);
        Compares<float, CMPMODE::LE>(safeMask, maxAbs, safeMagnitude, mask);
        for (uint16_t row = 0U; row < rowCount; ++row) {
            LoadAlign(value, readableInput + static_cast<uint32_t>(row) * rowPitchElements + offset);
            Muls(scaledValue, value, inputScale, mask);
            Select(valueToAdd, value, scaledValue, safeMask);
            Add(updated, sum, valueToAdd, mask);
            Abs(absSum, sum, mask);
            Abs(absValue, valueToAdd, mask);
            Compare<float, CMPMODE::GE>(sumDominatesMask, absSum, absValue, mask);
            Sub(correctionFromSum, sum, updated, mask);
            Add(correctionFromSum, correctionFromSum, valueToAdd, mask);
            Sub(correctionFromValue, valueToAdd, updated, mask);
            Add(correctionFromValue, correctionFromValue, sum, mask);
            Select(correction, correctionFromSum, correctionFromValue, sumDominatesMask);
            Add(comp, comp, correction, mask);
            Abs(absComp, comp, mask);
            Compare<float, CMPMODE::LE>(finiteCompMask, absComp, maxFinite, mask);
            Select(comp, comp, zero, finiteCompMask);
            sum = updated;
        }
        StoreAlign(accumulator + offset, sum, mask);
        StoreAlign(compensation + offset, comp, mask);
    }
}

__simd_vf__ inline void FinalizeReduction(__ubuf__ float* accumulator, const __ubuf__ float* compensation,
                                          const __ubuf__ float* magnitude, uint32_t count, float safeMagnitude,
                                          float outputScale)
{
    const uint16_t loopCount = static_cast<uint16_t>((count + VL_FP32 - 1U) / VL_FP32);
    RegTensor<float> sum;
    RegTensor<float> comp;
    RegTensor<float> maxAbs;
    RegTensor<float> result;
    RegTensor<float> restored;
    MaskReg mask;
    MaskReg safeMask;
    uint32_t remaining = count;
    __ubuf__ float* readableCompensation = const_cast<__ubuf__ float*>(compensation);
    __ubuf__ float* readableMagnitude = const_cast<__ubuf__ float*>(magnitude);
    for (uint16_t index = 0U; index < loopCount; ++index) {
        mask = UpdateMask<float>(remaining);
        const uint32_t offset = static_cast<uint32_t>(index) * VL_FP32;
        LoadAlign(sum, accumulator + offset);
        LoadAlign(comp, readableCompensation + offset);
        LoadAlign(maxAbs, readableMagnitude + offset);
        Compares<float, CMPMODE::LE>(safeMask, maxAbs, safeMagnitude, mask);
        Add(result, sum, comp, mask);
        Muls(restored, result, outputScale, mask);
        Select(result, result, restored, safeMask);
        StoreAlign(accumulator + offset, result, mask);
    }
}
} // namespace NsINTrainingUpdateGradGammaBeta

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_COMMON_H_
