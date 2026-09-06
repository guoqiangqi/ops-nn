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
 * \brief RegBase vector helpers for deterministic FP32 accumulation.
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_COMMON_H_
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_COMMON_H_

#include "kernel_operator.h"

namespace INTrainingUpdateGradGammaBeta {
using namespace AscendC;
using namespace AscendC::Reg;

constexpr uint32_t VL_FP32 = AscendC::VECTOR_REG_WIDTH / sizeof(float);
constexpr float MAX_FINITE_FP32 = 3.402823466e+38F;

// [RegBase-native] Keep the numerical core in VF and enter it only through asc_vf_call.
__simd_vf__ inline void ZeroFloatBuffers(__ubuf__ float* gammaAccumulator, __ubuf__ float* betaAccumulator,
                                         __ubuf__ float* gammaCompensation, __ubuf__ float* betaCompensation,
                                         uint32_t count)
{
    const uint16_t loopCount = static_cast<uint16_t>((count + VL_FP32 - 1U) / VL_FP32);
    RegTensor<float> zero;
    MaskReg mask;
    uint32_t remaining = count;
    for (uint16_t index = 0; index < loopCount; ++index) {
        mask = UpdateMask<float>(remaining);
        Duplicate(zero, 0.0f, mask);
        const uint32_t offset = static_cast<uint32_t>(index) * VL_FP32;
        StoreAlign(gammaAccumulator + offset, zero, mask);
        StoreAlign(betaAccumulator + offset, zero, mask);
        StoreAlign(gammaCompensation + offset, zero, mask);
        StoreAlign(betaCompensation + offset, zero, mask);
    }
}

// [general] Neumaier accumulation follows a fixed axis-0 order for every public and compatibility format.
// If the compensation becomes non-finite after an infinity operation or finite-input overflow, it is reset to zero
// so a valid infinite running sum is not poisoned by an opposite-signed infinity.
__simd_vf__ inline void AccumulateFloatRows(const __ubuf__ float* input, __ubuf__ float* accumulator,
                                            __ubuf__ float* compensation, uint32_t count, uint32_t rowPitchElements,
                                            uint16_t rowCount)
{
    const uint16_t loopCount = static_cast<uint16_t>((count + VL_FP32 - 1U) / VL_FP32);
    RegTensor<float> sum;
    RegTensor<float> value;
    RegTensor<float> comp;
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
    MaskReg sumDominatesMask;
    MaskReg finiteCompMask;
    uint32_t remaining = count;
    for (uint16_t index = 0; index < loopCount; ++index) {
        mask = UpdateMask<float>(remaining);
        Duplicate(zero, 0.0f, mask);
        Duplicate(maxFinite, MAX_FINITE_FP32, mask);
        const uint32_t offset = static_cast<uint32_t>(index) * VL_FP32;
        LoadAlign(sum, accumulator + offset);
        LoadAlign(comp, compensation + offset);
        // Keep the running state in registers while rows are visited in strict axis-zero order. Loading the
        // accumulator again immediately after StoreAlign in the same VF has no implicit V-to-V memory dependency.
        for (uint16_t row = 0; row < rowCount; ++row) {
            const __ubuf__ float* inputRow = input + static_cast<uint32_t>(row) * rowPitchElements;
            // The DAV_3510 LoadAlign overload is not const-qualified; this adapter is read-only at the API boundary.
            __ubuf__ float* readableInputRow = const_cast<__ubuf__ float*>(inputRow);
            LoadAlign(value, readableInputRow + offset);
            Add(updated, sum, value, mask);
            Abs(absSum, sum, mask);
            Abs(absValue, value, mask);
            Compare<float, CMPMODE::GE>(sumDominatesMask, absSum, absValue, mask);
            Sub(correctionFromSum, sum, updated, mask);
            Add(correctionFromSum, correctionFromSum, value, mask);
            Sub(correctionFromValue, value, updated, mask);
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

__simd_vf__ inline void FinalizeFloatBuffers(__ubuf__ float* gammaAccumulator, __ubuf__ float* betaAccumulator,
                                             const __ubuf__ float* gammaCompensation,
                                             const __ubuf__ float* betaCompensation, uint32_t count)
{
    const uint16_t loopCount = static_cast<uint16_t>((count + VL_FP32 - 1U) / VL_FP32);
    RegTensor<float> gammaSum;
    RegTensor<float> betaSum;
    RegTensor<float> gammaComp;
    RegTensor<float> betaComp;
    RegTensor<float> gammaResult;
    RegTensor<float> betaResult;
    MaskReg mask;
    // The DAV_3510 LoadAlign overload is not const-qualified; these adapters remain read-only.
    __ubuf__ float* readableGammaCompensation = const_cast<__ubuf__ float*>(gammaCompensation);
    __ubuf__ float* readableBetaCompensation = const_cast<__ubuf__ float*>(betaCompensation);
    uint32_t remaining = count;
    for (uint16_t index = 0; index < loopCount; ++index) {
        mask = UpdateMask<float>(remaining);
        const uint32_t offset = static_cast<uint32_t>(index) * VL_FP32;
        LoadAlign(gammaSum, gammaAccumulator + offset);
        LoadAlign(betaSum, betaAccumulator + offset);
        LoadAlign(gammaComp, readableGammaCompensation + offset);
        LoadAlign(betaComp, readableBetaCompensation + offset);
        Add(gammaResult, gammaSum, gammaComp, mask);
        Add(betaResult, betaSum, betaComp, mask);
        StoreAlign(gammaAccumulator + offset, gammaResult, mask);
        StoreAlign(betaAccumulator + offset, betaResult, mask);
    }
}
} // namespace INTrainingUpdateGradGammaBeta

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_COMMON_H_
