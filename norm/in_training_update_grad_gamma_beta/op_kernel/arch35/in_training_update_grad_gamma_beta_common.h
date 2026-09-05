/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file in_training_update_grad_gamma_beta_common.h
 * \brief RegBase vector helpers for deterministic FP32 accumulation: buffer zeroing and the
 *        Kahan-compensated vertical accumulation chain with a NaN guard on the compensation term.
 *        The kept axis (columns) maps to register lanes, rows are reduced vertically, so no
 *        horizontal reduction instruction is involved.
 */

#ifndef IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_COMMON_H_
#define IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_COMMON_H_

#include "kernel_operator.h"

namespace INTrainingUpdateGradGammaBeta {
using namespace AscendC;
using namespace AscendC::Reg;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::UpdateMask;

// DAV_3510 vector register width (256B); one full register load fetches 256B regardless of the
// mask, which is why every buffer consumed by this header is allocated with +256B slack.
constexpr uint32_t VECTOR_REG_WIDTH = 256U;
constexpr uint32_t VL_FP32 = VECTOR_REG_WIDTH / sizeof(float); // 64
// DataCopyPad pads each UB-side block to the 32B block boundary (Normal mode).
constexpr uint32_t UB_BLOCK_BYTES = 32U;
constexpr uint32_t FP32_PER_UB_BLOCK = UB_BLOCK_BYTES / sizeof(float); // 8

__aicore__ inline uint32_t CeilDivU32(uint32_t a, uint32_t b) { return (b == 0U) ? 0U : (a + b - 1U) / b; }

// Zero out `count` fp32 lanes of a UB buffer (register path, masked stores).
__aicore__ inline void ZeroFloatBuffer(__local_mem__ float* buffer, uint32_t count)
{
    const uint16_t loopCount = static_cast<uint16_t>((count + VL_FP32 - 1U) / VL_FP32);
    __VEC_SCOPE__
    {
        RegTensor<float> zero;
        MaskReg mask;
        uint32_t remaining = count;
        for (uint16_t index = 0; index < loopCount; ++index) {
            mask = UpdateMask<float>(remaining);
            Duplicate(zero, 0.0f, mask);
            DataCopy(buffer + static_cast<uint32_t>(index) * VL_FP32, zero, mask);
        }
    }
}

// Kahan-compensated vertical accumulation of one UB row into the (accumulator, compensation) pair:
//   y = x - comp;  t = acc + y;  comp = (t - acc) - y;  acc = t
// The accumulation follows a fixed row order (bitwise reproducible for a fixed tiling), and the
// compensation is carried across row batches (acc/comp live in UB for the whole column tile).
// NaN guard: after an inf overflow the compensation degenerates to (inf - inf) = NaN, which would
// poison the next row; whenever comp != comp it is reset to 0 so a valid infinite / NaN running
// sum stays intact (inf -> inf, NaN -> NaN, matching torch.sum propagation).
__aicore__ inline void AccumulateFloatBuffer(__local_mem__ float* input, __local_mem__ float* accumulator,
                                             __local_mem__ float* compensation, uint32_t count)
{
    const uint16_t loopCount = static_cast<uint16_t>((count + VL_FP32 - 1U) / VL_FP32);
    __VEC_SCOPE__
    {
        RegTensor<float> sum;
        RegTensor<float> value;
        RegTensor<float> comp;
        RegTensor<float> adjusted;
        RegTensor<float> updated;
        RegTensor<float> delta;
        RegTensor<float> zero;
        MaskReg mask;
        MaskReg notNanMask;
        uint32_t remaining = count;
        for (uint16_t index = 0; index < loopCount; ++index) {
            mask = UpdateMask<float>(remaining);
            const uint32_t offset = static_cast<uint32_t>(index) * VL_FP32;
            Duplicate(zero, 0.0f, mask);
            DataCopy(sum, accumulator + offset);
            DataCopy(value, input + offset);
            DataCopy(comp, compensation + offset);
            Sub(adjusted, value, comp, mask);
            Add(updated, sum, adjusted, mask);
            Sub(delta, updated, sum, mask);
            Sub(comp, delta, adjusted, mask);
            Compare<float, CMPMODE::EQ>(notNanMask, comp, comp, mask);
            Select(comp, comp, zero, notNanMask);
            DataCopy(accumulator + offset, updated, mask);
            DataCopy(compensation + offset, comp, mask);
        }
    }
}
} // namespace INTrainingUpdateGradGammaBeta

#endif // IN_TRAINING_UPDATE_GRAD_GAMMA_BETA_COMMON_H_
