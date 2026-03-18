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
 * \file swiglu_mx_quant_swiglu_vf.h
 * \brief VF1: SwiGLU activation vector function.
 *        Computes SiLU(gate) * up in FP32 domain, outputs BF16 to UB.
 *        Independent reusable vector function for SwiGLU activation.
 */

#ifndef SWIGLU_MX_QUANT_SWIGLU_VF_H
#define SWIGLU_MX_QUANT_SWIGLU_VF_H

#include "kernel_operator.h"

namespace SwigluMxQuantNs {
using namespace AscendC;

// CastTrait: bf16/fp16 -> fp32
static constexpr AscendC::MicroAPI::CastTrait SWIGLU_CAST_B16_TO_B32 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

// CastTrait: fp32 -> bf16 (truncation for intermediate result)
static constexpr AscendC::MicroAPI::CastTrait SWIGLU_CAST_B32_TO_BF16 = {
    AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC};

/*!
 * \brief VF1: SwiGLU vector function.
 *
 * Computes SwiGLU activation: SiLU(gate) * up = (gate / (1 + exp(-gate))) * up
 * Input gate/up are in fp16/bf16, computation in FP32, output in BF16.
 *
 * \tparam T         Input data type (half or bfloat16_t)
 * \tparam IsFloat16 True if T is half (fp16)
 * \tparam IsBfloat16 True if T is bfloat16_t
 *
 * \param gatePtr  UB address of gate data (fp16/bf16)
 * \param upPtr    UB address of up data (fp16/bf16)
 * \param dstPtr   UB address for SwiGLU result (BF16 output)
 * \param count    Number of elements to process
 */
template <typename T, bool IsFloat16, bool IsBfloat16>
__aicore__ inline void SwigluVF(
    __ubuf__ T* gatePtr,
    __ubuf__ T* upPtr,
    __ubuf__ bfloat16_t* dstPtr,
    uint32_t count)
{
    // Following dequant_swiglu_quant reference pattern exactly:
    //   Load: DataCopy<T, DIST_UNPACK_B16>(reg, ubAddr) — no POST_MODE_UPDATE
    //   Cast: Cast<float, T>(fp32_reg, bf16_reg, mask) — ZERO layout
    //   Compute: SiLU(gate) * up in FP32
    //   Cast: Cast<bf16, float>(bf16_reg, fp32_reg, mask)
    //   Store: DataCopy<bf16, DIST_PACK_B32>(ubAddr, bf16_reg, mask) — manual offset
    constexpr uint32_t VL_FP32 = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    uint16_t loopNum = static_cast<uint16_t>((count + VL_FP32 - 1) / VL_FP32);
    uint32_t tailCount = count % VL_FP32;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> vregGateB16;
        AscendC::MicroAPI::RegTensor<T> vregUpB16;
        AscendC::MicroAPI::RegTensor<float> vregGateFp32;
        AscendC::MicroAPI::RegTensor<float> vregUpFp32;
        AscendC::MicroAPI::RegTensor<float> vregNegGate;
        AscendC::MicroAPI::RegTensor<float> vregExpNeg;
        AscendC::MicroAPI::RegTensor<float> vregDenom;
        AscendC::MicroAPI::RegTensor<float> vregSilu;
        AscendC::MicroAPI::RegTensor<float> vregResult;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vregBf16Out;
        AscendC::MicroAPI::MaskReg mask;

        for (uint16_t i = 0; i < loopNum; i++) {
            uint32_t curCount;
            if (i == loopNum - 1 && tailCount != 0) {
                curCount = tailCount;
            } else {
                curCount = VL_FP32;
            }
            uint32_t sregCount = curCount;
            mask = AscendC::MicroAPI::UpdateMask<float>(sregCount);

            // Manual offset: each iteration processes VL_FP32 bf16 elements
            uint32_t offset = static_cast<uint32_t>(i) * VL_FP32;

            // Load gate and up with DIST_UNPACK_B16 (no POST_MODE_UPDATE, manual offset)
            AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                vregGateB16, gatePtr + offset);
            AscendC::MicroAPI::Cast<float, T, SWIGLU_CAST_B16_TO_B32>(vregGateFp32, vregGateB16, mask);

            AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_UNPACK_B16>(
                vregUpB16, upPtr + offset);
            AscendC::MicroAPI::Cast<float, T, SWIGLU_CAST_B16_TO_B32>(vregUpFp32, vregUpB16, mask);

            // SiLU(gate) = gate / (1 + exp(-gate))
            AscendC::MicroAPI::Muls(vregNegGate, vregGateFp32, -1.0f, mask);
            AscendC::MicroAPI::Exp(vregExpNeg, vregNegGate, mask);
            AscendC::MicroAPI::Adds(vregDenom, vregExpNeg, 1.0f, mask);
            AscendC::MicroAPI::Div(vregSilu, vregGateFp32, vregDenom, mask);
            AscendC::MicroAPI::Mul(vregResult, vregSilu, vregUpFp32, mask);

            // Cast fp32 result to bf16 and store with DIST_PACK_B32 (manual offset)
            AscendC::MicroAPI::Cast<bfloat16_t, float, SWIGLU_CAST_B32_TO_BF16>(vregBf16Out, vregResult, mask);
            AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                dstPtr + offset, vregBf16Out, mask);
        }
    }
}

/*!
 * \brief VF1 Mode 1: Even-odd split SwiGLU variant.
 *
 * Input data is interleaved: even indices = x_glu, odd indices = x_linear.
 * x_glu    = clamp(x[0::2], 0, clamp_limit)
 * x_linear = clamp(x[1::2], -clamp_limit, clamp_limit)
 * out_glu  = x_glu * sigmoid(glu_alpha * x_glu)
 * result   = out_glu * (x_linear + glu_bias)
 *
 * For mode 1, the input is not split into gate/up halves — the full input
 * is loaded into the first half of inQueue. Element count = total elements / 2
 * (pairs of even/odd produce one output each).
 *
 * \param srcPtr      UB address of input data (fp16/bf16), interleaved even/odd
 * \param dstPtr      UB address for result (BF16 output)
 * \param count       Number of OUTPUT elements (= input_elements / 2)
 * \param clampLimit  Clamp upper bound for x_glu, symmetric for x_linear
 * \param gluAlpha    Alpha multiplier in sigmoid(alpha * x_glu)
 * \param gluBias     Bias added to x_linear
 */
template <typename T, bool IsFloat16, bool IsBfloat16>
__aicore__ inline void SwigluVFMode1(
    __ubuf__ T* srcPtr,
    __ubuf__ bfloat16_t* dstPtr,
    uint32_t count,
    float clampLimit,
    float gluAlpha,
    float gluBias)
{
    // count = number of output elements; each output consumes 2 input elements
    // Process 'count' pairs, each pair at srcPtr[2*i] (glu) and srcPtr[2*i+1] (linear)
    constexpr uint32_t VL_FP32 = AscendC::VECTOR_REG_WIDTH / sizeof(float);
    uint16_t loopNum = static_cast<uint16_t>((count + VL_FP32 - 1) / VL_FP32);
    uint32_t tailCount = count % VL_FP32;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T> vregGluB16;
        AscendC::MicroAPI::RegTensor<T> vregLinB16;
        AscendC::MicroAPI::RegTensor<float> vregGluFp32;
        AscendC::MicroAPI::RegTensor<float> vregLinFp32;
        AscendC::MicroAPI::RegTensor<float> vregAlphaX;
        AscendC::MicroAPI::RegTensor<float> vregNegAlphaX;
        AscendC::MicroAPI::RegTensor<float> vregExpNeg;
        AscendC::MicroAPI::RegTensor<float> vregDenom;
        AscendC::MicroAPI::RegTensor<float> vregSigmoid;
        AscendC::MicroAPI::RegTensor<float> vregSwish;
        AscendC::MicroAPI::RegTensor<float> vregLinBias;
        AscendC::MicroAPI::RegTensor<float> vregResult;
        AscendC::MicroAPI::RegTensor<bfloat16_t> vregBf16Out;
        AscendC::MicroAPI::MaskReg mask;

        float negClamp = -clampLimit;

        for (uint16_t i = 0; i < loopNum; i++) {
            uint32_t curCount = (i == loopNum - 1 && tailCount != 0) ? tailCount : VL_FP32;
            uint32_t sregCount = curCount;
            mask = AscendC::MicroAPI::UpdateMask<float>(sregCount);

            // Even elements (x_glu) are at srcPtr[2*i*VL_FP32 + 0], srcPtr[2*i*VL_FP32 + 2], ...
            // Odd elements (x_linear) at srcPtr[2*i*VL_FP32 + 1], srcPtr[2*i*VL_FP32 + 3], ...
            // Use DIST_DINTLV_B16 to de-interleave: even -> vregGluB16, odd -> vregLinB16
            uint32_t srcOffset = static_cast<uint32_t>(i) * VL_FP32 * 2;
            AscendC::MicroAPI::DataCopy<T, AscendC::MicroAPI::LoadDist::DIST_DINTLV_B16>(
                vregGluB16, vregLinB16, srcPtr + srcOffset);

            // Cast to FP32
            AscendC::MicroAPI::Cast<float, T, SWIGLU_CAST_B16_TO_B32>(vregGluFp32, vregGluB16, mask);
            AscendC::MicroAPI::Cast<float, T, SWIGLU_CAST_B16_TO_B32>(vregLinFp32, vregLinB16, mask);

            // Clamp x_glu to [0, clamp_limit]
            AscendC::MicroAPI::Maxs(vregGluFp32, vregGluFp32, 0.0f, mask);
            AscendC::MicroAPI::Mins(vregGluFp32, vregGluFp32, clampLimit, mask);

            // Clamp x_linear to [-clamp_limit, clamp_limit]
            AscendC::MicroAPI::Maxs(vregLinFp32, vregLinFp32, negClamp, mask);
            AscendC::MicroAPI::Mins(vregLinFp32, vregLinFp32, clampLimit, mask);

            // out_glu = x_glu * sigmoid(alpha * x_glu)
            AscendC::MicroAPI::Muls(vregAlphaX, vregGluFp32, gluAlpha, mask);
            AscendC::MicroAPI::Muls(vregNegAlphaX, vregAlphaX, -1.0f, mask);
            AscendC::MicroAPI::Exp(vregExpNeg, vregNegAlphaX, mask);
            AscendC::MicroAPI::Adds(vregDenom, vregExpNeg, 1.0f, mask);
            AscendC::MicroAPI::Div(vregSigmoid, vregAlphaX, vregDenom, mask);
            // sigmoid = alpha*x / (1+exp(-alpha*x)), but we want x*sigmoid(alpha*x)
            // Actually: sigmoid(alpha*x) = 1/(1+exp(-alpha*x))
            // swish = x * sigmoid(alpha*x) = x / (1+exp(-alpha*x))
            AscendC::MicroAPI::Div(vregSwish, vregGluFp32, vregDenom, mask);

            // result = out_glu * (x_linear + glu_bias)
            AscendC::MicroAPI::Adds(vregLinBias, vregLinFp32, gluBias, mask);
            AscendC::MicroAPI::Mul(vregResult, vregSwish, vregLinBias, mask);

            // Cast to BF16 and store
            uint32_t dstOffset = static_cast<uint32_t>(i) * VL_FP32;
            AscendC::MicroAPI::Cast<bfloat16_t, float, SWIGLU_CAST_B32_TO_BF16>(vregBf16Out, vregResult, mask);
            AscendC::MicroAPI::DataCopy<bfloat16_t, AscendC::MicroAPI::StoreDist::DIST_PACK_B32>(
                dstPtr + dstOffset, vregBf16Out, mask);
        }
    }
}

}  // namespace SwigluMxQuantNs

#endif  // SWIGLU_MX_QUANT_SWIGLU_VF_H
