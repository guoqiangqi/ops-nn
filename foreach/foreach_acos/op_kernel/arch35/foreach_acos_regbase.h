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
 * \file foreach_acos_regbase.h
 * \brief arch35 RegBase implementation for foreach_acos.
 *        Reuses the shared double-buffered UB transport (DataCopy MTE2/MTE3) from
 *        ForeachRegbaseUnary and computes acos with the software-style reduced
 *        polynomial (5-term odd poly + sqrt reduced argument) on the register
 *        vector unit, mirroring simt_api's ``acosf``. half/bf16 are promoted to
 *        float (Cast -> acos -> Cast); float computes directly.
 */

#ifndef FOREACH_ACOS_REGBASE_H
#define FOREACH_ACOS_REGBASE_H

#include "../../foreach_utils/arch35/foreach_regbase_unary.h"

namespace ForeachAcos {
using namespace AscendC;

constexpr float ACOS_THRESHOLD = 0.56000000238418579102f;   // switch to sqrt((1-|x|)/2)
constexpr float ACOS_HALF_PI = 1.57079632679489661923f;
constexpr float ACOS_FP32_MAX = 4611686018427387904.0f;     // 2^62
constexpr float ACOS_FP32_MIN = 2.168404344971009e-19f;     // 2^-62

constexpr Reg::CastTrait ACOS_CAST_FLOOR = {
    Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_FLOOR};
constexpr Reg::CastTrait ACOS_CAST_RINT = {
    Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

constexpr uint16_t ACOS_STRIDE = VECTOR_REG_WIDTH / sizeof(float);

// Software-style acos on the UB buffer, executed on the register vector unit.
// y = acos(x) = PI/2 - asin(x), with asin evaluated by a 5-term reduced
// polynomial (matches simt_api acosf/asinf, without the hardware Taylor path).
__simd_vf__ inline void AcosReducedVF(__ubuf__ float* dstUb, __ubuf__ float* srcUb, uint32_t calSize,
                                      uint16_t repeatTimes)
{
    Reg::MaskReg mask;
    Reg::RegTensor<float> srcReg;
    Reg::RegTensor<float> absReg;
    Reg::RegTensor<float> tReg;
    Reg::RegTensor<float> sqrtReg;
    Reg::RegTensor<float> choiceReg;
    Reg::RegTensor<float> reducedReg;
    Reg::RegTensor<float> reduced2Reg;
    Reg::RegTensor<float> polyReg;
    Reg::RegTensor<float> asinReg;
    Reg::RegTensor<float> endpReg;
    Reg::RegTensor<float> signReg;
    Reg::RegTensor<float> denomReg;
    Reg::RegTensor<float> tmpReg;
    Reg::RegTensor<int32_t> s32Reg;

    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = Reg::UpdateMask<float>(calSize);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(srcReg, srcUb + i * ACOS_STRIDE);

        // abs_x = |x|
        Reg::Abs(absReg, srcReg, mask);
        // t = (1 - |x|) / 2 = 0.5 - 0.5*|x|
        Reg::Muls(tReg, absReg, -0.5f, mask);
        Reg::Adds(tReg, tReg, 0.5f, mask);
        // sqrt_t = sqrt((1-|x|)/2)
        Reg::Sqrt(sqrtReg, tReg, mask);
        // choice1 = (|x| <= threshold) ? 1 : 0  via  -floor(min(|x|,th)-th)
        Reg::Mins(choiceReg, absReg, ACOS_THRESHOLD, mask);
        Reg::Adds(choiceReg, choiceReg, -ACOS_THRESHOLD, mask);
        Reg::Cast<int32_t, float, ACOS_CAST_FLOOR>(s32Reg, choiceReg, mask);
        Reg::Cast<float, int32_t, ACOS_CAST_RINT>(choiceReg, s32Reg, mask);
        Reg::Muls(choiceReg, choiceReg, -1.0f, mask);
        // reduced = |x|*choice1 + sqrt_t*(1-choice1)
        Reg::Mul(reducedReg, absReg, choiceReg, mask);
        Reg::Muls(tmpReg, choiceReg, -1.0f, mask);
        Reg::Adds(tmpReg, tmpReg, 1.0f, mask);
        Reg::Mul(tmpReg, sqrtReg, tmpReg, mask);
        Reg::Add(reducedReg, reducedReg, tmpReg, mask);

        // reduced2 = reduced^2
        Reg::Mul(reduced2Reg, reducedReg, reducedReg, mask);
        // 5-term odd polynomial (asinf coefficients), Horner in z=reduced2
        Reg::Muls(polyReg, reduced2Reg, 0.05025001987814903259f, mask);
        Reg::Adds(polyReg, polyReg, 0.018773360177874565125f, mask);
        Reg::Mul(polyReg, polyReg, reduced2Reg, mask);
        Reg::Adds(polyReg, polyReg, 0.046769052743911743164f, mask);
        Reg::Mul(polyReg, polyReg, reduced2Reg, mask);
        Reg::Adds(polyReg, polyReg, 0.074823014438152313232f, mask);
        Reg::Mul(polyReg, polyReg, reduced2Reg, mask);
        Reg::Adds(polyReg, polyReg, 0.16667181253433227539f, mask);
        Reg::Mul(polyReg, polyReg, reduced2Reg, mask);
        // asin_reduced = reduced*poly + reduced  (= asin(reduced))
        Reg::Mul(tmpReg, reducedReg, polyReg, mask);
        Reg::Add(asinReg, tmpReg, reducedReg, mask);
        // endpoint (|x|>th): asin_abs = PI/2 - 2*asin_reduced, else keep
        Reg::Muls(endpReg, asinReg, -2.0f, mask);
        Reg::Adds(endpReg, endpReg, ACOS_HALF_PI, mask);
        Reg::Mul(asinReg, asinReg, choiceReg, mask);
        Reg::Muls(tmpReg, choiceReg, -1.0f, mask);
        Reg::Adds(tmpReg, tmpReg, 1.0f, mask);
        Reg::Mul(tmpReg, endpReg, tmpReg, mask);
        Reg::Add(asinReg, asinReg, tmpReg, mask);

        // sign(x) via large-magnitude division
        Reg::Muls(signReg, srcReg, ACOS_FP32_MAX, mask);
        Reg::Abs(denomReg, signReg, mask);
        Reg::Adds(denomReg, denomReg, ACOS_FP32_MIN, mask);
        Reg::Div(signReg, signReg, denomReg, mask);
        // acos = PI/2 - asin(|x|)*sign(x)
        Reg::Mul(asinReg, asinReg, signReg, mask);
        Reg::Muls(asinReg, asinReg, -1.0f, mask);
        Reg::Adds(asinReg, asinReg, ACOS_HALF_PI, mask);

        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM_B32>(dstUb + i * ACOS_STRIDE, asinReg, mask);
    }
}

template <typename T, typename Tiling>
class ForeachAcosRegbase : public ForeachRegbaseUnary<T, Tiling, ForeachAcosRegbase<T, Tiling>> {
public:
    using Base = ForeachRegbaseUnary<T, Tiling, ForeachAcosRegbase<T, Tiling>>;
    using Base::Process;
    __aicore__ inline ForeachAcosRegbase() : Base(*this){};
    __aicore__ inline void Init(GM_ADDR inputs, GM_ADDR outputs, GM_ADDR workspace, const Tiling* tilingData,
                                TPipe* tPipe)
    {
        Base::Init(inputs, outputs, workspace, tilingData, tPipe);
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            tPipe->InitBuffer(castBuf_, tilingData->inputsTensorUbSize * sizeof(float));
            castLocal_ = castBuf_.Get<float>();
        }
    }

    __aicore__ inline void Compute(LocalTensor<T> inLocal, LocalTensor<T> outLocal, int64_t dataCount)
    {
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            Cast(this->castLocal_, inLocal, RoundMode::CAST_NONE, dataCount);
            ApplyAcos(this->castLocal_, this->castLocal_, dataCount);
            Cast(outLocal, this->castLocal_, RoundMode::CAST_RINT, dataCount);
        } else {
            ApplyAcos(outLocal, inLocal, dataCount);
        }
    }

private:
    __aicore__ inline void ApplyAcos(LocalTensor<float> dst, LocalTensor<float> src, int64_t dataCount)
    {
        __ubuf__ float* srcAddr = reinterpret_cast<__ubuf__ float*>(src.GetPhyAddr());
        __ubuf__ float* dstAddr = reinterpret_cast<__ubuf__ float*>(dst.GetPhyAddr());
        uint32_t calSize = static_cast<uint32_t>(dataCount);
        uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(calSize, ACOS_STRIDE));
        AcosReducedVF(dstAddr, srcAddr, calSize, repeatTimes);
    }

    TBuf<TPosition::VECCALC> castBuf_;
    LocalTensor<float> castLocal_;
};
} // namespace ForeachAcos

#endif // FOREACH_ACOS_REGBASE_H