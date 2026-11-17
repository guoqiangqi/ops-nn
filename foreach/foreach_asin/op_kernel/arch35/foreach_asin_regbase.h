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
 * \file foreach_asin_regbase.h
 * \brief Reg-only compute policy for ForeachAsin on Ascend950.
 *        FP16/BF16 are promoted to FP32, matching the original SIMT kernel.
 */

#ifndef FOREACH_ASIN_REGBASE_H
#define FOREACH_ASIN_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachAsin {
using namespace AscendC;

constexpr float NUM_ONE = 1.0f;
constexpr float NEG_ONE = -1.0f;
constexpr float HALF_PI = 1.5707963267948966192313216916398f;
constexpr float BOUNDARY = 0.70710678118654752440084436210485f;
constexpr uint32_t ASIN_TAYLOR_EXPAND_COUNT = 7;
constexpr float kCOEF[] = {
    1.0f,
    0.16666666666666666666666666666667f,
    0.075f,
    0.04464285714285714285714285714286f,
    0.03038194444444444444444444444444f,
    0.02237215909090909090909090909091f,
    0.01735276442307692307692307692308f,
    0.01396484375f,
};

constexpr Reg::CastTrait ASIN_CAST_TRAIT_FLOOR = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                                  RoundMode::CAST_FLOOR};
constexpr Reg::CastTrait ASIN_CAST_TRAIT_RINT = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                                 RoundMode::CAST_RINT};

__simd_callee__ inline void AsinTaylorComputeInner(Reg::RegTensor<float>& dst, Reg::RegTensor<float>& src,
                                                   Reg::MaskReg& mask)
{
    Reg::Muls(dst, dst, kCOEF[ASIN_TAYLOR_EXPAND_COUNT], mask);
    Reg::Adds(dst, dst, kCOEF[6], mask);
    Reg::Mul(dst, dst, src, mask);
    Reg::Adds(dst, dst, kCOEF[5], mask);
    Reg::Mul(dst, dst, src, mask);
    Reg::Adds(dst, dst, kCOEF[4], mask);
    Reg::Mul(dst, dst, src, mask);
    Reg::Adds(dst, dst, kCOEF[3], mask);
    Reg::Mul(dst, dst, src, mask);
    Reg::Adds(dst, dst, kCOEF[2], mask);
    Reg::Mul(dst, dst, src, mask);
    Reg::Adds(dst, dst, kCOEF[1], mask);
    Reg::Mul(dst, dst, src, mask);
    Reg::Adds(dst, dst, kCOEF[0], mask);
}

__simd_callee__ inline void AsinTaylorCompute(Reg::RegTensor<float>& dst, Reg::RegTensor<float>& src,
                                              Reg::MaskReg& mask)
{
    Reg::RegTensor<float> tmp;
    Reg::Mul(dst, src, src, mask);
    Reg::Mul(tmp, src, src, mask);
    AsinTaylorComputeInner(dst, tmp, mask);
    Reg::Mul(dst, dst, src, mask);
}

__simd_callee__ inline void AsinTaylorComputeBySquareValue(Reg::RegTensor<float>& dst, Reg::RegTensor<float>& src,
                                                           Reg::MaskReg& mask)
{
    Reg::Muls(dst, src, NUM_ONE, mask);
    AsinTaylorComputeInner(dst, src, mask);
    Reg::Sqrt(src, src, mask);
    Reg::Mul(dst, dst, src, mask);
}

__simd_callee__ inline void CalRes2(Reg::RegTensor<float>& res, Reg::RegTensor<float>& src, Reg::MaskReg& mask)
{
    Reg::RegTensor<float> tmp;
    Reg::Mul(tmp, src, src, mask);
    Reg::Muls(tmp, tmp, NEG_ONE, mask);
    Reg::Adds(tmp, tmp, NUM_ONE, mask);
    Reg::Sqrt(tmp, tmp, mask);
    AsinTaylorCompute(res, tmp, mask);
    Reg::Muls(res, res, NEG_ONE, mask);
    Reg::Adds(res, res, HALF_PI, mask);
}

__simd_callee__ inline void ProcessBranch(Reg::RegTensor<float>& res1, Reg::RegTensor<float>& res2,
                                          Reg::RegTensor<float>& tmp, Reg::MaskReg& mask)
{
    Reg::RegTensor<int32_t> s32;
    Reg::Mins(tmp, tmp, BOUNDARY, mask);
    Reg::Adds(tmp, tmp, -BOUNDARY, mask);
    Reg::Cast<int32_t, float, ASIN_CAST_TRAIT_FLOOR>(s32, tmp, mask);
    Reg::Cast<float, int32_t, ASIN_CAST_TRAIT_RINT>(tmp, s32, mask);
    Reg::Muls(tmp, tmp, NEG_ONE, mask);
    Reg::Mul(res1, res1, tmp, mask);
    Reg::Muls(tmp, tmp, NEG_ONE, mask);
    Reg::Adds(tmp, tmp, NUM_ONE, mask);
    Reg::Mul(res2, res2, tmp, mask);
    Reg::Add(res1, res1, res2, mask);
}

__simd_callee__ inline void GetSign(Reg::RegTensor<float>& dst, Reg::RegTensor<float>& src, Reg::MaskReg& mask)
{
    Reg::RegTensor<float> denominator;
    constexpr float FP32_MAX = 4611686018427387904.0f;
    constexpr float FP32_MIN = 2.168404344971009e-19f;
    Reg::Muls(dst, src, FP32_MAX, mask);
    Reg::Abs(denominator, dst, mask);
    Reg::Adds(denominator, denominator, FP32_MIN, mask);
    Reg::Div(dst, dst, denominator, mask);
}

struct AsinOperation {
    static constexpr bool kPromoteHalf = true;
    static constexpr bool kPromoteBf16 = true;

    template <typename T>
    __simd_callee__ static inline void Apply(Reg::RegTensor<T, Reg::RegTraitNumOne>& dst,
                                             Reg::RegTensor<T, Reg::RegTraitNumOne>& src, Reg::MaskReg& mask)
    {
        Reg::RegTensor<T, Reg::RegTraitNumOne> res1;
        Reg::RegTensor<T, Reg::RegTraitNumOne> res2;
        Reg::RegTensor<T, Reg::RegTraitNumOne> sign;
        Reg::RegTensor<T, Reg::RegTraitNumOne> tmp;
        CalRes2(res2, src, mask);
        Reg::Mul(tmp, src, src, mask);
        AsinTaylorComputeBySquareValue(res1, tmp, mask);
        ProcessBranch(res1, res2, tmp, mask);
        GetSign(sign, src, mask);
        Reg::Mul(dst, res1, sign, mask);
    }
};

template <typename T, typename Tiling>
using ForeachAsinRegbase = ForeachUnaryRegbase::UnaryApplyKernel<T, Tiling, AsinOperation>;
} // namespace ForeachAsin

#endif // FOREACH_ASIN_REGBASE_H
