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
 * \brief Register-only compute policy for ForeachAcos on Ascend950.
 */

#ifndef FOREACH_ACOS_REGBASE_H
#define FOREACH_ACOS_REGBASE_H

#include "kernel_operator.h"
#include "lib/math/asin.h"
#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachAcos {
using namespace AscendC;

namespace Detail {
template <typename U>
__simd_callee__ inline void ApplyAsin(Reg::RegTensor<U>& dst, Reg::RegTensor<U>& src, Reg::MaskReg& mask)
{
    constexpr U SMALL_INPUT = static_cast<U>(0.000244140625f); // 2^-12
    Reg::RegTensor<U> directResult;
    Reg::RegTensor<U> transformedResult;
    Reg::RegTensor<U> sign;
    Reg::RegTensor<U> square;
    Reg::RegTensor<U> absSrc;
    Reg::MaskReg smallMask;

    // Keep the same two-branch approximation and arithmetic selection as CANN 9.2 AsinComputeVFF32.
    AscendC::Internal::CalRes2<U>(transformedResult, src, mask);
    Reg::Mul(square, src, src, mask);
    AscendC::Internal::AsinTaylorComputeBySquareValue<U>(directResult, square, mask);
    AscendC::Internal::ProcessBranch<U>(directResult, transformedResult, square, mask);
    AscendC::Internal::GetSign<U>(sign, src, mask);
    Reg::Mul(dst, directResult, sign, mask);
    Reg::Abs(absSrc, src, mask);
    Reg::CompareScalar<U, CMPMODE::LT>(smallMask, absSrc, SMALL_INPUT, mask);
    Reg::Select(dst, src, dst, smallMask);
}
} // namespace Detail

struct AcosRegOp {
    static constexpr bool kPromoteHalf = true;

    template <typename U>
    __simd_callee__ static inline void Apply(Reg::RegTensor<U>& dst, Reg::RegTensor<U>& src, Reg::MaskReg& mask)
    {
        static_assert(IsSameType<U, float>::value, "AcosRegOp computes in float registers");
        Reg::RegTensor<U> absSrc;
        Reg::RegTensor<U> halfDistance;
        Reg::RegTensor<U> reflected;
        Reg::MaskReg nonnegativeMask;

        // acos(x) is evaluated once through the well-conditioned half-angle form
        //   acos(|x|) = 2 * asin(sqrt((1 - |x|) / 2))
        // and reflected for negative inputs: acos(x) = pi - acos(|x|).
        Reg::Abs(absSrc, src, mask);
        Reg::Duplicate(halfDistance, static_cast<U>(1.0f), mask);
        Reg::Sub(halfDistance, halfDistance, absSrc, mask);
        Reg::Muls(halfDistance, halfDistance, static_cast<U>(0.5f), mask);
        Reg::Sqrt(halfDistance, halfDistance, mask);
        Detail::ApplyAsin<U>(dst, halfDistance, mask);
        Reg::Muls(dst, dst, static_cast<U>(2.0f), mask);

        Reg::Duplicate(reflected, static_cast<U>(2.0f * AscendC::HALF_PI), mask);
        Reg::Sub(reflected, reflected, dst, mask);
        Reg::CompareScalar<U, CMPMODE::GE>(nonnegativeMask, src, static_cast<U>(0), mask);
        Reg::Select(dst, dst, reflected, nonnegativeMask);
    }
};

template <typename T, typename Tiling>
using ForeachAcosRegbase = ForeachUnaryRegbase::UnaryApplyKernel<T, Tiling, AcosRegOp>;
} // namespace ForeachAcos

#endif // FOREACH_ACOS_REGBASE_H
