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
 * \file foreach_tanh_regbase.h
 * \brief Reg-only compute policy for ForeachTanh on Ascend950.
 *        FP16/BF16 are promoted to FP32; small |x| uses the compensation polynomial.
 */

#ifndef FOREACH_TANH_REGBASE_H
#define FOREACH_TANH_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachTanh {
using namespace AscendC;

struct TanhOperation {
    static constexpr bool kPromoteHalf = true;
    static constexpr bool kPromoteBf16 = true;

    template <typename T>
    __simd_callee__ static inline void Apply(Reg::RegTensor<T, Reg::RegTraitNumOne>& dst,
                                             Reg::RegTensor<T, Reg::RegTraitNumOne>& src, Reg::MaskReg& mask)
    {
        Reg::RegTensor<T, Reg::RegTraitNumOne> sqr;
        Reg::RegTensor<T, Reg::RegTraitNumOne> mid;
        Reg::RegTensor<T, Reg::RegTraitNumOne> absSrc;
        Reg::RegTensor<T, Reg::RegTraitNumOne> scalar1;
        Reg::RegTensor<T, Reg::RegTraitNumOne> scalar2;
        Reg::Duplicate(scalar1, static_cast<T>(0.133152977f));
        Reg::Duplicate(scalar2, static_cast<T>(-0.333327681f));
        Reg::Mul(sqr, src, src, mask);
        Reg::Muls(dst, sqr, static_cast<T>(0.0157296831f), mask);
        Reg::Adds(dst, dst, static_cast<T>(-0.0523029624f), mask);
        Reg::FusedMulDstAdd(dst, sqr, scalar1, mask);
        Reg::FusedMulDstAdd(dst, sqr, scalar2, mask);
        Reg::Mul(dst, dst, sqr, mask);
        Reg::FusedMulDstAdd(dst, src, src, mask);

        Reg::Abs(absSrc, src, mask);
        Reg::Mins(src, src, static_cast<T>(20.0f), mask);
        Reg::Muls(src, src, static_cast<T>(2.0f), mask);
        Reg::Exp(src, src, mask);
        Reg::Adds(mid, src, static_cast<T>(-1.0f), mask);
        Reg::Adds(sqr, src, static_cast<T>(1.0f), mask);
        Reg::Div(mid, mid, sqr, mask);

        Reg::MaskReg cmpMask;
        Reg::CompareScalar<T, CMPMODE::LT>(cmpMask, absSrc, static_cast<T>(0.55f), mask);
        Reg::Select(dst, dst, mid, cmpMask);
    }
};

template <typename T, typename Tiling>
using ForeachTanhRegbase = ForeachUnaryRegbase::UnaryApplyKernel<T, Tiling, TanhOperation>;
} // namespace ForeachTanh

#endif // FOREACH_TANH_REGBASE_H
