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
 *        FP16/BF16 are promoted to FP32; the FP32 formula matches SIMT tanhf:
 *        1 - 2 / (exp(2x) + 1).
 */

#ifndef FOREACH_TANH_REGBASE_H
#define FOREACH_TANH_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachTanh {
using namespace AscendC;

constexpr Reg::DivSpecificMode TANH_DIV_PRECISION = {Reg::MaskMergeMode::ZEROING, true,
                                                     DivAlgo::PRECISION_0ULP_FTZ_FALSE};

struct TanhOperation {
    static constexpr bool kPromoteHalf = true;
    static constexpr bool kPromoteBf16 = true;

    template <typename T>
    __simd_callee__ static inline void Apply(Reg::RegTensor<T, Reg::RegTraitNumOne>& dst,
                                             Reg::RegTensor<T, Reg::RegTraitNumOne>& src, Reg::MaskReg& mask)
    {
        Reg::RegTensor<T, Reg::RegTraitNumOne> tmp;
        Reg::RegTensor<T, Reg::RegTraitNumOne> two;
        Reg::Duplicate(two, static_cast<T>(2.0f));
        Reg::Muls(tmp, src, static_cast<T>(2.0f), mask);
        Reg::Exp(tmp, tmp, mask);
        Reg::Adds(tmp, tmp, static_cast<T>(1.0f), mask);
        Reg::Div<T, &TANH_DIV_PRECISION>(tmp, two, tmp, mask);
        Reg::Muls(dst, tmp, static_cast<T>(-1.0f), mask);
        Reg::Adds(dst, dst, static_cast<T>(1.0f), mask);
    }
};

template <typename T, typename Tiling>
using ForeachTanhRegbase = ForeachUnaryRegbase::UnaryApplyKernel<T, Tiling, TanhOperation>;
} // namespace ForeachTanh

#endif // FOREACH_TANH_REGBASE_H
