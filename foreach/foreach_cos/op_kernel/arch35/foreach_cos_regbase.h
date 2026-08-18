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
 * \file foreach_cos_regbase.h
 * \brief Register-only compute policy for ForeachCos on Ascend950.
 */

#ifndef FOREACH_COS_REGBASE_H
#define FOREACH_COS_REGBASE_H

#include "kernel_operator.h"
#include "lib/math/cos.h"
#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachCos {
using namespace AscendC;

struct CosRegOp {
    static constexpr bool kPromoteHalf = true;

    template <typename U>
    __simd_callee__ static inline void Apply(Reg::RegTensor<U>& dst, Reg::RegTensor<U>& src, Reg::MaskReg& mask)
    {
        Reg::RegTensor<U> reduced;
        Reg::RegTensor<U> rounded;
        Reg::RegTensor<U> scratch;
        AscendC::Internal::CosPolynomialApproximation(dst, src, reduced, rounded, scratch, mask);
    }
};

template <typename T, typename Tiling>
using ForeachCosRegbase = ForeachUnaryRegbase::UnaryApplyKernel<T, Tiling, CosRegOp>;
} // namespace ForeachCos

#endif // FOREACH_COS_REGBASE_H
