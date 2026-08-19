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
 * \file foreach_erfc_regbase.h
 * \brief Register-only compute policy for ForeachErfc on Ascend950.
 */

#ifndef FOREACH_ERFC_REGBASE_H
#define FOREACH_ERFC_REGBASE_H

#include "kernel_operator.h"
#include "lib/math/erfc.h"
#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachErfc {
using namespace AscendC;

namespace Detail {
template <typename U>
__simd_callee__ inline void RestoreNaN(Reg::RegTensor<U>& dst, Reg::RegTensor<U>& src, Reg::MaskReg& mask)
{
    Reg::MaskReg nanMask;
    Reg::Compare<U, CMPMODE::NE>(nanMask, src, src, mask);
    Reg::Select(dst, src, dst, nanMask);
}
} // namespace Detail

struct ErfcRegOp {
    static constexpr bool kPromoteHalf = true;

    template <typename U>
    __simd_callee__ static inline void Apply(Reg::RegTensor<U>& dst, Reg::RegTensor<U>& src, Reg::MaskReg& mask)
    {
        static_assert(IsSameType<U, float>::value, "ErfcRegOp computes in float registers");
        Reg::RegTensor<U> clippedReg, zeroReg, twoReg;
        Reg::MaskReg positiveInfMask, negativeInfMask;

        AscendC::ERFC::ErfcClip(clippedReg, src, mask);
        AscendC::ERFC::ErfcPublicSteps(dst, clippedReg, mask);
        Reg::CompareScalar<uint32_t, CMPMODE::EQ>(positiveInfMask, (Reg::RegTensor<uint32_t>&)src, 0x7F800000U, mask);
        Reg::CompareScalar<uint32_t, CMPMODE::EQ>(negativeInfMask, (Reg::RegTensor<uint32_t>&)src, 0xFF800000U, mask);
        Reg::Duplicate(zeroReg, static_cast<U>(0), mask);
        Reg::Duplicate(twoReg, static_cast<U>(2.0f), mask);
        Reg::Select(dst, zeroReg, dst, positiveInfMask);
        Reg::Select(dst, twoReg, dst, negativeInfMask);
        Detail::RestoreNaN(dst, src, mask);
    }
};

template <typename T, typename Tiling>
using ForeachErfcRegbase = ForeachUnaryRegbase::UnaryApplyKernel<T, Tiling, ErfcRegOp>;
} // namespace ForeachErfc

#endif // FOREACH_ERFC_REGBASE_H
