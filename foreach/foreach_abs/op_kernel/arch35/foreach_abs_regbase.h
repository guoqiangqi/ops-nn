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
 * \file foreach_abs_regbase.h
 * \brief Register-only compute policy for ForeachAbs on Ascend950.
 *        FP16/FP32/INT32 use native Abs; BF16 uses a native abs-mask AND, matching SIMT.
 */

#ifndef FOREACH_ABS_REGBASE_H
#define FOREACH_ABS_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachAbs {
using namespace AscendC;

struct AbsOperation {
    static constexpr bool kPromoteHalf = false;
    static constexpr bool kPromoteBf16 = false;

    template <typename T>
    __simd_callee__ static inline void Apply(Reg::RegTensor<T, Reg::RegTraitNumOne>& dst,
                                             Reg::RegTensor<T, Reg::RegTraitNumOne>& src, Reg::MaskReg& mask)
    {
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> absMask;
            Reg::Duplicate(absMask, 0x7FFFU);
            Reg::And((Reg::RegTensor<uint16_t, Reg::RegTraitNumOne>&)dst,
                     (Reg::RegTensor<uint16_t, Reg::RegTraitNumOne>&)src, absMask, mask);
        } else {
            Reg::Abs(dst, src, mask);
        }
    }
};

template <typename T, typename Tiling>
using ForeachAbsRegbase = ForeachUnaryRegbase::UnaryApplyKernel<T, Tiling, AbsOperation>;
} // namespace ForeachAbs

#endif // FOREACH_ABS_REGBASE_H
