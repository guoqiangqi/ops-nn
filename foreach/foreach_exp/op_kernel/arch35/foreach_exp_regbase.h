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
 * \file foreach_exp_regbase.h
 * \brief Register-only compute policy for ForeachExp on Ascend950.
 */

#ifndef FOREACH_EXP_REGBASE_H
#define FOREACH_EXP_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachExp {
using namespace AscendC;

struct ExpRegOp {
    static constexpr bool kPromoteHalf = false;

    template <typename U>
    __simd_callee__ static inline void Apply(Reg::RegTensor<U>& dst, Reg::RegTensor<U>& src, Reg::MaskReg& mask)
    {
        Reg::Exp(dst, src, mask);
    }
};

template <typename T, typename Tiling>
using ForeachExpRegbase = ForeachUnaryRegbase::UnaryApplyKernel<T, Tiling, ExpRegOp>;
} // namespace ForeachExp

#endif // FOREACH_EXP_REGBASE_H
