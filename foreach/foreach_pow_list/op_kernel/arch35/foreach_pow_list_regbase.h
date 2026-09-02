/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file foreach_pow_list_regbase.h
 * \brief Register-only compute policy for ForeachPowList on Ascend950.
 */

#ifndef FOREACH_POW_LIST_REGBASE_H
#define FOREACH_POW_LIST_REGBASE_H

#include "kernel_operator.h"
#include "lib/math/power.h"
#include "../../foreach_utils/arch35/foreach_flat_flow_regbase.h"

namespace ForeachPowList {
using namespace AscendC;

template <typename T>
struct PowListPolicy {
    static constexpr bool kUsesExtraUb = false;

    __aicore__ static inline void Run(LocalTensor<T>* inputs, LocalTensor<T> output, T scalar, uint32_t dataCount)
    {
        (void)scalar;
        __ubuf__ T* baseAddr = reinterpret_cast<__ubuf__ T*>(inputs[0].GetPhyAddr());
        __ubuf__ T* expAddr = reinterpret_cast<__ubuf__ T*>(inputs[1].GetPhyAddr());
        __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value || IsSameType<T, float>::value) {
            // Same IEEE-754 special-value handling as the CANN Power intrinsic path.
            PowerC310Impl::PowF::PowFIntrinsicImpl<T>(outputAddr, baseAddr, expAddr, dataCount);
        } else {
            // Full-loop exponentiation handles every exponent in [0, 8 * sizeof(T)];
            // GetMaxLoop is only an iteration-count optimization over the same result.
            constexpr uint16_t maxLoop = 8U * sizeof(T);
            PowerC310Impl::PowI::PowIComputeImpl<T>(outputAddr, baseAddr, expAddr, dataCount, maxLoop);
        }
    }
};

template <typename T, typename Tiling>
using ForeachPowListRegbase = ForeachFlatRegbase::FlatFlowKernel<T, T, Tiling, 2, PowListPolicy<T>>;
} // namespace ForeachPowList

#endif // FOREACH_POW_LIST_REGBASE_H
