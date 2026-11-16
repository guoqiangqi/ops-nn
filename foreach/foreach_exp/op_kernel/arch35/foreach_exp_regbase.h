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
 * \brief Compute policy for ForeachExp on Ascend950.
 *        FP16/BF16 promote to FP32; INT32 casts directly to FP32;
 *        INT8 goes through INT16 and UINT8 through FP16 (both exact transports) before FP32.
 */

#ifndef FOREACH_EXP_REGBASE_H
#define FOREACH_EXP_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachExp {
using namespace AscendC;

struct ExpOperation {
    static constexpr bool kPromoteHalf = true;
    static constexpr bool kPromoteBf16 = true;

    template <typename T>
    __simd_callee__ static inline void Apply(Reg::RegTensor<T, Reg::RegTraitNumOne>& dst,
                                             Reg::RegTensor<T, Reg::RegTraitNumOne>& src, Reg::MaskReg& mask)
    {
        Reg::Exp(dst, src, mask);
    }
};

template <typename X_T, typename Y_T>
struct ExpPolicy {
    static constexpr uint32_t kExtraFloatBuffers = (IsSameType<X_T, int8_t>::value || IsSameType<X_T, uint8_t>::value) ?
                                                       1U :
                                                       0U;

    __aicore__ static inline void Run(LocalTensor<X_T> input, LocalTensor<Y_T> output, uint32_t dataCount)
    {
        if constexpr (IsSameType<X_T, Y_T>::value) {
            ForeachUnaryRegbase::UnaryRegComputePolicy<X_T, ExpOperation>::Run(input, output, dataCount);
        } else {
            Cast(output, input, RoundMode::CAST_NONE, dataCount);
            Exp(output, output, dataCount);
        }
    }

    __aicore__ static inline void Run(LocalTensor<X_T> input, LocalTensor<Y_T> output, LocalTensor<float> scratch,
                                      uint32_t dataCount)
    {
        if constexpr (IsSameType<X_T, int8_t>::value) {
            LocalTensor<int16_t> int16Scratch = scratch.template ReinterpretCast<int16_t>();
            Cast(int16Scratch, input, RoundMode::CAST_NONE, dataCount);
            Cast(output, int16Scratch, RoundMode::CAST_NONE, dataCount);
        } else {
            LocalTensor<half> halfScratch = scratch.template ReinterpretCast<half>();
            Cast(halfScratch, input, RoundMode::CAST_NONE, dataCount);
            Cast(output, halfScratch, RoundMode::CAST_NONE, dataCount);
        }
        Exp(output, output, dataCount);
    }
};

template <typename X_T, typename Y_T, typename Tiling>
using ForeachExpRegbase = ForeachFlatRegbase::FlatUnaryKernel<X_T, Y_T, Tiling, ExpPolicy<X_T, Y_T>>;
} // namespace ForeachExp

#endif // FOREACH_EXP_REGBASE_H
