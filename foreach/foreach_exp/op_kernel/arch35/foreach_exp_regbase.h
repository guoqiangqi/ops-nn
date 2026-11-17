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
 * \brief Reg-only compute policy for ForeachExp on Ascend950.
 *        Every non-FP32 dtype is promoted to FP32, matching the original SIMT kernel.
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
__simd_vf__ inline void ExpIntVF(__ubuf__ X_T* src, __ubuf__ Y_T* dst, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
    static constexpr Reg::CastTrait CAST_NONE_TRAIT = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};
    static constexpr Reg::CastTrait CAST_RINT_TRAIT = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                       Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::RegTensor<X_T, Reg::RegTraitNumOne> srcStorage;
    Reg::RegTensor<int32_t, Reg::RegTraitNumOne> intReg;
    Reg::RegTensor<uint32_t, Reg::RegTraitNumOne> uintReg;
    Reg::RegTensor<float, Reg::RegTraitNumOne> floatReg;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = Reg::UpdateMask<float, Reg::RegTraitNumOne>(remain);
        if constexpr (IsSameType<X_T, int32_t>::value) {
            Reg::LoadAlign(intReg, src + i * VL);
            Reg::Cast<float, int32_t, CAST_RINT_TRAIT>(floatReg, intReg, mask);
        } else if constexpr (IsSameType<X_T, int8_t>::value) {
            Reg::LoadAlign<int8_t, Reg::LoadDist::DIST_UNPACK4_B8>(srcStorage, src + i * VL);
            Reg::Cast<int32_t, int8_t, CAST_NONE_TRAIT>(intReg, srcStorage, mask);
            Reg::Cast<float, int32_t, CAST_RINT_TRAIT>(floatReg, intReg, mask);
        } else if constexpr (IsSameType<X_T, int16_t>::value) {
            Reg::LoadAlign<int16_t, Reg::LoadDist::DIST_UNPACK_B16>(srcStorage, src + i * VL);
            Reg::Cast<float, int16_t, CAST_RINT_TRAIT>(floatReg, srcStorage, mask);
        } else {
            Reg::LoadAlign<uint8_t, Reg::LoadDist::DIST_UNPACK4_B8>(srcStorage, src + i * VL);
            Reg::Cast<uint32_t, uint8_t, CAST_NONE_TRAIT>(uintReg, srcStorage, mask);
            Reg::Cast<float, int32_t, CAST_RINT_TRAIT>(floatReg, (Reg::RegTensor<int32_t, Reg::RegTraitNumOne>&)uintReg,
                                                       mask);
        }
        Reg::Exp(floatReg, floatReg, mask);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM_B32>(dst + i * VL, floatReg, mask);
    }
}

template <typename X_T, typename Y_T>
struct ExpPolicy {
    static constexpr uint32_t kExtraFloatBuffers = 0U;

    __aicore__ static inline void Run(LocalTensor<X_T> input, LocalTensor<Y_T> output, uint32_t dataCount)
    {
        if constexpr (IsSameType<X_T, Y_T>::value) {
            ForeachUnaryRegbase::UnaryRegComputePolicy<X_T, ExpOperation>::Run(input, output, dataCount);
        } else {
            __ubuf__ X_T* inputAddr = reinterpret_cast<__ubuf__ X_T*>(input.GetPhyAddr());
            __ubuf__ Y_T* outputAddr = reinterpret_cast<__ubuf__ Y_T*>(output.GetPhyAddr());
            asc_vf_call<ExpIntVF<X_T, Y_T>>(inputAddr, outputAddr, dataCount);
        }
    }
};

template <typename X_T, typename Y_T, typename Tiling>
using ForeachExpRegbase = ForeachFlatRegbase::FlatUnaryKernel<X_T, Y_T, Tiling, ExpPolicy<X_T, Y_T>>;
} // namespace ForeachExp

#endif // FOREACH_EXP_REGBASE_H
