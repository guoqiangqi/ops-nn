/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCENDC_INDEX_BOUNDS_CHECK_H_
#define ASCENDC_INDEX_BOUNDS_CHECK_H_

#include "kernel_operator.h"
#include "utils/debug/asc_assert.h"

namespace Index {
using namespace AscendC;

constexpr Reg::CastTrait INDEX_I64_TO_I32_CAST_TRAIT = {
    Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};

__simt_callee__ __aicore__ inline void CheckIndexBoundOrTrap(int64_t index, int64_t bound)
{
    if (index < -bound || index >= bound) {
        __asc_simt_vf::__trap();
    }
}

template <typename P>
__simd_vf__ inline void CheckIndicesBoundsFlagVF(
    __ubuf__ P* src, P lowerBound, P upperBound, uint32_t count, __ubuf__ uint32_t* result)
{
    __VEC_SCOPE__
    {
        constexpr uint32_t repeatElm = GetVecLen() / sizeof(P);
        const uint16_t repeatTimes = (count + repeatElm - 1) / repeatElm;
        Reg::RegTensor<P> indices;
        Reg::MaskReg lowerMask;
        Reg::MaskReg upperMask;
        Reg::MaskReg invalidMask = Reg::CreateMask<P, Reg::MaskPattern::ALLF>();
        Reg::MaskReg allMask = Reg::CreateMask<P, Reg::MaskPattern::ALL>();
        uint32_t remaining = count;
        for (uint16_t i = 0; i < repeatTimes; ++i) {
            Reg::MaskReg validMask = Reg::UpdateMask<P>(remaining);
            Reg::LoadAlign(indices, src + i * repeatElm);
            Reg::Compares<P, CMPMODE::LT>(lowerMask, indices, lowerBound, validMask);
            Reg::Compares<P, CMPMODE::GT>(upperMask, indices, upperBound, validMask);
            Reg::Or(lowerMask, lowerMask, upperMask, validMask);
            Reg::Or(invalidMask, invalidMask, lowerMask, allMask);
        }
        Reg::RegTensor<uint32_t> flags;
        Reg::RegTensor<uint32_t> accumulated;
        Reg::Duplicate(flags, static_cast<uint32_t>(1), invalidMask);
        Reg::MaskReg all32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::LoadAlign(accumulated, result);
        Reg::Max(accumulated, accumulated, flags, all32);
        Reg::StoreAlign(result, accumulated, all32);
    }
}

__simd_vf__ inline void CheckCastIndicesI64VF(__ubuf__ int64_t* src, __ubuf__ int32_t* dst, int64_t lowerBound,
                                               int64_t upperBound, uint32_t count, __ubuf__ uint32_t* result)
{
    __VEC_SCOPE__
    {
        constexpr uint32_t repeatElm = 2 * GetVecLen() / sizeof(int64_t);
        const uint16_t repeatTimes = (count + repeatElm - 1) / repeatElm;
        Reg::RegTensor<int64_t, Reg::RegTraitNumTwo> indices;
        Reg::RegTensor<int32_t> converted;
        Reg::MaskReg lowerMask;
        Reg::MaskReg upperMask;
        Reg::MaskReg invalidMask =
            Reg::CreateMask<int64_t, Reg::MaskPattern::ALLF, Reg::RegTraitNumTwo>();
        Reg::MaskReg allMask = Reg::CreateMask<int64_t, Reg::MaskPattern::ALL, Reg::RegTraitNumTwo>();
        uint32_t remaining = count;
        for (uint16_t i = 0; i < repeatTimes; ++i) {
            Reg::MaskReg validMask = Reg::UpdateMask<int64_t, Reg::RegTraitNumTwo>(remaining);
            Reg::LoadAlign(indices, src + i * repeatElm);
            Reg::Compares<int64_t, CMPMODE::LT>(lowerMask, indices, lowerBound, validMask);
            Reg::Compares<int64_t, CMPMODE::GT>(upperMask, indices, upperBound, validMask);
            Reg::Or(lowerMask, lowerMask, upperMask, validMask);
            Reg::Or(invalidMask, invalidMask, lowerMask, allMask);
            Reg::Cast<int32_t, int64_t, INDEX_I64_TO_I32_CAST_TRAIT>(converted, indices, validMask);
            Reg::StoreAlign(dst + i * repeatElm, converted, validMask);
        }
        Reg::RegTensor<uint32_t> flags;
        Reg::RegTensor<uint32_t> accumulated;
        Reg::Duplicate(flags, static_cast<uint32_t>(1), invalidMask);
        Reg::MaskReg all32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::LoadAlign(accumulated, result);
        Reg::Max(accumulated, accumulated, flags, all32);
        Reg::StoreAlign(result, accumulated, all32);
    }
}

} // namespace Index

#endif // ASCENDC_INDEX_BOUNDS_CHECK_H_
