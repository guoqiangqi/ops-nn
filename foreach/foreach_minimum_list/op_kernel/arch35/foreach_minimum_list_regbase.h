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
 * \file foreach_maximum_list_regbase.h
 * \brief Register-only compute policy for ForeachMinimumList on Ascend950.
 */

#ifndef FOREACH_MINIMUM_LIST_REGBASE_H
#define FOREACH_MINIMUM_LIST_REGBASE_H

#include "../../foreach_utils/arch35/foreach_flat_flow_regbase.h"

namespace ForeachMinimumList {
using namespace AscendC;

constexpr static Reg::CastTrait CAST_STORAGE_TO_FLOAT = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

constexpr static Reg::CastTrait CAST_FLOAT_TO_STORAGE = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};

// BF16 unpacks and compares as FP32. Max is a selection, so the promote path is
// bit-exact with a native BF16 compare.
template <typename T>
__simd_vf__ inline void MinimumListPromoteVF(__ubuf__ T* lhsAddr, __ubuf__ T* rhsAddr, __ubuf__ T* outputAddr,
                                             uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::RegTensor<T, Reg::RegTraitNumOne> lhsStorage;
    Reg::RegTensor<T, Reg::RegTraitNumOne> rhsStorage;
    Reg::RegTensor<T, Reg::RegTraitNumOne> outputStorage;
    Reg::RegTensor<float, Reg::RegTraitNumOne> lhsFloat;
    Reg::RegTensor<float, Reg::RegTraitNumOne> rhsFloat;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<float, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(lhsStorage, lhsAddr + repeatIdx * VL);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(rhsStorage, rhsAddr + repeatIdx * VL);
        Reg::Cast<float, T, CAST_STORAGE_TO_FLOAT>(lhsFloat, lhsStorage, mask);
        Reg::Cast<float, T, CAST_STORAGE_TO_FLOAT>(rhsFloat, rhsStorage, mask);
        Reg::Min(lhsFloat, lhsFloat, rhsFloat, mask);
        Reg::Cast<T, float, CAST_FLOAT_TO_STORAGE>(outputStorage, lhsFloat, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputAddr + repeatIdx * VL, outputStorage, mask);
    }
}

template <typename T>
__simd_vf__ inline void MinimumListNativeVF(__ubuf__ T* lhsAddr, __ubuf__ T* rhsAddr, __ubuf__ T* outputAddr,
                                            uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(T);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::RegTensor<T, Reg::RegTraitNumOne> lhsReg;
    Reg::RegTensor<T, Reg::RegTraitNumOne> rhsReg;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<T, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(lhsReg, lhsAddr + repeatIdx * VL);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(rhsReg, rhsAddr + repeatIdx * VL);
        Reg::Min(lhsReg, lhsReg, rhsReg, mask);
        if constexpr (sizeof(T) == 2) {
            Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>(outputAddr + repeatIdx * VL, lhsReg, mask);
        } else {
            Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(outputAddr + repeatIdx * VL, lhsReg, mask);
        }
    }
}

template <typename T>
struct MinimumListPolicy {
    static constexpr bool kUsesExtraUb = false;

    __aicore__ static inline void Run(LocalTensor<T>* inputs, LocalTensor<T> output, T scalar, uint32_t dataCount)
    {
        (void)scalar;
        __ubuf__ T* lhsAddr = reinterpret_cast<__ubuf__ T*>(inputs[0].GetPhyAddr());
        __ubuf__ T* rhsAddr = reinterpret_cast<__ubuf__ T*>(inputs[1].GetPhyAddr());
        __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
        if constexpr (IsSameType<T, bfloat16_t>::value) {
            asc_vf_call<MinimumListPromoteVF<T>>(lhsAddr, rhsAddr, outputAddr, dataCount);
        } else {
            asc_vf_call<MinimumListNativeVF<T>>(lhsAddr, rhsAddr, outputAddr, dataCount);
        }
    }
};

template <typename T, typename Tiling>
using ForeachMinimumListRegbase = ForeachFlatRegbase::FlatFlowKernel<T, T, Tiling, 2, MinimumListPolicy<T>>;
} // namespace ForeachMinimumList

#endif // FOREACH_MINIMUM_LIST_REGBASE_H
