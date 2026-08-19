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
 * \file foreach_sub_list_regbase.h
 * \brief Register-only compute policy for ForeachSubList on Ascend950.
 */

#ifndef FOREACH_SUB_LIST_REGBASE_H
#define FOREACH_SUB_LIST_REGBASE_H

#include "../../foreach_utils/arch35/foreach_flat_flow_regbase.h"

namespace ForeachSubList {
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

// y = x1 - alpha * x2 evaluated as the fused Axpy form x1 + (-alpha) * x2 so the
// multiply-add keeps a single rounding, matching the torch reference behavior.
template <typename T>
__simd_vf__ inline void SubListPromoteVF(__ubuf__ T* x1Addr, __ubuf__ T* x2Addr, __ubuf__ T* outputAddr, float negAlpha,
                                         uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::RegTensor<T, Reg::RegTraitNumOne> x1Storage;
    Reg::RegTensor<T, Reg::RegTraitNumOne> x2Storage;
    Reg::RegTensor<T, Reg::RegTraitNumOne> outputStorage;
    Reg::RegTensor<float, Reg::RegTraitNumOne> x1Float;
    Reg::RegTensor<float, Reg::RegTraitNumOne> x2Float;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<float, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(x1Storage, x1Addr + repeatIdx * VL);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(x2Storage, x2Addr + repeatIdx * VL);
        Reg::Cast<float, T, CAST_STORAGE_TO_FLOAT>(x1Float, x1Storage, mask);
        Reg::Cast<float, T, CAST_STORAGE_TO_FLOAT>(x2Float, x2Storage, mask);
        Reg::Axpy(x1Float, x2Float, negAlpha, mask);
        Reg::Cast<T, float, CAST_FLOAT_TO_STORAGE>(outputStorage, x1Float, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputAddr + repeatIdx * VL, outputStorage, mask);
    }
}

__simd_vf__ inline void SubListFloatVF(__ubuf__ float* x1Addr, __ubuf__ float* x2Addr, __ubuf__ float* outputAddr,
                                       float negAlpha, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::RegTensor<float, Reg::RegTraitNumOne> x1Reg;
    Reg::RegTensor<float, Reg::RegTraitNumOne> x2Reg;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<float, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(x1Reg, x1Addr + repeatIdx * VL);
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(x2Reg, x2Addr + repeatIdx * VL);
        Reg::Axpy(x1Reg, x2Reg, negAlpha, mask);
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM_B32>(outputAddr + repeatIdx * VL, x1Reg, mask);
    }
}

// The register Axpy interface does not support INT32, so negate-multiply-add in
// two instructions; integer arithmetic wraps around exactly like the reference.
__simd_vf__ inline void SubListInt32VF(__ubuf__ int32_t* x1Addr, __ubuf__ int32_t* x2Addr, __ubuf__ int32_t* outputAddr,
                                       int32_t negAlpha, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(int32_t);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::RegTensor<int32_t, Reg::RegTraitNumOne> x1Reg;
    Reg::RegTensor<int32_t, Reg::RegTraitNumOne> x2Reg;
    Reg::RegTensor<int32_t, Reg::RegTraitNumOne> scalarReg;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<int32_t, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(x1Reg, x1Addr + repeatIdx * VL);
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(x2Reg, x2Addr + repeatIdx * VL);
        Reg::Duplicate(scalarReg, negAlpha, mask);
        Reg::Mul(x2Reg, x2Reg, scalarReg, mask);
        Reg::Add(x1Reg, x1Reg, x2Reg, mask);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM_B32>(outputAddr + repeatIdx * VL, x1Reg, mask);
    }
}

template <typename T, typename ScalarT>
struct SubAlphaPolicy {
    static constexpr bool kUsesExtraUb = false;

    __aicore__ static inline void Run(LocalTensor<T>* inputs, LocalTensor<T> output, ScalarT scalar, uint32_t dataCount)
    {
        __ubuf__ T* x1Addr = reinterpret_cast<__ubuf__ T*>(inputs[0].GetPhyAddr());
        __ubuf__ T* x2Addr = reinterpret_cast<__ubuf__ T*>(inputs[1].GetPhyAddr());
        __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
        if constexpr (IsSameType<T, bfloat16_t>::value || IsSameType<T, half>::value) {
            float negAlpha = -static_cast<float>(scalar);
            asc_vf_call<SubListPromoteVF<T>>(x1Addr, x2Addr, outputAddr, negAlpha, dataCount);
        } else if constexpr (IsSameType<T, float>::value) {
            float negAlpha = -static_cast<float>(scalar);
            asc_vf_call<SubListFloatVF>(reinterpret_cast<__ubuf__ float*>(x1Addr),
                                        reinterpret_cast<__ubuf__ float*>(x2Addr),
                                        reinterpret_cast<__ubuf__ float*>(outputAddr), negAlpha, dataCount);
        } else {
            int32_t alphaVal = static_cast<int32_t>(scalar);
            int32_t negAlpha = static_cast<int32_t>(-alphaVal);
            asc_vf_call<SubListInt32VF>(reinterpret_cast<__ubuf__ int32_t*>(x1Addr),
                                        reinterpret_cast<__ubuf__ int32_t*>(x2Addr),
                                        reinterpret_cast<__ubuf__ int32_t*>(outputAddr), negAlpha, dataCount);
        }
    }
};

template <typename T, typename ScalarT, typename Tiling>
using ForeachSubListRegbase = ForeachFlatRegbase::FlatFlowKernel<T, ScalarT, Tiling, 2, SubAlphaPolicy<T, ScalarT>>;
} // namespace ForeachSubList

#endif // FOREACH_SUB_LIST_REGBASE_H
