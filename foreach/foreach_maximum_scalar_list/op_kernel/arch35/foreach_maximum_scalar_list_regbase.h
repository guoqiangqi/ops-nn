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
 * \file foreach_maximum_scalar_list_regbase.h
 * \brief Register-only compute policy for ForeachMaximumScalarList on Ascend950.
 */

#ifndef FOREACH_MAXIMUM_SCALAR_LIST_REGBASE_H
#define FOREACH_MAXIMUM_SCALAR_LIST_REGBASE_H

#include "../../foreach_utils/arch35/foreach_flat_flow_regbase.h"

namespace ForeachMaximumScalarList {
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

template <typename U, typename ScalarT>
__simd_callee__ inline U MaximumScalarCast(ScalarT value)
{
    if constexpr (IsSameType<U, float>::value && IsSameType<ScalarT, bfloat16_t>::value) {
        uint16_t raw = *reinterpret_cast<uint16_t*>(&value);
        uint32_t bits = static_cast<uint32_t>(raw) << 16;
        return *reinterpret_cast<float*>(&bits);
    } else {
        return static_cast<U>(value);
    }
}

__simd_vf__ inline void FillInt32VF(__ubuf__ int32_t* outputAddr, int32_t value, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(int32_t);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::RegTensor<int32_t, Reg::RegTraitNumOne> outputReg;
    Reg::MaskReg mask;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<int32_t, Reg::RegTraitNumOne>(remain);
        Reg::Duplicate(outputReg, value, mask);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM_B32>(outputAddr + repeatIdx * VL, outputReg, mask);
    }
}

__simd_vf__ inline void CopyInt32VF(__ubuf__ int32_t* inputAddr, __ubuf__ int32_t* outputAddr, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(int32_t);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::RegTensor<int32_t, Reg::RegTraitNumOne> inputReg;
    Reg::MaskReg mask;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<int32_t, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(inputReg, inputAddr + repeatIdx * VL);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM_B32>(outputAddr + repeatIdx * VL, inputReg, mask);
    }
}

template <typename T, typename ScalarT>
__simd_vf__ inline void MaximumScalarPromoteVF(__ubuf__ T* inputAddr, __ubuf__ T* outputAddr, ScalarT scalarValue,
                                               uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = static_cast<uint32_t>(dataCount);
    Reg::MaskReg mask;
    Reg::RegTensor<T, Reg::RegTraitNumOne> inputStorage;
    Reg::RegTensor<T, Reg::RegTraitNumOne> outputStorage;
    Reg::RegTensor<float, Reg::RegTraitNumOne> inputFloat;
    Reg::RegTensor<float, Reg::RegTraitNumOne> outputFloat;
    float scalar = MaximumScalarCast<float>(scalarValue);
    Reg::RegTensor<float, Reg::RegTraitNumOne> scalarReg;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<float, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputStorage, inputAddr + repeatIdx * VL);
        Reg::Cast<float, T, CAST_STORAGE_TO_FLOAT>(inputFloat, inputStorage, mask);
        Reg::Duplicate(scalarReg, scalar, mask);
        Reg::Max(outputFloat, inputFloat, scalarReg, mask);
        Reg::Cast<T, float, CAST_FLOAT_TO_STORAGE>(outputStorage, outputFloat, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputAddr + repeatIdx * VL, outputStorage, mask);
    }
}

template <typename T, typename ScalarT>
__simd_vf__ inline void MaximumScalarNativeVF(__ubuf__ T* inputAddr, __ubuf__ T* outputAddr, ScalarT scalarValue,
                                              uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(T);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = static_cast<uint32_t>(dataCount);
    Reg::MaskReg mask;
    Reg::RegTensor<T, Reg::RegTraitNumOne> inputReg;
    Reg::RegTensor<T, Reg::RegTraitNumOne> outputReg;
    T scalar = MaximumScalarCast<T>(scalarValue);
    Reg::RegTensor<T, Reg::RegTraitNumOne> scalarReg;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<T, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(inputReg, inputAddr + repeatIdx * VL);
        Reg::Duplicate(scalarReg, scalar, mask);
        Reg::Max(outputReg, inputReg, scalarReg, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(outputAddr + repeatIdx * VL, outputReg, mask);
    }
}

template <typename T, typename ScalarT>
struct MaximumScalarPolicy {
    static constexpr bool kUsesExtraUb = false;

    __aicore__ static inline void Run(LocalTensor<T>* inputs, LocalTensor<T> output, ScalarT scalar, uint32_t dataCount)
    {
        __ubuf__ T* inputAddr = reinterpret_cast<__ubuf__ T*>(inputs[0].GetPhyAddr());
        __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
        if constexpr (IsSameType<T, int32_t>::value && IsSameType<ScalarT, int64_t>::value) {
            int64_t wideScalar = static_cast<int64_t>(scalar);
            if (wideScalar > 2147483647LL) {
                asc_vf_call<FillInt32VF>(reinterpret_cast<__ubuf__ int32_t*>(outputAddr),
                                         static_cast<int32_t>(wideScalar), dataCount);
                return;
            }
            if (wideScalar < -2147483648LL) {
                asc_vf_call<CopyInt32VF>(reinterpret_cast<__ubuf__ int32_t*>(inputAddr),
                                         reinterpret_cast<__ubuf__ int32_t*>(outputAddr), dataCount);
                return;
            }
        }
        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            asc_vf_call<MaximumScalarPromoteVF<T, ScalarT>>(inputAddr, outputAddr, scalar, dataCount);
        } else {
            asc_vf_call<MaximumScalarNativeVF<T, ScalarT>>(inputAddr, outputAddr, scalar, dataCount);
        }
    }
};

template <typename T, typename ScalarT, typename Tiling>
using ForeachMaximumScalarListRegbase = ForeachFlatRegbase::FlatFlowKernel<T, ScalarT, Tiling, 1,
                                                                           MaximumScalarPolicy<T, ScalarT>>;
} // namespace ForeachMaximumScalarList

#endif // FOREACH_MAXIMUM_SCALAR_LIST_REGBASE_H
