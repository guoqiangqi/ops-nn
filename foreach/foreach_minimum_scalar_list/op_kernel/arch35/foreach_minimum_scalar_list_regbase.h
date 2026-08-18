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
 * \file foreach_minimum_scalar_list_regbase.h
 * \brief RegBase kernel for ForeachMinimumScalarList on Ascend950.
 */

#ifndef FOREACH_MINIMUM_SCALAR_LIST_REGBASE_H
#define FOREACH_MINIMUM_SCALAR_LIST_REGBASE_H

#include "../../foreach_utils/arch35/flat/foreach_regbase_unary_scalar_list.h"

namespace ForeachMinimumScalarList {
using namespace AscendC;

#ifdef __CCE_AICORE__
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
#endif

template <typename ScalarT>
__simd_callee__ inline float ScalarToFloat(ScalarT value)
{
    if constexpr (IsSameType<ScalarT, bfloat16_t>::value) {
        uint16_t raw = *reinterpret_cast<uint16_t*>(&value);
        uint32_t bits = static_cast<uint32_t>(raw) << 16;
        return *reinterpret_cast<float*>(&bits);
    } else {
        return static_cast<float>(value);
    }
}

template <typename T, typename ScalarT>
struct MinimumScalarCompute;

#ifdef __CCE_AICORE__
__simd_vf__ inline void FillInt32VF(__ubuf__ int32_t* outputAddr, int32_t value, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(int32_t);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = static_cast<uint32_t>(dataCount);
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
    uint32_t remain = static_cast<uint32_t>(dataCount);
    Reg::RegTensor<int32_t, Reg::RegTraitNumOne> inputReg;
    Reg::MaskReg mask;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<int32_t, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<int32_t, Reg::LoadDist::DIST_NORM>(inputReg, inputAddr + repeatIdx * VL);
        Reg::StoreAlign<int32_t, Reg::StoreDist::DIST_NORM_B32>(outputAddr + repeatIdx * VL, inputReg, mask);
    }
}

template <typename T, typename ScalarT>
__simd_vf__ inline void MinimumScalarPromoteVF(__ubuf__ T* inputAddr, __ubuf__ T* outputAddr, ScalarT scalarValue,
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
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<float, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(inputStorage, inputAddr + repeatIdx * VL);
        Reg::Cast<float, T, CAST_STORAGE_TO_FLOAT>(inputFloat, inputStorage, mask);
        MinimumScalarCompute<T, ScalarT>::template Apply<float>(outputFloat, inputFloat, scalarValue, mask);
        Reg::Cast<T, float, CAST_FLOAT_TO_STORAGE>(outputStorage, outputFloat, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputAddr + repeatIdx * VL, outputStorage, mask);
    }
}

template <typename T, typename ScalarT>
__simd_vf__ inline void MinimumScalarNativeVF(__ubuf__ T* inputAddr, __ubuf__ T* outputAddr, ScalarT scalarValue,
                                              uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(T);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = static_cast<uint32_t>(dataCount);
    Reg::MaskReg mask;
    Reg::RegTensor<T, Reg::RegTraitNumOne> inputReg;
    Reg::RegTensor<T, Reg::RegTraitNumOne> outputReg;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<T, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(inputReg, inputAddr + repeatIdx * VL);
        MinimumScalarCompute<T, ScalarT>::template Apply<T>(outputReg, inputReg, scalarValue, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(outputAddr + repeatIdx * VL, outputReg, mask);
    }
}
#endif

template <typename T, typename ScalarT>
struct MinimumScalarCompute {
#ifdef __CCE_AICORE__
    template <typename CalcT>
    __simd_callee__ static inline void Apply(Reg::RegTensor<CalcT, Reg::RegTraitNumOne>& outputReg,
                                             Reg::RegTensor<CalcT, Reg::RegTraitNumOne>& inputReg, ScalarT scalarValue,
                                             Reg::MaskReg& mask)
    {
        CalcT scalar;
        if constexpr (IsSameType<CalcT, float>::value) {
            scalar = ScalarToFloat(scalarValue);
        } else {
            scalar = static_cast<CalcT>(scalarValue);
        }

        Reg::RegTensor<CalcT, Reg::RegTraitNumOne> scalarReg;
        Reg::Duplicate(scalarReg, scalar, mask);
        Reg::Min(outputReg, inputReg, scalarReg, mask);
    }
#endif

    __aicore__ static inline void Run(LocalTensor<T> input, LocalTensor<T> output, ScalarT scalarValue,
                                      int64_t dataCount)
    {
#ifdef __CCE_AICORE__
        __ubuf__ T* inputAddr = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
        __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());

        if constexpr (IsSameType<T, int32_t>::value && IsSameType<ScalarT, int64_t>::value) {
            int64_t wideScalar = static_cast<int64_t>(scalarValue);
            if (wideScalar < -2147483648LL) {
                asc_vf_call<FillInt32VF>(reinterpret_cast<__ubuf__ int32_t*>(outputAddr),
                                         static_cast<int32_t>(wideScalar), static_cast<uint32_t>(dataCount));
                return;
            }
            if (wideScalar > 2147483647LL) {
                asc_vf_call<CopyInt32VF>(reinterpret_cast<__ubuf__ int32_t*>(inputAddr),
                                         reinterpret_cast<__ubuf__ int32_t*>(outputAddr),
                                         static_cast<uint32_t>(dataCount));
                return;
            }
        }

        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            asc_vf_call<MinimumScalarPromoteVF<T, ScalarT>>(inputAddr, outputAddr, scalarValue,
                                                            static_cast<uint32_t>(dataCount));
        } else {
            asc_vf_call<MinimumScalarNativeVF<T, ScalarT>>(inputAddr, outputAddr, scalarValue,
                                                           static_cast<uint32_t>(dataCount));
        }
#else
        (void)input;
        (void)output;
        (void)scalarValue;
        (void)dataCount;
#endif
    }
};

template <typename T, typename ScalarT, typename Tiling>
class ForeachMinimumScalarListRegbase
    : public ForeachRegbaseUnaryScalarList<T, Tiling, ForeachMinimumScalarListRegbase<T, ScalarT, Tiling>> {
public:
    using Self = ForeachMinimumScalarListRegbase<T, ScalarT, Tiling>;
    using Base = ForeachRegbaseUnaryScalarList<T, Tiling, Self>;
    using Base::Process;

    __aicore__ inline ForeachMinimumScalarListRegbase() : Base(*this) {}

    __aicore__ inline void Init(GM_ADDR inputs, GM_ADDR scalars, GM_ADDR outputs, GM_ADDR workspace,
                                const Tiling* tilingData, TPipe* pipe)
    {
        Base::Init(inputs, outputs, workspace, tilingData, pipe);
        scalarPtr_ = reinterpret_cast<__gm__ ScalarT*>(scalars);
    }

    __aicore__ inline void Compute(LocalTensor<T> input, LocalTensor<T> output, int64_t tensorIndex, int64_t dataCount)
    {
        MinimumScalarCompute<T, ScalarT>::Run(input, output, scalarPtr_[tensorIndex], dataCount);
    }

private:
    __gm__ ScalarT* scalarPtr_ = nullptr;
};
} // namespace ForeachMinimumScalarList

#endif // FOREACH_MINIMUM_SCALAR_LIST_REGBASE_H
