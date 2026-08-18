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
 * \file foreach_addcdiv_scalar_list_regbase.h
 * \brief RegBase kernel for ForeachAddcdivScalarList on Ascend950.
 */

#ifndef FOREACH_ADDCDIV_SCALAR_LIST_REGBASE_H
#define FOREACH_ADDCDIV_SCALAR_LIST_REGBASE_H

#include "../../foreach_utils/arch35/flat/foreach_regbase_ternary_scalar_list.h"

namespace ForeachAddcdivScalarList {
using namespace AscendC;

#ifdef __CCE_AICORE__
constexpr static Reg::CastTrait ADDC_CAST_STORAGE_TO_FLOAT = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

constexpr static Reg::CastTrait ADDC_CAST_FLOAT_TO_STORAGE = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::NO_SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};
#endif

template <typename ScalarT>
__simd_callee__ inline float AddcdivScalarToFloat(ScalarT value)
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
struct AddcdivCompute;

#ifdef __CCE_AICORE__
template <typename T, typename ScalarT>
__simd_vf__ inline void AddcdivPromoteVF(__ubuf__ T* x1Addr, __ubuf__ T* x2Addr, __ubuf__ T* x3Addr,
                                         __ubuf__ T* outputAddr, ScalarT scalarValue, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = static_cast<uint32_t>(dataCount);
    Reg::MaskReg mask;
    Reg::RegTensor<T, Reg::RegTraitNumOne> x1Storage;
    Reg::RegTensor<T, Reg::RegTraitNumOne> x2Storage;
    Reg::RegTensor<T, Reg::RegTraitNumOne> x3Storage;
    Reg::RegTensor<T, Reg::RegTraitNumOne> outputStorage;
    Reg::RegTensor<float, Reg::RegTraitNumOne> x1Float;
    Reg::RegTensor<float, Reg::RegTraitNumOne> x2Float;
    Reg::RegTensor<float, Reg::RegTraitNumOne> x3Float;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<float, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(x1Storage, x1Addr + repeatIdx * VL);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(x2Storage, x2Addr + repeatIdx * VL);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(x3Storage, x3Addr + repeatIdx * VL);
        Reg::Cast<float, T, ADDC_CAST_STORAGE_TO_FLOAT>(x1Float, x1Storage, mask);
        Reg::Cast<float, T, ADDC_CAST_STORAGE_TO_FLOAT>(x2Float, x2Storage, mask);
        Reg::Cast<float, T, ADDC_CAST_STORAGE_TO_FLOAT>(x3Float, x3Storage, mask);
        AddcdivCompute<T, ScalarT>::template Apply<float>(x1Float, x2Float, x3Float, scalarValue, mask);
        Reg::Cast<T, float, ADDC_CAST_FLOAT_TO_STORAGE>(outputStorage, x1Float, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(outputAddr + repeatIdx * VL, outputStorage, mask);
    }
}

template <typename T, typename ScalarT>
__simd_vf__ inline void AddcdivNativeVF(__ubuf__ T* x1Addr, __ubuf__ T* x2Addr, __ubuf__ T* x3Addr,
                                        __ubuf__ T* outputAddr, ScalarT scalarValue, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(T);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = static_cast<uint32_t>(dataCount);
    Reg::MaskReg mask;
    Reg::RegTensor<T, Reg::RegTraitNumOne> x1Reg;
    Reg::RegTensor<T, Reg::RegTraitNumOne> x2Reg;
    Reg::RegTensor<T, Reg::RegTraitNumOne> x3Reg;
    for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
        mask = Reg::UpdateMask<T, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(x1Reg, x1Addr + repeatIdx * VL);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(x2Reg, x2Addr + repeatIdx * VL);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_NORM>(x3Reg, x3Addr + repeatIdx * VL);
        AddcdivCompute<T, ScalarT>::template Apply<T>(x1Reg, x2Reg, x3Reg, scalarValue, mask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(outputAddr + repeatIdx * VL, x1Reg, mask);
    }
}
#endif

template <typename T, typename ScalarT>
struct AddcdivCompute {
#ifdef __CCE_AICORE__
    template <typename CalcT>
    __simd_callee__ static inline void Apply(Reg::RegTensor<CalcT, Reg::RegTraitNumOne>& x1Reg,
                                             Reg::RegTensor<CalcT, Reg::RegTraitNumOne>& x2Reg,
                                             Reg::RegTensor<CalcT, Reg::RegTraitNumOne>& x3Reg, ScalarT scalarValue,
                                             Reg::MaskReg& mask)
    {
        CalcT scalar;
        if constexpr (IsSameType<CalcT, float>::value) {
            scalar = AddcdivScalarToFloat(scalarValue);
        } else {
            scalar = static_cast<CalcT>(scalarValue);
        }

        Reg::RegTensor<CalcT, Reg::RegTraitNumOne> productReg;
        Reg::Div(productReg, x2Reg, x3Reg, mask);

        if constexpr (IsSameType<CalcT, int32_t>::value) {
            Reg::RegTensor<int32_t, Reg::RegTraitNumOne> scalarReg;
            Reg::Duplicate(scalarReg, scalar, mask);
            Reg::Mul(productReg, productReg, scalarReg, mask);
            Reg::Add(x1Reg, x1Reg, productReg, mask);
        } else {
            Reg::Axpy(x1Reg, productReg, scalar, mask);
        }
    }
#endif

    __aicore__ static inline void Run(LocalTensor<T> x1, LocalTensor<T> x2, LocalTensor<T> x3, LocalTensor<T> output,
                                      ScalarT scalarValue, int64_t dataCount)
    {
#ifdef __CCE_AICORE__
        __ubuf__ T* x1Addr = reinterpret_cast<__ubuf__ T*>(x1.GetPhyAddr());
        __ubuf__ T* x2Addr = reinterpret_cast<__ubuf__ T*>(x2.GetPhyAddr());
        __ubuf__ T* x3Addr = reinterpret_cast<__ubuf__ T*>(x3.GetPhyAddr());
        __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());

        if constexpr (IsSameType<T, half>::value || IsSameType<T, bfloat16_t>::value) {
            asc_vf_call<AddcdivPromoteVF<T, ScalarT>>(x1Addr, x2Addr, x3Addr, outputAddr, scalarValue,
                                                      static_cast<uint32_t>(dataCount));
        } else {
            asc_vf_call<AddcdivNativeVF<T, ScalarT>>(x1Addr, x2Addr, x3Addr, outputAddr, scalarValue,
                                                     static_cast<uint32_t>(dataCount));
        }
#else
        (void)x1;
        (void)x2;
        (void)x3;
        (void)output;
        (void)scalarValue;
        (void)dataCount;
#endif
    }
};

template <typename T, typename ScalarT, typename Tiling>
class ForeachAddcdivScalarListRegbase
    : public ForeachRegbaseTernaryScalarList<T, Tiling, ForeachAddcdivScalarListRegbase<T, ScalarT, Tiling>> {
public:
    using Self = ForeachAddcdivScalarListRegbase<T, ScalarT, Tiling>;
    using Base = ForeachRegbaseTernaryScalarList<T, Tiling, Self>;
    using Base::Process;

    __aicore__ inline ForeachAddcdivScalarListRegbase() : Base(*this) {}

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR x3, GM_ADDR scalars, GM_ADDR output, GM_ADDR workspace,
                                const Tiling* tilingData, TPipe* pipe)
    {
        Base::Init(x1, x2, x3, output, workspace, tilingData, pipe);
        scalarPtr_ = reinterpret_cast<__gm__ ScalarT*>(scalars);
    }

    __aicore__ inline void Compute(LocalTensor<T> x1, LocalTensor<T> x2, LocalTensor<T> x3, LocalTensor<T> output,
                                   int64_t tensorIndex, int64_t dataCount)
    {
        AddcdivCompute<T, ScalarT>::Run(x1, x2, x3, output, scalarPtr_[tensorIndex], dataCount);
    }

private:
    __gm__ ScalarT* scalarPtr_ = nullptr;
};
} // namespace ForeachAddcdivScalarList

#endif // FOREACH_ADDCDIV_SCALAR_LIST_REGBASE_H
