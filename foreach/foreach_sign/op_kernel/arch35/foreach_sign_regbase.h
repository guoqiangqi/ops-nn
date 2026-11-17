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
 * \file foreach_sign_regbase.h
 * \brief Reg-only compute policy for ForeachSign on Ascend950.
 *        Every dtype keeps the SIMT promotion rule: no dtype is promoted for sign.
 */

#ifndef FOREACH_SIGN_REGBASE_H
#define FOREACH_SIGN_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachSign {
using namespace AscendC;

template <typename T>
__simd_vf__ inline void Sign16Or32VF(__ubuf__ T* dst, __ubuf__ T* src, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(T);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::MaskReg ltMask;
    Reg::MaskReg gtMask;
    Reg::RegTensor<T, Reg::RegTraitNumOne> srcReg;
    Reg::RegTensor<T, Reg::RegTraitNumOne> dstReg;
    Reg::RegTensor<T, Reg::RegTraitNumOne> zeroReg;
    Reg::RegTensor<T, Reg::RegTraitNumOne> oneReg;
    Reg::RegTensor<T, Reg::RegTraitNumOne> negOneReg;
    Reg::RegTensor<T, Reg::RegTraitNumOne> selReg;
    Reg::Duplicate(zeroReg, 0);
    Reg::Duplicate(oneReg, 1);
    Reg::Duplicate(negOneReg, -1);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = Reg::UpdateMask<T, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign(srcReg, src + i * VL);
        Reg::CompareScalar<T, CMPMODE::LT>(ltMask, srcReg, 0, mask);
        Reg::CompareScalar<T, CMPMODE::GT>(gtMask, srcReg, 0, mask);
        Reg::Select(selReg, negOneReg, zeroReg, ltMask);
        Reg::Select(dstReg, oneReg, selReg, gtMask);
        if constexpr (sizeof(T) == 2) {
            Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B16>(dst + i * VL, dstReg, mask);
        } else {
            Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(dst + i * VL, dstReg, mask);
        }
    }
}

__simd_vf__ inline void Sign64VF(__ubuf__ int64_t* dst, __ubuf__ int64_t* src, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(int64_t) * 2;
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::MaskReg ltMask;
    Reg::MaskReg gtMask;
    Reg::RegTensor<int64_t, Reg::RegTraitNumTwo> srcReg;
    Reg::RegTensor<int64_t, Reg::RegTraitNumTwo> dstReg;
    Reg::RegTensor<int64_t, Reg::RegTraitNumTwo> zeroReg;
    Reg::RegTensor<int64_t, Reg::RegTraitNumTwo> oneReg;
    Reg::RegTensor<int64_t, Reg::RegTraitNumTwo> negOneReg;
    Reg::RegTensor<int64_t, Reg::RegTraitNumTwo> selReg;
    Reg::Duplicate(zeroReg, 0);
    Reg::Duplicate(oneReg, 1);
    Reg::Duplicate(negOneReg, -1);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = Reg::UpdateMask<int64_t, Reg::RegTraitNumTwo>(remain);
        Reg::LoadAlign(srcReg, src + i * VL);
        Reg::CompareScalar<int64_t, CMPMODE::LT>(ltMask, srcReg, 0, mask);
        Reg::CompareScalar<int64_t, CMPMODE::GT>(gtMask, srcReg, 0, mask);
        Reg::Select(selReg, negOneReg, zeroReg, ltMask);
        Reg::Select(dstReg, oneReg, selReg, gtMask);
        Reg::StoreAlign(dst + i * VL, dstReg, mask);
    }
}

__simd_vf__ inline void SignBf16VF(__ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* src, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(uint16_t);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::MaskReg isZeroMask;
    Reg::MaskReg isNaNeMask;
    Reg::MaskReg isNegMask;
    Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> srcReg;
    Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> dstReg;
    Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> absBits;
    Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> signBits;
    Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> absMask;
    Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> signMask;
    Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> zeroBits;
    Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> oneBits;
    Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> negOneBits;
    Reg::RegTensor<uint16_t, Reg::RegTraitNumOne> selReg;
    Reg::Duplicate(absMask, 0x7FFFU);
    Reg::Duplicate(signMask, 0x8000U);
    Reg::Duplicate(zeroBits, 0U);
    Reg::Duplicate(oneBits, 0x3F80U);
    Reg::Duplicate(negOneBits, 0xBF80U);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = Reg::UpdateMask<uint16_t, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign(srcReg, reinterpret_cast<__ubuf__ uint16_t*>(src) + i * VL);
        Reg::And(absBits, srcReg, absMask, mask);
        Reg::And(signBits, srcReg, signMask, mask);
        Reg::CompareScalar<uint16_t, CMPMODE::EQ>(isZeroMask, absBits, 0U, mask);
        Reg::CompareScalar<uint16_t, CMPMODE::GT>(isNaNeMask, absBits, 0x7F80U, mask);
        Reg::CompareScalar<uint16_t, CMPMODE::NE>(isNegMask, signBits, 0U, mask);
        Reg::Select(selReg, negOneBits, oneBits, isNegMask);
        Reg::Select(selReg, zeroBits, selReg, isZeroMask);
        Reg::Select(dstReg, zeroBits, selReg, isNaNeMask);
        Reg::StoreAlign<uint16_t, Reg::StoreDist::DIST_NORM_B16>(reinterpret_cast<__ubuf__ uint16_t*>(dst) + i * VL,
                                                                 dstReg, mask);
    }
}

template <typename T>
__simd_vf__ inline void SignInt8VF(__ubuf__ T* dst, __ubuf__ T* src, uint32_t dataCount)
{
    using ComputeT = typename std::conditional<IsSameType<T, int8_t>::value, int32_t, uint32_t>::type;
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(ComputeT);
    static constexpr Reg::CastTrait CAST_TRAIT = {Reg::RegLayout::ZERO, Reg::SatMode::SAT, Reg::MaskMergeMode::ZEROING,
                                                  RoundMode::CAST_NONE};
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::MaskReg ltMask;
    Reg::MaskReg gtMask;
    Reg::RegTensor<T, Reg::RegTraitNumOne> srcStorage;
    Reg::RegTensor<ComputeT, Reg::RegTraitNumOne> srcReg;
    Reg::RegTensor<ComputeT, Reg::RegTraitNumOne> dstReg;
    Reg::RegTensor<ComputeT, Reg::RegTraitNumOne> zeroReg;
    Reg::RegTensor<ComputeT, Reg::RegTraitNumOne> oneReg;
    Reg::RegTensor<ComputeT, Reg::RegTraitNumOne> negOneReg;
    Reg::RegTensor<ComputeT, Reg::RegTraitNumOne> selReg;
    Reg::Duplicate(zeroReg, 0);
    Reg::Duplicate(oneReg, 1);
    Reg::Duplicate(negOneReg, -1);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = Reg::UpdateMask<ComputeT, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK4_B8>(srcStorage, src + i * VL);
        Reg::Cast<ComputeT, T, CAST_TRAIT>(srcReg, srcStorage, mask);
        Reg::CompareScalar<ComputeT, CMPMODE::LT>(ltMask, srcReg, 0, mask);
        Reg::CompareScalar<ComputeT, CMPMODE::GT>(gtMask, srcReg, 0, mask);
        Reg::Select(selReg, negOneReg, zeroReg, ltMask);
        Reg::Select(dstReg, oneReg, selReg, gtMask);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK4_B32>(dst + i * VL,
                                                           (Reg::RegTensor<T, Reg::RegTraitNumOne>&)dstReg, mask);
    }
}

template <typename T>
struct SignPolicy {
    static constexpr uint32_t kExtraFloatBuffers = 0U;

    __aicore__ static inline void Run(LocalTensor<T> input, LocalTensor<T> output, uint32_t dataCount)
    {
        __ubuf__ T* inputAddr = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
        __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
        if constexpr (IsSameType<T, float>::value || IsSameType<T, half>::value || IsSameType<T, int32_t>::value) {
            asc_vf_call<Sign16Or32VF<T>>(inputAddr, outputAddr, dataCount);
        } else if constexpr (IsSameType<T, int64_t>::value) {
            asc_vf_call<Sign64VF>(inputAddr, outputAddr, dataCount);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            asc_vf_call<SignBf16VF>(reinterpret_cast<__ubuf__ bfloat16_t*>(inputAddr),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(outputAddr), dataCount);
        } else {
            asc_vf_call<SignInt8VF<T>>(inputAddr, outputAddr, dataCount);
        }
    }
};

template <typename T, typename Tiling>
using ForeachSignRegbase = ForeachFlatRegbase::FlatUnaryKernel<T, T, Tiling, SignPolicy<T>>;
} // namespace ForeachSign

#endif // FOREACH_SIGN_REGBASE_H
