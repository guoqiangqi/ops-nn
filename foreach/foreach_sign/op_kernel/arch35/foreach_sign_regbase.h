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
 * \brief Compute policy for ForeachSign on Ascend950.
 *        FP16/FP32/INT64 use the native Sign API; INT8/UINT8 compare through exact
 *        INT32/UINT32 widening; BF16 compares through exact FP32 widening.
 */

#ifndef FOREACH_SIGN_REGBASE_H
#define FOREACH_SIGN_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachSign {
using namespace AscendC;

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

__simd_vf__ inline void SignBf16VF(__ubuf__ bfloat16_t* dst, __ubuf__ bfloat16_t* src, uint32_t dataCount)
{
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::MaskReg ltMask;
    Reg::MaskReg gtMask;
    Reg::RegTensor<bfloat16_t, Reg::RegTraitNumOne> srcStorage;
    Reg::RegTensor<bfloat16_t, Reg::RegTraitNumOne> dstStorage;
    Reg::RegTensor<float, Reg::RegTraitNumOne> srcReg;
    Reg::RegTensor<float, Reg::RegTraitNumOne> dstReg;
    Reg::RegTensor<float, Reg::RegTraitNumOne> zeroReg;
    Reg::RegTensor<float, Reg::RegTraitNumOne> oneReg;
    Reg::RegTensor<float, Reg::RegTraitNumOne> negOneReg;
    Reg::RegTensor<float, Reg::RegTraitNumOne> selReg;
    Reg::Duplicate(zeroReg, 0.0f);
    Reg::Duplicate(oneReg, 1.0f);
    Reg::Duplicate(negOneReg, -1.0f);
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        mask = Reg::UpdateMask<float, Reg::RegTraitNumOne>(remain);
        Reg::LoadAlign<bfloat16_t, Reg::LoadDist::DIST_UNPACK_B16>(srcStorage, src + i * VL);
        Reg::Cast<float, bfloat16_t, ForeachUnaryRegbase::UNARY_CAST_TO_FLOAT>(srcReg, srcStorage, mask);
        Reg::CompareScalar<float, CMPMODE::LT>(ltMask, srcReg, 0.0f, mask);
        Reg::CompareScalar<float, CMPMODE::GT>(gtMask, srcReg, 0.0f, mask);
        Reg::Select(selReg, negOneReg, zeroReg, ltMask);
        Reg::Select(dstReg, oneReg, selReg, gtMask);
        Reg::Cast<bfloat16_t, float, ForeachUnaryRegbase::UNARY_CAST_TO_STORAGE>(dstStorage, dstReg, mask);
        Reg::StoreAlign<bfloat16_t, Reg::StoreDist::DIST_PACK_B32>(dst + i * VL, dstStorage, mask);
    }
}

template <typename T>
__simd_vf__ inline void SignInt32VF(__ubuf__ T* dst, __ubuf__ T* src, uint32_t dataCount)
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
        Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(dst + i * VL, dstReg, mask);
    }
}

template <typename T>
struct SignPolicy {
    static constexpr uint32_t kExtraFloatBuffers = 0U;

    __aicore__ static inline void Run(LocalTensor<T> input, LocalTensor<T> output, uint32_t dataCount)
    {
        if constexpr (IsSameType<T, int8_t>::value || IsSameType<T, uint8_t>::value) {
            __ubuf__ T* inputAddr = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
            __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
            asc_vf_call<SignInt8VF<T>>(inputAddr, outputAddr, dataCount);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            __ubuf__ T* inputAddr = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
            __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
            asc_vf_call<SignBf16VF>(reinterpret_cast<__ubuf__ bfloat16_t*>(inputAddr),
                                    reinterpret_cast<__ubuf__ bfloat16_t*>(outputAddr), dataCount);
        } else if constexpr (IsSameType<T, int32_t>::value) {
            __ubuf__ T* inputAddr = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
            __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
            asc_vf_call<SignInt32VF<T>>(inputAddr, outputAddr, dataCount);
        } else {
            Sign(output, input, dataCount);
        }
    }
};

template <typename T, typename Tiling>
using ForeachSignRegbase = ForeachFlatRegbase::FlatUnaryKernel<T, T, Tiling, SignPolicy<T>>;
} // namespace ForeachSign

#endif // FOREACH_SIGN_REGBASE_H
