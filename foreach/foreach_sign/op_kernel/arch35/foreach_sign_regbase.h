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
 *        FP16/FP32/INT64 use the native Sign API; INT8/UINT8/INT32/BF16 use native
 *        register comparisons so no dtype is promoted beyond what the SIMT kernel does.
 */

#ifndef FOREACH_SIGN_REGBASE_H
#define FOREACH_SIGN_REGBASE_H

#include "../../foreach_utils/arch35/foreach_unary_regbase_common.h"

namespace ForeachSign {
using namespace AscendC;

template <typename T>
__simd_vf__ inline void SignNativeVF(__ubuf__ T* dst, __ubuf__ T* src, uint32_t dataCount)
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
        } else if constexpr (sizeof(T) == 4) {
            Reg::StoreAlign<T, Reg::StoreDist::DIST_NORM_B32>(dst + i * VL, dstReg, mask);
        } else {
            Reg::StoreAlign(dst + i * VL, dstReg, mask);
        }
    }
}

template <typename T>
struct SignPolicy {
    static constexpr uint32_t kExtraFloatBuffers = 0U;

    __aicore__ static inline void Run(LocalTensor<T> input, LocalTensor<T> output, uint32_t dataCount)
    {
        if constexpr (IsSameType<T, int8_t>::value || IsSameType<T, uint8_t>::value || IsSameType<T, int32_t>::value ||
                      IsSameType<T, bfloat16_t>::value) {
            __ubuf__ T* inputAddr = reinterpret_cast<__ubuf__ T*>(input.GetPhyAddr());
            __ubuf__ T* outputAddr = reinterpret_cast<__ubuf__ T*>(output.GetPhyAddr());
            asc_vf_call<SignNativeVF<T>>(inputAddr, outputAddr, dataCount);
        } else {
            Sign(output, input, dataCount);
        }
    }
};

template <typename T, typename Tiling>
using ForeachSignRegbase = ForeachFlatRegbase::FlatUnaryKernel<T, T, Tiling, SignPolicy<T>>;
} // namespace ForeachSign

#endif // FOREACH_SIGN_REGBASE_H
