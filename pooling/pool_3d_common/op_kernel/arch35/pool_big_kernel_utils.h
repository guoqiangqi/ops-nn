/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef POOL_BIG_KERNEL_UTILS_H_
#define POOL_BIG_KERNEL_UTILS_H_

#include "kernel_operator.h"
#include "../adaptive_pool_common/arch35/adaptive_pool_big_kernel_utils.h"

namespace PoolBigKernelUtils {
using namespace AscendC;
using AdaptivePoolOp::StoreOneValue;
using AdaptivePoolOp::LoadOneValue;
using AdaptivePoolOp::LoadXLocalToReg;
using AdaptivePoolOp::CASTB4TOB2;
using AdaptivePoolOp::CASTB2TOB4;
using AdaptivePoolOp::CASTB4TOB8;

constexpr int32_t FOUR = 4;

template <typename T>
__aicore__ inline void DuplicateNegInfReg(MicroAPI::RegTensor<T>& negInfReg)
{
    constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
    constexpr uint16_t FLOAT16_NEG_INF = 0xFC00;
    constexpr uint16_t BFLOAT16_NEG_INF = 0xFF80;
    using computeType = std::conditional_t<std::is_same<T, float>::value, uint32_t, uint16_t>;

    if constexpr (std::is_same<T, float>::value) {
        MicroAPI::Duplicate((MicroAPI::RegTensor<computeType>&)negInfReg, FLOAT32_NEG_INF);
    } else if constexpr (std::is_same<T, half>::value) {
        MicroAPI::Duplicate((MicroAPI::RegTensor<computeType>&)negInfReg, FLOAT16_NEG_INF);
    } else {
        MicroAPI::Duplicate((MicroAPI::RegTensor<computeType>&)negInfReg, BFLOAT16_NEG_INF);
    }
}

template <typename T>
__aicore__ inline void DuplicateNegInf(const __ubuf__ void* dstAddr, uint32_t calNum, uint32_t offset)
{
    MicroAPI::RegTensor<T> v0;
    MicroAPI::UnalignRegForStore u0;
    DuplicateNegInfReg<T>(v0);
    __ubuf__ T* addr = (__ubuf__ T*)dstAddr + offset;
    MicroAPI::StoreUnAlign(addr, v0, u0, calNum);
    MicroAPI::StoreUnAlignPost(addr, u0, 0);
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
}

template <typename T, bool SPLITKW>
__aicore__ inline void CalcRealIndex(Reg::RegTensor<T>& resIndex, Reg::RegTensor<int32_t>& index, int64_t curKw,
                                     int64_t inputW, int64_t offset)
{
    Reg::MaskReg pregOneIndex = Reg::CreateMask<int32_t, Reg::MaskPattern::VL1>();

    Reg::RegTensor<T> indexCast;
    if constexpr (IsSameType<T, int64_t>::value) {
        MicroAPI::Cast<int64_t, int32_t, CASTB4TOB8>(indexCast, index, pregOneIndex);
    } else {
        Reg::Move(indexCast, index, pregOneIndex);
    }
    if constexpr (SPLITKW) {
        Reg::Adds(resIndex, indexCast, static_cast<T>(offset), pregOneIndex);
    } else {
        Reg::RegTensor<T> wLen;
        Reg::RegTensor<T> v0;
        Reg::RegTensor<T> v1;
        Reg::Duplicate(wLen, static_cast<T>(curKw), pregOneIndex);
        Reg::Div(v0, indexCast, wLen, pregOneIndex);
        Reg::Muls(resIndex, v0, inputW, pregOneIndex);
        Reg::Adds(resIndex, resIndex, static_cast<T>(offset), pregOneIndex);
        Reg::Mul(wLen, wLen, v0, pregOneIndex);
        Reg::Sub(v0, indexCast, wLen, pregOneIndex);
        Reg::Add(resIndex, resIndex, v0, pregOneIndex);
    }
}

template <typename T>
__aicore__ inline void ReduceMaxWithIndex(MicroAPI::RegTensor<T>& dst, MicroAPI::RegTensor<int32_t>& dstIndex,
                                          MicroAPI::RegTensor<T>& src, MicroAPI::RegTensor<int32_t>& srcIndex,
                                          int32_t indexPadValue)
{
    Reg::MaskReg maskAll = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
    Reg::MaskReg notNanMaskReg;
    Reg::MaskReg nanMaskReg;
    Reg::RegTensor<T> vd1;
    Reg::RegTensor<T> vd2;
    Reg::RegTensor<int32_t> nanIndex;
    Reg::Duplicate(nanIndex, indexPadValue);
    Reg::Compare<T, CMPMODE::NE>(nanMaskReg, src, src, maskAll);
    Reg::Not(notNanMaskReg, nanMaskReg, maskAll);
    Reg::Select(nanIndex, srcIndex, nanIndex, nanMaskReg);
    Reg::Reduce<Reg::ReduceType::MAX>(nanIndex, nanIndex, maskAll);
    Reg::Reduce<Reg::ReduceType::MAX>(vd1, src, notNanMaskReg);
    Reg::Duplicate(vd2, vd1, maskAll);
    Reg::Compare<T, CMPMODE::EQ>(notNanMaskReg, src, vd2, maskAll);
    Reg::Reduce<Reg::ReduceType::MIN>(dstIndex, srcIndex, notNanMaskReg);
    Reg::Compares<int32_t, CMPMODE::NE>(nanMaskReg, nanIndex, indexPadValue, maskAll);
    Reg::Select(dstIndex, nanIndex, dstIndex, nanMaskReg);
    Reg::Duplicate(dstIndex, dstIndex, maskAll);
    Reg::Compare<int32_t, CMPMODE::EQ>(notNanMaskReg, dstIndex, srcIndex, maskAll);
    Reg::Reduce<Reg::ReduceType::MAX>(dst, src, notNanMaskReg);
    Reg::Compares<int32_t, CMPMODE::EQ>(notNanMaskReg, dstIndex, indexPadValue, maskAll);
    Reg::Duplicate(nanIndex, static_cast<int32_t>(0));
    Reg::Select(dstIndex, nanIndex, dstIndex, notNanMaskReg);
}

} // namespace PoolBigKernelUtils
#endif // POOL_BIG_KERNEL_UTILS_H_
