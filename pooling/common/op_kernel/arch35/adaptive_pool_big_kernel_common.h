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
 * \file adaptive_pool_big_kernel_common.h
 * \brief Common kernel utilities for adaptive pool big kernel: StoreOneValue, LoadOneValue, LoadXLocalToReg, UpdateSum
 */
#ifndef ADAPTIVE_POOL_BIG_KERNEL_COMMON_H_
#define ADAPTIVE_POOL_BIG_KERNEL_COMMON_H_

#include "kernel_operator.h"

namespace PoolCommon {

using namespace AscendC;

constexpr MicroAPI::CastTrait CASTB4TOB2 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::NO_SAT,
                                            MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
constexpr MicroAPI::CastTrait CASTB2TOB4 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                            MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
constexpr int32_t DIGHT4 = 4;
constexpr uint32_t BUFFER_NUM = 2;

__aicore__ inline void SyncVectorToScalar()
{
    event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);
}

template <typename T, typename U>
__aicore__ inline void StoreOneValue(const __ubuf__ void* dstAddr, MicroAPI::RegTensor<U>& srcReg,
                                     MicroAPI::MaskReg& maskReg, uint32_t offset)
{
    auto addr = (__ubuf__ T*)dstAddr + offset;
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> regfp16;
        MicroAPI::Cast<half, float, CASTB4TOB2>(regfp16, srcReg, maskReg);
        MicroAPI::StoreAlign<half, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regfp16, maskReg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> regBf16;
        MicroAPI::Cast<bfloat16_t, float, CASTB4TOB2>(regBf16, srcReg, maskReg);
        MicroAPI::StoreAlign<bfloat16_t, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B16>(addr, regBf16, maskReg);
    } else if constexpr (sizeof(T) == DIGHT4) {
        MicroAPI::StoreAlign<T, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(addr, (MicroAPI::RegTensor<T>&)srcReg,
                                                                           maskReg);
    } else {
        MicroAPI::UnalignReg uReg;
        MicroAPI::StoreUnAlign(addr, srcReg, uReg, 1);
        MicroAPI::StoreUnAlignPost(addr, uReg, 0);
    }
}

template <typename U>
__aicore__ inline void LoadOneValue(const __ubuf__ void* srcAddr, MicroAPI::RegTensor<U>& dstReg,
                                    MicroAPI::MaskReg& preg, uint32_t offset)
{
    auto addr = (__ubuf__ U*)srcAddr + offset;
    if constexpr (sizeof(U) == DIGHT4) {
        MicroAPI::LoadAlign<U, MicroAPI::LoadDist::DIST_BRC_B32>(dstReg, addr);
    } else {
        MicroAPI::UnalignReg ureg;
        MicroAPI::LoadUnAlignPre(ureg, addr);
        MicroAPI::LoadUnAlign(dstReg, ureg, addr, 1);
    }
}

template <typename T, typename U>
__aicore__ inline void LoadXLocalToReg(const __ubuf__ void* srcAddr, MicroAPI::RegTensor<U>& dstReg,
                                       MicroAPI::MaskReg& preg, MicroAPI::AddrReg& offset)
{
    if constexpr (IsSameType<T, half>::value) {
        MicroAPI::RegTensor<half> regfp16;
        MicroAPI::LoadAlign<half, MicroAPI::LoadDist::DIST_UNPACK_B16>(regfp16, (__ubuf__ half*)srcAddr, offset);
        MicroAPI::Cast<float, half, CASTB2TOB4>(dstReg, regfp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        MicroAPI::RegTensor<bfloat16_t> regBf16;
        MicroAPI::LoadAlign<bfloat16_t, MicroAPI::LoadDist::DIST_UNPACK_B16>(regBf16, (__ubuf__ bfloat16_t*)srcAddr,
                                                                            offset);
        MicroAPI::Cast<float, bfloat16_t, CASTB2TOB4>(dstReg, regBf16, preg);
    } else {
        MicroAPI::LoadAlign(dstReg, (__ubuf__ float*)srcAddr, offset);
    }
}

template <typename U>
__aicore__ inline void UpdateSum(MicroAPI::RegTensor<U>& res, const __ubuf__ U* storeLocalAddr, int32_t offset)
{
    // get data from local mem
    MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<U, MicroAPI::MaskPattern::VL1>();
    MicroAPI::RegTensor<U> lastRes;

    // get last res from local mem
    LoadOneValue<U>(storeLocalAddr, lastRes, pregOne, offset);

    // calc sum
    MicroAPI::Add(res, res, lastRes, pregOne);
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
}

template <int32_t SPLIT_MODE, typename T, typename U>
__aicore__ inline void ComputeSumCommon(LocalTensor<T> xLocal, TBuf<QuePosition::VECCALC>& storeAddUB,
                                        int64_t dataCount)
{
    LocalTensor<U> storeAddLocal = storeAddUB.template Get<U>();
    __ubuf__ T* xLocalAddr = (__ubuf__ T*)xLocal.GetPhyAddr();
    __ubuf__ U* storeLocalAddr = (__ubuf__ U*)storeAddLocal.GetPhyAddr();

    uint32_t repeatCount = platform::GetVRegSize() / sizeof(U);
    uint16_t repeatTimes = ops::CeilDiv(static_cast<uint32_t>(dataCount), repeatCount);
    uint32_t dataCount_ = dataCount;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<U> vd0;
        MicroAPI::RegTensor<U> vd1;
        MicroAPI::RegTensor<U> res;
        MicroAPI::MaskReg sumMask = MicroAPI::CreateMask<U, MicroAPI::MaskPattern::VL1>();
        MicroAPI::Duplicate(res, static_cast<U>(0));
        for (uint16_t i = 0; i < repeatTimes; i++) {
            MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<U>(dataCount_);
            MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T>(i, repeatCount);
            LoadXLocalToReg<T, U>(xLocalAddr, vd0, p0, offset);
            MicroAPI::ReduceSum(vd1, vd0, p0);
            MicroAPI::Add(res, res, vd1, sumMask);
        }
        if constexpr (SPLIT_MODE != 0) {
            UpdateSum<U>(res, storeLocalAddr, 0);
        }
        StoreOneValue<U, U>(storeLocalAddr, res, sumMask, 0);
    }
}

template <typename KernelT, typename T>
__aicore__ inline void TransInputCommon(KernelT& kernel, TQue<QuePosition::VECIN, BUFFER_NUM>& inputQue,
                                        TQue<QuePosition::VECOUT, BUFFER_NUM>& transQue, uint32_t rowNum,
                                        uint32_t colNum)
{
    LocalTensor<T> srcLocal = inputQue.template DeQue<T>();
    LocalTensor<T> dstLocal = transQue.template AllocTensor<T>();

    if constexpr (IsSameType<T, float>::value) {
        kernel.template TransposeB32<T>(dstLocal, srcLocal, rowNum, colNum);
    } else {
        kernel.TransposeB16(dstLocal, srcLocal, rowNum, colNum);
    }

    SyncVectorToScalar();

    inputQue.FreeTensor(srcLocal);
    transQue.EnQue(dstLocal);
}

} // namespace PoolCommon

#endif // ADAPTIVE_POOL_BIG_KERNEL_COMMON_H_
