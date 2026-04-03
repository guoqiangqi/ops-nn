/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024-2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file simple_softmax_impl.h
 * \brief
 */
#ifndef IMPL_ACTIVATION_SOFTMAX_C310_SOFTMAX_FLASH_IMPL_H
#define IMPL_ACTIVATION_SOFTMAX_C310_SOFTMAX_FLASH_IMPL_H

#include "softmax_common_impl.h"

namespace AscendC {
namespace Internal {
template <typename T1, typename T2>
__aicore__ inline void SoftmaxFlashNDImpl(__local_mem__ T1* dstUb, __local_mem__ T2* sumUb,
    __local_mem__ T2* maxUb, __local_mem__ T1* srcUb, __local_mem__ T1* expMaxUb, __local_mem__ T2* inSumUb,
    __local_mem__ T2* inMaxUb, __local_mem__ float* workUb, __local_mem__ float* tmpUb, const uint16_t srcM,
    const uint16_t repeatTimes, const uint32_t srcK)
{
    constexpr uint32_t stride = GetVecLen() / sizeof(float);
    constexpr uint32_t blockStride = GetDataBlockSizeInBytes() / sizeof(T2);
    NotNumUnion notNum;
    notNum.i = F32_NEG_INF;

    MicroAPI::MaskReg maskFull = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskExpMax = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::VL16>();
    MicroAPI::MaskReg maskOneBlk;
    if constexpr (IsSameType<T2, half>::value) {
        maskOneBlk = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::VL16>();
    } else {
        maskOneBlk = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::VL8>();
    }
    MicroAPI::RegTensor<float> srcVreg;
    MicroAPI::RegTensor<float> maxVreg;
    MicroAPI::RegTensor<float> expMaxVreg;
    MicroAPI::RegTensor<float> sumVreg;
    MicroAPI::RegTensor<float> tmpVreg;
    MicroAPI::RegTensor<float> dstVreg;
    MicroAPI::RegTensor<T1> t1Reg;

    for (uint16_t i = 0; i < srcM; ++i) {
        MicroAPI::Duplicate(maxVreg, notNum.f);
        for (uint16_t j = 0; j < repeatTimes; ++j) {
            LoadIfNeedCast<T1>(srcVreg, srcUb + i * srcK + j * stride, maskFull);
            MicroAPI::Max(maxVreg, maxVreg, srcVreg, maskFull);
        }
        MicroAPI::ReduceMax(maxVreg, maxVreg, maskFull);
        MicroAPI::Duplicate(maxVreg, maxVreg, maskOneBlk);
        LoadIfNeedCast<T2>(tmpVreg, inMaxUb + i * blockStride, maskOneBlk);
        MicroAPI::Max(maxVreg, maxVreg, tmpVreg, maskOneBlk);
        StoreIfNeedCast<T2>(maxUb + i * blockStride, maxVreg, maskOneBlk);

        MicroAPI::FusedExpSub(expMaxVreg, tmpVreg, maxVreg, maskOneBlk);
        MicroAPI::Duplicate(sumVreg, 0);
        MicroAPI::Duplicate(maxVreg, maxVreg, maskFull);
        for (uint16_t j = 0; j < repeatTimes; ++j) {
            LoadIfNeedCast<T1>(srcVreg, srcUb + i * srcK + j * stride, maskFull);
            MicroAPI::FusedExpSub(tmpVreg, srcVreg, maxVreg, maskFull);
            StoreIfNeedCast<float>(workUb + i * srcK + j * stride, tmpVreg, maskFull);
            MicroAPI::Add(sumVreg, sumVreg, tmpVreg, maskFull);
        }
        MicroAPI::ReduceSum(sumVreg, sumVreg, maskFull);
        MicroAPI::Duplicate(sumVreg, sumVreg, maskOneBlk);
        LoadIfNeedCast<T2>(tmpVreg, inSumUb + i * blockStride, maskOneBlk);
        MicroAPI::MulAddDst(sumVreg, expMaxVreg, tmpVreg, maskOneBlk);
        MicroAPI::Mul(tmpVreg, expMaxVreg, tmpVreg, maskOneBlk);
        MicroAPI::Div(expMaxVreg, tmpVreg, sumVreg, maskOneBlk);
        if constexpr (sizeof(T1) == 2 && sizeof (T2) == 4) {
            MicroAPI::Interleave(expMaxVreg, tmpVreg, expMaxVreg, expMaxVreg);
            StoreIfNeedCast<T1>(expMaxUb + i * blockStride * 2, expMaxVreg, maskExpMax);
        } else {
            StoreIfNeedCast<T1>(expMaxUb + i * blockStride, expMaxVreg, maskOneBlk);
        }

        StoreIfNeedCast<T2>(sumUb + i * blockStride, sumVreg, maskOneBlk);
        if constexpr (sizeof(T2) == sizeof(half)) {
            MicroAPI::DataCopy(tmpUb + i * blockStride, sumVreg, maskOneBlk);
        }
    }

    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();

    for (uint16_t i = 0; i < srcM; ++i) {
        if constexpr (sizeof(T2) == sizeof(half)) {
            MicroAPI::DataCopy(sumVreg, tmpUb + i * blockStride);
        } else {
            MicroAPI::DataCopy(sumVreg, sumUb + i * blockStride);
        }
        MicroAPI::Duplicate(sumVreg, sumVreg, maskFull);
        for (uint16_t j = 0; j < repeatTimes; ++j) {
            MicroAPI::DataCopy(tmpVreg, workUb + i * srcK + j * stride);
            MicroAPI::Div(dstVreg, tmpVreg, sumVreg, maskFull);
            StoreIfNeedCast<T1>(dstUb + i * srcK + j * stride, dstVreg, maskFull);
        }
    }
}

template <typename T1, typename T2>
__aicore__ inline void SoftmaxFlashNDWithTailImpl(__local_mem__ T1* dstUb, __local_mem__ T2* sumUb,
    __local_mem__ T2* maxUb, __local_mem__ T1* srcUb, __local_mem__ T1* expMaxUb, __local_mem__ T2* inSumUb,
    __local_mem__ T2* inMaxUb, __local_mem__ float* workUb, __local_mem__ float* tmpUb, const uint16_t srcM,
    const uint16_t repeatTimes, const uint32_t srcK, const uint32_t originK)
{
    constexpr uint32_t stride = GetVecLen() / sizeof(float);
    constexpr uint32_t blockStride = GetDataBlockSizeInBytes() / sizeof(T2);
    NotNumUnion notNum;
    notNum.i = F32_NEG_INF;

    MicroAPI::MaskReg maskCnt;
    MicroAPI::MaskReg maskFull = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg maskExpMax = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::VL16>();
    MicroAPI::MaskReg maskOneBlk;
    if constexpr (IsSameType<T2, half>::value) {
        maskOneBlk = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::VL16>();
    } else {
        maskOneBlk = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::VL8>();
    }
    MicroAPI::RegTensor<float> srcVreg;
    MicroAPI::RegTensor<float> maxVreg;
    MicroAPI::RegTensor<float> expMaxVreg;
    MicroAPI::RegTensor<float> sumVreg;
    MicroAPI::RegTensor<float> tmpVreg;
    MicroAPI::RegTensor<float> minVreg;
    MicroAPI::RegTensor<float> dstVreg;
    MicroAPI::RegTensor<T1> t1Reg;

    Duplicate(minVreg, notNum.f);
    for (uint16_t i = 0; i < srcM; ++i) {
        uint32_t sreg = originK;
        Duplicate(maxVreg, notNum.f);
        for (uint16_t j = 0; j < static_cast<uint16_t>(repeatTimes - 1); ++j) {
            maskCnt = MicroAPI::UpdateMask<uint32_t>(sreg);
            LoadIfNeedCast<T1>(srcVreg, srcUb + i * srcK + j * stride, maskFull);
            MicroAPI::Max(maxVreg, maxVreg, srcVreg, maskCnt);
        }
        maskCnt = MicroAPI::UpdateMask<uint32_t>(sreg);
        LoadIfNeedCast<T1>(srcVreg, srcUb + i * srcK + (repeatTimes - 1) * stride, maskFull);
        MicroAPI::Select(srcVreg, srcVreg, minVreg, maskCnt);
        MicroAPI::Max(maxVreg, maxVreg, srcVreg, maskFull);

        MicroAPI::ReduceMax(maxVreg, maxVreg, maskFull);
        Duplicate(maxVreg, maxVreg, maskOneBlk);
        LoadIfNeedCast<T2>(tmpVreg, inMaxUb + i *blockStride, maskOneBlk);
        MicroAPI::Max(maxVreg, maxVreg, tmpVreg, maskOneBlk);
        StoreIfNeedCast<T2>(maxUb + i * blockStride, maxVreg, maskOneBlk);

        MicroAPI::FusedExpSub(expMaxVreg, tmpVreg, maxVreg, maskOneBlk);
        Duplicate(sumVreg, 0);
        Duplicate(maxVreg, maxVreg, maskFull);
        sreg = originK;
        for (uint16_t j = 0; j < repeatTimes; ++j) {
            maskCnt = MicroAPI::UpdateMask<uint32_t>(sreg);
            LoadIfNeedCast<T1>(srcVreg, srcUb + i * srcK + j * stride, maskFull);
            MicroAPI::FusedExpSub(tmpVreg, srcVreg, maxVreg, maskCnt);
            StoreIfNeedCast<float>(workUb + i * srcK + j * stride, tmpVreg, maskCnt);
            MicroAPI::Add(sumVreg, sumVreg, tmpVreg, maskFull);
        }
        MicroAPI::ReduceSum(sumVreg, sumVreg, maskFull);
        Duplicate(sumVreg, sumVreg, maskOneBlk);
        LoadIfNeedCast<T2>(tmpVreg, inSumUb + i * blockStride, maskOneBlk);
        MicroAPI::MulAddDst(sumVreg, expMaxVreg, tmpVreg, maskOneBlk);
        MicroAPI::Mul(tmpVreg, expMaxVreg, tmpVreg, maskOneBlk);
        MicroAPI::Div(expMaxVreg, tmpVreg, sumVreg, maskOneBlk);
        if constexpr (sizeof(T1) == 2 && sizeof (T2) == 4) {
            MicroAPI::Interleave(expMaxVreg, tmpVreg, expMaxVreg, expMaxVreg);
            StoreIfNeedCast<T1>(expMaxUb + i * blockStride * 2, expMaxVreg, maskExpMax);
        } else {
            StoreIfNeedCast<T1>(expMaxUb + i * blockStride, expMaxVreg, maskOneBlk);
        }
        StoreIfNeedCast<T2>(sumUb + i * blockStride, sumVreg, maskOneBlk);
        if constexpr (sizeof(T2) == sizeof(half)) {
            MicroAPI::DataCopy(tmpUb + i * blockStride, sumVreg, maskOneBlk);
        }
    }

    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();

    for (uint16_t i = 0; i < srcM; ++i) {
        if constexpr (sizeof(T2) == sizeof(half)) {
            MicroAPI::DataCopy(sumVreg, tmpUb + i * blockStride);
        } else {
            MicroAPI::DataCopy(sumVreg, sumUb + i * blockStride);
        }
        Duplicate(sumVreg, sumVreg, maskFull);
        uint32_t sreg = originK;
        for (uint16_t j = 0; j < repeatTimes; ++j) {
            maskCnt = MicroAPI::UpdateMask<uint32_t>(sreg);
            MicroAPI::DataCopy(tmpVreg, workUb + i * srcK + j * stride);
            MicroAPI::Div(dstVreg, tmpVreg, sumVreg, maskCnt);
            StoreIfNeedCast<T1>(dstUb + i * srcK + j * stride, dstVreg, maskCnt);
        }
    }
}
} // namespace Internal

template <typename T1, typename T2, bool isBasicBlock = false>
__aicore__ inline void SoftmaxFlashPostProcess(const LocalTensor<T1> &dstTensor, const LocalTensor<T2> &sumTensor,
    const LocalTensor<T2> &maxTensor, const LocalTensor<T1> &srcTensor, const LocalTensor<T1> &expMaxTensor,
    const LocalTensor<T2> &inSumTensor, const LocalTensor<T2> &inMaxTensor, const LocalTensor<float> &workLocal,
    const LastAxisShapeND &originalSrcShape, const SoftMaxTiling &tiling, bool isUpdate = false,
    const SoftMaxShapeInfo &softmaxShapeInfo = {})
{
    static_assert((SupportType<Tuple<T1, T2>, Tuple<half, float>, Tuple<half, half>,
                Tuple<float, float>>()), "Failed to check dtype in SoftmaxFlash, current api "
                "support dtype combination is T1 : half, T2 : float; T1 : half, T2 : half; "
                "T1 : float, T2 : float");
    constexpr uint32_t stride = GetVecLen() / sizeof(float);
    constexpr uint32_t blockStride = GetDataBlockSizeInBytes() / sizeof(T2);
    uint32_t srcK = tiling.srcK;
    uint32_t originK = originalSrcShape.k;
    uint16_t srcM = static_cast<uint16_t>(originalSrcShape.m);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(originK, stride));

    __local_mem__ T1* dstUb = (__local_mem__ T1*)dstTensor.GetPhyAddr();
    __local_mem__ T2* sumUb = (__local_mem__ T2*)sumTensor.GetPhyAddr();
    __local_mem__ T2* inSumUb = (__local_mem__ T2*)inSumTensor.GetPhyAddr();
    __local_mem__ T2* maxUb = (__local_mem__ T2*)maxTensor.GetPhyAddr();
    __local_mem__ T2* inMaxUb = (__local_mem__ T2*)inMaxTensor.GetPhyAddr();
    __local_mem__ T1* srcUb = (__local_mem__ T1*)srcTensor.GetPhyAddr();
    __local_mem__ T1* expMaxUb = (__local_mem__ T1*)expMaxTensor.GetPhyAddr();
    __local_mem__ float* tmpUb = (__local_mem__ float*)workLocal.GetPhyAddr();
    __local_mem__ float* workUb = (__local_mem__ float*)workLocal.GetPhyAddr(srcM * blockStride);

    if (!isUpdate) {
        SoftMaxNDImpl<T1, T2, isBasicBlock>(dstTensor, sumTensor, maxTensor, srcTensor, workLocal, originalSrcShape, tiling);
    } else {
        if constexpr (isBasicBlock) {
            VF_CALL<Internal::SoftmaxFlashNDImpl<T1, T2>>(dstUb, sumUb, maxUb, srcUb, expMaxUb, inSumUb,
                    inMaxUb, workUb, tmpUb, srcM, repeatTimes, srcK);
        } else {
            if (originalSrcShape.k % stride != 0) {
                VF_CALL<Internal::SoftmaxFlashNDWithTailImpl<T1, T2>>(dstUb, sumUb, maxUb, srcUb, expMaxUb, inSumUb,
                        inMaxUb, workUb, tmpUb, srcM, repeatTimes, srcK, originK);
            } else {
                VF_CALL<Internal::SoftmaxFlashNDImpl<T1, T2>>(dstUb, sumUb, maxUb, srcUb, expMaxUb, inSumUb,
                        inMaxUb, workUb, tmpUb, srcM, repeatTimes, srcK);
            }
        }
    }
}
}
#endif // IMPL_ACTIVATION_SOFTMAX_C310_SOFTMAX_FLASH_IMPL_H
