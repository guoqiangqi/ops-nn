/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 * This file is a part of the CANN Open Software.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file kernel_check_vec.h
 * \brief
 */
#ifndef ASCENDC_MODULE_CHECK_VEC_H
#define ASCENDC_MODULE_CHECK_VEC_H

#if ASCENDC_CPU_DEBUG
#include "kernel_check_util.h"
#include "kernel_common.h"
#include "kernel_struct_unary.h"
#include "kernel_struct_mm.h"

namespace AscendC {
template <typename T, typename U>
bool CheckVectorPadding(const LocalTensor<T>& dstLocal, const LocalTensor<U>& srcLocal, const uint8_t padMode,
    const bool padSide, const uint64_t mask[], const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams,
    const char* intriName)
{
    check::VectorPaddingApiParams chkParams {
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        repeatTimes, static_cast<uint16_t>(repeatParams.dstBlkStride), static_cast<uint16_t>(repeatParams.srcBlkStride),
        static_cast<uint16_t>(repeatParams.dstRepStride), static_cast<uint16_t>(repeatParams.srcRepStride),
        static_cast<uint32_t>(sizeof(PrimT<T>)), static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)), static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        padMode, padSide};
    return CheckVectorPaddingForMaskArray(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckVectorPadding(const LocalTensor<T>& dstLocal, const LocalTensor<U>& srcLocal, const uint8_t padMode,
    const bool padSide, const uint64_t mask, const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams,
    const char* intriName)
{
    check::VectorPaddingApiParams chkParams {
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        repeatTimes, static_cast<uint16_t>(repeatParams.dstBlkStride), static_cast<uint16_t>(repeatParams.srcBlkStride),
        static_cast<uint16_t>(repeatParams.dstRepStride), static_cast<uint16_t>(repeatParams.srcRepStride),
        static_cast<uint32_t>(sizeof(PrimT<T>)), static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)), static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        padMode, padSide};
    return CheckVectorPadding(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckVectorPadding(const LocalTensor<T>& dstLocal, const LocalTensor<U>& srcLocal, const uint8_t padMode,
    const bool padSide, const uint32_t calCount, const char* intriName)
{
    check::VectorPaddingApiParams chkParams {
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)), static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)), static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        calCount, padMode, padSide};
    return CheckVectorPadding(chkParams, intriName);
}

template <typename T>
bool CheckFuncLoadDataTranspose(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal,
    const LoadData2dTransposeParams &loadDataParams, const char *intriName)
{
#if __NPU_ARCH__ == 3102
    constexpr bool dtypeMatch = SupportType<PrimT<T>, uint8_t, int8_t, half>();
    ASSERT(dtypeMatch && "LoadData2dTransposeParams without dtype of u8/s8/fp16 is not supported on current device");
    return dtypeMatch;
#elif defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102)
    constexpr bool dtypeMatch = SupportType<PrimT<T>, uint8_t, int8_t, half, bfloat16_t, float, int32_t, uint32_t>();
    ASSERT(dtypeMatch && "LoadData2dTransposeParams without dtype of u8/s8/fp16/bf16/f32/s32/u32 is not supported on current device");
    return dtypeMatch;
#else
    return true;
#endif
}

template <typename T>
bool CheckFuncLoadDataTranspose(const LocalTensor<T> &dstLocal, const LocalTensor<T> &srcLocal,
    const LoadData2dTransposeParamsV2 &loadDataParams, const char *intriName)
{
#if __NPU_ARCH__ == 3102 || defined(__DAV_C310__) || defined(__DAV_310R6__) || \
    (__NPU_ARCH__ == 5102)
    bool scopeMatch = (GetPhyType(static_cast<TPosition>(dstLocal.GetPosition())) == Hardware::L0B &&
                       GetPhyType(static_cast<TPosition>(srcLocal.GetPosition())) == Hardware::L1);
    ASSERT(scopeMatch && "LoadDataWithTranspose without B1->B2 is not supported on current device");
#if __NPU_ARCH__ == 3102
    constexpr bool dtypeMatch =
        IsSameType<PrimT<T>, int4b_t>::value || sizeof(PrimT<T>) == sizeof(int8_t) || sizeof(PrimT<T>) == sizeof(half);
#elif defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102)
    constexpr bool dtypeMatch =
        sizeof(PrimT<T>) == sizeof(int8_t) || sizeof(PrimT<T>) == sizeof(half) || sizeof(PrimT<T>) == sizeof(float);
#endif
    ASSERT(dtypeMatch && "LoadDataWithTranspose is not supported on current device");
    return scopeMatch && dtypeMatch ;
#else
    ASSERT(false && "Current version don't support LoadDataWithTranspose using LoadData2dTransposeParamsV2");
    return false;
#endif
}

template <typename DstT, typename Src0T, typename Src1T, typename biasT>
bool CheckMmadParams(const LocalTensor<DstT>& dstLocal, const LocalTensor<Src0T>& fmLocal,
    const LocalTensor<Src1T>& filterLocal, const LocalTensor<biasT>& biasLocal, const MmadParams& mmadParams,
    const char* intriName)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2103) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3103) || \
    (__NPU_ARCH__ == 3113) || (__NPU_ARCH__ == 5101))
    return true;
#else
    check::MmadApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fmLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(filterLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(biasLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<DstT>)),
        static_cast<uint32_t>(sizeof(PrimT<Src0T>)),
        static_cast<uint32_t>(sizeof(PrimT<Src1T>)),
        static_cast<uint32_t>(sizeof(PrimT<biasT>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<DstT>)),
        static_cast<uint64_t>(fmLocal.GetSize() * sizeof(PrimT<Src0T>)),
        static_cast<uint64_t>(filterLocal.GetSize() * sizeof(PrimT<Src1T>)),
        static_cast<uint64_t>(biasLocal.GetSize() * sizeof(PrimT<biasT>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(fmLocal.GetPosition()),
        static_cast<uint8_t>(filterLocal.GetPosition()),
        static_cast<uint8_t>(biasLocal.GetPosition()),
        mmadParams.m,
        mmadParams.n,
        mmadParams.k,
        mmadParams.isBias,
        mmadParams.fmOffset,
        mmadParams.enSsparse,
        mmadParams.enWinogradA,
        mmadParams.enWinogradB };
    return CheckFuncMmadImpl(chkParams, intriName);
#endif
}
template <typename DstT, typename Src0T, typename Src1T>
bool CheckMmadParams(const LocalTensor<DstT>& dstLocal, const LocalTensor<Src0T>& fmLocal,
    const LocalTensor<Src1T>& filterLocal, const MmadParams& mmadParams, const char* intriName)
{
#if defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 2103) || (__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3103) || \
    (__NPU_ARCH__ == 3113) || (__NPU_ARCH__ == 5101))
    return true;
#else
    check::MmadApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fmLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(filterLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<DstT>)),
        static_cast<uint32_t>(sizeof(PrimT<Src0T>)),
        static_cast<uint32_t>(sizeof(PrimT<Src1T>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<DstT>)),
        static_cast<uint64_t>(fmLocal.GetSize() * sizeof(PrimT<Src0T>)),
        static_cast<uint64_t>(filterLocal.GetSize() * sizeof(PrimT<Src1T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(fmLocal.GetPosition()),
        static_cast<uint8_t>(filterLocal.GetPosition()),
        mmadParams.m,
        mmadParams.n,
        mmadParams.k,
        mmadParams.isBias,
        mmadParams.fmOffset,
        mmadParams.enSsparse,
        mmadParams.enWinogradA,
        mmadParams.enWinogradB };
    return CheckFuncMmadImpl(chkParams, intriName);
#endif
}

template <typename T, typename U>
bool CheckFuncBroadCastToMM(const LocalTensor<T>& dstLocal, const LocalTensor<U>& srcLocal, const int32_t blockCount,
    const uint8_t blockLen, const uint8_t srcGap, const uint8_t dstGap, const char* intriName)
{
    check::VecBroadCastToMMApiParams chkParams { static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint32_t>(blockCount),
        static_cast<uint8_t>(blockLen),
        static_cast<uint8_t>(srcGap),
        static_cast<uint8_t>(dstGap) };
    return CheckFuncBroadCastToMMImpl(chkParams, intriName);
}

template <typename T, typename U = T>
bool CheckFunVecReduceOther(const LocalTensor<U>& dstLocal, const LocalTensor<T>& srcLocal, const int32_t repeatTimes,
    const int32_t maskCount, const int32_t dstRepStride, const int32_t srcBlkStride, const int32_t srcRepStride,
    const char* intriName)
{
    check::VecReduceApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        repeatTimes,
        static_cast<uint16_t>(dstRepStride),
        static_cast<uint16_t>(srcBlkStride),
        static_cast<uint16_t>(srcRepStride),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFunReduceOtherImpl(chkParams, maskCount, intriName);
}

template <typename T, typename U = T>
bool CheckFunVecReduceOther(const LocalTensor<U>& dstLocal, const LocalTensor<T>& srcLocal, const int32_t repeatTimes,
    const uint64_t mask[], const int32_t dstRepStride, const int32_t srcBlkStride, const int32_t srcRepStride,
    const char* intriName)
{
    check::VecReduceApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        repeatTimes,
        static_cast<uint16_t>(dstRepStride),
        static_cast<uint16_t>(srcBlkStride),
        static_cast<uint16_t>(srcRepStride),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFunReduceOtherImplForMaskArray(chkParams, mask, intriName);
}

template <typename T>
bool CheckFunVecReduceOtherWhl(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const int32_t repeatTimes,
    const int32_t maskCount, const int32_t dstRepStride, const int32_t srcBlkStride, const int32_t srcRepStride,
    ReduceOrder order, const char* intriName)
{
    check::VecReduceWhlApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        repeatTimes,
        static_cast<uint16_t>(dstRepStride),
        static_cast<uint16_t>(srcBlkStride),
        static_cast<uint16_t>(srcRepStride),
        order,
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFunReduceOtherWhlImpl(chkParams, maskCount, intriName);
}

template <typename T>
bool CheckFunVecReduceOtherWhl(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const int32_t repeatTimes,
    const uint64_t mask[], const int32_t dstRepStride, const int32_t srcBlkStride, const int32_t srcRepStride,
    ReduceOrder order, const char* intriName)
{
    check::VecReduceWhlApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        repeatTimes,
        static_cast<uint16_t>(dstRepStride),
        static_cast<uint16_t>(srcBlkStride),
        static_cast<uint16_t>(srcRepStride),
        order,
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFunReduceOtherWhlImplForMaskArray(chkParams, mask, intriName);
}

template <typename T>
bool CheckFunVecReduce(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const LocalTensor<T>& workLocal,
    const int32_t repeatTimes, const int32_t mask, bool calIndex, const int32_t srcRepStride, const char* intriName)
{
    // max or min level0
    check::VecReduceApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(workLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        repeatTimes,
        calIndex,
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(workLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint8_t>(workLocal.GetPosition()),
        static_cast<uint16_t>(srcRepStride) };
    return CheckFunReduceImpl(chkParams, mask, intriName);
}

template <typename T>
bool CheckFunVecReduce(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const LocalTensor<T>& workLocal,
    const int32_t repeatTimes, const uint64_t mask[], bool calIndex, const int32_t srcRepStride, const char* intriName)
{
    // max or min level0
    check::VecReduceApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(workLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        repeatTimes,
        calIndex,
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(workLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint8_t>(workLocal.GetPosition()),
        static_cast<uint16_t>(srcRepStride) };
    return CheckFunReduceImplForMaskArray(chkParams, mask, intriName);
}

template <typename T>
bool CheckFunVecReduce(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const LocalTensor<T>& workLocal,
    const int32_t repeatTimes, const int32_t mask, const int32_t srcRepStride, const char* intriName)
{
    check::VecReduceApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(workLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        repeatTimes,
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(workLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint8_t>(workLocal.GetPosition()),
        static_cast<uint16_t>(srcRepStride) };
    return CheckFunReduceImpl(chkParams, mask, intriName);
}

template <typename T>
bool CheckFunVecReduce(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const LocalTensor<T>& workLocal,
    const int32_t repeatTimes, const uint64_t mask[], const int32_t srcRepStride, const char* intriName)
{
    // sum level0
    check::VecReduceApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(workLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        repeatTimes,
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(workLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint8_t>(workLocal.GetPosition()),
        static_cast<uint16_t>(srcRepStride) };
    return CheckFunReduceImplForMaskArray(chkParams, mask, intriName);
}

template <typename T>
bool CheckFunVecReduce(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const LocalTensor<T>& workLocal,
    int32_t repeatTimes, const int32_t count, bool calIndex, const char* intriName)
{
    // max or min level2
    check::VecReduceApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(workLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        repeatTimes,
        static_cast<uint32_t>(count),
        calIndex,
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(workLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint8_t>(workLocal.GetPosition()) };
    return CheckFunReduceImpl(chkParams, intriName);
}

template <typename T>
bool CheckFunVecReduce(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const LocalTensor<T>& workLocal,
    const int32_t count, int32_t repeatTimes, const char* intriName)
{
    // sum level 2
    check::VecReduceApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(workLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        repeatTimes,
        static_cast<uint32_t>(count),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(workLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint8_t>(workLocal.GetPosition()) };
    return CheckFunReduceImpl(chkParams, intriName);
}

template <typename T>
bool CheckFunVecReduceMode2(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const int32_t count,
    const char* intriName)
{
    check::VecReduceApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(count),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition())};
    return CheckFunReduceImplMode2(chkParams, intriName);
}

template <typename T, typename U>
bool CheckFunScatter(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
    const LocalTensor<U>& dstOffsetLocal, const uint32_t dstBaseAddr, const uint64_t mask[],
    const uint8_t repeatTimes, const uint16_t srcRepStride, const char* intriName)
{
    check::VecScatterApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstOffsetLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        dstBaseAddr,
        repeatTimes,
        static_cast<uint16_t>(srcRepStride),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(dstOffsetLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint8_t>(dstOffsetLocal.GetPosition()) };
    return CheckFunScatterImplForMaskArray(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckFunScatter(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
    const LocalTensor<U>& dstOffsetLocal, const uint32_t dstBaseAddr, const uint64_t mask,
    const uint8_t repeatTimes, const uint16_t srcRepStride, const char* intriName)
{
    check::VecScatterApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstOffsetLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        dstBaseAddr,
        repeatTimes,
        static_cast<uint16_t>(srcRepStride),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(dstOffsetLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint8_t>(dstOffsetLocal.GetPosition()) };
    return CheckFunScatterImpl(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckFunScatter(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal,
    const LocalTensor<U>& dstOffsetLocal, const uint32_t dstBaseAddr,
    const uint32_t count, const char* intriName)
{
    check::VecScatterApiParams chkParams { static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstOffsetLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        dstBaseAddr,
        static_cast<uint32_t>(count),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(dstOffsetLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint8_t>(dstOffsetLocal.GetPosition()) };
    return CheckFunScatterImpl(chkParams, intriName);
}
} // namespace AscendC
#endif

#endif