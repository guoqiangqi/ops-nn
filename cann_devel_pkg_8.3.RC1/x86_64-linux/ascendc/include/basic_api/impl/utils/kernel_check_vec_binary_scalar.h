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
 * \file kernel_check_vec_binary_scalar.h
 * \brief
 */
#ifndef ASCENDC_MODULE_CHECK_VEC_BINARY_SACLAR_H
#define ASCENDC_MODULE_CHECK_VEC_BINARY_SACLAR_H

#if ASCENDC_CPU_DEBUG
#include "kernel_check_util.h"
#include "kernel_common.h"
#include "kernel_struct_binary.h"
#include "kernel_struct_unary.h"

namespace AscendC {
template <typename T, typename U>
bool CheckFuncVecBinaryScalarCmp(const LocalTensor<U>& dstLocal, const LocalTensor<T>& srcLocal, const T& scalarValue,
    const uint64_t mask, const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams, const char* intriName)
{
    (void)(scalarValue);
    check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        repeatTimes,
        static_cast<uint16_t>(repeatParams.dstBlkStride),
        static_cast<uint16_t>(repeatParams.srcBlkStride),
        static_cast<uint16_t>(repeatParams.dstRepStride),
        static_cast<uint16_t>(repeatParams.srcRepStride),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFuncVecBinaryScalarCmpImpl(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckFuncVecBinaryScalarCmp(const LocalTensor<U>& dstLocal, const LocalTensor<T>& src0Local,
    T src1Scalar, const int32_t& calCount, const char* intriName)
{
    check::VecBinaryScalarApiParams chkParams {
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src0Local.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint64_t>(src0Local.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(src0Local.GetPosition()),
        static_cast<uint32_t>(calCount) };
    return CheckFuncVecBinaryScalarCmpImpl(chkParams, intriName);
}

#if (defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102))
template <const BinaryConfig &config, typename DstT, typename Src0T, typename Src1T>
bool CheckFuncVecBinaryScalarCmp(const DstT& dstLocal, const Src0T& src0, const Src1T& src1,
    const int32_t& calCount, const char* intriName)
{
    using U = typename DstT::PrimType;
    constexpr int8_t pos = config.scalarTensorIndex;
    if constexpr((pos == 0) || (pos == 1 && TypeUtils::IsInnerDefaultType<Src0T>())) {
        (void)(src0);
        using T = typename Src1T::PrimType;
        check::VecBinaryScalarApiParams chkParams {
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src1.GetPhyAddr())),
            static_cast<uint32_t>(sizeof(U)),
            static_cast<uint32_t>(sizeof(T)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(U)),
            static_cast<uint64_t>(src1.GetSize() * sizeof(T)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src1.GetPosition()),
            static_cast<uint32_t>(calCount), 0};
        return CheckFuncVecBinaryScalarCmpImpl(chkParams, intriName);
    }  else if constexpr (pos == 1) {
        (void)(src1);
        using T = typename Src0T::PrimType;
        check::VecBinaryScalarApiParams chkParams {
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src0.GetPhyAddr())),
            static_cast<uint32_t>(sizeof(U)),
            static_cast<uint32_t>(sizeof(T)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(U)),
            static_cast<uint64_t>(src0.GetSize() * sizeof(T)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src0.GetPosition()),
            static_cast<uint32_t>(calCount), 1};
        return CheckFuncVecBinaryScalarCmpImpl(chkParams, intriName);
    }
}

template <const BinaryConfig &config, typename DstT, typename Src0T, typename Src1T>
bool CheckFuncVecBinaryScalarCmp(const DstT& dstLocal, const Src0T& src0, const Src1T& src1,
    const uint64_t mask, const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams, const char* intriName)
{
    using U = typename DstT::PrimType;
    constexpr int8_t pos = config.scalarTensorIndex;
    if constexpr((pos == 0) || (pos == 1 && TypeUtils::IsInnerDefaultType<Src0T>())) {
        (void)(src0);
        using T = typename Src1T::PrimType;
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src1.GetPhyAddr())),
            repeatTimes,
            static_cast<uint16_t>(repeatParams.dstBlkStride),
            static_cast<uint16_t>(repeatParams.srcBlkStride),
            static_cast<uint16_t>(repeatParams.dstRepStride),
            static_cast<uint16_t>(repeatParams.srcRepStride),
            static_cast<uint32_t>(sizeof(T)),
            static_cast<uint32_t>(sizeof(T)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(U)),
            static_cast<uint64_t>(src1.GetSize() * sizeof(T)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src1.GetPosition()), 0};
        return CheckFuncVecBinaryScalarCmpImpl(chkParams, mask, intriName);
    }  else if constexpr (pos == 1) {
        (void)(src1);
        using T = typename Src0T::PrimType;
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src0.GetPhyAddr())),
            repeatTimes,
            static_cast<uint16_t>(repeatParams.dstBlkStride),
            static_cast<uint16_t>(repeatParams.srcBlkStride),
            static_cast<uint16_t>(repeatParams.dstRepStride),
            static_cast<uint16_t>(repeatParams.srcRepStride),
            static_cast<uint32_t>(sizeof(T)),
            static_cast<uint32_t>(sizeof(T)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(U)),
            static_cast<uint64_t>(src0.GetSize() * sizeof(T)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src0.GetPosition()), 1};
        return CheckFuncVecBinaryScalarCmpImpl(chkParams, mask, intriName);
    }
}
#endif

template <typename T, typename U>
bool CheckFunVecBinaryScalar(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const U& scalarValue,
    const uint64_t mask[], const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams, const char* intriName)
{
    using PrimType = PrimT<T>;
    (void)(scalarValue);
    check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        repeatTimes,
        static_cast<uint16_t>(repeatParams.dstBlkStride),
        static_cast<uint16_t>(repeatParams.srcBlkStride),
        static_cast<uint16_t>(repeatParams.dstRepStride),
        static_cast<uint16_t>(repeatParams.srcRepStride),
        static_cast<uint32_t>(sizeof(PrimType)),
        static_cast<uint32_t>(sizeof(PrimType)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimType)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimType)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFunVecBinaryScalarImplForMaskArray(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckFunVecBinaryScalar(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const U& scalarValue,
    const uint64_t mask[], const uint8_t repeatTimes, const BinaryRepeatParams& repeatParams, const char* intriName)
{
    using PrimType = PrimT<T>;
    (void)(scalarValue);
    check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        repeatTimes,
        static_cast<uint16_t>(repeatParams.dstBlkStride),
        static_cast<uint16_t>(repeatParams.src0BlkStride),
        static_cast<uint16_t>(repeatParams.dstRepStride),
        static_cast<uint16_t>(repeatParams.src0RepStride),
        static_cast<uint32_t>(sizeof(PrimType)),
        static_cast<uint32_t>(sizeof(PrimType)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimType)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimType)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFunVecBinaryScalarImplForMaskArray(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckFunVecBinaryScalar(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const U& scalarValue,
    const uint64_t mask, const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams, const char* intriName)
{
    using PrimType = PrimT<T>;
    (void)(scalarValue);
    check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        repeatTimes,
        static_cast<uint16_t>(repeatParams.dstBlkStride),
        static_cast<uint16_t>(repeatParams.srcBlkStride),
        static_cast<uint16_t>(repeatParams.dstRepStride),
        static_cast<uint16_t>(repeatParams.srcRepStride),
        static_cast<uint32_t>(sizeof(PrimType)),
        static_cast<uint32_t>(sizeof(PrimType)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimType)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimType)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFunVecBinaryScalarImpl(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckFunVecBinaryScalar(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const U& scalarValue,
    const uint64_t mask, const uint8_t repeatTimes, const BinaryRepeatParams& repeatParams, const char* intriName)
{
    using PrimType = PrimT<T>;
    (void)(scalarValue);
    check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        repeatTimes,
        static_cast<uint16_t>(repeatParams.dstBlkStride),
        static_cast<uint16_t>(repeatParams.src0BlkStride),
        static_cast<uint16_t>(repeatParams.dstRepStride),
        static_cast<uint16_t>(repeatParams.src0RepStride),
        static_cast<uint32_t>(sizeof(PrimType)),
        static_cast<uint32_t>(sizeof(PrimType)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimType)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimType)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFunVecBinaryScalarImpl(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckFunVecBinaryScalar(const LocalTensor<T>& dstLocal, const LocalTensor<T>& srcLocal, const U& scalarValue,
    const int32_t& calCount, const char* intriName)
{
    using PrimType = PrimT<T>;
    (void)(scalarValue);
    check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimType)),
        static_cast<uint32_t>(sizeof(PrimType)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimType)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimType)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint32_t>(calCount) };
    return CheckFunVecBinaryScalarImpl(chkParams, intriName);
}

#if (defined(__DAV_C310__) || defined(__DAV_310R6__) || (__NPU_ARCH__ == 5102))
template <const BinaryConfig &config, typename DstT, typename Src0T, typename Src1T>
bool CheckFunVecBinaryScalar(const DstT& dstLocal, const Src0T& src0, const Src1T& src1,
    const uint64_t mask[2], const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams, const char* intriName)
{
    using ActualT = typename DstT::PrimType;
    constexpr int8_t pos = config.scalarTensorIndex;
    if constexpr((pos == 0) || (pos == 1 && IsSameType<ActualT, Src0T>::value)) {
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src1.GetPhyAddr())),
            repeatTimes,
            static_cast<uint16_t>(repeatParams.dstBlkStride),
            static_cast<uint16_t>(repeatParams.srcBlkStride),
            static_cast<uint16_t>(repeatParams.dstRepStride),
            static_cast<uint16_t>(repeatParams.srcRepStride),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(ActualT)),
            static_cast<uint64_t>(src1.GetSize() * sizeof(ActualT)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src1.GetPosition()), 0};
        return CheckFunVecBinaryScalarImplForMaskArray(chkParams, mask, intriName);
    }  else if constexpr (pos == 1) {
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src0.GetPhyAddr())),
            repeatTimes,
            static_cast<uint16_t>(repeatParams.dstBlkStride),
            static_cast<uint16_t>(repeatParams.srcBlkStride),
            static_cast<uint16_t>(repeatParams.dstRepStride),
            static_cast<uint16_t>(repeatParams.srcRepStride),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(ActualT)),
            static_cast<uint64_t>(src0.GetSize() * sizeof(ActualT)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src0.GetPosition()), 1};
        return CheckFunVecBinaryScalarImplForMaskArray(chkParams, mask, intriName);
    }
}

template <const BinaryConfig &config, typename DstT, typename Src0T, typename Src1T>
bool CheckFunVecBinaryScalar(const DstT& dstLocal, const Src0T& src0, const Src1T& src1,
    const uint64_t mask, const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams, const char* intriName)
{
    using ActualT = typename DstT::PrimType;
    constexpr int8_t pos = config.scalarTensorIndex;
    if constexpr((pos == 0) || (pos == 1 && IsSameType<ActualT, Src0T>::value)) {
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src1.GetPhyAddr())),
            repeatTimes,
            static_cast<uint16_t>(repeatParams.dstBlkStride),
            static_cast<uint16_t>(repeatParams.srcBlkStride),
            static_cast<uint16_t>(repeatParams.dstRepStride),
            static_cast<uint16_t>(repeatParams.srcRepStride),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(ActualT)),
            static_cast<uint64_t>(src1.GetSize() * sizeof(ActualT)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src1.GetPosition()), 0};
        return CheckFunVecBinaryScalarImpl(chkParams, mask, intriName);
    }  else if constexpr (pos == 1) {
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src0.GetPhyAddr())),
            repeatTimes,
            static_cast<uint16_t>(repeatParams.dstBlkStride),
            static_cast<uint16_t>(repeatParams.srcBlkStride),
            static_cast<uint16_t>(repeatParams.dstRepStride),
            static_cast<uint16_t>(repeatParams.srcRepStride),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(ActualT)),
            static_cast<uint64_t>(src0.GetSize() * sizeof(ActualT)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src0.GetPosition()), 1};
        return CheckFunVecBinaryScalarImpl(chkParams, mask, intriName);
    }
}

template <const BinaryConfig &config, typename DstT, typename Src0T, typename Src1T>
bool CheckFunVecBinaryScalar(const DstT& dstLocal, const Src0T& src0, const Src1T& src1,
    const int32_t& calCount, const char* intriName)
{
    using ActualT = typename DstT::PrimType;
    constexpr int8_t pos = config.scalarTensorIndex;
    if constexpr((pos == 0) || (pos == 1 && IsSameType<ActualT, Src0T>::value)) {
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src1.GetPhyAddr())),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(ActualT)),
            static_cast<uint64_t>(src1.GetSize() * sizeof(ActualT)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src1.GetPosition()),
            static_cast<uint32_t>(calCount), 0};
        return CheckFunVecBinaryScalarImpl(chkParams, intriName);
    } else if constexpr (pos == 1) {
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src0.GetPhyAddr())),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(ActualT)),
            static_cast<uint64_t>(src0.GetSize() * sizeof(ActualT)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src0.GetPosition()),
            static_cast<uint32_t>(calCount), 1};
        return CheckFunVecBinaryScalarImpl(chkParams, intriName);
    }
}

template <const BinaryConfig &config, typename DstT, typename Src0T, typename Src1T>
bool CheckFunVecBinaryScalar(const DstT& dstLocal, const Src0T& src0, const Src1T& src1,
    const uint64_t mask[2], const uint8_t repeatTimes, const BinaryRepeatParams& repeatParams, const char* intriName)
{
    using ActualT = typename DstT::PrimType;
    constexpr int8_t pos = config.scalarTensorIndex;
    if constexpr((pos == 0) || (pos == 1 && IsSameType<ActualT, Src0T>::value)) {
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src1.GetPhyAddr())),
            repeatTimes,
            static_cast<uint16_t>(repeatParams.dstBlkStride),
            static_cast<uint16_t>(repeatParams.src1BlkStride),
            static_cast<uint16_t>(repeatParams.dstRepStride),
            static_cast<uint16_t>(repeatParams.src1RepStride),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(ActualT)),
            static_cast<uint64_t>(src1.GetSize() * sizeof(ActualT)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src1.GetPosition()), 0};
        return CheckFunVecBinaryScalarImplForMaskArray(chkParams, mask, intriName);
    }  else if constexpr (pos == 1) {
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src0.GetPhyAddr())),
            repeatTimes,
            static_cast<uint16_t>(repeatParams.dstBlkStride),
            static_cast<uint16_t>(repeatParams.src0BlkStride),
            static_cast<uint16_t>(repeatParams.dstRepStride),
            static_cast<uint16_t>(repeatParams.src0RepStride),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(ActualT)),
            static_cast<uint64_t>(src0.GetSize() * sizeof(ActualT)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src0.GetPosition()), 1};
        return CheckFunVecBinaryScalarImplForMaskArray(chkParams, mask, intriName);
    }
}

template <const BinaryConfig &config, typename DstT, typename Src0T, typename Src1T>
bool CheckFunVecBinaryScalar(const DstT& dstLocal, const Src0T& src0, const Src1T& src1,
    const uint64_t mask, const uint8_t repeatTimes, const BinaryRepeatParams& repeatParams, const char* intriName)
{
    using ActualT = typename DstT::PrimType;
    constexpr int8_t pos = config.scalarTensorIndex;
    if constexpr((pos == 0) || (pos == 1 && IsSameType<ActualT, Src0T>::value)) {
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src1.GetPhyAddr())),
            repeatTimes,
            static_cast<uint16_t>(repeatParams.dstBlkStride),
            static_cast<uint16_t>(repeatParams.src1BlkStride),
            static_cast<uint16_t>(repeatParams.dstRepStride),
            static_cast<uint16_t>(repeatParams.src1RepStride),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(ActualT)),
            static_cast<uint64_t>(src1.GetSize() * sizeof(ActualT)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src1.GetPosition()), 0};
        return CheckFunVecBinaryScalarImpl(chkParams, mask, intriName);
    }  else if constexpr (pos == 1) {
        check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
            reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(src0.GetPhyAddr())),
            repeatTimes,
            static_cast<uint16_t>(repeatParams.dstBlkStride),
            static_cast<uint16_t>(repeatParams.src0BlkStride),
            static_cast<uint16_t>(repeatParams.dstRepStride),
            static_cast<uint16_t>(repeatParams.src0RepStride),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint32_t>(sizeof(ActualT)),
            static_cast<uint64_t>(dstLocal.GetSize() * sizeof(ActualT)),
            static_cast<uint64_t>(src0.GetSize() * sizeof(ActualT)),
            static_cast<uint8_t>(dstLocal.GetPosition()),
            static_cast<uint8_t>(src0.GetPosition()), 1};
        return CheckFunVecBinaryScalarImpl(chkParams, mask, intriName);
    }
}
#endif

template <typename T, typename U>
bool CheckFunVecBinaryScalarDiffType(const LocalTensor<T>& dstLocal, const LocalTensor<U>& srcLocal,
    const PrimT<U>& scalarValue, const uint64_t mask[], const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams,
    const char* intriName)
{
    (void)(scalarValue);
    check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        repeatTimes,
        static_cast<uint16_t>(repeatParams.dstBlkStride),
        static_cast<uint16_t>(repeatParams.srcBlkStride),
        static_cast<uint16_t>(repeatParams.dstRepStride),
        static_cast<uint16_t>(repeatParams.srcRepStride),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFunVecBinaryScalarImplForMaskArray(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckFunVecBinaryScalarDiffType(const LocalTensor<T>& dstLocal, const LocalTensor<U>& srcLocal,
    const PrimT<U>& scalarValue, const uint64_t mask, const uint8_t repeatTimes, const UnaryRepeatParams& repeatParams,
    const char* intriName)
{
    (void)(scalarValue);
    check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        repeatTimes,
        static_cast<uint16_t>(repeatParams.dstBlkStride),
        static_cast<uint16_t>(repeatParams.srcBlkStride),
        static_cast<uint16_t>(repeatParams.dstRepStride),
        static_cast<uint16_t>(repeatParams.srcRepStride),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()) };
    return CheckFunVecBinaryScalarImpl(chkParams, mask, intriName);
}

template <typename T, typename U>
bool CheckFunVecBinaryScalarDiffType(const LocalTensor<T>& dstLocal, const LocalTensor<U>& srcLocal,
    const PrimT<U>& scalarValue, const int32_t& calCount, const char* intriName)
{
    (void)(scalarValue);
    check::VecBinaryScalarApiParams chkParams { static_cast<uint64_t>(
        reinterpret_cast<uintptr_t>(dstLocal.GetPhyAddr())),
        static_cast<uint64_t>(reinterpret_cast<uintptr_t>(srcLocal.GetPhyAddr())),
        static_cast<uint32_t>(sizeof(PrimT<T>)),
        static_cast<uint32_t>(sizeof(PrimT<U>)),
        static_cast<uint64_t>(dstLocal.GetSize() * sizeof(PrimT<T>)),
        static_cast<uint64_t>(srcLocal.GetSize() * sizeof(PrimT<U>)),
        static_cast<uint8_t>(dstLocal.GetPosition()),
        static_cast<uint8_t>(srcLocal.GetPosition()),
        static_cast<uint32_t>(calCount) };
    return CheckFunVecBinaryScalarImpl(chkParams, intriName);
}
} // namespace AscendC
#endif

#endif