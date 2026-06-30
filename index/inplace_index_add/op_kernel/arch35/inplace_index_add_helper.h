/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License")
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file inplace_index_add_helper.h
 * \brief helpers (constants, type traits, free functions) for inplace_index_add
 */
#ifndef ASCENDC_INPLACE_INDEX_ADD_HELPER_H_
#define ASCENDC_INPLACE_INDEX_ADD_HELPER_H_

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "../inc/load_store_utils.h"
#include "./indices_sort_utils.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"

namespace InplaceIndexAdd
{
using namespace AscendC;

constexpr int64_t DOUBLE_BUFFER = 2;
constexpr uint64_t UB_AGLIN_VALUE = 32;
constexpr uint32_t VECTOR_LENGTH = platform::GetVRegSize();
constexpr uint32_t VL_B32 = VECTOR_LENGTH / sizeof(uint32_t);

constexpr uint64_t SORT_PAD_NUM = 2;
constexpr uint32_t HASH_SCORE_BUF_SIZE = 128;
constexpr float SORT_HIST_THRESHOLD = 0.01f;
static constexpr SortConfig sortConfig{SortType::RADIX_SORT, false};

constexpr uint32_t TWO = 2;
constexpr uint32_t THREE = 3;
constexpr uint32_t FOUR = 4;
constexpr uint32_t CAST_0 = 0;
constexpr uint32_t CAST_1 = 1;
constexpr uint32_t CAST_2 = 2;
constexpr uint32_t CAST_3 = 3;
constexpr uint32_t CAST_4 = 4;
constexpr uint32_t CAST_5 = 5;
constexpr uint32_t MASK_UINT8 = 255;
constexpr int64_t VFLEN_INT64 = platform::GetVRegSize() / sizeof(int64_t);
constexpr int64_t VFLEN_INT32 = platform::GetVRegSize() / sizeof(int32_t);
constexpr int64_t VFLEN_INT16 = platform::GetVRegSize() / sizeof(int16_t);
constexpr int64_t VFLEN_INT16HALF = platform::GetVRegSize() / sizeof(int16_t) / TWO;
constexpr int64_t VFLEN_UINT8 = platform::GetVRegSize() / sizeof(uint8_t);
constexpr int64_t VFLEN_UINT8HALFHALF = platform::GetVRegSize() / sizeof(uint8_t) / FOUR;

static constexpr MicroAPI::CastTrait castTraitB8B162B32 = {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN,
                                                           MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
template <typename T>  
struct MulsSelType {                                                         
    using type = typename std::conditional<
        IsSameType<T, int8_t>::value, half, 
            typename std::conditional<IsSameType<T, uint8_t>::value, half,
                typename std::conditional<IsSameType<T, bool>::value, int32_t, T>::type>::type>::type;
};

template <typename T, uint32_t CAST_MODE>  
struct CastType {                                                         
    using type = typename std::conditional<
        CAST_MODE == CAST_1, int16_t, typename std::conditional<CAST_MODE == CAST_2, int32_t, 
            typename std::conditional<CAST_MODE == CAST_3, int16_t, typename std::conditional<CAST_MODE == CAST_4, uint8_t,
                typename std::conditional<CAST_MODE == CAST_5, uint8_t, T>::type>::type>::type>::type>::type;
};

template <typename T>  
struct AtomicSelType { 
    using type = typename std::conditional<
        IsSameType<T, bool>::value, int8_t, 
            typename std::conditional<IsSameType<T, uint8_t>::value, uint32_t, T>::type>::type;
};

template <typename T>
__aicore__ inline void CopyIn(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, int64_t dataLen)
{
    DataCopyExtParams copyParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(T)),
                                    static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams = {false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
    DataCopyPad(dstTensor, srcTensor, copyParams, padParams);
}

template <typename T>
__aicore__ inline void CopyInNoContiguous(const LocalTensor<T>& dstTensor, const GlobalTensor<T>& srcTensor, int64_t dataCount,
                                          int64_t dataLen, int64_t srcStride = 0, int64_t dstStride = 0)
{
    DataCopyExtParams copyParams = {static_cast<uint16_t>(dataCount), static_cast<uint32_t>(dataLen * sizeof(T)),
                                    static_cast<uint32_t>(srcStride * sizeof(T)), static_cast<uint32_t>(dstStride), static_cast<uint32_t>(0)};
    DataCopyPadExtParams<T> padParams = {false, static_cast<uint8_t>(0), static_cast<uint8_t>(0), static_cast<T>(0)};
    DataCopyPad<T, PaddingMode::Compact>(dstTensor, srcTensor, copyParams, padParams);
}

template <typename T>
__aicore__ inline void CopyOut(const GlobalTensor<T>& dstTensor, const LocalTensor<T>& srcTensor, int64_t dataLen)
{
    DataCopyExtParams copyParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(T)),
                                    static_cast<uint32_t>(0), static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(dstTensor, srcTensor, copyParams);
}

template <typename T, typename CAST_T>
__simd_vf__ inline void CastToInt32Vf(__ubuf__ T* srcAddr, __ubuf__ CAST_T* dstAddr, uint16_t loopTimes, uint32_t dataLen)
{
    MicroAPI::RegTensor<T> srcValue;
    MicroAPI::RegTensor<CAST_T> dstValue;
    MicroAPI::MaskReg preg;
    uint32_t sregMask = dataLen;
    for (uint16_t j = 0; j < loopTimes; j++) {
        auto srcReg = MicroAPI::CreateAddrReg<T>(j, static_cast<uint16_t>(VL_B32));
        auto dstReg = MicroAPI::CreateAddrReg<CAST_T>(j, static_cast<uint16_t>(VL_B32));
        preg = MicroAPI::UpdateMask<uint32_t>(sregMask);
        if constexpr (IsSameType<T, int16_t>::value) {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK_B16>(srcValue, srcAddr, srcReg);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::LoadDist::DIST_UNPACK4_B8>(srcValue, srcAddr, srcReg);
        }
        MicroAPI::Cast<CAST_T, T, castTraitB8B162B32>(dstValue, srcValue, preg);
        MicroAPI::DataCopy<CAST_T, MicroAPI::StoreDist::DIST_NORM>(dstAddr, dstValue, dstReg, preg);
    }
}

template <typename T, typename CAST_T>
__aicore__ inline void CastToInt32(LocalTensor<CAST_T>& dstLocal, LocalTensor<T>& srcLocal, uint32_t dataLen)
{
    __local_mem__ T* srcAddr = (__local_mem__ T*)srcLocal.GetPhyAddr();
    __local_mem__ CAST_T* dstAddr = (__local_mem__ CAST_T*)dstLocal.GetPhyAddr();

    uint16_t loopTimes = ops::CeilDiv(dataLen, VL_B32);

    CastToInt32Vf<T, CAST_T>(srcAddr, dstAddr, loopTimes, dataLen);
}

template <typename T, typename CAST_T>
__simd_vf__ inline void CastToOriginVf(__ubuf__ CAST_T* srcAddr, __ubuf__ T* dstAddr, uint16_t loopTimes, uint32_t dataLen)
{
    MicroAPI::RegTensor<CAST_T> srcValue;
    MicroAPI::MaskReg preg;
    uint32_t sregMask = dataLen;
    for (uint16_t j = 0; j < loopTimes; j++) {
        auto srcReg = MicroAPI::CreateAddrReg<CAST_T>(j, static_cast<uint16_t>(VL_B32));
        auto dstReg = MicroAPI::CreateAddrReg<T>(j, static_cast<uint16_t>(VL_B32));
        preg = MicroAPI::UpdateMask<uint32_t>(sregMask);
        MicroAPI::DataCopy<CAST_T, MicroAPI::LoadDist::DIST_NORM>(srcValue, srcAddr, srcReg);
        if constexpr (IsSameType<T, int16_t>::value) {
            MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK_B32>(dstAddr, (MicroAPI::RegTensor<T>&)srcValue,
                                                                     dstReg, preg);
        } else {
            MicroAPI::DataCopy<T, MicroAPI::StoreDist::DIST_PACK4_B32>(dstAddr, (MicroAPI::RegTensor<T>&)srcValue,
                                                                     dstReg, preg);
        }
    }
}

template <typename T, typename CAST_T>
__aicore__ inline void CastToOrigin(LocalTensor<T>& dstLocal, LocalTensor<CAST_T>& srcLocal, uint32_t dataLen)
{
    __local_mem__ CAST_T* srcAddr = (__local_mem__ CAST_T*)srcLocal.GetPhyAddr();
    __local_mem__ T* dstAddr = (__local_mem__ T*)dstLocal.GetPhyAddr();

    uint16_t loopTimes = ops::CeilDiv(dataLen, VL_B32);

    CastToOriginVf<T, CAST_T>(srcAddr, dstAddr, loopTimes, dataLen);
}
template <typename T>
__simd_callee__ inline void LoadOneTensorForDtypeInt(__ubuf__ T *input, MicroAPI::RegTensor<int16_t> &dst,
    MicroAPI::MaskReg &preg, uint32_t offset)
{
    if constexpr (IsSameType<T, int8_t>::value) {
        DataCopy<int8_t, MicroAPI::LoadDist::DIST_UNPACK_B8>((MicroAPI::RegTensor<int8_t>&)(dst),
            ((__local_mem__ int8_t *)(input) + (offset)));
    } else if constexpr (IsSameType<T, bool>::value) {
        DataCopy<bool, MicroAPI::LoadDist::DIST_UNPACK_B8>((MicroAPI::RegTensor<bool>&)(dst),
            ((__local_mem__ bool *)(input) + (offset)));
    } else {
        DataCopy(dst, ((__local_mem__ int16_t *)(input) + (offset)));
    }
}

template <typename T>
__simd_callee__ inline void StoreOneTensorForDtypeInt(__ubuf__ T *output, MicroAPI::RegTensor<int16_t> &src,
    MicroAPI::MaskReg &preg, uint32_t offset)
{
    if constexpr (IsSameType<T, int8_t>::value) {
        DataCopy<int8_t, MicroAPI::StoreDist::DIST_PACK_B16>(((__local_mem__ int8_t *)output + offset),
            (MicroAPI::RegTensor<int8_t>&)src, preg);
    } else if constexpr (IsSameType<T, bool>::value) {
        DataCopy<bool, MicroAPI::StoreDist::DIST_PACK_B16>(((__local_mem__ bool *)output + offset),
            (MicroAPI::RegTensor<bool>&)src, preg);
    } else {
        DataCopy(((__local_mem__ int16_t *)output + offset), src, preg);
    }
}

template <typename VAR_T>
__simd_vf__ inline void ComputeMulWithIntCastVf(__ubuf__ VAR_T* updatesAddr, __ubuf__ VAR_T* updateMulAddr,
    uint16_t loopSize, uint32_t maskLen, int16_t alphaValue, uint32_t vfLen)
{
    AscendC::MicroAPI::RegTensor<int16_t> sumReg;
    AscendC::MicroAPI::RegTensor<int16_t> castReg;
    AscendC::MicroAPI::RegTensor<int16_t> alphaReg;
    AscendC::MicroAPI::MaskReg maskReg;
    for (uint16_t j = 0; j < loopSize; j++) {
        maskReg = AscendC::MicroAPI::UpdateMask<int16_t>(maskLen);
        AscendC::MicroAPI::Duplicate(alphaReg, alphaValue, maskReg);
        auto updatesOffet = j * vfLen;
        LoadOneTensorForDtypeInt<VAR_T>(updatesAddr, castReg, maskReg, updatesOffet);
        AscendC::MicroAPI::Mul(sumReg, castReg, alphaReg, maskReg);
        StoreOneTensorForDtypeInt<VAR_T>(updateMulAddr, sumReg, maskReg, updatesOffet);
    }
}

template <typename VAR_T>
__aicore__ inline void ComputeMulWithIntCast(
    LocalTensor<VAR_T> updateMulLocal, LocalTensor<VAR_T> updatesLocal, VAR_T alphaValue, int64_t colLen)
{
    __local_mem__ VAR_T* updatesAddr = (__local_mem__ VAR_T*)updatesLocal.GetPhyAddr();
    __local_mem__ VAR_T* updateMulAddr = (__local_mem__ VAR_T*)updateMulLocal.GetPhyAddr();

    constexpr uint32_t vfLen = platform::GetVRegSize() / sizeof(int16_t);
    int32_t loopSize = ops::CeilDiv(static_cast<uint32_t>(colLen), vfLen);

    ComputeMulWithIntCastVf<VAR_T>(updatesAddr, updateMulAddr, static_cast<uint16_t>(loopSize),
        static_cast<uint32_t>(colLen), static_cast<int16_t>(alphaValue), vfLen);
}

template <typename VAR_T, typename UPDATES_CT, typename COMPUTE_T>
__simd_vf__ inline void ComputeSumSingleRowVf(__ubuf__ VAR_T* updatesAddr, __ubuf__ UPDATES_CT* updateSumAddr, uint16_t loopSize, 
                                            uint32_t maskLen, COMPUTE_T alpha, uint32_t vfLen)
{
    AscendC::MicroAPI::RegTensor<COMPUTE_T> sumReg;
    AscendC::MicroAPI::RegTensor<COMPUTE_T> castReg;
    AscendC::MicroAPI::MaskReg zeroMask = AscendC::MicroAPI::CreateMask<COMPUTE_T>();
    for (uint16_t i = 0; i < loopSize; i++) {
        AscendC::MicroAPI::MaskReg maskReg = AscendC::MicroAPI::UpdateMask<COMPUTE_T>(maskLen);
        if constexpr (IsSameType<VAR_T, half>::value || IsSameType<VAR_T, bfloat16_t>::value) {
            ops_vf::LoadOneTensorForDtypeT<VAR_T>(updatesAddr + i * vfLen, castReg, maskReg, 0);
            AscendC::MicroAPI::DataCopy(sumReg, updateSumAddr + i * vfLen);
            AscendC::MicroAPI::Axpy(sumReg, castReg, alpha, maskReg);
            AscendC::MicroAPI::DataCopy(updateSumAddr + i * vfLen, sumReg, maskReg);
        } else if constexpr (IsSameType<VAR_T, int8_t>::value || IsSameType<VAR_T, bool>::value) {
            LoadOneTensorForDtypeInt<VAR_T>(updatesAddr, castReg, maskReg, i * vfLen);
            LoadOneTensorForDtypeInt<VAR_T>(updateSumAddr, sumReg, maskReg, i * vfLen);
            AscendC::MicroAPI::Muls(castReg, castReg, alpha, maskReg);
            AscendC::MicroAPI::Add(sumReg, sumReg, castReg, maskReg);
            StoreOneTensorForDtypeInt<VAR_T>(updateSumAddr, sumReg, maskReg, i * vfLen);
        } else {
            AscendC::MicroAPI::DataCopy(sumReg, updateSumAddr + i * vfLen);
            AscendC::MicroAPI::DataCopy(castReg, updatesAddr + i * vfLen);
            AscendC::MicroAPI::Muls(castReg, castReg, alpha, maskReg);
            AscendC::MicroAPI::Add(sumReg, sumReg, castReg, maskReg);
            AscendC::MicroAPI::DataCopy(updateSumAddr + i * vfLen, sumReg, maskReg);
        }
    }
}
}  // namespace InplaceIndexAdd

#endif // ASCENDC_INPLACE_INDEX_ADD_HELPER_H_
