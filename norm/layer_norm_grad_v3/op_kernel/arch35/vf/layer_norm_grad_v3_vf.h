/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file layer_norm_grad_v3_vf.h
 * \brief Register-level SIMD VF functions (__simd_vf__) for LayerNormGradV3 on Ascend 950.
 *
 * VF bodies for layer_norm_grad_v3_base.h / layer_norm_grad_v3_transpose_backward_impl.h /
 * layer_norm_grad_v3_transpose_gamma_beta_impl.h. The __aicore__ entry functions keep their
 * names and signatures and launch these VF bodies via asc_vf_call.
 */

#ifndef LAYER_NORM_GRAD_V3_VF_H
#define LAYER_NORM_GRAD_V3_VF_H

#include "kernel_operator.h"

namespace LayerNormGradV3 {
using namespace AscendC;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskReg;
using AscendC::Reg::Move;
using AscendC::Reg::MulAddDst;
using AscendC::Reg::Neg;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

// cast traits for LayerNormGradV3 VF functions (equivalent to castTraitB162B32 / castTraitB322B16 in
// layer_norm_grad_v3_base.h; renamed to avoid redefinition when both headers are included in one TU)
constexpr static AscendC::Reg::CastTrait castTraitLngv3B162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitLngv3B322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// Only called inside __simd_vf__ VF bodies; free-function variant of
// LayerNormGradV3Base::StoreTensorForDtypeT (the __aicore__ class member is kept untouched).
template <typename T>
__simd_callee__ inline void StoreTensorForDtypeTVf(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src,
                                                   AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        Cast<T, float, castTraitLngv3B322B16>(xFp16, src, preg);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, xFp16, preg);
    }
}

// Only called inside __simd_vf__ VF bodies; free-function variant of
// LayerNormGradV3Base::LoadTensorForDtypeT (the __aicore__ class member is kept untouched).
template <typename T>
__simd_callee__ inline void LoadTensorForDtypeTVf(const __ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                  AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
    } else {
        AscendC::Reg::RegTensor<T> tmpReg;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmpReg, (__ubuf__ T*)src + offset);
        Cast<float, T, castTraitLngv3B162B32>(dst, tmpReg, preg);
    }
}

// ======================= layer_norm_grad_v3_base.h =======================

template <typename T>
__simd_vf__ inline void LayerNormGradV3CastToFp32OneLoopVF(__ubuf__ float* dstAddr, __ubuf__ T* srcAddr,
                                                           uint16_t outerLoopTimes, uint32_t outerLoopSrcStride,
                                                           uint32_t outerLoopDstStride, int64_t colSize)
{
    uint32_t count;
    AscendC::Reg::RegTensor<float> fp32Reg;
    AscendC::Reg::RegTensor<T> b16Reg;
    AscendC::Reg::MaskReg pMask;
    count = static_cast<uint32_t>(colSize);
    pMask = AscendC::Reg::UpdateMask<float>(count);
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        AscendC::Reg::AddrReg srcAddrReg = AscendC::Reg::CreateAddrReg<T>(i, outerLoopSrcStride);
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, srcAddr, srcAddrReg);
        Cast<float, T, castTraitLngv3B162B32>(fp32Reg, b16Reg, pMask);
        AscendC::Reg::AddrReg dstAddrReg = AscendC::Reg::CreateAddrReg<float>(i, outerLoopDstStride);
        StoreAlign(dstAddr, fp32Reg, dstAddrReg, pMask);
    }
}

template <typename T>
__simd_vf__ inline void LayerNormGradV3CastToFp32MultiLoopVF(__ubuf__ float* dstAddr, __ubuf__ T* srcAddr,
                                                             uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                                             uint32_t outerLoopSrcStride, uint32_t outerLoopDstStride,
                                                             uint32_t innerLoopStride, int64_t colSize)
{
    uint32_t count;
    AscendC::Reg::RegTensor<float> fp32Reg;
    AscendC::Reg::RegTensor<T> b16Reg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        count = static_cast<uint32_t>(colSize);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            AscendC::Reg::AddrReg srcAddrReg = AscendC::Reg::CreateAddrReg<T>(i, outerLoopSrcStride, j,
                                                                              innerLoopStride);
            LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, srcAddr, srcAddrReg);
            Cast<float, T, castTraitLngv3B162B32>(fp32Reg, b16Reg, pMask);
            AscendC::Reg::AddrReg dstAddrReg = AscendC::Reg::CreateAddrReg<float>(i, outerLoopDstStride, j,
                                                                                  innerLoopStride);
            StoreAlign(dstAddr, fp32Reg, dstAddrReg, pMask);
        }
    }
}

template <typename T>
__simd_vf__ inline void LayerNormGradV3CopyUb2UbWithCastVF(__ubuf__ T* dstAddr, __ubuf__ float* srcAddr, uint32_t cnt,
                                                           uint16_t loopNum, uint32_t vlFp32)
{
    RegTensor<float> srcReg;
    RegTensor<T> xFp16;
    MaskReg pregMask;
    uint32_t sreg = cnt;
    for (uint16_t k = 0; k < loopNum; k++) {
        pregMask = UpdateMask<float>(sreg);
        uint32_t offset = k * vlFp32;
        LoadAlign<float, LoadDist::DIST_NORM>(srcReg, (__ubuf__ float*)srcAddr + offset);

        Cast<T, float, castTraitLngv3B322B16>(xFp16, srcReg, pregMask);
        StoreAlign<T, StoreDist::DIST_PACK_B32>(((__ubuf__ T*)dstAddr) + offset, xFp16, pregMask);
    }
}

__simd_vf__ inline void LayerNormGradV3VectorAddVF(__ubuf__ float* dstAddr, __ubuf__ float* src0Addr,
                                                   __ubuf__ float* src1Addr, uint16_t loopTimes, int64_t count,
                                                   uint32_t vlFp32)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        LoadAlign(aReg, src0Addr + static_cast<uint32_t>(i * vlFp32));
        LoadAlign(bReg, src1Addr + static_cast<uint32_t>(i * vlFp32));
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
        StoreAlign(dstAddr + static_cast<uint32_t>(i * vlFp32), aReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3VectorAddStrideOneVF(__ubuf__ float* dstAddr, __ubuf__ float* src0Addr,
                                                            __ubuf__ float* src1Addr, uint16_t outerLoopTimes,
                                                            uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                            int64_t nSize)
{
    uint32_t count = nSize;
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(count);
        LoadAlign(aReg, src0Addr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        LoadAlign(bReg, src1Addr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
        StoreAlign(dstAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride), aReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3VectorAddStrideVF(__ubuf__ float* dstAddr, __ubuf__ float* src0Addr,
                                                         __ubuf__ float* src1Addr, uint16_t outerLoopTimes,
                                                         uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                                         uint32_t innerLoopStride, int64_t nSize)
{
    uint32_t count = nSize;
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(count);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            LoadAlign(aReg, src0Addr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            LoadAlign(bReg, src1Addr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
            StoreAlign(dstAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride), aReg, pMask);
        }
    }
}

__simd_vf__ inline void LayerNormGradV3NlastBroadcastMulOneVF(__ubuf__ float* dstAddr, __ubuf__ float* src0Addr,
                                                              __ubuf__ float* src1Addr, uint16_t outerLoopTimes,
                                                              uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                              int64_t aSize)
{
    uint32_t count = static_cast<uint32_t>(aSize);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(count);
        LoadAlign(bReg, src1Addr + static_cast<uint32_t>(i * outerLoopStride));
        LoadAlign(aReg, src0Addr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        StoreAlign(dstAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride), cReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3NlastBroadcastMulVF(__ubuf__ float* dstAddr, __ubuf__ float* src0Addr,
                                                           __ubuf__ float* src1Addr, uint16_t outerLoopTimes,
                                                           uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                                           uint32_t innerLoopStride, int64_t aSize)
{
    uint32_t count = static_cast<uint32_t>(aSize);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(count);
        LoadAlign(bReg, src1Addr + static_cast<uint32_t>(i * outerLoopStride));
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            LoadAlign(aReg, src0Addr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            StoreAlign(dstAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride), cReg, pMask);
        }
    }
}

__simd_vf__ inline void LayerNormGradV3LastReduceSumSmallRVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr,
                                                             uint16_t loopTimes, int64_t stride, int64_t rSize)
{
    uint32_t count = static_cast<uint32_t>(rSize);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::UnalignRegForStore UReg;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        LoadAlign(aReg, srcAddr + static_cast<uint32_t>(i * stride));
        Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
        AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dstAddr, bReg, UReg, 1);
    }
    AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dstAddr, UReg, 0);
}

__simd_vf__ inline void LayerNormGradV3LastReduceSumSmallRHalfVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr,
                                                                 uint16_t loopTimes, int64_t stride, int64_t rSize,
                                                                 uint32_t vlFp32)
{
    __ubuf__ float* src1 = srcAddr + vlFp32;
    uint32_t count = static_cast<uint32_t>(rSize - vlFp32);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::UnalignRegForStore UReg;
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    for (uint16_t i = 0; i < loopTimes; ++i) {
        LoadAlign(aReg, srcAddr + static_cast<uint32_t>(i * stride));
        LoadAlign(bReg, (__ubuf__ float*)src1 + static_cast<uint32_t>(i * stride));
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
        Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
        AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dstAddr, bReg, UReg, 1);
    }
    AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dstAddr, UReg, 0);
}

__simd_vf__ inline void LayerNormGradV3LastReduceSumVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr,
                                                       uint16_t outerLoopTimes, uint16_t mainFoldLoopTimes,
                                                       uint16_t tailFoldLoopTimes, uint16_t unFoldLoopTimes,
                                                       uint32_t tailFoldElemCount, uint32_t outerLoopStride,
                                                       uint32_t innerLoopStride, uint32_t outerLoopDstStride,
                                                       int64_t foldSrcBOffset, int64_t tailSrcAOffset,
                                                       int64_t tailSrcBOffset, int64_t unFoldSrcOffset)
{
    __ubuf__ float* dst = dstAddr;

    __ubuf__ float* foldSrcB = srcAddr + foldSrcBOffset;
    __ubuf__ float* tailSrcA = srcAddr + tailSrcAOffset;
    __ubuf__ float* tailSrcB = srcAddr + tailSrcBOffset;
    __ubuf__ float* unFoldSrc = srcAddr + unFoldSrcOffset;
    AscendC::Reg::MaskReg pFull = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
    AscendC::Reg::UnalignRegForStore UReg;

    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        dst = dstAddr + i * outerLoopDstStride;
        for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
            AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dReg;
            LoadAlign(aReg, srcAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            LoadAlign(bReg,
                      (__ubuf__ float*)foldSrcB + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pFull);
            Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, dReg, UReg, 1);
        }
        for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
            uint32_t count = static_cast<uint32_t>(tailFoldElemCount);
            AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
            AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
            LoadAlign(aReg,
                      (__ubuf__ float*)tailSrcA + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            LoadAlign(bReg,
                      (__ubuf__ float*)tailSrcB + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
            Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
        }
        for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
            AscendC::Reg::RegTensor<float> aReg, bReg;
            LoadAlign(aReg,
                      (__ubuf__ float*)unFoldSrc + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
            AscendC::Reg::StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
        }
        AscendC::Reg::StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
    }
}

__simd_vf__ inline void LayerNormGradV3UpdateCacheOneVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr,
                                                        int64_t cacheID, int64_t stride, uint16_t outerLoopTimes,
                                                        uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                        int64_t count)
{
    __ubuf__ float* cah = dstAddr + cacheID * stride;

    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        LoadAlign(aReg, srcAddr + static_cast<uint32_t>(i * outerLoopStride));
        LoadAlign(bReg, dstAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        StoreAlign((__ubuf__ float*)cah + static_cast<uint32_t>(i * outerLoopStride), aReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3UpdateCacheTwoVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr,
                                                        int64_t cacheID, int64_t stride, uint16_t outerLoopTimes,
                                                        uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                        int64_t count)
{
    __ubuf__ float* cah = dstAddr + cacheID * stride;

    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        LoadAlign(aReg, srcAddr + static_cast<uint32_t>(i * outerLoopStride));
        LoadAlign(bReg, dstAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        LoadAlign(bReg, dstAddr + static_cast<uint32_t>(i * outerLoopStride + 1 * innerLoopStride));
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        StoreAlign((__ubuf__ float*)cah + static_cast<uint32_t>(i * outerLoopStride), aReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3UpdateCacheVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr, int64_t cacheID,
                                                     int64_t stride, uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                                     uint32_t outerLoopStride, uint32_t innerLoopStride, int64_t count)
{
    __ubuf__ float* cah = dstAddr + cacheID * stride;

    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        LoadAlign(aReg, srcAddr + static_cast<uint32_t>(i * outerLoopStride));
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            LoadAlign(bReg, dstAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        StoreAlign((__ubuf__ float*)cah + static_cast<uint32_t>(i * outerLoopStride), aReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3NormalizeOneVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr,
                                                      __ubuf__ float* meanAddr, __ubuf__ float* rstdAddr,
                                                      uint16_t outerLoopTimes, uint32_t outerLoopStride,
                                                      uint32_t innerLoopStride, int64_t colSize)
{
    uint32_t count;
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::RegTensor<float> meanReg, rstdReg;
    AscendC::Reg::MaskReg pMask;
    count = static_cast<uint32_t>(colSize);
    pMask = AscendC::Reg::UpdateMask<float>(count);
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, meanAddr + i);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + i);
        LoadAlign(aReg, srcAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(bReg, aReg, meanReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, bReg, rstdReg, pMask);
        StoreAlign(dstAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride), cReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3NormalizeVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr,
                                                   __ubuf__ float* meanAddr, __ubuf__ float* rstdAddr,
                                                   uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                                   uint32_t outerLoopStride, uint32_t innerLoopStride, int64_t colSize)
{
    uint32_t count;
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::RegTensor<float> meanReg, rstdReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        count = static_cast<uint32_t>(colSize);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, meanAddr + i);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + i);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            LoadAlign(aReg, srcAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(bReg, aReg, meanReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, bReg, rstdReg, pMask);
            StoreAlign(dstAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride), cReg, pMask);
        }
    }
}

__simd_vf__ inline void LayerNormGradV3ComputeSum2MultiVectorVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr,
                                                                __ubuf__ float* dyGammaAddr, __ubuf__ float* meanAddr,
                                                                __ubuf__ float* rstdAddr, uint16_t outerLoopTimes,
                                                                uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                                                uint32_t innerLoopStride, int64_t colSize)
{
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dyGammaReg;
    AscendC::Reg::RegTensor<float> meanReg, rstdReg;
    AscendC::Reg::MaskReg pMask;
    uint32_t count;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        count = static_cast<uint32_t>(colSize);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, meanAddr + i);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + i);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            LoadAlign(aReg, srcAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(bReg, aReg, meanReg, pMask);
            LoadAlign(dyGammaReg, dyGammaAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dyGammaReg, bReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, cReg, rstdReg, pMask);
            StoreAlign(dstAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride), cReg, pMask);
        }
    }
}

__simd_vf__ inline void LayerNormGradV3ComputeSum2CommonVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr,
                                                           __ubuf__ float* dyGammaAddr, __ubuf__ float* meanAddr,
                                                           __ubuf__ float* rstdAddr, uint16_t outerLoopTimes,
                                                           uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                           int64_t colSize)
{
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg, dyGammaReg;
    AscendC::Reg::RegTensor<float> meanReg, rstdReg;
    AscendC::Reg::MaskReg pMask;
    uint32_t count = static_cast<uint32_t>(colSize);
    pMask = AscendC::Reg::UpdateMask<float>(count);
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, meanAddr + i);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + i);
        LoadAlign(aReg, srcAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(bReg, aReg, meanReg, pMask);
        LoadAlign(dyGammaReg, dyGammaAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dyGammaReg, bReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, cReg, rstdReg, pMask);
        StoreAlign(dstAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride), cReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3ComputeGammaCommonOneVF(__ubuf__ float* dstAddr, __ubuf__ float* xAddr,
                                                               __ubuf__ float* dyAddr, __ubuf__ float* meanAddr,
                                                               __ubuf__ float* rstdAddr, uint16_t outerLoopTimes,
                                                               uint32_t outerStride, uint32_t innerStride,
                                                               int64_t colSize)
{
    uint32_t count = static_cast<uint32_t>(colSize);
    AscendC::Reg::MaskReg pMask;
    pMask = AscendC::Reg::UpdateMask<float>(count);
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        AscendC::Reg::RegTensor<float> meanReg;
        AscendC::Reg::RegTensor<float> rstdReg;
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, meanAddr + i);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + i);

        AscendC::Reg::RegTensor<float> xReg;
        AscendC::Reg::RegTensor<float> dyReg;
        LoadAlign(xReg, xAddr + static_cast<uint32_t>(i * outerStride + 0 * innerStride));
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, meanReg, pMask);
        LoadAlign(dyReg, dyAddr + static_cast<uint32_t>(i * outerStride + 0 * innerStride));
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, dyReg, xReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, rstdReg, pMask);
        StoreAlign(dstAddr + static_cast<uint32_t>(i * outerStride + 0 * innerStride), xReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3ComputeGammaCommonVF(__ubuf__ float* dstAddr, __ubuf__ float* xAddr,
                                                            __ubuf__ float* dyAddr, __ubuf__ float* meanAddr,
                                                            __ubuf__ float* rstdAddr, uint16_t outerLoopTimes,
                                                            uint16_t innerLoopTimes, uint32_t outerStride,
                                                            uint32_t innerStride, int64_t colSize)
{
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        uint32_t count = static_cast<uint32_t>(colSize);
        AscendC::Reg::RegTensor<float> meanReg;
        AscendC::Reg::RegTensor<float> rstdReg;
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, meanAddr + i);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + i);

        AscendC::Reg::RegTensor<float> xReg;
        AscendC::Reg::RegTensor<float> dyReg;
        AscendC::Reg::MaskReg pMask;
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            LoadAlign(xReg, xAddr + static_cast<uint32_t>(i * outerStride + j * innerStride));
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, meanReg, pMask);
            LoadAlign(dyReg, dyAddr + static_cast<uint32_t>(i * outerStride + j * innerStride));
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, dyReg, xReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, rstdReg, pMask);
            StoreAlign(dstAddr + static_cast<uint32_t>(i * outerStride + j * innerStride), xReg, pMask);
        }
    }
}

template <typename T>
__simd_vf__ inline void LayerNormGradV3ComputeDxCommonOneVF(__ubuf__ T* dstAddr, __ubuf__ float* dyAddr,
                                                            __ubuf__ float* xAddr, __ubuf__ float* gammaAddr,
                                                            __ubuf__ float* sum1Addr, __ubuf__ float* sum2Addr,
                                                            __ubuf__ float* rstdAddr, uint16_t outerLoopTimes,
                                                            uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                            int64_t colSize, float floatN, float reciprocalN)
{
    __ubuf__ T* dst = dstAddr;

    uint32_t count;

    AscendC::Reg::RegTensor<float> xReg, dyReg, dxReg;
    AscendC::Reg::RegTensor<float> sum1Reg, sum2Reg, rstdReg;
    AscendC::Reg::RegTensor<float> gammaReg;
    AscendC::Reg::RegTensor<float> Reg0, Reg1, Reg4, Reg5;
    AscendC::Reg::MaskReg pMask;
    count = static_cast<uint32_t>(colSize);
    pMask = AscendC::Reg::UpdateMask<float>(count);
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sum1Reg, sum1Addr + i);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sum2Reg, sum2Addr + i);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + i);
        LoadAlign(dyReg, dyAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        LoadAlign(xReg, xAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        LoadAlign(gammaReg, gammaAddr + 0 * innerLoopStride);
        Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg0, gammaReg, floatN, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, xReg, sum2Reg, pMask);
        Neg<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, Reg1, pMask);
        MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, Reg0, dyReg, pMask);
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg4, Reg1, sum1Reg, pMask);
        Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg5, rstdReg, reciprocalN, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(dxReg, Reg4, Reg5, pMask);
        StoreTensorForDtypeTVf<T>(dst, dxReg, pMask, static_cast<uint32_t>(i * outerLoopStride));
    }
}

template <typename T>
__simd_vf__ inline void LayerNormGradV3ComputeDxCommonVF(__ubuf__ T* dstAddr, __ubuf__ float* dyAddr,
                                                         __ubuf__ float* xAddr, __ubuf__ float* gammaAddr,
                                                         __ubuf__ float* sum1Addr, __ubuf__ float* sum2Addr,
                                                         __ubuf__ float* rstdAddr, uint16_t outerLoopTimes,
                                                         uint16_t innerLoopTimes, uint32_t outerLoopStride,
                                                         uint32_t innerLoopStride, int64_t colSize, float floatN,
                                                         float reciprocalN)
{
    __ubuf__ T* dst = dstAddr;

    uint32_t count;

    AscendC::Reg::RegTensor<float> xReg, dyReg, dxReg;
    AscendC::Reg::RegTensor<float> sum1Reg, sum2Reg, rstdReg;
    AscendC::Reg::RegTensor<float> gammaReg;
    AscendC::Reg::RegTensor<float> Reg0, Reg1, Reg4, Reg5;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        count = static_cast<uint32_t>(colSize);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sum1Reg, sum1Addr + i);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sum2Reg, sum2Addr + i);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, rstdAddr + i);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            LoadAlign(dyReg, dyAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            LoadAlign(xReg, xAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            LoadAlign(gammaReg, gammaAddr + static_cast<uint32_t>(j * innerLoopStride));
            Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg0, gammaReg, floatN, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, xReg, sum2Reg, pMask);
            Neg<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, Reg1, pMask);
            MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, Reg0, dyReg, pMask);
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg4, Reg1, sum1Reg, pMask);
            Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg5, rstdReg, reciprocalN, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(dxReg, Reg4, Reg5, pMask);
            StoreTensorForDtypeTVf<T>(dst, dxReg, pMask,
                                      static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
        }
    }
}

// ======================= layer_norm_grad_v3_transpose_backward_impl.h =======================

template <typename T>
__simd_vf__ inline void LayerNormGradV3ComputeDyMulGammaXNormOneVF(__ubuf__ float* xNormAddr, __ubuf__ float* xMainAddr,
                                                                   __ubuf__ T* dyTAddr, __ubuf__ T* xTAddr,
                                                                   __ubuf__ float* gammaAddr, __ubuf__ float* meanAddr,
                                                                   __ubuf__ float* rstdAddr, uint32_t inputDataOffset,
                                                                   uint16_t outerLoopTimes, uint32_t outerLoopStride,
                                                                   uint32_t outerLoopStrideDtypeT, int64_t colSize)
{
    __ubuf__ T* dy = dyTAddr + inputDataOffset;
    __ubuf__ T* x = xTAddr + inputDataOffset;

    __ubuf__ float* mean = meanAddr;
    __ubuf__ float* rstd = rstdAddr;
    uint32_t count = static_cast<uint32_t>(colSize);
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::RegTensor<float> dyReg, xReg, gammaReg;
    AscendC::Reg::RegTensor<float> dygReg, xNormReg, xMainReg;
    AscendC::Reg::RegTensor<float> meanReg, rstdReg, tmpReg;
    LoadAlign(meanReg, mean);
    LoadAlign(rstdReg, rstd);
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, gammaAddr + i);
        LoadTensorForDtypeTVf<T>(dy, dyReg, pMask, static_cast<uint32_t>(i * outerLoopStrideDtypeT));
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(dygReg, dyReg, gammaReg, pMask);
        LoadTensorForDtypeTVf<T>(x, xReg, pMask, static_cast<uint32_t>(i * outerLoopStrideDtypeT));
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpReg, xReg, meanReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xNormReg, tmpReg, rstdReg, pMask);
        StoreAlign(xNormAddr + static_cast<uint32_t>(i * outerLoopStride), xNormReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xMainReg, dygReg, tmpReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xMainReg, xMainReg, rstdReg, pMask);
        StoreAlign(xMainAddr + static_cast<uint32_t>(i * outerLoopStride), xMainReg, pMask);
    }
}

template <typename T>
__simd_vf__ inline void LayerNormGradV3ComputeDyMulGammaXNormVF(
    __ubuf__ float* xNormAddr, __ubuf__ float* xMainAddr, __ubuf__ T* dyTAddr, __ubuf__ T* xTAddr,
    __ubuf__ float* gammaAddr, __ubuf__ float* meanAddr, __ubuf__ float* rstdAddr, uint32_t inputDataOffset,
    uint16_t outerLoopTimes, uint32_t outerLoopStride, uint32_t outerLoopStrideDtypeT, uint32_t innerLoopStride,
    uint16_t innerLoopTimes, int64_t colSize)
{
    __ubuf__ T* dy = dyTAddr + inputDataOffset;
    __ubuf__ T* x = xTAddr + inputDataOffset;

    AscendC::Reg::RegTensor<float> dyReg, xReg, gammaReg;
    AscendC::Reg::RegTensor<float> dygReg, xNormReg, xMainReg;
    AscendC::Reg::RegTensor<float> meanReg, rstdReg, tmpReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, gammaAddr + i);
        uint32_t count = static_cast<uint32_t>(colSize);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            LoadAlign(meanReg, meanAddr + static_cast<uint32_t>(j * innerLoopStride));
            LoadAlign(rstdReg, rstdAddr + static_cast<uint32_t>(j * innerLoopStride));
            LoadTensorForDtypeTVf<T>(dy, dyReg, pMask,
                                     static_cast<uint32_t>(i * outerLoopStrideDtypeT + j * innerLoopStride));
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(dygReg, dyReg, gammaReg, pMask);
            LoadTensorForDtypeTVf<T>(x, xReg, pMask,
                                     static_cast<uint32_t>(i * outerLoopStrideDtypeT + j * innerLoopStride));
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpReg, xReg, meanReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xNormReg, tmpReg, rstdReg, pMask);
            StoreAlign(xNormAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride), xNormReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xMainReg, dygReg, tmpReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xMainReg, xMainReg, rstdReg, pMask);
            StoreAlign(xMainAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride), xMainReg, pMask);
        }
    }
}

template <typename T>
__simd_vf__ inline void LayerNormGradV3ComputeSum1TermsVF(__ubuf__ float* dstAddr, __ubuf__ T* dyTAddr,
                                                          __ubuf__ float* gammaAddr, uint32_t dyOffset,
                                                          uint16_t rowCount, uint16_t vectorCount, uint32_t rowStride,
                                                          uint32_t dyStride, int64_t colSize, uint32_t vlFp32)
{
    __ubuf__ T* dy = dyTAddr + dyOffset;

    AscendC::Reg::RegTensor<float> dyReg, gammaReg, productReg;
    AscendC::Reg::MaskReg mask;
    for (uint16_t row = 0; row < rowCount; ++row) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, gammaAddr + row);
        uint32_t remaining = static_cast<uint32_t>(colSize);
        for (uint16_t vec = 0; vec < vectorCount; ++vec) {
            mask = AscendC::Reg::UpdateMask<float>(remaining);
            LoadTensorForDtypeTVf<T>(dy, dyReg, mask, row * dyStride + vec * vlFp32);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(productReg, dyReg, gammaReg, mask);
            StoreAlign(dstAddr + row * rowStride + vec * vlFp32, productReg, mask);
        }
    }
}

template <typename T>
__simd_vf__ inline void LayerNormGradV3TransposeComputeDxOneVF(
    __ubuf__ T* dstAddr, __ubuf__ T* dyTAddr, __ubuf__ float* gammaAddr, __ubuf__ float* xnAddr,
    __ubuf__ float* sum1Addr, __ubuf__ float* sum2Addr, __ubuf__ float* rstdAddr, uint32_t dyOffset, uint32_t dyStride,
    uint16_t outerLoopTimes, uint32_t outerLoopStride, int64_t colSize, float floatN, float reciprocalN)
{
    __ubuf__ T* dst = dstAddr;
    __ubuf__ T* dy = dyTAddr + dyOffset;

    __ubuf__ float* sum1 = sum1Addr;
    __ubuf__ float* sum2 = sum2Addr;
    __ubuf__ float* rstd = rstdAddr;
    uint32_t count = static_cast<uint32_t>(colSize);
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);

    AscendC::Reg::RegTensor<float> xReg, dyReg, dxReg, gammaReg;
    AscendC::Reg::RegTensor<float> sum1Reg, sum2Reg, rstdReg;
    AscendC::Reg::RegTensor<float> Reg0, Reg1, Reg4, Reg5;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        LoadTensorForDtypeTVf<T>(dy, dyReg, pMask, static_cast<uint32_t>(i * dyStride));
        LoadAlign(sum1Reg, sum1);
        LoadAlign(sum2Reg, sum2);
        LoadAlign(rstdReg, rstd);
        LoadAlign(xReg, xnAddr + static_cast<uint32_t>(i * outerLoopStride));
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, gammaAddr + i);
        Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg0, gammaReg, floatN, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, xReg, sum2Reg, pMask);
        Neg<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, Reg1, pMask);
        MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, Reg0, dyReg, pMask);
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg4, Reg1, sum1Reg, pMask);
        Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg5, rstdReg, reciprocalN, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(dxReg, Reg4, Reg5, pMask);
        StoreTensorForDtypeTVf<T>(dst, dxReg, pMask, static_cast<uint32_t>(i * outerLoopStride));
    }
}

template <typename T>
__simd_vf__ inline void LayerNormGradV3TransposeComputeDxVF(
    __ubuf__ T* dstAddr, __ubuf__ T* dyTAddr, __ubuf__ float* gammaAddr, __ubuf__ float* xnAddr,
    __ubuf__ float* sum1Addr, __ubuf__ float* sum2Addr, __ubuf__ float* rstdAddr, uint32_t dyOffset, uint32_t dyStride,
    uint16_t outerLoopTimes, uint32_t outerLoopStride, uint32_t innerLoopStride, uint16_t innerLoopTimes,
    int64_t colSize, float floatN, float reciprocalN)
{
    __ubuf__ T* dst = dstAddr;
    __ubuf__ T* dy = dyTAddr + dyOffset;

    AscendC::Reg::RegTensor<float> xReg, dyReg, dxReg, gammaReg;
    AscendC::Reg::RegTensor<float> sum1Reg, sum2Reg, rstdReg;
    AscendC::Reg::RegTensor<float> Reg0, Reg1, Reg4, Reg5;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, gammaAddr + i);
        uint32_t count = static_cast<uint32_t>(colSize);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            LoadTensorForDtypeTVf<T>(dy, dyReg, pMask, static_cast<uint32_t>(i * dyStride + j * innerLoopStride));
            LoadAlign(sum1Reg, sum1Addr + static_cast<uint32_t>(j * innerLoopStride));
            LoadAlign(sum2Reg, sum2Addr + static_cast<uint32_t>(j * innerLoopStride));
            LoadAlign(rstdReg, rstdAddr + static_cast<uint32_t>(j * innerLoopStride));
            LoadAlign(xReg, xnAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg0, gammaReg, floatN, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, xReg, sum2Reg, pMask);
            Neg<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, Reg1, pMask);
            MulAddDst<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, Reg0, dyReg, pMask);
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg4, Reg1, sum1Reg, pMask);
            Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg5, rstdReg, reciprocalN, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(dxReg, Reg4, Reg5, pMask);
            StoreTensorForDtypeTVf<T>(dst, dxReg, pMask,
                                      static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
        }
    }
}

// ======================= layer_norm_grad_v3_transpose_gamma_beta_impl.h =======================

__simd_vf__ inline void LayerNormGradV3ComputeDyMulXNormMainOneVF(__ubuf__ float* xAddr, __ubuf__ float* meanAddr,
                                                                  __ubuf__ float* rstdAddr, __ubuf__ float* dyAddr,
                                                                  uint16_t outerLoopTimes, uint32_t outerLoopStride,
                                                                  int64_t colSize)
{
    __ubuf__ float* mean = meanAddr;
    __ubuf__ float* rstd = rstdAddr;

    uint32_t count = static_cast<uint32_t>(colSize);
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::RegTensor<float> xReg, dyReg, meanReg, rstdReg, tmpReg, resultReg;
    LoadAlign(meanReg, mean);
    LoadAlign(rstdReg, rstd);
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        LoadAlign(xReg, xAddr + static_cast<uint32_t>(i * outerLoopStride));
        LoadAlign(dyReg, dyAddr + static_cast<uint32_t>(i * outerLoopStride));
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpReg, xReg, meanReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(resultReg, dyReg, tmpReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(resultReg, resultReg, rstdReg, pMask);
        StoreAlign(xAddr + static_cast<uint32_t>(i * outerLoopStride), resultReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3ComputeDyMulXNormMainVF(__ubuf__ float* xAddr, __ubuf__ float* meanAddr,
                                                               __ubuf__ float* rstdAddr, __ubuf__ float* dyAddr,
                                                               uint16_t outerLoopTimes, uint32_t outerLoopStride,
                                                               uint32_t innerLoopStride, uint16_t innerLoopTimes,
                                                               int64_t colSize)
{
    AscendC::Reg::MaskReg pMask;
    AscendC::Reg::RegTensor<float> xReg, dyReg, meanReg, rstdReg, tmpReg, resultReg;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        uint32_t count = static_cast<uint32_t>(colSize);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            LoadAlign(meanReg, meanAddr + static_cast<uint32_t>(j * innerLoopStride));
            LoadAlign(rstdReg, rstdAddr + static_cast<uint32_t>(j * innerLoopStride));
            LoadAlign(xReg, xAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            LoadAlign(dyReg, dyAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpReg, xReg, meanReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(resultReg, dyReg, tmpReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(resultReg, resultReg, rstdReg, pMask);
            StoreAlign(xAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride), resultReg, pMask);
        }
    }
}

__simd_vf__ inline void LayerNormGradV3ComputeDyMulXNormFoldOneVF(__ubuf__ float* xAddr, __ubuf__ float* meanAddr,
                                                                  __ubuf__ float* rstdAddr, __ubuf__ float* dyAddr,
                                                                  __ubuf__ float* xMainAddr, uint16_t outerLoopTimes,
                                                                  uint32_t outerLoopStride, int64_t colSize)
{
    __ubuf__ float* mean = meanAddr;
    __ubuf__ float* rstd = rstdAddr;

    uint32_t count = static_cast<uint32_t>(colSize);
    AscendC::Reg::MaskReg pMask = AscendC::Reg::UpdateMask<float>(count);
    AscendC::Reg::RegTensor<float> xReg, dyReg, meanReg, rstdReg, tmpReg, resultReg, xMainReg;
    LoadAlign(meanReg, mean);
    LoadAlign(rstdReg, rstd);
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        LoadAlign(xReg, xAddr + static_cast<uint32_t>(i * outerLoopStride));
        LoadAlign(dyReg, dyAddr + static_cast<uint32_t>(i * outerLoopStride));
        LoadAlign(xMainReg, xMainAddr + static_cast<uint32_t>(i * outerLoopStride));
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpReg, xReg, meanReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(resultReg, dyReg, tmpReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(resultReg, resultReg, rstdReg, pMask);
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(resultReg, xMainReg, resultReg, pMask);
        StoreAlign(xMainAddr + static_cast<uint32_t>(i * outerLoopStride), resultReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradV3ComputeDyMulXNormFoldVF(__ubuf__ float* xAddr, __ubuf__ float* meanAddr,
                                                               __ubuf__ float* rstdAddr, __ubuf__ float* dyAddr,
                                                               __ubuf__ float* xMainAddr, uint16_t outerLoopTimes,
                                                               uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                               uint16_t innerLoopTimes, int64_t colSize)
{
    AscendC::Reg::MaskReg pMask;
    AscendC::Reg::RegTensor<float> xReg, dyReg, meanReg, rstdReg, tmpReg, resultReg, xMainReg;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        uint32_t count = static_cast<uint32_t>(colSize);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            LoadAlign(meanReg, meanAddr + static_cast<uint32_t>(j * innerLoopStride));
            LoadAlign(rstdReg, rstdAddr + static_cast<uint32_t>(j * innerLoopStride));
            LoadAlign(xReg, xAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            LoadAlign(dyReg, dyAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            LoadAlign(xMainReg, xMainAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(tmpReg, xReg, meanReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(resultReg, dyReg, tmpReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(resultReg, resultReg, rstdReg, pMask);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(resultReg, xMainReg, resultReg, pMask);
            StoreAlign(xMainAddr + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride), resultReg, pMask);
        }
    }
}

} // namespace LayerNormGradV3

#endif // LAYER_NORM_GRAD_V3_VF_H
