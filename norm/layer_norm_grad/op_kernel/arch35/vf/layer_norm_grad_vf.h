/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR
 * A PARTICULAR PURPOSE. See LICENSE in the root of the software repository for
 * the full text of the License.
 */

/*!
 * \file layer_norm_grad_vf.h
 * \brief Register-level vector functions for LayerNormGrad on Ascend 950.
 *
 * These __simd_vf__ functions operate on UB addresses and scalar arguments.
 * GM transfers, synchronization, and dispatch are handled by the caller.
 */

#ifndef LAYER_NORM_GRAD_VF_H
#define LAYER_NORM_GRAD_VF_H

#include "../../../norm_common/reduce_common_regbase.h"
#include "kernel_operator.h"

namespace LayerNormGrad {
using namespace AscendC;
using AscendC::Reg::Add;
using AscendC::Reg::AddrReg;
using AscendC::Reg::Cast;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskReg;
using AscendC::Reg::Move;
using AscendC::Reg::Mul;
using AscendC::Reg::Muls;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::Sub;
using AscendC::Reg::UpdateMask;

// cast traits for LayerNormGrad VF functions (equivalent to castTraitB162B32 /
// castTraitB322B16 in layer_norm_grad_base.h; renamed to avoid redefinition
// when both headers are included in one TU)
constexpr static AscendC::Reg::CastTrait castTraitLngB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitLngB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// Only called inside a __simd_vf__ VF body; free-function variant of
// LayerNormGradBase::StoreTensorForDtypeT (all original call sites moved into
// VF bodies).
template <typename T>
__simd_callee__ inline void StoreTensorForDtypeTVf(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src,
                                                   AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        Cast<T, float, castTraitLngB322B16>(xFp16, src, preg);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst + offset, xFp16, preg);
    }
}

// Only called inside a __simd_vf__ VF body; free-function variant of
// LayerNormGradBase::LoadTensorForDtypeT (all original call sites moved into VF
// bodies).
template <typename T>
__simd_callee__ inline void LoadTensorForDtypeTVf(const __ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                  AscendC::Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, float>::value) {
        // float类型: 直接对齐加载, 无需cast
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src + offset);
    } else {
        // 非float(bf16/half): 先按B16解包加载到T寄存器, 再Cast到fp32寄存器
        AscendC::Reg::RegTensor<T> tmpReg;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmpReg, (__ubuf__ T*)src + offset);
        Cast<float, T, castTraitLngB162B32>(dst, tmpReg, preg);
    }
}

// (element unit of T must match the __ubuf__ T* base); dtype branches kept
// identical.
template <typename T>
__simd_callee__ inline void StoreTensorForDtypeTAddrRegVf(__ubuf__ T* dst, AscendC::Reg::RegTensor<float>& src,
                                                          AscendC::Reg::MaskReg& preg, AscendC::Reg::AddrReg& addr)
{
    if constexpr (IsSameType<T, float>::value) {
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(dst, src, addr, preg);
    } else {
        AscendC::Reg::RegTensor<T> xFp16;
        Cast<T, float, castTraitLngB322B16>(xFp16, src, preg);
        StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(dst, xFp16, addr, preg);
    }
}

// (element unit of T must match the __ubuf__ T* base); dtype branches kept
// identical.
template <typename T>
__simd_callee__ inline void LoadTensorForDtypeTAddrRegVf(const __ubuf__ T* src, AscendC::Reg::RegTensor<float>& dst,
                                                         AscendC::Reg::MaskReg& preg, AscendC::Reg::AddrReg& addr)
{
    if constexpr (IsSameType<T, float>::value) {
        // float类型: 直接对齐加载, 无需cast
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_NORM>(dst, (__ubuf__ float*)src, addr);
    } else {
        // 非float(bf16/half): 先按B16解包加载到T寄存器, 再Cast到fp32寄存器
        AscendC::Reg::RegTensor<T> tmpReg;
        LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(tmpReg, (__ubuf__ T*)src, addr);
        Cast<float, T, castTraitLngB162B32>(dst, tmpReg, preg);
    }
}

// ======================= layer_norm_grad_base.h =======================

__simd_vf__ inline void LayerNormGradVectorAddVF(__ubuf__ float* dstAddr, __ubuf__ float* src0Addr,
                                                 __ubuf__ float* src1Addr, uint16_t loopTimes, int64_t count,
                                                 uint32_t vlFp32)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg, cReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < loopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(i, vlFp32);
        LoadAlign(aReg, src0Addr, arOff0);
        AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<float>(i, vlFp32);
        LoadAlign(bReg, src1Addr, arOff1);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, aReg, bReg, pMask);
#else
        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
#endif
        AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, vlFp32);
        StoreAlign(dstAddr, aReg, arOff2, pMask);
    }
}

__simd_vf__ inline void LayerNormGradUpdateCacheVF(__ubuf__ float* dstAddr, __ubuf__ float* srcAddr, int64_t cacheID,
                                                   int64_t stride, uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                                   uint32_t outerLoopStride, uint32_t innerLoopStride, int64_t count)
{
    __ubuf__ float* cah = dstAddr + cacheID * stride;

    uint32_t sreg = static_cast<uint32_t>(count);
    AscendC::Reg::RegTensor<float> aReg, bReg;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = AscendC::Reg::UpdateMask<float>(sreg);
        AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride);
        LoadAlign(aReg, srcAddr, arOff3);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            AddrReg dstAddrReg = CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            LoadAlign(bReg, dstAddr, dstAddrReg);
            Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<float>(i, outerLoopStride);
        StoreAlign((__ubuf__ float*)cah, aReg, arOff4, pMask);
    }
}

// ======================= gamma-beta ComputeGamma (var + epsilon, shared by
// grouped_reduce_big_n / recompute_gamma_beta) =======================

__simd_vf__ inline void LayerNormGradComputeGammaOneVF(__ubuf__ float* dstAddr, __ubuf__ float* xAddr,
                                                       __ubuf__ float* dyAddr, __ubuf__ float* meanAddr,
                                                       __ubuf__ float* varAddr, uint16_t outerLoopTimes,
                                                       uint32_t outerStride, uint32_t innerStride, int64_t colSize,
                                                       float epsilonTmp)
{
    uint32_t count = static_cast<uint32_t>(colSize);
    AscendC::Reg::MaskReg pMask;
    pMask = AscendC::Reg::UpdateMask<float>(count);
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        AscendC::Reg::RegTensor<float> meanReg;
        AscendC::Reg::RegTensor<float> varReg, rstdReg;
        AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, meanAddr, arOff5);
        AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(varReg, varAddr, arOff6);
        AscendC::Reg::MaskReg pregRstdAll1 = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        NormCommon::ComputeRstdNewtonRaphsonRegCallee(varReg, rstdReg, pregRstdAll1, epsilonTmp);

        AscendC::Reg::RegTensor<float> xReg;
        AscendC::Reg::RegTensor<float> dyReg;
        LoadAlign(xReg, xAddr + static_cast<uint32_t>(i * outerStride + 0 * innerStride));
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, meanReg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, rstdReg, pMask);
        LoadAlign(dyReg, dyAddr + static_cast<uint32_t>(i * outerStride + 0 * innerStride));
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, dyReg, pMask);
        StoreAlign(dstAddr + static_cast<uint32_t>(i * outerStride + 0 * innerStride), xReg, pMask);
    }
}

__simd_vf__ inline void LayerNormGradComputeGammaVF(__ubuf__ float* dstAddr, __ubuf__ float* xAddr,
                                                    __ubuf__ float* dyAddr, __ubuf__ float* meanAddr,
                                                    __ubuf__ float* varAddr, uint16_t outerLoopTimes,
                                                    uint16_t innerLoopTimes, uint32_t outerStride, uint32_t innerStride,
                                                    int64_t colSize, float epsilonTmp)
{
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        uint32_t count = static_cast<uint32_t>(colSize);
        AscendC::Reg::RegTensor<float> meanReg;
        AscendC::Reg::RegTensor<float> varReg, rstdReg;
        AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, meanAddr, arOff7);
        AscendC::Reg::AddrReg arOff8 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(varReg, varAddr, arOff8);
        AscendC::Reg::MaskReg pregRstdAll2 = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        NormCommon::ComputeRstdNewtonRaphsonRegCallee(varReg, rstdReg, pregRstdAll2, epsilonTmp);

        AscendC::Reg::RegTensor<float> xReg;
        AscendC::Reg::RegTensor<float> dyReg;
        AscendC::Reg::MaskReg pMask;
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            AddrReg srcAddrReg = CreateAddrReg<float>(i, outerStride, j, innerStride);
            LoadAlign(xReg, xAddr, srcAddrReg);
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, meanReg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, rstdReg, pMask);
            LoadAlign(dyReg, dyAddr, srcAddrReg);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(xReg, xReg, dyReg, pMask);
            StoreAlign(dstAddr, xReg, srcAddrReg, pMask);
        }
    }
}

// ======================= grouped_reduce_big_m ComputeGamma (rstd, no epsilon)
// =======================

// ======================= backward ComputeDx (var + epsilon, shared by
// grouped_reduce_big_n / recompute_backward) =======================

template <typename T>
__simd_vf__ inline void LayerNormGradComputeDxOneVF(__ubuf__ T* dstAddr, __ubuf__ float* dyAddr, __ubuf__ float* xAddr,
                                                    __ubuf__ float* gammaAddr, __ubuf__ float* sum1Addr,
                                                    __ubuf__ float* sum2Addr, __ubuf__ float* varAddr,
                                                    uint16_t outerLoopTimes, uint32_t outerLoopStride,
                                                    uint32_t innerLoopStride, int64_t colSize, float floatN,
                                                    float reciprocalN, float epsilonTmp)
{
    __ubuf__ T* dst = dstAddr;

    uint32_t count;

    AscendC::Reg::RegTensor<float> xReg, dyReg, dxReg;
    AscendC::Reg::RegTensor<float> sum1Reg, sum2Reg, varReg, rstdReg;
    AscendC::Reg::RegTensor<float> gammaReg;
    AscendC::Reg::RegTensor<float> Reg0, Reg1, Reg2, Reg3, Reg4, Reg5;
    AscendC::Reg::MaskReg pMask;
    count = static_cast<uint32_t>(colSize);
    pMask = AscendC::Reg::UpdateMask<float>(count);
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        AscendC::Reg::AddrReg arOff9 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sum1Reg, sum1Addr, arOff9);
        AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sum2Reg, sum2Addr, arOff10);
        AscendC::Reg::AddrReg arOff11 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(varReg, varAddr, arOff11);
        AscendC::Reg::MaskReg pregRstdAll3 = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        NormCommon::ComputeRstdNewtonRaphsonRegCallee(varReg, rstdReg, pregRstdAll3, epsilonTmp);
        LoadAlign(dyReg, dyAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        LoadAlign(xReg, xAddr + static_cast<uint32_t>(i * outerLoopStride + 0 * innerLoopStride));
        LoadAlign(gammaReg, gammaAddr + 0 * innerLoopStride);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg0, dyReg, gammaReg, pMask);
        Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, Reg0, floatN, pMask);
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg2, Reg1, sum1Reg, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg3, xReg, sum2Reg, pMask);
        Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg4, Reg2, Reg3, pMask);
        Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg5, Reg4, reciprocalN, pMask);
        Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(dxReg, Reg5, rstdReg, pMask);
        StoreTensorForDtypeTVf<T>(dst, dxReg, pMask, static_cast<uint32_t>(i * outerLoopStride));
    }
}

template <typename T>
__simd_vf__ inline void LayerNormGradComputeDxVF(__ubuf__ T* dstAddr, __ubuf__ float* dyAddr, __ubuf__ float* xAddr,
                                                 __ubuf__ float* gammaAddr, __ubuf__ float* sum1Addr,
                                                 __ubuf__ float* sum2Addr, __ubuf__ float* varAddr,
                                                 uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                                 uint32_t outerLoopStride, uint32_t innerLoopStride, int64_t colSize,
                                                 float floatN, float reciprocalN, float epsilonTmp)
{
    __ubuf__ T* dst = dstAddr;

    uint32_t count;

    AscendC::Reg::RegTensor<float> xReg, dyReg, dxReg;
    AscendC::Reg::RegTensor<float> sum1Reg, sum2Reg, varReg, rstdReg;
    AscendC::Reg::RegTensor<float> gammaReg;
    AscendC::Reg::RegTensor<float> Reg0, Reg1, Reg2, Reg3, Reg4, Reg5;
    AscendC::Reg::MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        count = static_cast<uint32_t>(colSize);
        AscendC::Reg::AddrReg arOff12 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sum1Reg, sum1Addr, arOff12);
        AscendC::Reg::AddrReg arOff13 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(sum2Reg, sum2Addr, arOff13);
        AscendC::Reg::AddrReg arOff14 = AscendC::Reg::CreateAddrReg<float>(i, 1);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(varReg, varAddr, arOff14);
        AscendC::Reg::MaskReg pregRstdAll4 = AscendC::Reg::CreateMask<float, AscendC::Reg::MaskPattern::ALL>();
        NormCommon::ComputeRstdNewtonRaphsonRegCallee(varReg, rstdReg, pregRstdAll4, epsilonTmp);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            pMask = AscendC::Reg::UpdateMask<float>(count);
            AddrReg srcAddrReg = CreateAddrReg<float>(i, outerLoopStride, j, innerLoopStride);
            LoadAlign(dyReg, dyAddr, srcAddrReg);
            LoadAlign(xReg, xAddr, srcAddrReg);
            AscendC::Reg::AddrReg arOff15 = AscendC::Reg::CreateAddrReg<float>(j, innerLoopStride);
            LoadAlign(gammaReg, gammaAddr, arOff15);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg0, dyReg, gammaReg, pMask);
            Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg1, Reg0, floatN, pMask);
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg2, Reg1, sum1Reg, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg3, xReg, sum2Reg, pMask);
            Sub<float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg4, Reg2, Reg3, pMask);
            Muls<float, float, AscendC::Reg::MaskMergeMode::ZEROING>(Reg5, Reg4, reciprocalN, pMask);
            Mul<float, AscendC::Reg::MaskMergeMode::ZEROING>(dxReg, Reg5, rstdReg, pMask);
            AddrReg dstAddrReg = CreateAddrReg<T>(i, outerLoopStride, j, innerLoopStride);
            StoreTensorForDtypeTAddrRegVf<T>(dst, dxReg, pMask, dstAddrReg);
        }
    }
}

// ======================= grouped_reduce_big_m ComputeDx (rstd, no epsilon)
// =======================

// ======================= transpose_backward ComputeDx (var + epsilon, per-row
// rstd) =======================

// ======================= transpose_gamma_beta ComputeDyMulXNormMain / Fold
// =======================

// ======================= transpose_backward ComputeDyMulGammaXNorm
// =======================

} // namespace LayerNormGrad

#endif // LAYER_NORM_GRAD_VF_H
