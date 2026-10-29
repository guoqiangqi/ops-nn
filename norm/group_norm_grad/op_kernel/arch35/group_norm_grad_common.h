/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under
 * the terms and conditions of CANN Open Software License Agreement Version 2.0
 * (the "License"). Please refer to the License for details. You may not use
 * this file except in compliance with the License. THIS SOFTWARE IS PROVIDED ON
 * AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS
 * FOR A PARTICULAR PURPOSE. See LICENSE in the root of the software repository
 * for the full text of the License.
 */

/* !
 * \file group_norm_grad_common.h
 * \brief
 */
#ifndef GROUP_NORM_GRAD_COMMON_H
#define GROUP_NORM_GRAD_COMMON_H
#pragma once

#include "../../norm_common/reduce_common_regbase.h"
#include "kernel_operator.h"
#include "op_kernel/platform_util.h"

namespace GroupNormGrad {
using namespace AscendC;
using AscendC::Reg::Add;
using AscendC::Reg::AddrReg;
using AscendC::Reg::Cast;
using AscendC::Reg::CreateAddrReg;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadAlign;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LoadUnAlignPre;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::Move;
using AscendC::Reg::Reduce;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreAlign;
using AscendC::Reg::StoreDist;
using AscendC::Reg::StoreUnAlignPost;
using AscendC::Reg::UnalignRegForLoad;
using AscendC::Reg::UnalignRegForStore;
using AscendC::Reg::UpdateMask;
using namespace NormCommon;
using namespace NormCommon::NormCommonRegbase;

constexpr int DOUBLE_BUFFER = 2;
constexpr int TRIPLE_BUFFER = 3;

__aicore__ inline constexpr uint32_t GetVRegSize() { return Ops::Base::GetVRegSize(); }

__aicore__ inline constexpr uint32_t GetUbBlockSize() { return Ops::Base::GetUbBlockSize(); }

constexpr static AscendC::Reg::CastTrait castTraitB162B32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr static AscendC::Reg::CastTrait castTraitB322B16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T>
__aicore__ inline void LoadTwoTensorForDtypeT(__ubuf__ T* src1, __ubuf__ T* src2, RegTensor<float>& dst1,
                                              RegTensor<float>& dst2, MaskReg& dst1Preg, MaskReg& dst2Preg,
                                              uint32_t src1Offset, uint32_t src2Offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16Q;
        RegTensor<half> xFp16R;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16Q, ((__ubuf__ half*)(src1) + (src1Offset)));
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16R, ((__ubuf__ half*)(src2) + (src2Offset)));
        Cast<float, half, castTraitB162B32>(dst1, xFp16Q, dst1Preg);
        Cast<float, half, castTraitB162B32>(dst2, xFp16R, dst2Preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xFp16Q;
        RegTensor<bfloat16_t> xFp16R;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xFp16Q, ((__ubuf__ bfloat16_t*)(src1) + (src1Offset)));
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xFp16R, ((__ubuf__ bfloat16_t*)(src2) + (src2Offset)));
        Cast<float, bfloat16_t, castTraitB162B32>(dst1, xFp16Q, dst1Preg);
        Cast<float, bfloat16_t, castTraitB162B32>(dst2, xFp16R, dst2Preg);
    } else {
        LoadAlign(dst1, ((__ubuf__ float*)(src1) + (src1Offset)));
        LoadAlign(dst2, ((__ubuf__ float*)(src2) + (src2Offset)));
    }
}

template <typename T>
__aicore__ inline void LoadOneTensorForDtypeT(__ubuf__ T* input, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ half*)(input) + (offset)));
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBf16, ((__ubuf__ bfloat16_t*)(input) + (offset)));
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16, preg);
    } else {
        LoadAlign(dst, ((__ubuf__ float*)(input) + (offset)));
    }
}

template <typename T>
__aicore__ inline void LoadUnAlignOneTensor(__ubuf__ T*& input, RegTensor<float>& dst, UnalignRegForLoad& uSrc,
                                            MaskReg& preg, uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        RegTensor<half> xFp16UnPack;
        LoadUnAlign(xFp16, uSrc, input, postUpdateStride);
        UnPack((RegTensor<uint32_t>&)xFp16UnPack, (RegTensor<uint16_t>&)xFp16);
        Cast<float, half, castTraitB162B32>(dst, xFp16UnPack, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        RegTensor<bfloat16_t> xBf16UnPack;
        LoadUnAlign(xBf16, uSrc, input, postUpdateStride);
        UnPack((RegTensor<uint32_t>&)xBf16UnPack, (RegTensor<uint16_t>&)xBf16);
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16UnPack, preg);
    } else {
        LoadUnAlign(dst, uSrc, input, postUpdateStride);
    }
}

template <typename T>
__aicore__ inline void StoreOneTensorForDtypeT(__ubuf__ T* output, RegTensor<float>& src, MaskReg& preg,
                                               uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        StoreAlign<half, StoreDist::DIST_PACK_B32>(((__ubuf__ half*)(output) + offset), xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        Cast<bfloat16_t, float, castTraitB322B16>(xBf16, src, preg);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + offset, xBf16, preg);
    } else {
        StoreAlign(output + offset, src, preg);
    }
}

template <typename T>
__aicore__ inline void StoreUnAlignOneTensor(__ubuf__ T*& output, RegTensor<float>& src, UnalignRegForStore& uValue,
                                             MaskReg& preg, uint32_t postUpdateStride)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        RegTensor<half> xFp16Pack;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        Pack((RegTensor<uint16_t>&)xFp16Pack, (RegTensor<uint32_t>&)xFp16);
        StoreUnAlign(output, xFp16Pack, uValue, postUpdateStride);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        RegTensor<bfloat16_t> xBf16Pack;
        Cast<bfloat16_t, float, castTraitB322B16>(xBf16, src, preg);
        Pack((RegTensor<uint16_t>&)xBf16Pack, (RegTensor<uint32_t>&)xBf16);
        StoreUnAlign(output, xBf16Pack, uValue, postUpdateStride);
    } else {
        StoreUnAlign(output, src, uValue, postUpdateStride);
    }
}

template <typename T>
__simd_vf__ inline void CommonCastFloat2TVF(__ubuf__ T* ubAddrOut, __ubuf__ float* ubAddrIn, uint16_t loopCnt,
                                            uint32_t length, uint32_t vecLen)
{
    __ubuf__ float* srcAddr = (__ubuf__ float*)ubAddrIn;
    __ubuf__ T* dstAddr = (__ubuf__ T*)ubAddrOut;
    uint32_t sregMask = (uint32_t)length;
    MaskReg preg;
    uint32_t sregvl = (uint32_t)vecLen;

    for (uint16_t i = 0; i < loopCnt; ++i) {
        preg = UpdateMask<float>(sregMask);
        if constexpr (IsSameType<T, half>::value) {
            RegTensor<half> vregB16;
            RegTensor<float> vregF32;
            AscendC::Reg::AddrReg arOff0 = AscendC::Reg::CreateAddrReg<float>(i, sregvl);
            LoadAlign(vregF32, srcAddr, arOff0);
            Cast<half, float, castTraitB322B16>(vregB16, vregF32, preg);
            AscendC::Reg::AddrReg arOff1 = AscendC::Reg::CreateAddrReg<T>(i, sregvl);
            StoreAlign<half, StoreDist::DIST_PACK_B32>(dstAddr, vregB16, arOff1, preg);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            RegTensor<bfloat16_t> vregBF16;
            RegTensor<float> vregF32;
            AscendC::Reg::AddrReg arOff2 = AscendC::Reg::CreateAddrReg<float>(i, sregvl);
            LoadAlign(vregF32, srcAddr, arOff2);
            Cast<bfloat16_t, float, castTraitB322B16>(vregBF16, vregF32, preg);
            AscendC::Reg::AddrReg arOff3 = AscendC::Reg::CreateAddrReg<T>(i, sregvl);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstAddr, vregBF16, arOff3, preg);
        }
    }
}

template <typename T>
__aicore__ inline void VFCastFloat2T(const __ubuf__ T* ubAddrOut, const __ubuf__ float* ubAddrIn, const uint32_t length,
                                     const uint32_t vecLen)
{
    uint16_t loopCnt = CeilDiv(length, vecLen);
    asc_vf_call<CommonCastFloat2TVF<T>>((__ubuf__ T*)ubAddrOut, (__ubuf__ float*)ubAddrIn, loopCnt, length, vecLen);
}

template <typename T>
__simd_vf__ inline void CommonCastT2FloatVF(__ubuf__ T* srcAddr, __ubuf__ float* dstAddr, uint16_t loopCnt,
                                            uint32_t length, uint32_t vecLen)
{
    uint32_t sregMask = (uint32_t)length;
    MaskReg preg;
    uint32_t sregvl = (uint32_t)vecLen;

    for (uint16_t i = 0; i < loopCnt; ++i) {
        preg = UpdateMask<float>(sregMask);
        if constexpr (IsSameType<T, half>::value) {
            RegTensor<half> vregB16;
            RegTensor<float> vregF32;
            AscendC::Reg::AddrReg arOff4 = AscendC::Reg::CreateAddrReg<T>(i, sregvl);
            LoadAlign<half, LoadDist::DIST_UNPACK_B16>(vregB16, srcAddr, arOff4);
            Cast<float, half, castTraitB162B32>(vregF32, vregB16, preg);
            AscendC::Reg::AddrReg arOff5 = AscendC::Reg::CreateAddrReg<float>(i, sregvl);
            StoreAlign(dstAddr, vregF32, arOff5, preg);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            RegTensor<bfloat16_t> vregBF16;
            RegTensor<float> vregF32;
            AscendC::Reg::AddrReg arOff6 = AscendC::Reg::CreateAddrReg<T>(i, sregvl);
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(vregBF16, srcAddr, arOff6);
            Cast<float, bfloat16_t, castTraitB162B32>(vregF32, vregBF16, preg);
            AscendC::Reg::AddrReg arOff7 = AscendC::Reg::CreateAddrReg<float>(i, sregvl);
            StoreAlign(dstAddr, vregF32, arOff7, preg);
        }
    }
}

template <typename T>
__aicore__ inline void VFCastT2Float(const __ubuf__ float* ubAddrOut, const __ubuf__ T* ubAddrIn, const uint32_t length,
                                     const uint32_t vecLen)
{
    __ubuf__ T* srcAddr = (__ubuf__ T*)ubAddrIn;
    __ubuf__ float* dstAddr = (__ubuf__ float*)ubAddrOut;
    uint16_t loopCnt = CeilDiv(length, vecLen);
    asc_vf_call<CommonCastT2FloatVF<T>>(srcAddr, dstAddr, loopCnt, length, vecLen);
}

template <typename T>
__simd_callee__ inline void LoadUnAlignOneTensorCallee(__ubuf__ T*& input, RegTensor<float>& dst,
                                                       UnalignRegForLoad& uSrc, MaskReg& preg, uint32_t count)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        RegTensor<half> xFp16UnPack;
        LoadUnAlign(xFp16, uSrc, input, count);
        UnPack((RegTensor<uint32_t>&)xFp16UnPack, (RegTensor<uint16_t>&)xFp16);
        Cast<float, half, castTraitB162B32>(dst, xFp16UnPack, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        RegTensor<bfloat16_t> xBf16UnPack;
        LoadUnAlign(xBf16, uSrc, input, count);
        UnPack((RegTensor<uint32_t>&)xBf16UnPack, (RegTensor<uint16_t>&)xBf16);
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16UnPack, preg);
    } else {
        LoadUnAlign(dst, uSrc, input, count);
    }
}

template <typename T>
__simd_callee__ inline void StoreUnAlignOneTensorCallee(__ubuf__ T*& output, RegTensor<float>& src,
                                                        UnalignRegForStore& uDst, MaskReg& preg, uint32_t count)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        RegTensor<half> xFp16Pack;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        Pack((RegTensor<uint16_t>&)xFp16Pack, (RegTensor<uint32_t>&)xFp16);
        StoreUnAlign(output, xFp16Pack, uDst, count);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        RegTensor<bfloat16_t> xBf16Pack;
        Cast<bfloat16_t, float, castTraitB322B16>(xBf16, src, preg);
        Pack((RegTensor<uint16_t>&)xBf16Pack, (RegTensor<uint32_t>&)xBf16);
        StoreUnAlign(output, xBf16Pack, uDst, count);
    } else {
        StoreUnAlign(output, src, uDst, count);
    }
}

template <typename T>
__simd_callee__ inline void LoadOneTensorForDtypeTCallee(__ubuf__ T* input, RegTensor<float>& dst, MaskReg& preg,
                                                         uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16, ((__ubuf__ half*)(input) + (offset)));
        Cast<float, half, castTraitB162B32>(dst, xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xBf16, ((__ubuf__ bfloat16_t*)(input) + (offset)));
        Cast<float, bfloat16_t, castTraitB162B32>(dst, xBf16, preg);
    } else {
        LoadAlign(dst, ((__ubuf__ float*)(input) + (offset)));
    }
}

template <typename T>
__simd_callee__ inline void LoadTwoTensorForDtypeTCallee(__ubuf__ T* src1, __ubuf__ T* src2, RegTensor<float>& dst1,
                                                         RegTensor<float>& dst2, MaskReg& dst1Preg, MaskReg& dst2Preg,
                                                         uint32_t src1Offset, uint32_t src2Offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16Q;
        RegTensor<half> xFp16R;
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16Q, ((__ubuf__ half*)(src1) + (src1Offset)));
        LoadAlign<half, LoadDist::DIST_UNPACK_B16>(xFp16R, ((__ubuf__ half*)(src2) + (src2Offset)));
        Cast<float, half, castTraitB162B32>(dst1, xFp16Q, dst1Preg);
        Cast<float, half, castTraitB162B32>(dst2, xFp16R, dst2Preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xFp16Q;
        RegTensor<bfloat16_t> xFp16R;
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xFp16Q, ((__ubuf__ bfloat16_t*)(src1) + (src1Offset)));
        LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(xFp16R, ((__ubuf__ bfloat16_t*)(src2) + (src2Offset)));
        Cast<float, bfloat16_t, castTraitB162B32>(dst1, xFp16Q, dst1Preg);
        Cast<float, bfloat16_t, castTraitB162B32>(dst2, xFp16R, dst2Preg);
    } else {
        LoadAlign(dst1, ((__ubuf__ float*)(src1) + (src1Offset)));
        LoadAlign(dst2, ((__ubuf__ float*)(src2) + (src2Offset)));
    }
}

template <typename T>
__simd_callee__ inline void StoreOneTensorForDtypeTCallee(__ubuf__ T* output, RegTensor<float>& src, MaskReg& preg,
                                                          uint32_t offset)
{
    if constexpr (IsSameType<T, half>::value) {
        RegTensor<half> xFp16;
        Cast<half, float, castTraitB322B16>(xFp16, src, preg);
        StoreAlign<half, StoreDist::DIST_PACK_B32>(((__ubuf__ half*)(output) + offset), xFp16, preg);
    } else if constexpr (IsSameType<T, bfloat16_t>::value) {
        RegTensor<bfloat16_t> xBf16;
        Cast<bfloat16_t, float, castTraitB322B16>(xBf16, src, preg);
        StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(output + offset, xBf16, preg);
    } else {
        StoreAlign(output + offset, src, preg);
    }
}

/*
  dbeta = reduceSum(dy)
  dgamma = reduceSum(dy * x)
*/
template <typename T>
__simd_vf__ inline void CommonComputeDbetaDsVF(__ubuf__ T* ubX, __ubuf__ T* ubDy, __ubuf__ float* ubDbeta,
                                               __ubuf__ float* ubDgamma, uint32_t eleNumPerC, uint32_t vecLen,
                                               uint32_t storeBaseOffset, uint16_t loopCount, uint16_t repeatTimes)
{
    UnalignRegForLoad uSrcX;
    UnalignRegForLoad uSrcDy;
    RegTensor<float> vregDbeta;
    RegTensor<float> vregDgamma;
    RegTensor<float> tempDbeta;
    RegTensor<float> vregX;
    RegTensor<float> vregDy;
    __ubuf__ T* curUbX;
    __ubuf__ T* curUbDy;

    for (uint16_t idx = 0; idx < loopCount; idx++) {
        MaskReg preg;
        uint32_t sreg = (uint32_t)eleNumPerC;
        uint32_t sregvl = (uint32_t)vecLen;
        uint32_t ubOffSet = idx * eleNumPerC;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        curUbX = ubX + ubOffSet;
        curUbDy = ubDy + ubOffSet;
        Duplicate(vregDbeta, 0, pregAll);
        Duplicate(vregDgamma, 0, pregAll);
        LoadUnAlignPre(uSrcX, curUbX);
        LoadUnAlignPre(uSrcDy, curUbDy);
        for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {
            preg = UpdateMask<float>(sreg);
            LoadUnAlignOneTensorCallee<T>(curUbX, vregX, uSrcX, preg, sregvl);
            LoadUnAlignOneTensorCallee<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
            MulDstAdd(vregX, vregDy, vregDgamma, preg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbeta, vregDbeta, vregDy, preg);
#else
            Add(tempDbeta, vregDbeta, vregDy, preg);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbeta, tempDbeta, preg);
#endif
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDgamma, vregX, preg);
        }
        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregAll);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + storeBaseOffset + static_cast<uint32_t>(idx),
                                                             vregDbeta, pregMerge);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregAll);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + storeBaseOffset + static_cast<uint32_t>(idx),
                                                             vregDgamma, pregMerge);
    }
}

/*
  dbeta = reduceSum(dy)
  dgamma = reduceSum(dy * x)
*/
template <typename T>
__aicore__ inline void VFComputeDbetaDs(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                        const LocalTensor<float>& dbeta, const LocalTensor<float>& dgamma,
                                        uint32_t eleNumPerC, uint32_t vecLen, uint32_t storeBaseOffset,
                                        uint16_t loopCount)
{
    __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
    __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
    uint16_t repeatTimes = CeilDiv(eleNumPerC, vecLen);

    asc_vf_call<CommonComputeDbetaDsVF<T>>(ubX, ubDy, ubDbeta, ubDgamma, eleNumPerC, vecLen, storeBaseOffset, loopCount,
                                           repeatTimes);
}

template <typename U>
__simd_vf__ inline void CommonUpdateCacheStage2Mode2VF(__ubuf__ U* dst, __ubuf__ U* cache, __ubuf__ U* src,
                                                       uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                                       uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                       uint32_t count)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    RegTensor<U> aReg, bReg;
    MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = UpdateMask<U>(sreg);
        AscendC::Reg::AddrReg arOff10 = AscendC::Reg::CreateAddrReg<U>(i, outerLoopStride);
        LoadAlign(aReg, (__ubuf__ U*)src, arOff10);
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            LoadAlign(bReg, (__ubuf__ U*)dst + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Add<U, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        AscendC::Reg::AddrReg arOff11 = AscendC::Reg::CreateAddrReg<U>(i, outerLoopStride);
        StoreAlign((__ubuf__ U*)cache, aReg, arOff11, pMask);
    }
}

template <typename U>
__aicore__ inline void UpdateCacheStage2Mode2(const LocalTensor<U>& dstTensor, const LocalTensor<U>& srcTensor,
                                              const int64_t cacheId, const int64_t stride, const int64_t count)
{
    uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(U)), static_cast<int64_t>(GetVRegSize()));
    uint16_t innerLoopTimes = cacheId;
    uint32_t outerLoopStride = GetVRegSize() / sizeof(U);
    uint32_t innerLoopStride = stride;
    __ubuf__ U* dst = (__ubuf__ U*)dstTensor.GetPhyAddr();
    __ubuf__ U* cache = (__ubuf__ U*)dstTensor.GetPhyAddr() + cacheId * stride;
    __ubuf__ U* src = (__ubuf__ U*)srcTensor.GetPhyAddr();
    asc_vf_call<CommonUpdateCacheStage2Mode2VF<U>>(dst, cache, src, outerLoopTimes, innerLoopTimes, outerLoopStride,
                                                   innerLoopStride, static_cast<uint32_t>(count));
}

__aicore__ inline int64_t GetCacheId(const int64_t idx) { return ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1; }
} // namespace GroupNormGrad
#endif
