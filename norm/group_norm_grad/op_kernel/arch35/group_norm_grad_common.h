/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_common.h
 * \brief
 */
#ifndef GROUP_NORM_GRAD_COMMON_H
#define GROUP_NORM_GRAD_COMMON_H
#pragma once

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "../../norm_common/reduce_common_regbase.h"
#include "group_norm_grad_base.h"

namespace GroupNormGrad {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::LoadUnAlignPre;
using AscendC::Reg::LocalMemBar;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::MemType;
using AscendC::Reg::RegTensor;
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
__aicore__ inline void VFCastFloat2T(const __ubuf__ T* ubAddrOut, const __ubuf__ float* ubAddrIn, const uint32_t length,
                                     const uint32_t vecLen)
{
    uint16_t loopCnt = CeilDiv(length, vecLen);
    __VEC_SCOPE__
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
                LoadAlign(vregF32, srcAddr + i * sregvl);
                Cast<half, float, castTraitB322B16>(vregB16, vregF32, preg);
                StoreAlign<half, StoreDist::DIST_PACK_B32>(dstAddr + i * sregvl, vregB16, preg);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                RegTensor<bfloat16_t> vregBF16;
                RegTensor<float> vregF32;
                LoadAlign(vregF32, srcAddr + i * sregvl);
                Cast<bfloat16_t, float, castTraitB322B16>(vregBF16, vregF32, preg);
                StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstAddr + i * sregvl, vregBF16, preg);
            }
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
    __VEC_SCOPE__
    {
        uint32_t sregMask = (uint32_t)length;
        MaskReg preg;
        uint32_t sregvl = (uint32_t)vecLen;

        for (uint16_t i = 0; i < loopCnt; ++i) {
            preg = UpdateMask<float>(sregMask);
            if constexpr (IsSameType<T, half>::value) {
                RegTensor<half> vregB16;
                RegTensor<float> vregF32;
                LoadAlign<half, LoadDist::DIST_UNPACK_B16>(vregB16, srcAddr + i * sregvl);
                Cast<float, half, castTraitB162B32>(vregF32, vregB16, preg);
                StoreAlign(dstAddr + i * sregvl, vregF32, preg);
            } else if constexpr (IsSameType<T, bfloat16_t>::value) {
                RegTensor<bfloat16_t> vregBF16;
                RegTensor<float> vregF32;
                LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(vregBF16, srcAddr + i * sregvl);
                Cast<float, bfloat16_t, castTraitB162B32>(vregF32, vregBF16, preg);
                StoreAlign(dstAddr + i * sregvl, vregF32, preg);
            }
        }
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
    __ubuf__ T* curUbX;
    __ubuf__ T* curUbDy;

    __VEC_SCOPE__
    {
        UnalignRegForLoad uSrcX;
        UnalignRegForLoad uSrcDy;
        RegTensor<float> vregDbeta;
        RegTensor<float> vregDgamma;
        RegTensor<float> tempDbeta;
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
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
                LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
                MulDstAdd(vregX, vregDy, vregDgamma, preg);
                Add(tempDbeta, vregDbeta, vregDy, preg);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbeta, tempDbeta, preg);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDgamma, vregX, preg);
            }
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregAll);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + storeBaseOffset + idx, vregDbeta, pregMerge);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregAll);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + storeBaseOffset + idx, vregDgamma,
                                                                 pregMerge);
        }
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
    __VEC_SCOPE__
    {
        uint32_t sreg = static_cast<uint32_t>(count);
        RegTensor<U> aReg, bReg;
        MaskReg pMask;
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            pMask = UpdateMask<U>(sreg);
            LoadAlign(aReg, (__ubuf__ U*)src + i * outerLoopStride);
            for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                LoadAlign(bReg, (__ubuf__ U*)dst + i * outerLoopStride + j * innerLoopStride);
                Add<U, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
            }
            StoreAlign((__ubuf__ U*)cache + i * outerLoopStride, aReg, pMask);
        }
    }
}

__aicore__ inline int64_t GetCacheId(const int64_t idx) { return ScalarGetCountOfValue<1>(idx ^ (idx + 1)) - 1; }

// ============================ lngv3 base 公共提取件 ============================
// （原 split_c_per_g 模板的私有复制件收敛为公共件，逻辑不变，供各模板复用）

// 不超过value的最近二次幂（0/1/2/4...；value<=1时为0）
__aicore__ inline int64_t FindNearestPower2(const int64_t value)
{
    constexpr int64_t CONST_ONE = 1;
    constexpr int64_t CONST_TWO = 2;
    constexpr int64_t CONST_FOUR = 4;
    constexpr int64_t CONST_SIXTY_THREE = 63;
    if (value <= CONST_ONE) {
        return 0;
    } else if (value <= CONST_TWO) {
        return CONST_ONE;
    } else if (value <= CONST_FOUR) {
        return CONST_TWO;
    } else {
        const int64_t num = value - CONST_ONE;
        const int64_t pow = CONST_SIXTY_THREE - ScalarCountLeadingZero(num);
        return (CONST_ONE << pow);
    }
}

// 每行rSize(<=2*VL)连续元素求和得dst[aSize]，行距stride（提取自LayerNormGradV3Base）
__aicore__ inline void LastReduceSumSmallR(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                           const int64_t aSize, const int64_t rSize, const int64_t stride)
{
    constexpr int64_t CONST_TWO = 2;
    if (aSize <= 0 || rSize <= 0 || rSize > CONST_TWO * VecLen_) {
        return;
    }
    uint16_t loopTimes = static_cast<uint16_t>(aSize);
    if (rSize <= VecLen_) {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t count = static_cast<uint32_t>(rSize);
            RegTensor<float> aReg, bReg;
            MaskReg pMask = UpdateMask<float>(count);
            UnalignRegForStore UReg;
            for (uint16_t i = 0; i < loopTimes; ++i) {
                LoadAlign(aReg, (__ubuf__ float*)src + i * stride);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pMask);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
        }
    } else {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* src0 = (__ubuf__ float*)srcTensor.GetPhyAddr();
            __ubuf__ float* src1 = (__ubuf__ float*)srcTensor.GetPhyAddr() + VecLen_;
            uint32_t count = static_cast<uint32_t>(rSize - VecLen_);
            RegTensor<float> aReg, bReg, cReg;
            UnalignRegForStore UReg;
            MaskReg pMask = UpdateMask<float>(count);
            MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t i = 0; i < loopTimes; ++i) {
                LoadAlign(aReg, (__ubuf__ float*)src0 + i * stride);
                LoadAlign(bReg, (__ubuf__ float*)src1 + i * stride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
        }
    }
}

// dst[aSize] = 每行rSize连续元素求和，行距stride（提取自LayerNormGradV3Base）
__aicore__ inline void LastReduceSum(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                     const LocalTensor<float>& reduceSumTempTensor, const int64_t aSize,
                                     const int64_t rSize, const int64_t stride)
{
    constexpr int64_t CONST_TWO = 2;
    if (aSize <= 0 || rSize <= 0) {
        return;
    }
    if (rSize <= CONST_TWO * VecLen_) {
        LastReduceSumSmallR(dstTensor, srcTensor, aSize, rSize, stride);
        return;
    }
    int64_t ceilVLCount = CeilDiv(rSize, static_cast<int64_t>(VecLen_));
    int64_t floorVLCount = rSize / VecLen_;
    int64_t foldPoint = FindNearestPower2(ceilVLCount);

    uint16_t outerLoopTimes = static_cast<uint16_t>(aSize);
    uint16_t tailFoldLoopTimes = static_cast<uint16_t>(ceilVLCount - floorVLCount);
    uint32_t tailFoldElemCount = static_cast<uint32_t>(rSize - floorVLCount * VecLen_);
    uint16_t mainFoldLoopTimes = static_cast<uint16_t>(floorVLCount - foldPoint);
    uint16_t unFoldLoopTimes = static_cast<uint16_t>(foldPoint + foldPoint - ceilVLCount);
    uint32_t outerLoopStride = static_cast<uint32_t>(stride);
    uint32_t innerLoopStride = VecLen_;
    uint32_t outerLoopDstStride = Aligned(static_cast<int64_t>(foldPoint),
                                          static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));

    int64_t foldSrcBOffset = foldPoint * VecLen_;
    int64_t tailSrcAOffset = mainFoldLoopTimes * VecLen_;
    int64_t tailSrcBOffset = floorVLCount * VecLen_;
    int64_t unFoldSrcOffset = (mainFoldLoopTimes + tailFoldLoopTimes) * VecLen_;

    __VEC_SCOPE__
    {
        __ubuf__ float* dst = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr();
        __ubuf__ float* foldSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr();
        __ubuf__ float* foldSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + foldSrcBOffset;
        __ubuf__ float* tailSrcA = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcAOffset;
        __ubuf__ float* tailSrcB = (__ubuf__ float*)srcTensor.GetPhyAddr() + tailSrcBOffset;
        __ubuf__ float* unFoldSrc = (__ubuf__ float*)srcTensor.GetPhyAddr() + unFoldSrcOffset;
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        UnalignRegForStore UReg;

        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            dst = (__ubuf__ float*)reduceSumTempTensor.GetPhyAddr() + i * outerLoopDstStride;
            for (uint16_t j = 0; j < mainFoldLoopTimes; ++j) {
                RegTensor<float> aReg, bReg, cReg, dReg;
                LoadAlign(aReg, (__ubuf__ float*)foldSrcA + i * outerLoopStride + j * innerLoopStride);
                LoadAlign(bReg, (__ubuf__ float*)foldSrcB + i * outerLoopStride + j * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, dReg, UReg, 1);
            }
            for (uint16_t j = 0; j < tailFoldLoopTimes; ++j) {
                uint32_t count = tailFoldElemCount;
                RegTensor<float> aReg, bReg, cReg;
                MaskReg pMask = UpdateMask<float>(count);
                LoadAlign(aReg, (__ubuf__ float*)tailSrcA + i * outerLoopStride + j * innerLoopStride);
                LoadAlign(bReg, (__ubuf__ float*)tailSrcB + i * outerLoopStride + j * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            for (uint16_t j = 0; j < unFoldLoopTimes; ++j) {
                RegTensor<float> aReg, bReg;
                LoadAlign(aReg, (__ubuf__ float*)unFoldSrc + i * outerLoopStride + j * innerLoopStride);
                Reduce<AscendC::Reg::ReduceType::SUM>(bReg, aReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dst, bReg, UReg, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dst, UReg, 0);
        }
    }
    LastReduceSumSmallR(dstTensor, reduceSumTempTensor, aSize, foldPoint, outerLoopDstStride);
}

// RA reduce前n轴 dst[aSize]（提取自LayerNormGradV3Base）
__aicore__ inline void NlastReduceSum(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                      const LocalTensor<float>& reduceSumTempTensor, const int64_t rSize,
                                      const int64_t aSize, const int64_t stride)
{
    uint32_t srcShape[2] = {static_cast<uint32_t>(rSize), static_cast<uint32_t>(stride)};
    bool srcInnerPad = false;
    AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(dstTensor, srcTensor, srcShape, srcInnerPad);
}

// cache[cacheID] = src + sum_{j<cacheID} cache[j]（提取自LayerNormGradV3Base）
__aicore__ inline void UpdateCache(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                   const int64_t cacheID, const int64_t stride, const int64_t count)
{
    uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(float)), static_cast<int64_t>(GetVRegSize()));
    uint16_t innerLoopTimes = static_cast<uint16_t>(cacheID);
    uint32_t outerLoopStride = VecLen_;
    uint32_t innerLoopStride = static_cast<uint32_t>(stride);
    if (innerLoopTimes == 1) {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t sreg = static_cast<uint32_t>(count);
            RegTensor<float> aReg, bReg;
            MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = UpdateMask<float>(sreg);
                LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
                LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + 0 * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                StoreAlign((__ubuf__ float*)cah + i * outerLoopStride, aReg, pMask);
            }
        }
    } else if (innerLoopTimes == 2) {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t sreg = static_cast<uint32_t>(count);
            RegTensor<float> aReg, bReg;
            MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = UpdateMask<float>(sreg);
                LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
                LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + 0 * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + 1 * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                StoreAlign((__ubuf__ float*)cah + i * outerLoopStride, aReg, pMask);
            }
        }
    } else {
        __VEC_SCOPE__
        {
            __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
            __ubuf__ float* cah = (__ubuf__ float*)dstTensor.GetPhyAddr() + cacheID * stride;
            __ubuf__ float* src = (__ubuf__ float*)srcTensor.GetPhyAddr();
            uint32_t sreg = static_cast<uint32_t>(count);
            RegTensor<float> aReg, bReg;
            MaskReg pMask;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = UpdateMask<float>(sreg);
                LoadAlign(aReg, (__ubuf__ float*)src + i * outerLoopStride);
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    LoadAlign(bReg, (__ubuf__ float*)dst + i * outerLoopStride + j * innerLoopStride);
                    Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
                }
                StoreAlign((__ubuf__ float*)cah + i * outerLoopStride, aReg, pMask);
            }
        }
    }
}

// dst[j][i] = src0[j][i] + src1[j][i]，j为mSize行，行距stride（提取自LayerNormGradV3Base）
__aicore__ inline void VectorAdd(const LocalTensor<float>& dstTensor, const LocalTensor<float>& src0Tensor,
                                 const LocalTensor<float>& src1Tensor, const int64_t mSize, const int64_t nSize,
                                 const int64_t stride)
{
    if (mSize <= 0 || nSize <= 0) {
        return;
    }
    uint16_t outerLoopTimes = CeilDiv(static_cast<int64_t>(nSize * sizeof(float)), static_cast<int64_t>(GetVRegSize()));
    uint16_t innerLoopTimes = static_cast<uint16_t>(mSize);
    uint32_t outerLoopStride = VecLen_;
    uint32_t innerLoopStride = static_cast<uint32_t>(stride);
    __VEC_SCOPE__
    {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ float* src0 = (__ubuf__ float*)src0Tensor.GetPhyAddr();
        __ubuf__ float* src1 = (__ubuf__ float*)src1Tensor.GetPhyAddr();
        uint32_t count = static_cast<uint32_t>(nSize);
        RegTensor<float> aReg, bReg, cReg;
        MaskReg pMask;
        for (uint16_t i = 0; i < outerLoopTimes; ++i) {
            pMask = UpdateMask<float>(count);
            for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                LoadAlign(aReg, (__ubuf__ float*)src0 + i * outerLoopStride + j * innerLoopStride);
                LoadAlign(bReg, (__ubuf__ float*)src1 + i * outerLoopStride + j * innerLoopStride);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, aReg, bReg, pMask);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(aReg, cReg, pMask);
                StoreAlign((__ubuf__ float*)dst + i * outerLoopStride + j * innerLoopStride, aReg, pMask);
            }
        }
    }
}

// b16 unpack cast到fp32（提取自LayerNormGradV3Base单行版本；fp32时为空操作）
template <typename U>
__aicore__ inline void CastToFp32From(const LocalTensor<float>& dstTensor, const LocalTensor<U>& srcTensor,
                                      const int64_t count)
{
    if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
        __ubuf__ float* dst = (__ubuf__ float*)dstTensor.GetPhyAddr();
        __ubuf__ U* src = (__ubuf__ U*)srcTensor.GetPhyAddr();
        uint16_t innerLoopTimes = CeilDiv(static_cast<int64_t>(count * sizeof(float)),
                                          static_cast<int64_t>(GetVRegSize()));
        __VEC_SCOPE__
        {
            RegTensor<float> fp32Reg;
            RegTensor<U> b16Reg;
            MaskReg pMask;
            uint32_t sreg = static_cast<uint32_t>(count);
            for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                pMask = UpdateMask<float>(sreg);
                LoadAlign<U, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(b16Reg, (__ubuf__ U*)src + j * VecLen_);
                Cast<float, U, castTraitB162B32>(fp32Reg, b16Reg, pMask);
                StoreAlign((__ubuf__ float*)dst + j * VecLen_, fp32Reg, pMask);
            }
        }
    }
}

// UB内过渡拷贝（提取自LayerNormGradV3Base）：sum partial经outQue搬出前的过渡
__aicore__ inline void CopyUB2UB(const LocalTensor<float>& dstTensor, const LocalTensor<float>& srcTensor,
                                 const int64_t count)
{
    DataCopy(dstTensor, srcTensor,
             Aligned(static_cast<int64_t>(count), static_cast<int64_t>(BLOCK_BYTES / sizeof(float))));
}

// ============================ 统一搬运（softmax_v2_base样式） ============================
// 内部只配置搬运参数与适配dtype，供各模板复用

// 1D连续搬入：rowSize个元素
template <typename V>
__aicore__ inline void CopyIn(const LocalTensor<V>& dstTensor, const GlobalTensor<V>& srcTensor, const int64_t rowSize)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(V);
    DataCopyPadExtParams<V> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

// 2D按行搬入：rowSize行 x colSize列（GM行距srcStride、UB行距dstStride，单位元素）
template <typename V>
__aicore__ inline void CopyIn(const LocalTensor<V>& dstTensor, const GlobalTensor<V>& srcTensor, const int64_t rowSize,
                              const int64_t colSize, const int64_t dstStride, const int64_t srcStride)
{
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(V);
    params.srcStride = srcStride * sizeof(V) - params.blockLen;
    params.dstStride = (dstStride * sizeof(V) -
                        Aligned(static_cast<int64_t>(params.blockLen), static_cast<int64_t>(BLOCK_BYTES))) /
                       BLOCK_BYTES;
    DataCopyPadExtParams<V> padParams;
    padParams.isPad = false;
    DataCopyPad(dstTensor, srcTensor, params, padParams);
}

// 1D连续搬出：rowSize个元素
template <typename V>
__aicore__ inline void CopyOut(const GlobalTensor<V>& dstTensor, const LocalTensor<V>& srcTensor, const int64_t rowSize)
{
    DataCopyExtParams params;
    params.blockCount = 1;
    params.blockLen = rowSize * sizeof(V);
    DataCopyPad(dstTensor, srcTensor, params);
}

// 2D按行搬出：rowSize行 x colSize列（GM行距dstStride、UB行距srcStride，单位元素）
template <typename V>
__aicore__ inline void CopyOut(const GlobalTensor<V>& dstTensor, const LocalTensor<V>& srcTensor, const int64_t rowSize,
                               const int64_t colSize, const int64_t dstStride, const int64_t srcStride)
{
    DataCopyExtParams params;
    params.blockCount = rowSize;
    params.blockLen = colSize * sizeof(V);
    params.dstStride = dstStride * sizeof(V) - params.blockLen;
    params.srcStride = (srcStride * sizeof(V) -
                        Aligned(static_cast<int64_t>(params.blockLen), static_cast<int64_t>(BLOCK_BYTES))) /
                       BLOCK_BYTES;
    DataCopyPad(dstTensor, srcTensor, params);
}

// ============================ split_cperg 家族公共静态函数 ============================
// （small_hw/big_hw两模板完全独立实现，仅相同静态函数在此公共件复用；先隔开重复实现，
// 后续再考虑收敛优化）
// Reg级全载：stage1单块/分块行内reduce（HW<=VL场景，VFComputeDbetaDs增加行pitch参数的
// 变体，按“本次载入行”参数化：small_hw=整行HW，big_hw=HW分块）
template <typename T>
__aicore__ inline void VFComputeDbetaDsRegFullLoad(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                                   const LocalTensor<float>& dbeta, const LocalTensor<float>& dgamma,
                                                   uint32_t eleNumPerC, uint32_t rowStride, uint32_t vecLen,
                                                   uint16_t loopCount)
{
    __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
    __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
    uint16_t repeatTimes = CeilDiv(eleNumPerC, vecLen);

    __VEC_SCOPE__
    {
        UnalignRegForLoad uSrcX;
        UnalignRegForLoad uSrcDy;
        RegTensor<float> vregDbeta;
        RegTensor<float> vregDgamma;
        RegTensor<float> tempDbeta;
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        for (uint16_t idx = 0; idx < loopCount; idx++) {
            MaskReg preg;
            uint32_t sreg = (uint32_t)eleNumPerC;
            uint32_t sregvl = (uint32_t)vecLen;
            uint32_t ubOffSet = idx * rowStride;
            MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
            __ubuf__ T* curUbX = ubX + ubOffSet;
            __ubuf__ T* curUbDy = ubDy + ubOffSet;
            Duplicate(vregDbeta, 0, pregAll);
            Duplicate(vregDgamma, 0, pregAll);
            LoadUnAlignPre(uSrcX, curUbX);
            LoadUnAlignPre(uSrcDy, curUbDy);
            for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {
                preg = UpdateMask<float>(sreg);
                LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
                MulDstAdd(vregX, vregDy, vregDgamma, preg);
                Add(tempDbeta, vregDbeta, vregDy, preg);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbeta, tempDbeta, preg);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDgamma, vregX, preg);
            }
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregAll);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + idx, vregDbeta, pregMerge);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregAll);
            StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + idx, vregDgamma, pregMerge);
        }
    }
}

// UB级全载：stage1单块/分块行内乘x+二分折叠AR reduce一体（HW>VL场景，先乘法物化再折叠
// reduce，与c_full_load一致；binaryQuotient/binaryK/binaryLastNum为“本次载入行”的折叠参数）
template <typename T>
__aicore__ inline void VFComputeDbetaDsUBFullLoad(const LocalTensor<T>& x, const LocalTensor<T>& dy,
                                                  const LocalTensor<float>& dbeta, const LocalTensor<float>& dgamma,
                                                  const LocalTensor<float>& binaryTmp, const uint32_t outputOffset,
                                                  const uint32_t curCNum, const uint32_t hw, const uint32_t rowStride,
                                                  const uint32_t binaryQuotient, const uint32_t binaryK,
                                                  const uint32_t binaryLastNum)
{
    __ubuf__ T* ubX = (__ubuf__ T*)x.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dy.GetPhyAddr();
    __ubuf__ float* ubDbeta = (__ubuf__ float*)dbeta.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgamma.GetPhyAddr();
    uint32_t binaryQuotientOffset = binaryQuotient;
    uint32_t binaryAddRemainder = hw - binaryQuotient;
    uint16_t remainderLoop = CeilDiv(binaryAddRemainder, VecLen_);
    uint16_t remainderGeneral = remainderLoop == 0 ? 0 : remainderLoop - 1;
    uint16_t quotientLoop = CeilDiv(binaryQuotient, VecLen_);
    uint16_t binaryAddKLoop = binaryK;
    uint16_t binaryAddLoop = ((binaryQuotient / VecLen_) / VecLen_);
    uint32_t binaryAddLastNumLocal = binaryLastNum;
    uint32_t HxWSpaceOffset = hw / 4;
    HxWSpaceOffset = CeilAlign(HxWSpaceOffset, static_cast<uint32_t>(BLOCK_BYTES / sizeof(float)));
    LocalTensor<float> binaryDbetaTensor = binaryTmp;
    LocalTensor<float> binaryDgammaTensor = binaryTmp[HxWSpaceOffset];
    __ubuf__ T* ubXR = (__ubuf__ T*)ubX + binaryQuotientOffset;
    __ubuf__ T* ubDyR = (__ubuf__ T*)ubDy + binaryQuotientOffset;
    __ubuf__ float* ubBinaryDbeta = (__ubuf__ float*)binaryDbetaTensor.GetPhyAddr();
    __ubuf__ float* ubBinaryDgamma = (__ubuf__ float*)binaryDgammaTensor.GetPhyAddr();
    uint32_t sregvl = VecLen_;
    __ubuf__ T* curUbX;
    __ubuf__ T* curUbXR;
    __ubuf__ T* curUbDy;
    __ubuf__ T* curUbDyR;

    __VEC_SCOPE__
    {
        UnalignRegForLoad uSrcX;
        UnalignRegForLoad uSrcXR;
        UnalignRegForLoad uSrcDy;
        UnalignRegForLoad uSrcDyR;
        RegTensor<float> vregDbeta;
        RegTensor<float> vregDgamma;
        RegTensor<float> vregX;
        RegTensor<float> vregXQ;
        RegTensor<float> vregXR;
        RegTensor<float> vregDy;
        RegTensor<float> vregDyQ;
        RegTensor<float> vregDyR;
        RegTensor<float> tempX;
        RegTensor<float> tempDy;
        for (uint16_t cgIdx = 0; cgIdx < static_cast<uint16_t>(curCNum); cgIdx++) {
            uint32_t sreg0 = binaryAddRemainder;
            uint32_t ubOffSet = cgIdx * rowStride;
            MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
            MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
            curUbX = ubX + ubOffSet;
            curUbXR = ubXR + ubOffSet;
            curUbDy = ubDy + ubOffSet;
            curUbDyR = ubDyR + ubOffSet;
            Duplicate(vregDbeta, 0, pregMain);
            Duplicate(vregDgamma, 0, pregMain);
            LoadUnAlignPre(uSrcX, curUbX);
            LoadUnAlignPre(uSrcXR, curUbXR);
            LoadUnAlignPre(uSrcDy, curUbDy);
            LoadUnAlignPre(uSrcDyR, curUbDyR);
            for (uint16_t i = 0; i < remainderGeneral; i++) {
                MaskReg pregLoop = UpdateMask<float>(sreg0);
                LoadUnAlignOneTensor<T>(curUbX, vregXQ, uSrcX, pregMain, sregvl);
                LoadUnAlignOneTensor<T>(curUbXR, vregXR, uSrcXR, pregLoop, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDyQ, uSrcDy, pregMain, sregvl);
                LoadUnAlignOneTensor<T>(curUbDyR, vregDyR, uSrcDyR, pregLoop, sregvl);
                Mul(vregXQ, vregXQ, vregDyQ, pregMain);
                MulAddDst(vregXQ, vregXR, vregDyR, pregLoop);
                Add(tempDy, vregDyQ, vregDyR, pregLoop);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregXQ, vregXQ, pregLoop);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXQ, pregLoop);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + i, vregDgamma,
                                                                                   pregMerge);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, tempDy, pregLoop);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + i, vregDbeta,
                                                                                   pregMerge);
            }
            {
                MaskReg pregLoop = UpdateMask<float>(sreg0);
                LoadUnAlignPre(uSrcX, curUbX);
                LoadUnAlignPre(uSrcXR, curUbXR);
                LoadUnAlignPre(uSrcDy, curUbDy);
                LoadUnAlignPre(uSrcDyR, curUbDyR);
                LoadUnAlignOneTensor<T>(curUbX, vregXQ, uSrcX, pregMain, sregvl);
                LoadUnAlignOneTensor<T>(curUbXR, vregXR, uSrcXR, pregLoop, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDyQ, uSrcDy, pregMain, sregvl);
                LoadUnAlignOneTensor<T>(curUbDyR, vregDyR, uSrcDyR, pregLoop, sregvl);
                Mul(vregXQ, vregXQ, vregDyQ, pregMain);
                MulDstAdd(vregXR, vregDyR, vregXQ, pregLoop);
                Add(tempDy, vregDyQ, vregDyR, pregLoop);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregXQ, vregXR, pregLoop);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDyQ, tempDy, pregLoop);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXQ, pregMain);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + remainderGeneral,
                                                                                   vregDgamma, pregMerge);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDyQ, pregMain);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + remainderGeneral,
                                                                                   vregDbeta, pregMerge);
            }
            LoadUnAlignPre(uSrcX, curUbX);
            LoadUnAlignPre(uSrcDy, curUbDy);
            for (uint16_t i = 0; i < static_cast<uint16_t>(quotientLoop - remainderLoop); i++) {
                LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, pregMain, sregvl);
                LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, pregMain, sregvl);
                Mul(vregX, vregX, vregDy, pregMain);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregX, pregMain);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + remainderLoop + i,
                                                                                   vregDgamma, pregMerge);
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDy, pregMain);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + remainderLoop + i,
                                                                                   vregDbeta, pregMerge);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            pregMain = CreateMask<float, MaskPattern::ALL>();
            uint16_t curBinaryAddLoop = binaryAddLoop;
            for (uint16_t i = 0; i < binaryAddKLoop; i++) {
                curBinaryAddLoop = curBinaryAddLoop / 2;
                for (uint16_t j = 0; j < curBinaryAddLoop; j++) {
                    LoadAlign(vregXQ, ((__ubuf__ float*)ubBinaryDgamma + j * sregvl));
                    LoadAlign(vregXR, ((__ubuf__ float*)ubBinaryDgamma + (j + curBinaryAddLoop) * sregvl));
                    Add(vregXQ, vregXQ, vregXR, pregMain);
                    StoreAlign(ubBinaryDgamma + j * sregvl, vregXQ, pregMain);
                    LoadAlign(vregDyQ, ((__ubuf__ float*)ubBinaryDbeta + j * sregvl));
                    LoadAlign(vregDyR, ((__ubuf__ float*)ubBinaryDbeta + (j + curBinaryAddLoop) * sregvl));
                    Add(vregDyQ, vregDyQ, vregDyR, pregMain);
                    StoreAlign(ubBinaryDbeta + j * sregvl, vregDyQ, pregMain);
                }
                LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
            }
            {
                uint32_t sreg2 = binaryAddLastNumLocal;
                MaskReg pregLoop = UpdateMask<float>(sreg2);
                LoadAlign(vregDgamma, ((__ubuf__ float*)ubBinaryDgamma));
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregLoop);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + outputOffset + cgIdx,
                                                                                   vregDgamma, pregMerge);
                LoadAlign(vregDbeta, ((__ubuf__ float*)ubBinaryDbeta));
                Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregLoop);
                StoreAlign<float, AscendC::Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + outputOffset + cgIdx,
                                                                                   vregDbeta, pregMerge);
            }
        }
    }
}

// v2样式：按行计算dx（行首32B对齐，LoadOneTensorForDtypeT+broadcast gamma；rows行x hw列，
// 行距pitch按“本次载入行”参数化：small_hw=整行HW，big_hw=HW分块）
template <typename T>
__aicore__ inline void ComputeDxRows(const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor,
                                     const LocalTensor<T>& xTensor, const LocalTensor<float>& gammaF32, uint32_t rows,
                                     uint32_t hw, uint32_t pitch, float rstdScalar, float c2, float c3)
{
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((hw + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> gammaReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
            __ubuf__ T* rowDy = ubDy + r * pitch;
            __ubuf__ T* rowX = ubX + r * pitch;
            __ubuf__ T* rowDx = ubDx + r * pitch;
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma + r);
            Muls(gammaReg, gammaReg, rstdScalar, pregAll);
            uint32_t sreg = hw;
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadOneTensorForDtypeT<T>(rowDy, vregDy, preg, i * VecLen_);
                LoadOneTensorForDtypeT<T>(rowX, vregX, preg, i * VecLen_);
                Muls(vregX, vregX, c2, preg);
                MulAddDst(vregX, vregDy, gammaReg, preg); // vregX = vregDy*gammaReg + vregX
                Adds(vregX, vregX, c3, preg);
                StoreOneTensorForDtypeT<T>(rowDx, vregX, preg, i * VecLen_);
            }
        }
    }
}

// c2/c3行计算（stage2第二阶段单核最终reduce后）：对[ngCount]行向量计算，
// 显式使用vector的Neg + MulAddDst构成FMA结构，括号与标量版（原LoadNgScalars）逐序一致
// （用户已做诱导fma的括号，不得改写结合方式）：
//   c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
//   c3 = (0 - c2) * mean + (0 - sum2*rstd*s)
__aicore__ inline void ComputeC2C3Rows(const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res,
                                       const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
                                       const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
                                       const int64_t ngCount, const float s)
{
    __ubuf__ float* ubSum1 = (__ubuf__ float*)sum1Res.GetPhyAddr();
    __ubuf__ float* ubSum2 = (__ubuf__ float*)sum2Res.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Res.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Res.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((ngCount + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vSum1;
        RegTensor<float> vSum2;
        RegTensor<float> vMean;
        RegTensor<float> vRstd;
        RegTensor<float> vC2;
        RegTensor<float> vT;
        RegTensor<float> vU;
        uint32_t sreg = static_cast<uint32_t>(ngCount);
        for (uint16_t i = 0; i < chunkCnt; i++) {
            MaskReg preg = UpdateMask<float>(sreg);
            LoadAlign(vSum1, ubSum1 + i * VecLen_);
            LoadAlign(vSum2, ubSum2 + i * VecLen_);
            LoadAlign(vMean, ubMean + i * VecLen_);
            LoadAlign(vRstd, ubRstd + i * VecLen_);
            // c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
            Neg(vC2, vSum1, preg);              // vC2 = 0 - sum1（vector neg）
            MulAddDst(vC2, vSum2, vMean, preg); // vC2 = sum2*mean + vC2（FMA）
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Muls(vC2, vC2, s, preg);
            StoreAlign(ubC2 + i * VecLen_, vC2, preg);
            // c3 = (0 - c2)*mean + (0 - sum2*rstd*s)
            Neg(vT, vC2, preg);             // vT = 0 - c2
            Mul(vU, vSum2, vRstd, preg);    // vU = sum2*rstd
            Muls(vU, vU, s, preg);          // vU = sum2*rstd*s
            Neg(vU, vU, preg);              // vU = 0 - (sum2*rstd*s)
            MulAddDst(vU, vT, vMean, preg); // vU = vT*mean + vU（FMA）
            StoreAlign(ubC3 + i * VecLen_, vU, preg);
        }
    }
}

// v2样式BRC版：按行计算dx（c2/c3/rstd均从UB行按ngIdx取单元素BRC广播到寄存器后直接向量
// 参与计算，替代标量Muls/Adds的scalar搬入方式——标量取数易阻塞流水，一律vector方式；行首32B
// 对齐，LoadOneTensorForDtypeT+broadcast gamma；rows行x hw列，行距pitch按“本次载入行”参数化）
template <typename T>
__aicore__ inline void ComputeDxRowsBrc(const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor,
                                        const LocalTensor<T>& xTensor, const LocalTensor<float>& gammaF32,
                                        const LocalTensor<float>& c2Row, const LocalTensor<float>& c3Row,
                                        const LocalTensor<float>& rstdRow, const int64_t ngIdx, uint32_t rows,
                                        uint32_t hw, uint32_t pitch)
{
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdRow.GetPhyAddr();
    uint16_t chunkCnt = static_cast<uint16_t>((hw + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> gammaReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> rstdReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        // c2/c3/rstd按ngIdx从UB行取单元素BRC广播到寄存器（shape相同；一个tile内所有行共用，
        // 行循环外一次载入）
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2 + ngIdx);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3 + ngIdx);
        LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd + ngIdx);
        for (uint16_t r = 0; r < static_cast<uint16_t>(rows); r++) {
            __ubuf__ T* rowDy = ubDy + r * pitch;
            __ubuf__ T* rowX = ubX + r * pitch;
            __ubuf__ T* rowDx = ubDx + r * pitch;
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma + r);
            Mul(gammaReg, gammaReg, rstdReg, pregAll);
            uint32_t sreg = hw;
            for (uint16_t i = 0; i < chunkCnt; i++) {
                MaskReg preg = UpdateMask<float>(sreg);
                LoadOneTensorForDtypeT<T>(rowDy, vregDy, preg, i * VecLen_);
                LoadOneTensorForDtypeT<T>(rowX, vregX, preg, i * VecLen_);
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, gammaReg, preg); // vregX = vregDy*gammaReg + vregX
                Add(vregX, vregX, c3Reg, preg);
                StoreOneTensorForDtypeT<T>(rowDx, vregX, preg, i * VecLen_);
            }
        }
    }
}

} // namespace GroupNormGrad
#endif
