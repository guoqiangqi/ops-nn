/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_vf.h
 * \brief SIMD VF bodies (__simd_vf__) for group_norm_grad
 *        (base / common / g_full_load / recompute / small_ng_c_full_load).
 *
 * The __aicore__ entry wrappers in the host files launch these VF bodies via asc_vf_call.
 *
 * Cast traits, the dtype load/store helpers and TwoRowAdd / TwoRowAddWithTail are shared
 * __simd_callee__ definitions (their call sites all live inside __simd_vf__ bodies).
 * CANN Reg APIs (LoadAlign/StoreAlign/Add/Mul/Axpy/MulDstAdd/
 * MulAddDst/Move/Duplicate/Cast/Or/Pack/UnPack/LoadUnAlign/StoreUnAlign/LoadUnAlignPre/
 * StoreUnAlignPost/UpdateMask/CreateMask/LocalMemBar/Reduce/plt_b32 ...) are intrinsic
 * __simd_callee__ overloads resolved via ADL and are kept as-is.
 */

#ifndef GROUP_NORM_GRAD_VF_H
#define GROUP_NORM_GRAD_VF_H

#include "kernel_operator.h"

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

// Moved verbatim from group_norm_grad_common.h (all users are now VF bodies in this file).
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

// ======================= dtype helpers moved from group_norm_grad_common.h =======================
// Only called inside __simd_vf__ VF bodies (all original call sites moved into VF bodies).

template <typename T>
__simd_callee__ inline void LoadTwoTensorForDtypeT(__ubuf__ T* src1, __ubuf__ T* src2, RegTensor<float>& dst1,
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
__simd_callee__ inline void LoadOneTensorForDtypeT(__ubuf__ T* input, RegTensor<float>& dst, MaskReg& preg,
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
__simd_callee__ inline void LoadUnAlignOneTensor(__ubuf__ T*& input, RegTensor<float>& dst, UnalignRegForLoad& uSrc,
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
__simd_callee__ inline void StoreOneTensorForDtypeT(__ubuf__ T* output, RegTensor<float>& src, MaskReg& preg,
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
__simd_callee__ inline void StoreUnAlignOneTensor(__ubuf__ T*& output, RegTensor<float>& src,
                                                  UnalignRegForStore& uValue, MaskReg& preg, uint32_t postUpdateStride)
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

// ======================= row helpers moved from GroupNormGradBase =======================
// Only called inside __simd_vf__ VF bodies (all original call sites moved into VF bodies).

__simd_callee__ inline void TwoRowAddWithTail(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg,
                                              uint32_t offset1, uint32_t offset2, uint32_t offset3, uint32_t offset4,
                                              RegTensor<float>& rem, RegTensor<float>& nextRow,
                                              RegTensor<float>& remNextRow)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(rem, ((__ubuf__ float*)(input) + (offset2)));
    Add(dst, dst, rem, preg);
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset3)));
    LoadAlign(remNextRow, ((__ubuf__ float*)(input) + (offset4)));
    Add(nextRow, nextRow, remNextRow, preg);
    Add(dst, dst, nextRow, preg);
}

__simd_callee__ inline void TwoRowAdd(RegTensor<float>& dst, __ubuf__ float* input, MaskReg& preg, uint32_t offset1,
                                      uint32_t offset2, RegTensor<float>& nextRow)
{
    LoadAlign(dst, ((__ubuf__ float*)(input) + (offset1)));
    LoadAlign(nextRow, ((__ubuf__ float*)(input) + (offset2)));
    Add(dst, dst, nextRow, preg);
}

// ======================= group_norm_grad_base.h =======================

__simd_vf__ inline void GroupNormGradCustomReduceSumVF(__ubuf__ float* dst, __ubuf__ float* src, uint32_t idx,
                                                       uint32_t vecLen)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> x3;
    RegTensor<float> x4;
    RegTensor<float> sum1;
    RegTensor<float> sum2;
    RegTensor<float> sum12;
    RegTensor<float> vlSum;

    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    LoadAlign(x1, src + 0 * vecLen);
    LoadAlign(x2, src + 1 * vecLen);
    LoadAlign(x3, src + 2 * vecLen);
    LoadAlign(x4, src + 3 * vecLen);
    Add(sum1, x1, x3, pregAll);
    Add(sum2, x2, x4, pregAll);
    Add(sum12, sum1, sum2, pregAll);
    Reduce<AscendC::Reg::ReduceType::SUM>(vlSum, sum12, pregAll);
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(dst + idx, vlSum, pregMerge);
}

template <typename OUT>
__simd_vf__ inline void GroupNormGradStoreDgammaVF(__ubuf__ float* ubDbeta, __ubuf__ float* ubDs,
                                                   __ubuf__ OUT* ubDgamma, float negMeanScalar, float rstdScalar,
                                                   uint16_t repeatTimes, uint32_t calCount, uint32_t vecLen)
{
    RegTensor<float> vregDbeta;
    RegTensor<float> vregDs;
    MaskReg preg;
    uint32_t sreg = (uint32_t)calCount;
    uint32_t sregvl = (uint32_t)vecLen;
    for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {
        preg = UpdateMask<float>(sreg);
        LoadAlign(vregDs, ubDs + static_cast<uint32_t>(i * sregvl));
        LoadAlign(vregDbeta, ubDbeta + static_cast<uint32_t>(i * sregvl));
        Axpy(vregDs, vregDbeta, negMeanScalar, preg);
        Muls(vregDs, vregDs, rstdScalar, preg);
        StoreOneTensorForDtypeT<OUT>(ubDgamma, vregDs, preg, static_cast<uint32_t>(i * sregvl));
    }
}

__simd_vf__ inline void GroupNormGradComputeBinaryFoldSum1Sum2VF(
    __ubuf__ float* ubDbeta, __ubuf__ float* ubDgamma, __ubuf__ float* ubGamma, __ubuf__ float* ubBinaryDbeta,
    __ubuf__ float* ubBinaryDgamma, __ubuf__ float* outDbeta, __ubuf__ float* outDgamma, uint32_t binaryQuotientOffset,
    uint32_t binaryCGRemainder, uint16_t remainderLoop, uint16_t remainderGeneral, uint16_t quotientLoop,
    uint16_t binaryCGKLoop, uint16_t binaryCGLoop, uint32_t binaryCGLastNum, uint32_t sregvl)
{
    RegTensor<float> vregSumDgamma;
    RegTensor<float> vregSumDbeta;
    RegTensor<float> vregDbeta;
    RegTensor<float> vregDbetaQ;
    RegTensor<float> vregDbetaR;
    RegTensor<float> vregDgamma;
    RegTensor<float> vregDgammaQ;
    RegTensor<float> vregDgammaR;
    RegTensor<float> vregGamma;
    RegTensor<float> vregGammaQ;
    RegTensor<float> vregGammaR;
    RegTensor<float> tempDgamma;
    RegTensor<float> tempDbeta;
    uint32_t sreg0 = binaryCGRemainder;
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    // step1: reduce quotient remaider overlap part, reduce to 1
    for (uint16_t i = 0; i < remainderGeneral; i++) {
        MaskReg pregLoop = UpdateMask<float>(sreg0);
        LoadTwoTensorForDtypeT<float>(ubDbeta, ubDbeta, vregDbetaQ, vregDbetaR, pregMain, pregLoop,
                                      static_cast<uint32_t>(i * sregvl),
                                      static_cast<uint32_t>(i * sregvl + binaryQuotientOffset));
        LoadTwoTensorForDtypeT<float>(ubDgamma, ubDgamma, vregDgammaQ, vregDgammaR, pregMain, pregLoop,
                                      static_cast<uint32_t>(i * sregvl),
                                      static_cast<uint32_t>(i * sregvl + binaryQuotientOffset));
        LoadTwoTensorForDtypeT<float>(ubGamma, ubGamma, vregGammaQ, vregGammaR, pregMain, pregLoop,
                                      static_cast<uint32_t>(i * sregvl),
                                      static_cast<uint32_t>(i * sregvl + binaryQuotientOffset));
        Mul(vregDbetaQ, vregGammaQ, vregDbetaQ, pregMain);
        Mul(vregDgammaQ, vregGammaQ, vregDgammaQ, pregMain);
        MulAddDst(vregDbetaQ, vregDbetaR, vregGammaR, pregLoop);
        MulAddDst(vregDgammaQ, vregDgammaR, vregGammaR, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregSumDgamma, vregDgammaQ, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + i, vregSumDgamma, pregMerge);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregSumDbeta, vregDbetaQ, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + i, vregSumDbeta, pregMerge);
    }
    // step2: the tail (last 64 or less than 64) blocks reduce to 1.
    {
        MaskReg pregLoop = UpdateMask<float>(sreg0);
        LoadTwoTensorForDtypeT<float>(ubDbeta, ubDbeta, vregDbetaQ, vregDbetaR, pregMain, pregLoop,
                                      remainderGeneral * sregvl, remainderGeneral * sregvl + binaryQuotientOffset);
        LoadTwoTensorForDtypeT<float>(ubDgamma, ubDgamma, vregDgammaQ, vregDgammaR, pregMain, pregLoop,
                                      remainderGeneral * sregvl, remainderGeneral * sregvl + binaryQuotientOffset);
        LoadTwoTensorForDtypeT<float>(ubGamma, ubGamma, vregGammaQ, vregGammaR, pregMain, pregLoop,
                                      remainderGeneral * sregvl, remainderGeneral * sregvl + binaryQuotientOffset);
        Mul(vregDbetaQ, vregGammaQ, vregDbetaQ, pregMain);
        Mul(vregDgammaQ, vregGammaQ, vregDgammaQ, pregMain);
        MulDstAdd(vregDbetaR, vregGammaR, vregDbetaQ, pregLoop);
        MulDstAdd(vregDgammaR, vregGammaR, vregDgammaQ, pregLoop);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbetaQ, vregDbetaR, pregLoop);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDgammaQ, vregDgammaR, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregSumDgamma, vregDgammaQ, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + remainderGeneral, vregSumDgamma,
                                                             pregMerge);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregSumDbeta, vregDbetaQ, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + remainderGeneral, vregSumDbeta, pregMerge);
    }
    // step3: non-overlapping portions of the first half reduce by 64, this part always 64 align
    for (uint16_t i = 0; i < static_cast<uint16_t>(quotientLoop - remainderLoop); i++) {
        LoadOneTensorForDtypeT<float>(ubDbeta, vregDbeta, pregMain, ((i + remainderLoop) * sregvl));
        LoadOneTensorForDtypeT<float>(ubDgamma, vregDgamma, pregMain, ((i + remainderLoop) * sregvl));
        LoadOneTensorForDtypeT<float>(ubGamma, vregGamma, pregMain, ((i + remainderLoop) * sregvl));
        Mul(vregDbeta, vregGamma, vregDbeta, pregMain);
        Mul(vregDgamma, vregGamma, vregDgamma, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregSumDgamma, vregDgamma, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + remainderLoop + i, vregSumDgamma,
                                                             pregMerge);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregSumDbeta, vregDbeta, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + remainderLoop + i, vregSumDbeta,
                                                             pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    // step4: binary folding reduce calculation
    pregMain = CreateMask<float, MaskPattern::ALL>();
    uint16_t curBinaryCGLoop = binaryCGLoop;
    for (uint16_t i = 0; i < binaryCGKLoop; i++) {
        curBinaryCGLoop = curBinaryCGLoop / 2;
        for (uint16_t j = 0; j < curBinaryCGLoop; j++) {
            LoadAlign(vregDgammaQ, (__ubuf__ float*)ubBinaryDgamma + static_cast<uint32_t>(j * sregvl));
            LoadAlign(vregDgammaR, ((__ubuf__ float*)ubBinaryDgamma + (j + curBinaryCGLoop) * sregvl));
            Add(vregDgammaQ, vregDgammaQ, vregDgammaR, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + static_cast<uint32_t>(j * sregvl),
                                                                 vregDgammaQ, pregMain);
            LoadAlign(vregDbetaQ, (__ubuf__ float*)ubBinaryDbeta + static_cast<uint32_t>(j * sregvl));
            LoadAlign(vregDbetaR, ((__ubuf__ float*)ubBinaryDbeta + (j + curBinaryCGLoop) * sregvl));
            Add(vregDbetaQ, vregDbetaQ, vregDbetaR, pregMain);
            StoreAlign(ubBinaryDbeta + static_cast<uint32_t>(j * sregvl), vregDbetaQ, pregMain);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    // step5: vcadd reduce to 1
    {
        uint32_t sreg2 = binaryCGLastNum;
        MaskReg pregLoop = UpdateMask<float>(sreg2);
        LoadAlign(vregDgamma, ((__ubuf__ float*)ubBinaryDgamma));
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregLoop);
        StoreAlign(outDgamma, vregDgamma, pregMerge);
        LoadAlign(vregDbeta, ((__ubuf__ float*)ubBinaryDbeta));
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregLoop);
        StoreAlign(outDbeta, vregDbeta, pregMerge);
    }
}

__simd_vf__ inline void GroupNormGradComputeSum1Sum2VF(__ubuf__ float* ubDbeta, __ubuf__ float* ubDs,
                                                       __ubuf__ float* ubGamma, __ubuf__ float* outDbeta,
                                                       __ubuf__ float* outDs, uint16_t repeatTimes, uint32_t cGCnt,
                                                       uint32_t vecLen)
{
    uint32_t sreg = cGCnt;
    uint32_t sregvl = (uint32_t)vecLen;
    RegTensor<float> vregSumDs;
    RegTensor<float> vregSumDbeta;
    RegTensor<float> vregGamma;
    RegTensor<float> vregDs;
    RegTensor<float> vregDbeta;
    RegTensor<float> tempDs;
    RegTensor<float> tempDbeta;
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    Duplicate(vregSumDbeta, 0, pregAll);
    Duplicate(vregSumDs, 0, pregAll);
    for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {
        MaskReg preg = UpdateMask<float>(sreg);
        LoadAlign(vregGamma, ubGamma + static_cast<uint32_t>(i * sregvl));
        LoadAlign(vregDbeta, ubDbeta + static_cast<uint32_t>(i * sregvl));
        LoadAlign(vregDs, ubDs + static_cast<uint32_t>(i * sregvl));
        MulDstAdd(vregDbeta, vregGamma, vregSumDbeta, preg);
        MulDstAdd(vregDs, vregGamma, vregSumDs, preg);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregSumDbeta, vregDbeta, preg);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregSumDs, vregDs, preg);
    }
    Reduce<AscendC::Reg::ReduceType::SUM>(vregSumDbeta, vregSumDbeta, pregAll);
    Reduce<AscendC::Reg::ReduceType::SUM>(vregSumDs, vregSumDs, pregAll);
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outDbeta, vregSumDbeta, pregMerge);
    StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(outDs, vregSumDs, pregMerge);
}

__simd_vf__ inline void GroupNormGradReduceNMode1LessThan2VF(__ubuf__ float* inUbAddr, __ubuf__ float* calUbAddr,
                                                             uint32_t currentCNum, uint32_t rStride,
                                                             uint16_t rLoopCount, uint16_t cLoopCount, uint32_t vecLen)
{
    RegTensor<float> inld;
    RegTensor<float> sum;

    MaskReg pregLoop;
    uint32_t sreg0 = currentCNum;
    for (uint16_t k = 0; k < cLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        Duplicate(sum, 0.0, pregLoop);
        for (uint16_t i = 0; i < rLoopCount; i++) {
            LoadAlign(inld, (__ubuf__ float*)inUbAddr + static_cast<uint32_t>(i * rStride + k * vecLen));
            Add(sum, sum, inld, pregLoop);
        }
        StoreAlign((__ubuf__ float*)calUbAddr + static_cast<uint32_t>(k * vecLen), sum, pregLoop);
    }
}

__simd_vf__ inline void GroupNormGradReduceNMode1LessThan4VF(__ubuf__ float* inUbAddr, __ubuf__ float* calUbAddr,
                                                             uint32_t currentCNum, uint16_t aLoopCount,
                                                             uint32_t validNumInXUb, uint32_t remainderTailOffset0,
                                                             uint32_t remainderTailOffset1, uint32_t aLength,
                                                             uint32_t vecLen)
{
    RegTensor<float> x1;
    RegTensor<float> nextRow;
    RegTensor<float> rem;
    RegTensor<float> remNextRow;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero;
    Duplicate(zero, 0.0, pregMain);

    MaskReg pregLoop;
    uint32_t sreg0 = currentCNum;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        uint32_t aLoopOffset = k * vecLen;
        StoreAlign(((__ubuf__ float*)inUbAddr + validNumInXUb + aLoopOffset), zero, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        TwoRowAddWithTail(x1, inUbAddr, pregLoop, aLoopOffset, remainderTailOffset0 + aLoopOffset,
                          aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, rem, nextRow, remNextRow);
        StoreAlign(((__ubuf__ float*)calUbAddr + aLoopOffset), x1, pregLoop);
    }
}

__simd_vf__ inline void GroupNormGradReduceNMode1LessThan8VF(
    __ubuf__ float* inUbAddr, __ubuf__ float* calUbAddr, uint32_t currentCNum, uint16_t aLoopCount,
    uint32_t validNumInXUb, uint32_t remainderTailOffset0, uint32_t remainderTailOffset1, uint32_t remainderTailOffset2,
    uint32_t remainderTailOffset3, uint32_t aLength, uint32_t vecLen)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> nextRow;
    RegTensor<float> rem;
    RegTensor<float> remNextRow;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero;
    Duplicate(zero, 0.0, pregMain);

    MaskReg pregLoop;
    uint32_t sreg0 = currentCNum;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        uint32_t aLoopOffset = k * vecLen;
        StoreAlign(((__ubuf__ float*)inUbAddr + validNumInXUb + aLoopOffset), zero, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        TwoRowAddWithTail(x1, inUbAddr, pregLoop, aLoopOffset, remainderTailOffset0 + aLoopOffset,
                          aLength + aLoopOffset, remainderTailOffset1 + aLoopOffset, rem, nextRow, remNextRow);
        TwoRowAddWithTail(x2, inUbAddr, pregLoop, 2 * aLength + aLoopOffset, remainderTailOffset2 + aLoopOffset,
                          3 * aLength + aLoopOffset, remainderTailOffset3 + aLoopOffset, rem, nextRow, remNextRow);
        Add(x1, x1, x2, pregLoop);
        StoreAlign(((__ubuf__ float*)calUbAddr + aLoopOffset), x1, pregLoop);
    }
}

__simd_vf__ inline void GroupNormGradReduceNMode1MoreThan8VF(
    __ubuf__ float* inUbAddr, __ubuf__ float* tempUbAddr, __ubuf__ float* calUbAddr, uint32_t currentCNum,
    uint16_t aLoopCount, uint16_t remainderLoopCount, uint16_t quotientLoopCount, uint32_t validNumInXUb,
    uint32_t baseLineOffset, uint32_t remainderOffset, uint32_t aLength, uint16_t binaryAddKLoop,
    uint16_t binaryAddInnerLoop, uint32_t quotientTailOffset, uint32_t remainderTailOffset0,
    uint32_t remainderTailOffset1, uint32_t remainderTailOffset2, uint32_t remainderTailOffset3,
    uint32_t remainderTailOffset4, uint32_t remainderTailOffset5, uint32_t remainderTailOffset6,
    uint32_t remainderTailOffset7, uint32_t rowTwoOffset, uint32_t rowThreeOffset, uint32_t rowFourOffset,
    uint32_t rowFiveOffset, uint32_t rowSixOffset, uint32_t rowSevenOffset, uint32_t vecLen)
{
    RegTensor<float> x1;
    RegTensor<float> x2;
    RegTensor<float> x3;
    RegTensor<float> x4;

    RegTensor<float> nextRow;
    RegTensor<float> rem;
    RegTensor<float> remNextRow;

    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    RegTensor<float> zero;
    Duplicate(zero, 0.0, pregMain);

    MaskReg pregLoop;
    uint32_t sreg0 = currentCNum;
    for (uint16_t k = 0; k < aLoopCount; k++) {
        pregLoop = UpdateMask<float>(sreg0);
        uint32_t aLoopOffset = k * vecLen;
        StoreAlign(((__ubuf__ float*)inUbAddr + validNumInXUb + aLoopOffset), zero, pregLoop);
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        // 前半部分与后半部分中，都为8行的部分
        for (uint16_t i = 0; i < static_cast<uint16_t>(remainderLoopCount - 1); i++) {
            uint32_t quotOffset = i * baseLineOffset + aLoopOffset;
            uint32_t remOffset = i * baseLineOffset + remainderOffset + aLoopOffset;
            TwoRowAddWithTail(x1, inUbAddr, pregLoop, quotOffset, remOffset, quotOffset + aLength, remOffset + aLength,
                              rem, nextRow, remNextRow);
            TwoRowAddWithTail(x2, inUbAddr, pregLoop, quotOffset + rowTwoOffset * aLength,
                              remOffset + rowTwoOffset * aLength, quotOffset + rowThreeOffset * aLength,
                              remOffset + rowThreeOffset * aLength, rem, nextRow, remNextRow);
            Add(x1, x1, x2, pregLoop);
            TwoRowAddWithTail(x3, inUbAddr, pregLoop, quotOffset + rowFourOffset * aLength,
                              remOffset + rowFourOffset * aLength, quotOffset + rowFiveOffset * aLength,
                              remOffset + rowFiveOffset * aLength, rem, nextRow, remNextRow);
            TwoRowAddWithTail(x4, inUbAddr, pregLoop, quotOffset + rowSixOffset * aLength,
                              remOffset + rowSixOffset * aLength, quotOffset + rowSevenOffset * aLength,
                              remOffset + rowSevenOffset * aLength, rem, nextRow, remNextRow);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign((__ubuf__ float*)tempUbAddr + static_cast<uint32_t>(i * aLength + aLoopOffset), x1, pregLoop);
        }
        // 前半部分为8行，后半部分可能不足8行
        {
            TwoRowAddWithTail(x1, inUbAddr, pregLoop, quotientTailOffset + aLoopOffset,
                              remainderTailOffset0 + aLoopOffset, quotientTailOffset + aLength + aLoopOffset,
                              remainderTailOffset1 + aLoopOffset, rem, nextRow, remNextRow);
            TwoRowAddWithTail(x2, inUbAddr, pregLoop, quotientTailOffset + rowTwoOffset * aLength + aLoopOffset,
                              remainderTailOffset2 + aLoopOffset,
                              quotientTailOffset + rowThreeOffset * aLength + aLoopOffset,
                              remainderTailOffset3 + aLoopOffset, rem, nextRow, remNextRow);
            Add(x1, x1, x2, pregLoop);
            TwoRowAddWithTail(x3, inUbAddr, pregLoop, quotientTailOffset + rowFourOffset * aLength + aLoopOffset,
                              remainderTailOffset4 + aLoopOffset,
                              quotientTailOffset + rowFiveOffset * aLength + aLoopOffset,
                              remainderTailOffset5 + aLoopOffset, rem, nextRow, remNextRow);
            TwoRowAddWithTail(x4, inUbAddr, pregLoop, quotientTailOffset + rowSixOffset * aLength + aLoopOffset,
                              remainderTailOffset6 + aLoopOffset,
                              quotientTailOffset + rowSevenOffset * aLength + aLoopOffset,
                              remainderTailOffset7 + aLoopOffset, rem, nextRow, remNextRow);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign(((__ubuf__ float*)tempUbAddr + (remainderLoopCount - 1) * aLength + aLoopOffset), x1, pregLoop);
        }
        // 剩余的前半部分，一次for循环，处理8行
        for (uint16_t i = 0; i < quotientLoopCount; i++) {
            uint32_t baseOffset = (remainderLoopCount + i) * baseLineOffset + aLoopOffset;
            TwoRowAdd(x1, inUbAddr, pregLoop, baseOffset, baseOffset + aLength, nextRow);
            TwoRowAdd(x2, inUbAddr, pregLoop, baseOffset + rowTwoOffset * aLength,
                      baseOffset + rowThreeOffset * aLength, nextRow);
            Add(x1, x1, x2, pregLoop);
            TwoRowAdd(x3, inUbAddr, pregLoop, baseOffset + rowFourOffset * aLength,
                      baseOffset + rowFiveOffset * aLength, nextRow);
            TwoRowAdd(x4, inUbAddr, pregLoop, baseOffset + rowSixOffset * aLength,
                      baseOffset + rowSevenOffset * aLength, nextRow);
            Add(x3, x3, x4, pregLoop);
            Add(x1, x1, x3, pregLoop);
            StoreAlign(((__ubuf__ float*)tempUbAddr + (remainderLoopCount + i) * aLength + aLoopOffset), x1, pregLoop);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        uint16_t curBinaryAddInnerLoop = binaryAddInnerLoop;
        for (uint16_t i = 0; i < binaryAddKLoop; i++) {
            curBinaryAddInnerLoop = curBinaryAddInnerLoop / 2;
            for (uint16_t j = 0; j < curBinaryAddInnerLoop; j++) {
                LoadAlign(x1, ((__ubuf__ float*)tempUbAddr) + static_cast<uint32_t>(j * aLength + aLoopOffset));
                LoadAlign(x2, ((__ubuf__ float*)tempUbAddr) + (j + curBinaryAddInnerLoop) * aLength + aLoopOffset);
                Add(x1, x1, x2, pregLoop);
                StoreAlign((__ubuf__ float*)tempUbAddr + static_cast<uint32_t>(j * aLength + aLoopOffset), x1,
                           pregLoop);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }
        LoadAlign(x1, ((__ubuf__ float*)tempUbAddr) + aLoopOffset);
        StoreAlign(((__ubuf__ float*)calUbAddr + aLoopOffset), x1, pregLoop);
    }
}

__simd_vf__ inline void GroupNormGradFlodSumDgammaVF(__ubuf__ float* src1, __ubuf__ float* src2, int32_t num,
                                                     uint16_t vlFp32, uint16_t flodTimes)
{
    RegTensor<float> src1Reg;
    RegTensor<float> src2Reg;
    MaskReg mask;
    uint32_t width = num;

    for (uint16_t i = 0; i < flodTimes; i++) {
        mask = UpdateMask<float>(width);
        auto src1Addr = src1 + i * vlFp32;
        auto src2Addr = src2 + i * vlFp32;
        LoadAlign<float, LoadDist::DIST_NORM>(src1Reg, src1Addr);
        LoadAlign<float, LoadDist::DIST_NORM>(src2Reg, src2Addr);
        Add(src1Reg, src1Reg, src2Reg, mask);
        StoreAlign<float, StoreDist::DIST_NORM>(src1Addr, src1Reg, mask);
    }
}

template <typename T>
__simd_vf__ inline void GroupNormGradDbetaDgammaBinaryFoldCommonVF(
    __ubuf__ T* ubX, __ubuf__ T* ubDy, __ubuf__ float* ubDbeta, __ubuf__ float* ubDgamma, __ubuf__ T* ubXR,
    __ubuf__ T* ubDyR, __ubuf__ float* ubBinaryDbeta, __ubuf__ float* ubBinaryDgamma, uint32_t outputOffset,
    uint32_t curCNum, uint32_t binaryAddRemainder, uint16_t remainderGeneral, uint16_t quotientLoop,
    uint16_t remainderLoop, uint16_t binaryAddKLoop, uint16_t binaryAddLoop, uint32_t binaryAddLastNum,
    uint32_t eleNumPerC, uint32_t sregvl)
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
    __ubuf__ T* curUbX;
    __ubuf__ T* curUbXR;
    __ubuf__ T* curUbDy;
    __ubuf__ T* curUbDyR;
    for (uint16_t cgIdx = 0; cgIdx < static_cast<uint16_t>(curCNum); cgIdx++) {
        uint32_t sreg0 = binaryAddRemainder;
        uint32_t ubOffSet = cgIdx * eleNumPerC;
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
            Add(vregDyQ, vregDyQ, vregDyR, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXQ, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + i, vregDgamma, pregMerge);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDyQ, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + i, vregDbeta, pregMerge);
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
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
            Add<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDyQ, vregDyQ, vregDyR, pregLoop);
#else
            Add(tempDy, vregDyQ, vregDyR, pregLoop);
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregXQ, vregXR, pregLoop);
#endif
            Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDyQ, tempDy, pregLoop);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXQ, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + remainderGeneral, vregDgamma,
                                                                 pregMerge);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDyQ, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + remainderGeneral, vregDbeta,
                                                                 pregMerge);
        }
        LoadUnAlignPre(uSrcX, curUbX);
        LoadUnAlignPre(uSrcDy, curUbDy);
        for (uint16_t i = 0; i < static_cast<uint16_t>(quotientLoop - remainderLoop); i++) {
            LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, pregMain, sregvl);
            LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, pregMain, sregvl);
            Mul(vregX, vregX, vregDy, pregMain);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregX, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + remainderLoop + i, vregDgamma,
                                                                 pregMerge);
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDy, pregMain);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + remainderLoop + i, vregDbeta,
                                                                 pregMerge);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        pregMain = CreateMask<float, MaskPattern::ALL>();
        uint16_t curBinaryAddLoop = binaryAddLoop;
        for (uint16_t i = 0; i < binaryAddKLoop; i++) {
            curBinaryAddLoop = curBinaryAddLoop / 2;
            for (uint16_t j = 0; j < curBinaryAddLoop; j++) {
                LoadAlign(vregXQ, (__ubuf__ float*)ubBinaryDgamma + static_cast<uint32_t>(j * sregvl));
                LoadAlign(vregXR, ((__ubuf__ float*)ubBinaryDgamma + (j + curBinaryAddLoop) * sregvl));
                Add(vregXQ, vregXQ, vregXR, pregMain);
                StoreAlign(ubBinaryDgamma + static_cast<uint32_t>(j * sregvl), vregXQ, pregMain);
                LoadAlign(vregDyQ, (__ubuf__ float*)ubBinaryDbeta + static_cast<uint32_t>(j * sregvl));
                LoadAlign(vregDyR, ((__ubuf__ float*)ubBinaryDbeta + (j + curBinaryAddLoop) * sregvl));
                Add(vregDyQ, vregDyQ, vregDyR, pregMain);
                StoreAlign(ubBinaryDbeta + static_cast<uint32_t>(j * sregvl), vregDyQ, pregMain);
            }
            LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
        }
        {
            uint32_t sreg2 = binaryAddLastNum;
            MaskReg pregLoop = UpdateMask<float>(sreg2);
            LoadAlign(vregDgamma, ((__ubuf__ float*)ubBinaryDgamma));
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + outputOffset + cgIdx, vregDgamma,
                                                                 pregMerge);
            LoadAlign(vregDbeta, ((__ubuf__ float*)ubBinaryDbeta));
            Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregLoop);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + outputOffset + cgIdx, vregDbeta, pregMerge);
        }
    }
}

template <typename T>
__simd_vf__ inline void GroupNormGradComputeMode1DxCommonVF(__ubuf__ T* ubX, __ubuf__ T* ubDy, __ubuf__ T* ubDst,
                                                            __ubuf__ float* ubGamma, float rstdScalar, uint32_t sregvl,
                                                            uint16_t loopCnt, uint32_t tailNum, uint32_t gammaOffset,
                                                            uint32_t curCNum, uint32_t eleNumPerC, float C2, float C3)
{
    UnalignRegForLoad uSrcX;
    UnalignRegForLoad uSrcDy;
    UnalignRegForStore uValue;
    RegTensor<float> vregX;
    RegTensor<float> vregDy;
    RegTensor<float> vregGamma;
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    __ubuf__ T* curUbDst;
    __ubuf__ T* curUbX;
    __ubuf__ T* curUbDy;
    for (uint16_t idx = 0; idx < static_cast<uint16_t>(curCNum); idx++) {
        MaskReg preg;
        uint32_t ubOffSet = idx * eleNumPerC;
        curUbX = ubX + ubOffSet;
        curUbDy = ubDy + ubOffSet;
        curUbDst = ubDst + ubOffSet;
        uint32_t dataLen = loopCnt * sregvl;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vregGamma, ubGamma + gammaOffset + idx);
        LoadUnAlignPre(uSrcX, curUbX);
        LoadUnAlignPre(uSrcDy, curUbDy);
        Muls(vregGamma, vregGamma, rstdScalar, pregAll);
        for (uint16_t i = 0; i < loopCnt; ++i) {
            preg = UpdateMask<float>(dataLen);
            LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, sregvl);
            LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
            Muls(vregX, vregX, C2, preg);
            MulAddDst(vregX, vregDy, vregGamma, preg);
            Adds(vregX, vregX, C3, preg);
            StoreUnAlignOneTensor<T>(curUbDst, vregX, uValue, preg, sregvl);
        }
        {
            uint32_t tail = tailNum;
            preg = UpdateMask<float>(tail);
            LoadUnAlignPre(uSrcX, curUbX);
            LoadUnAlignPre(uSrcDy, curUbDy);
            LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, tailNum);
            LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, tailNum);
            Muls(vregX, vregX, C2, preg);
            MulAddDst(vregX, vregDy, vregGamma, preg);
            Adds(vregX, vregX, C3, preg);
            StoreUnAlignOneTensor<T>(curUbDst, vregX, uValue, preg, tailNum);
        }
        StoreUnAlignPost(curUbDst, uValue, 0);
    }
}

// ======================= group_norm_grad_common.h =======================

template <typename T>
__simd_vf__ inline void GroupNormGradCastFloat2TVF(__ubuf__ T* ubAddrOut, __ubuf__ float* ubAddrIn, uint32_t length,
                                                   uint32_t vecLen, uint16_t loopCnt)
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
            LoadAlign(vregF32, srcAddr + static_cast<uint32_t>(i * sregvl));
            Cast<half, float, castTraitB322B16>(vregB16, vregF32, preg);
            StoreAlign<half, StoreDist::DIST_PACK_B32>(dstAddr + static_cast<uint32_t>(i * sregvl), vregB16, preg);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            RegTensor<bfloat16_t> vregBF16;
            RegTensor<float> vregF32;
            LoadAlign(vregF32, srcAddr + static_cast<uint32_t>(i * sregvl));
            Cast<bfloat16_t, float, castTraitB322B16>(vregBF16, vregF32, preg);
            StoreAlign<bfloat16_t, StoreDist::DIST_PACK_B32>(dstAddr + static_cast<uint32_t>(i * sregvl), vregBF16,
                                                             preg);
        }
    }
}

template <typename T>
__simd_vf__ inline void GroupNormGradCastT2FloatVF(__ubuf__ float* ubAddrOut, __ubuf__ T* ubAddrIn, uint32_t length,
                                                   uint32_t vecLen, uint16_t loopCnt)
{
    __ubuf__ T* srcAddr = (__ubuf__ T*)ubAddrIn;
    __ubuf__ float* dstAddr = (__ubuf__ float*)ubAddrOut;
    uint32_t sregMask = (uint32_t)length;
    MaskReg preg;
    uint32_t sregvl = (uint32_t)vecLen;

    for (uint16_t i = 0; i < loopCnt; ++i) {
        preg = UpdateMask<float>(sregMask);
        if constexpr (IsSameType<T, half>::value) {
            RegTensor<half> vregB16;
            RegTensor<float> vregF32;
            LoadAlign<half, LoadDist::DIST_UNPACK_B16>(vregB16, srcAddr + static_cast<uint32_t>(i * sregvl));
            Cast<float, half, castTraitB162B32>(vregF32, vregB16, preg);
            StoreAlign(dstAddr + static_cast<uint32_t>(i * sregvl), vregF32, preg);
        } else if constexpr (IsSameType<T, bfloat16_t>::value) {
            RegTensor<bfloat16_t> vregBF16;
            RegTensor<float> vregF32;
            LoadAlign<bfloat16_t, LoadDist::DIST_UNPACK_B16>(vregBF16, srcAddr + static_cast<uint32_t>(i * sregvl));
            Cast<float, bfloat16_t, castTraitB162B32>(vregF32, vregBF16, preg);
            StoreAlign(dstAddr + static_cast<uint32_t>(i * sregvl), vregF32, preg);
        }
    }
}

template <typename T>
__simd_vf__ inline void GroupNormGradComputeDbetaDsVF(__ubuf__ T* ubX, __ubuf__ T* ubDy, __ubuf__ float* ubDbeta,
                                                      __ubuf__ float* ubDgamma, uint32_t eleNumPerC, uint32_t vecLen,
                                                      uint32_t storeBaseOffset, uint16_t loopCount,
                                                      uint16_t repeatTimes)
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
            LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, sregvl);
            LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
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
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + storeBaseOffset + idx, vregDbeta, pregMerge);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregAll);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + storeBaseOffset + idx, vregDgamma, pregMerge);
    }
}

template <typename U>
__simd_vf__ inline void GroupNormGradUpdateCacheStage2Mode2VF(__ubuf__ U* dst, __ubuf__ U* cache, __ubuf__ U* src,
                                                              uint16_t outerLoopTimes, uint16_t innerLoopTimes,
                                                              uint32_t outerLoopStride, uint32_t innerLoopStride,
                                                              uint32_t count)
{
    uint32_t sreg = static_cast<uint32_t>(count);
    RegTensor<U> aReg, bReg;
    MaskReg pMask;
    for (uint16_t i = 0; i < outerLoopTimes; ++i) {
        pMask = UpdateMask<U>(sreg);
        LoadAlign(aReg, (__ubuf__ U*)src + static_cast<uint32_t>(i * outerLoopStride));
        for (uint16_t j = 0; j < innerLoopTimes; ++j) {
            LoadAlign(bReg, (__ubuf__ U*)dst + static_cast<uint32_t>(i * outerLoopStride + j * innerLoopStride));
            Add<U, AscendC::Reg::MaskMergeMode::ZEROING>(aReg, aReg, bReg, pMask);
        }
        StoreAlign((__ubuf__ U*)cache + static_cast<uint32_t>(i * outerLoopStride), aReg, pMask);
    }
}

// ======================= group_norm_grad_g_full_load.h =======================

template <typename T>
__simd_vf__ inline void GroupNormGradMode0DbetaDsOneHwVF(__ubuf__ T* ubX, __ubuf__ T* ubDy, __ubuf__ float* ubDbeta,
                                                         __ubuf__ float* ubDgamma, uint32_t cGCount, uint32_t sregvl,
                                                         uint16_t loopCnt, uint32_t tailNum)
{
    UnalignRegForLoad uSrcX;
    UnalignRegForLoad uSrcDy;
    UnalignRegForStore uDbeta;
    UnalignRegForStore uDgamma;
    RegTensor<float> vregX;
    RegTensor<float> vregDy;
    LoadUnAlignPre(uSrcX, ubX);
    LoadUnAlignPre(uSrcDy, ubDy);
    uint32_t sreg = (uint32_t)cGCount;
    for (uint16_t i = 0; i < loopCnt; i++) {
        MaskReg preg = UpdateMask<float>(sreg);
        LoadUnAlignOneTensor<T>(ubX, vregX, uSrcX, preg, sregvl);
        LoadUnAlignOneTensor<T>(ubDy, vregDy, uSrcDy, preg, sregvl);
        Mul(vregX, vregX, vregDy, preg);
        StoreUnAlignOneTensor(ubDbeta, vregDy, uDbeta, preg, sregvl);
        StoreUnAlignOneTensor(ubDgamma, vregX, uDgamma, preg, sregvl);
    }
    {
        uint32_t tail = tailNum;
        MaskReg preg = UpdateMask<float>(tail);
        LoadUnAlignPre(uSrcX, ubX);
        LoadUnAlignPre(uSrcDy, ubDy);
        LoadUnAlignOneTensor<T>(ubX, vregX, uSrcX, preg, tailNum);
        LoadUnAlignOneTensor<T>(ubDy, vregDy, uSrcDy, preg, tailNum);
        Mul(vregX, vregX, vregDy, preg);
        StoreUnAlignOneTensor(ubDbeta, vregDy, uDbeta, preg, tailNum);
        StoreUnAlignOneTensor(ubDgamma, vregX, uDgamma, preg, tailNum);
    }
    StoreUnAlignPost(ubDbeta, uDbeta, 0);
    StoreUnAlignPost(ubDgamma, uDgamma, 0);
}

template <typename T>
__simd_vf__ inline void GroupNormGradComputeMode0DxOneHwVF(__ubuf__ T* ubX, __ubuf__ T* ubDy, __ubuf__ T* ubDst,
                                                           __ubuf__ float* ubGamma, float C2, float C3,
                                                           float rstdScalar, uint32_t sregvl, uint16_t loopCnt,
                                                           uint32_t tailNum)
{
    UnalignRegForLoad uSrcX;
    UnalignRegForLoad uSrcDy;
    UnalignRegForStore uValue;
    RegTensor<float> vregX;
    RegTensor<float> vregDy;
    RegTensor<float> vregGamma;
    LoadUnAlignPre(uSrcX, ubX);
    LoadUnAlignPre(uSrcDy, ubDy);
    for (uint16_t i = 0; i < loopCnt; ++i) {
        uint32_t dataLen = (uint32_t)loopCnt * sregvl;
        MaskReg preg = UpdateMask<float>(dataLen);
        LoadUnAlignOneTensor<T>(ubX, vregX, uSrcX, preg, sregvl);
        LoadUnAlignOneTensor<T>(ubDy, vregDy, uSrcDy, preg, sregvl);
        LoadOneTensorForDtypeT<float>(ubGamma, vregGamma, preg, static_cast<uint32_t>(i * sregvl));
        Muls(vregGamma, vregGamma, rstdScalar, preg);
        Muls(vregX, vregX, C2, preg);
        MulAddDst(vregX, vregDy, vregGamma, preg);
        Adds(vregX, vregX, C3, preg);
        StoreUnAlignOneTensor<T>(ubDst, vregX, uValue, preg, sregvl);
    }
    {
        uint32_t tail = tailNum;
        MaskReg preg = UpdateMask<float>(tail);
        LoadUnAlignPre(uSrcX, ubX);
        LoadUnAlignPre(uSrcDy, ubDy);
        LoadUnAlignOneTensor<T>(ubX, vregX, uSrcX, preg, (uint32_t)tailNum);
        LoadUnAlignOneTensor<T>(ubDy, vregDy, uSrcDy, preg, (uint32_t)tailNum);
        LoadOneTensorForDtypeT<float>(ubGamma, vregGamma, preg, loopCnt * sregvl);
        Muls(vregGamma, vregGamma, rstdScalar, preg);
        Muls(vregX, vregX, C2, preg);
        MulAddDst(vregX, vregDy, vregGamma, preg);
        Adds(vregX, vregX, C3, preg);
        StoreUnAlignOneTensor<T>(ubDst, vregX, uValue, preg, tailNum);
    }
    StoreUnAlignPost(ubDst, uValue, 0);
}

template <typename T>
__simd_vf__ inline void GroupNormGradComputeMode0DxVF(__ubuf__ T* ubX, __ubuf__ T* ubDy, __ubuf__ T* ubDst,
                                                      __ubuf__ float* ubGamma, float C2, float C3, float rstdScalar,
                                                      uint32_t eleNumPerC, uint32_t sregvl, uint16_t loopCnt,
                                                      uint32_t tailNum, uint32_t cGNum)
{
    UnalignRegForLoad uSrcX;
    UnalignRegForLoad uSrcDy;
    UnalignRegForStore uValue;
    RegTensor<float> vregX;
    RegTensor<float> vregDy;
    RegTensor<float> vregGamma;
    MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
    __ubuf__ T* curUbDst;
    __ubuf__ T* curUbX;
    __ubuf__ T* curUbDy;
    for (uint16_t cgIdx = 0; cgIdx < static_cast<uint16_t>(cGNum); cgIdx++) {
        MaskReg preg;
        uint32_t ubOffSet = cgIdx * eleNumPerC;
        curUbX = ubX + ubOffSet;
        curUbDy = ubDy + ubOffSet;
        curUbDst = ubDst + ubOffSet;
        uint32_t dataLen = (uint32_t)loopCnt * sregvl;
        LoadAlign<float, LoadDist::DIST_BRC_B32>(vregGamma, ubGamma + cgIdx);
        LoadUnAlignPre(uSrcX, curUbX);
        LoadUnAlignPre(uSrcDy, curUbDy);
        Muls(vregGamma, vregGamma, rstdScalar, pregAll);
        for (uint16_t i = 0; i < (uint16_t)loopCnt; ++i) {
            preg = UpdateMask<float>(dataLen);
            LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, sregvl);
            LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
            Muls(vregX, vregX, C2, preg);
            MulAddDst(vregX, vregDy, vregGamma, preg);
            Adds(vregX, vregX, C3, preg);
            StoreUnAlignOneTensor<T>(curUbDst, vregX, uValue, preg, sregvl);
        }
        {
            uint32_t tail = tailNum;
            preg = UpdateMask<float>(tail);
            LoadUnAlignPre(uSrcX, curUbX);
            LoadUnAlignPre(uSrcDy, curUbDy);
            LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, tailNum);
            LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, tailNum);
            Muls(vregX, vregX, C2, preg);
            MulAddDst(vregX, vregDy, vregGamma, preg);
            Adds(vregX, vregX, C3, preg);
            StoreUnAlignOneTensor<T>(curUbDst, vregX, uValue, preg, tailNum);
        }
        StoreUnAlignPost(curUbDst, uValue, 0);
    }
}

// ======================= group_norm_grad_recompute.h =======================

template <typename T>
__simd_vf__ inline void GroupNormGradMode2DbetaDsVF(
    __ubuf__ T* ubXMain, __ubuf__ T* ubXFold, __ubuf__ T* ubDyMain, __ubuf__ T* ubDyFold, __ubuf__ float* ubDbeta,
    __ubuf__ float* ubDgamma, __ubuf__ float* ubBinaryDbeta, __ubuf__ float* ubBinaryDgamma, uint32_t sregvl,
    uint32_t foldAddNum, uint32_t overLapLoopTimes, uint32_t remainerLoopTimes, uint32_t unFoldLoopTimes,
    uint32_t unFoldAddNum, uint16_t binaryAddKLoop, uint16_t binaryAddLoop, uint32_t binaryUbLastNum, uint32_t loopIdx)
{
    RegTensor<float> vregDbeta;
    RegTensor<float> vregDgamma;
    RegTensor<float> vregXM;
    RegTensor<float> vregXF;
    RegTensor<float> vregDyM;
    RegTensor<float> vregDyF;
    RegTensor<float> tempX;
    RegTensor<float> tempDy;
    uint32_t sreg0 = foldAddNum;
    MaskReg pregMain = CreateMask<float, MaskPattern::ALL>();
    MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
    // step1: reduce main and fold overlapping block by 64
    for (uint16_t i = 0; i < static_cast<uint16_t>(overLapLoopTimes); i++) {
        MaskReg pregLoop = UpdateMask<float>(sreg0);
        LoadTwoTensorForDtypeT<T>(ubXMain, ubXFold, vregXM, vregXF, pregMain, pregLoop,
                                  static_cast<uint32_t>(i * sregvl), static_cast<uint32_t>(i * sregvl));
        LoadTwoTensorForDtypeT<T>(ubDyMain, ubDyFold, vregDyM, vregDyF, pregMain, pregLoop,
                                  static_cast<uint32_t>(i * sregvl), static_cast<uint32_t>(i * sregvl));
        Mul(vregXF, vregXF, vregDyF, pregLoop);
        MulDstAdd(vregXM, vregDyM, vregXF, pregMain);
        Add(vregDyM, vregDyM, vregDyF, pregMain);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXM, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + i, vregDgamma, pregMerge);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDyM, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + i, vregDbeta, pregMerge);
    }
    // step2:  reduce the fold  tail (last 64 or less than 64) blocks reduce to 1.
    for (uint16_t i = 0; i < static_cast<uint16_t>(remainerLoopTimes); i++) {
        MaskReg pregLoop = UpdateMask<float>(sreg0);
        LoadTwoTensorForDtypeT<T>(ubXMain, ubXFold, vregXM, vregXF, pregMain, pregLoop, overLapLoopTimes * sregvl,
                                  overLapLoopTimes * sregvl);
        LoadTwoTensorForDtypeT<T>(ubDyMain, ubDyFold, vregDyM, vregDyF, pregMain, pregLoop, overLapLoopTimes * sregvl,
                                  overLapLoopTimes * sregvl);
        Mul(vregXM, vregXM, vregDyM, pregMain);
        MulDstAdd(vregXF, vregDyF, vregXM, pregLoop);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDyM, vregDyM, vregDyF, pregLoop);
#else
        Add(tempDy, vregDyM, vregDyF, pregLoop);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregXM, vregXF, pregLoop);
#endif
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDyM, tempDy, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXM, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + overLapLoopTimes, vregDgamma, pregMerge);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDyM, pregMain);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + overLapLoopTimes, vregDbeta, pregMerge);
    }
    // step3: non-overlapping portions of the first half reduce by 64, this part always 64 align
    uint32_t sreg2 = unFoldAddNum;
    for (uint16_t i = 0; i < static_cast<uint16_t>(unFoldLoopTimes); i++) {
        MaskReg pregLoop = UpdateMask<float>(sreg2);
        LoadOneTensorForDtypeT<T>(ubXMain, vregXM, pregLoop, (i + overLapLoopTimes + remainerLoopTimes) * sregvl);
        LoadOneTensorForDtypeT<T>(ubDyMain, vregDyM, pregLoop, (i + overLapLoopTimes + remainerLoopTimes) * sregvl);
        Mul(vregXM, vregXM, vregDyM, pregLoop);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregXM, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDgamma + i + overLapLoopTimes + remainerLoopTimes,
                                                             vregDgamma, pregMerge);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDyM, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubBinaryDbeta + i + overLapLoopTimes + remainerLoopTimes,
                                                             vregDbeta, pregMerge);
    }
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    // step4: binary folding reduce calculation
    pregMain = CreateMask<float, MaskPattern::ALL>();
    uint16_t curBinaryAddLoop = binaryAddLoop;
    for (uint16_t i = 0; i < binaryAddKLoop; i++) {
        curBinaryAddLoop = curBinaryAddLoop / 2;
        for (uint16_t j = 0; j < curBinaryAddLoop; j++) {
            LoadAlign(vregXM, (__ubuf__ float*)ubBinaryDgamma + static_cast<uint32_t>(j * sregvl));
            LoadAlign(vregXF, ((__ubuf__ float*)ubBinaryDgamma + (j + curBinaryAddLoop) * sregvl));
            Add(vregXM, vregXM, vregXF, pregMain);
            StoreAlign((__ubuf__ float*)ubBinaryDgamma + static_cast<uint32_t>(j * sregvl), vregXM, pregMain);

            LoadAlign(vregDyM, (__ubuf__ float*)ubBinaryDbeta + static_cast<uint32_t>(j * sregvl));
            LoadAlign(vregDyF, ((__ubuf__ float*)ubBinaryDbeta + (j + curBinaryAddLoop) * sregvl));
            Add(vregDyM, vregDyM, vregDyF, pregMain);
            StoreAlign((__ubuf__ float*)ubBinaryDbeta + static_cast<uint32_t>(j * sregvl), vregDyM, pregMain);
        }
        LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    }
    // step5: vcadd reduce to 1
    {
        uint32_t sreg3 = binaryUbLastNum;
        uint32_t pos = loopIdx & 0xFF;
        MaskReg pregLoop = UpdateMask<float>(sreg3);
        LoadAlign(vregDgamma, ((__ubuf__ float*)ubBinaryDgamma));
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDgamma, vregDgamma, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDgamma + pos, vregDgamma, pregMerge);
        LoadAlign(vregDbeta, ((__ubuf__ float*)ubBinaryDbeta));
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregLoop);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + pos, vregDbeta, pregMerge);
    }
}

template <typename T>
__simd_vf__ inline void GroupNormGradComputeMode2DxVF(__ubuf__ T* ubX, __ubuf__ T* ubDy, __ubuf__ T* ubDst, float C2,
                                                      float C3, float dyMulScalar, uint32_t calCount,
                                                      uint16_t repeatTimes, uint32_t sregvl)
{
    RegTensor<float> vregX;
    RegTensor<float> vregDy;
    uint32_t sreg = (uint32_t)calCount;
    MaskReg preg;
    for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {
        preg = UpdateMask<float>(sreg);
        LoadOneTensorForDtypeT<T>(ubX, vregX, preg, static_cast<uint32_t>(i * sregvl));
        LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, static_cast<uint32_t>(i * sregvl));
        Muls(vregX, vregX, C2, preg);
        Axpy(vregX, vregDy, dyMulScalar, preg);
        Adds(vregX, vregX, C3, preg);
        StoreOneTensorForDtypeT<T>(ubDst, vregX, preg, static_cast<uint32_t>(i * sregvl));
    }
}

// ======================= group_norm_grad_small_ng_c_full_load.h =======================

template <typename T>
__simd_vf__ inline void GroupNormGradMode0DbetaDsVF(__ubuf__ T* ubX, __ubuf__ T* ubDy, __ubuf__ float* ubDbeta,
                                                    __ubuf__ float* ubDs, uint32_t eleNumPerC, uint32_t cIdxOffSet,
                                                    uint32_t curCNum, uint32_t vecLen)
{
    UnalignRegForLoad uSrcX;
    UnalignRegForLoad uSrcDy;
    RegTensor<float> vregDbeta;
    RegTensor<float> vregDs;
    RegTensor<float> tempDbeta;
    RegTensor<float> tempDs;
    RegTensor<float> vregX;
    RegTensor<float> vregDy;
    __ubuf__ T* curUbX;
    __ubuf__ T* curUbDy;
    for (uint16_t idx = 0; idx < static_cast<uint16_t>(curCNum); idx++) {
        MaskReg preg;
        uint32_t sreg = (uint32_t)eleNumPerC;
        uint32_t sregvl = (uint32_t)vecLen;
        uint32_t ubOffSet = idx * eleNumPerC;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        curUbX = ubX + ubOffSet;
        curUbDy = ubDy + ubOffSet;
        Duplicate(vregDbeta, 0, pregAll);
        Duplicate(vregDs, 0, pregAll);
        LoadUnAlignPre(uSrcX, curUbX);
        LoadUnAlignPre(uSrcDy, curUbDy);

        preg = UpdateMask<float>(sreg);
        LoadUnAlignOneTensor<T>(curUbX, vregX, uSrcX, preg, sregvl);
        LoadUnAlignOneTensor<T>(curUbDy, vregDy, uSrcDy, preg, sregvl);
        MulDstAdd(vregX, vregDy, vregDs, preg);
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
        Add<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbeta, vregDbeta, vregDy, preg);
#else
        Add(tempDbeta, vregDbeta, vregDy, preg);
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDbeta, tempDbeta, preg);
#endif
        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vregDs, vregX, preg);

        MaskReg pregMerge = CreateMask<float, MaskPattern::VL1>();
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDbeta, vregDbeta, pregAll);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDbeta + cIdxOffSet + idx, vregDbeta, pregMerge);
        Reduce<AscendC::Reg::ReduceType::SUM>(vregDs, vregDs, pregAll);
        StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(ubDs + cIdxOffSet + idx, vregDs, pregMerge);
    }
}

__simd_vf__ inline void GroupNormGradComputeStage1DsVF(__ubuf__ float* ubDb, __ubuf__ float* ubDs,
                                                       __ubuf__ float* ubDst, float meanScalar, float rstdScalar,
                                                       uint32_t calCount, uint16_t repeatTimes, uint32_t sregvl)
{
    RegTensor<float> vregDb;
    RegTensor<float> vregDs;
    MaskReg preg;
    uint32_t sreg = (uint32_t)calCount;
    for (uint16_t i = 0; i < (uint16_t)repeatTimes; ++i) {
        preg = UpdateMask<float>(sreg);
        LoadAlign(vregDs, ubDs + static_cast<uint32_t>(i * sregvl));
        LoadAlign(vregDb, ubDb + static_cast<uint32_t>(i * sregvl));
        Muls(vregDb, vregDb, meanScalar, preg);
        Sub(vregDs, vregDs, vregDb, preg);
        Muls(vregDs, vregDs, rstdScalar, preg);
        StoreAlign(ubDst + static_cast<uint32_t>(i * sregvl), vregDs, preg);
    }
}

} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_VF_H
