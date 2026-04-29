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
 * \file adaptive_max_pool3d_grad_ncdhw_simd.h
 * \brief Unified SIMD implementation for adaptive_max_pool3d_grad
 *
 * Algorithm: For each grad output element, read its argmax index,
 * convert to output UB offset via adaptive mapping, and scatter the
 * gradient value using MicroAPI DataCopyGather/DataCopyScatter.
 *
 * 4-level parallel paths:
 *   singleLineProcessVF:       W=1, process 1 element at a time
 *   multipleLineHwProcessVF:   W×H parallel
 *   multipleLineDhwProcessVF:  W×H×D parallel
 *   multipleLineProcessVF2:    W×H×D×NC parallel
 *
 * Reference: max_pool3d_grad_with_argmax_simd.h
 */

#ifndef ADAPTIVE_MAX_POOL3D_GRAD_NCDHW_SIMD_IMPL_H_
#define ADAPTIVE_MAX_POOL3D_GRAD_NCDHW_SIMD_IMPL_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_max_pool3d_grad_struct.h"

namespace AdaptiveMaxPool3dGradOp {
using namespace AscendC;

constexpr uint32_t SIMD_BUFFER_NUM = 2;
constexpr uint32_t SIMD_DOUBLE = 2;

constexpr uint32_t INDEX_TWO = 2;
constexpr uint32_t INDEX_THREE = 3;
constexpr uint32_t INDEX_FOUR = 4;
constexpr uint32_t INDEX_FIVE = 5;
constexpr uint32_t INDEX_SIX = 6;
constexpr uint32_t INDEX_SEVEN = 7;
constexpr uint32_t INDEX_EIGHT = 8;

using computeType = float;

constexpr AscendC::MicroAPI::CastTrait castTraitT1ComputeType = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::MicroAPI::CastTrait castTraitI64I32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr AscendC::MicroAPI::CastTrait castTraitU32U16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template<typename T>
__aicore__ inline T GetStartFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return (idx * sizeA) / sizeB;
}

template<typename T>
__aicore__ inline T GetEndFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return ((idx + 1) * sizeA + sizeB - 1) / sizeB;
}

template <typename T2, typename T3>
__aicore__ inline MicroAPI::MaskReg GenT2Mask(uint32_t& maskCount)
{
    MicroAPI::MaskReg reg;
    if constexpr (std::is_same<T3, int32_t>::value && std::is_same<T2, int64_t>::value) {
        reg = AscendC::MicroAPI::UpdateMask<T2, AscendC::MicroAPI::RegTraitNumTwo>(maskCount);
    } else {
        reg = AscendC::MicroAPI::UpdateMask<T2>(maskCount);
    }
    return reg;
}

template <typename T>
__aicore__ inline void GradientAcc(__local_mem__ computeType* yAddr, MicroAPI::RegTensor<computeType>& gradReg,
                                   MicroAPI::RegTensor<T>& argmaxReg, MicroAPI::MaskReg& pregArgmax)
{
    AscendC::MicroAPI::RegTensor<computeType> scatterAccResReg;
    AscendC::MicroAPI::DataCopyGather(scatterAccResReg, yAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)argmaxReg,
                                      pregArgmax);
    AscendC::MicroAPI::Add(scatterAccResReg, scatterAccResReg, gradReg, pregArgmax);
    AscendC::MicroAPI::DataCopyScatter(yAddr, scatterAccResReg, (AscendC::MicroAPI::RegTensor<uint32_t>&)argmaxReg,
                                       pregArgmax);
}

template <typename T1, typename T2, typename T3>
__aicore__ inline void GetConCurrentInput(MicroAPI::RegTensor<T3>& argmaxReg, MicroAPI::RegTensor<computeType>& gradReg,
                                          __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
                                          MicroAPI::RegTensor<uint32_t>& parallelRegIndex, MicroAPI::MaskReg& pregT1,
                                          MicroAPI::MaskReg& pregT2)
{
    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        AscendC::MicroAPI::RegTensor<T1> gradRegT1;
        AscendC::MicroAPI::RegTensor<uint16_t> parallelRegIndexU16;
        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(parallelRegIndexU16, parallelRegIndex, allMaskU32);
        AscendC::MicroAPI::Pack(parallelRegIndexU16, (AscendC::MicroAPI::RegTensor<int32_t>&)parallelRegIndexU16);
        AscendC::MicroAPI::DataCopyGather(gradRegT1, gradAddr, parallelRegIndexU16, pregT1);
        AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT1,
                                  (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT1);
        AscendC::MicroAPI::Cast<computeType, T1, castTraitT1ComputeType>(gradReg, gradRegT1, allMaskU32);
    } else {
        AscendC::MicroAPI::DataCopyGather(gradReg, gradAddr, parallelRegIndex, pregT1);
    }

    if constexpr (std::is_same<T3, int32_t>::value && std::is_same<T2, int32_t>::value) {
        AscendC::MicroAPI::DataCopyGather(argmaxReg, argmaxAddr, parallelRegIndex, pregT2);
    } else if constexpr (std::is_same<T3, int32_t>::value && std::is_same<T2, int64_t>::value) {
        AscendC::MicroAPI::RegTensor<T2, AscendC::MicroAPI::RegTraitNumTwo> argmaxRegTwo;
        AscendC::MicroAPI::DataCopyGather(argmaxRegTwo, argmaxAddr, parallelRegIndex, pregT2);
        argmaxReg = (AscendC::MicroAPI::RegTensor<T3>&)argmaxRegTwo.reg[0];
    } else if constexpr (std::is_same<T3, int64_t>::value && std::is_same<T2, int64_t>::value) {
        AscendC::MicroAPI::DataCopyGather(argmaxReg, argmaxAddr, parallelRegIndex, pregT2);
    }
}

template <typename T, const uint32_t IS_MUL_NC = 0>
__aicore__ inline void AdaptiveIndexConvNcdhw(MicroAPI::RegTensor<T>& argmaxReg,
                                               MicroAPI::RegTensor<int32_t>& dIndexReg,
                                               MicroAPI::RegTensor<int32_t>& hIndexReg,
                                               MicroAPI::RegTensor<int32_t>& wIndexReg,
                                               MicroAPI::RegTensor<T>& hwInputConstReg,
                                               MicroAPI::RegTensor<T>& wInputConstReg,
                                               int64_t dStartCorner, int64_t hStartCorner, int64_t wStartCorner,
                                               int32_t hGradInputActual, int32_t wGradInputAligned,
                                               int32_t highOutputOffset, int32_t highOutputPlaneActual,
                                               int32_t highArgmaxPlaneActual)
{
    AscendC::MicroAPI::RegTensor<T> dTmpIndexReg;
    AscendC::MicroAPI::RegTensor<T> hTmpIndexReg;
    AscendC::MicroAPI::RegTensor<T> wTmpIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> dhwTmpIndexReg;
    AscendC::MicroAPI::RegTensor<T> remReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::MaskReg allMask = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::MaskReg allMaskU32 =
        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

    AscendC::MicroAPI::Div(dTmpIndexReg, argmaxReg, hwInputConstReg, allMask);
    AscendC::MicroAPI::Mul(remReg, dTmpIndexReg, hwInputConstReg, allMask);
    AscendC::MicroAPI::Sub(remReg, argmaxReg, remReg, allMask);
    AscendC::MicroAPI::Div(hTmpIndexReg, remReg, wInputConstReg, allMask);
    AscendC::MicroAPI::Mul(wTmpIndexReg, hTmpIndexReg, wInputConstReg, allMask);
    AscendC::MicroAPI::Sub(wTmpIndexReg, remReg, wTmpIndexReg, allMask);

    if constexpr (std::is_same<T, int64_t>::value) {
        AscendC::MicroAPI::Adds(tmpReg, dTmpIndexReg, T(-dStartCorner), allMask);
        AscendC::MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(dIndexReg, tmpReg, allMask);
        AscendC::MicroAPI::Pack((AscendC::MicroAPI::RegTensor<uint32_t>&)dIndexReg,
                                (AscendC::MicroAPI::RegTensor<int64_t>&)dIndexReg);
        AscendC::MicroAPI::Adds(tmpReg, hTmpIndexReg, T(-hStartCorner), allMask);
        AscendC::MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(hIndexReg, tmpReg, allMask);
        AscendC::MicroAPI::Pack((AscendC::MicroAPI::RegTensor<uint32_t>&)hIndexReg,
                                (AscendC::MicroAPI::RegTensor<int64_t>&)hIndexReg);
        AscendC::MicroAPI::Adds(tmpReg, wTmpIndexReg, T(-wStartCorner), allMask);
        AscendC::MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(wIndexReg, tmpReg, allMask);
        AscendC::MicroAPI::Pack((AscendC::MicroAPI::RegTensor<uint32_t>&)wIndexReg,
                                (AscendC::MicroAPI::RegTensor<int64_t>&)wIndexReg);
    } else {
        AscendC::MicroAPI::Adds(dIndexReg, dTmpIndexReg, T(-dStartCorner), allMask);
        AscendC::MicroAPI::Adds(hIndexReg, hTmpIndexReg, T(-hStartCorner), allMask);
        AscendC::MicroAPI::Adds(wIndexReg, wTmpIndexReg, T(-wStartCorner), allMask);
    }

    int32_t hwGradInputAligned = hGradInputActual * wGradInputAligned;
    AscendC::MicroAPI::Muls((AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, hIndexReg, T(wGradInputAligned),
                            allMaskU32);
    AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
                           (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, wIndexReg, allMaskU32);
    AscendC::MicroAPI::Adds((AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
                            (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, highOutputOffset, allMaskU32);
    AscendC::MicroAPI::Muls(dhwTmpIndexReg, dIndexReg, T(hwGradInputAligned), allMaskU32);
    AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
                           (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, dhwTmpIndexReg, allMaskU32);

    if constexpr (IS_MUL_NC == 1) {
        AscendC::MicroAPI::RegTensor<int32_t> highIncReg;
        AscendC::MicroAPI::Arange(highIncReg, 0);
        AscendC::MicroAPI::RegTensor<int32_t> constReg;
        AscendC::MicroAPI::Duplicate(constReg, highArgmaxPlaneActual);
        AscendC::MicroAPI::Div(highIncReg, highIncReg, constReg, allMaskU32);
        AscendC::MicroAPI::Muls(highIncReg, highIncReg, highOutputPlaneActual, allMaskU32);
        AscendC::MicroAPI::Add((AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
                               (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, highIncReg, allMaskU32);
    }
}

__aicore__ inline void FilterMask3D(MicroAPI::MaskReg& preg, MicroAPI::RegTensor<int32_t>& dIndexReg,
                                    MicroAPI::RegTensor<int32_t>& hIndexReg, MicroAPI::RegTensor<int32_t>& wIndexReg,
                                    MicroAPI::RegTensor<int32_t>& dMaxReg,
                                    MicroAPI::RegTensor<int32_t>& hMaxReg,
                                    MicroAPI::RegTensor<int32_t>& wMaxReg)
{
    AscendC::MicroAPI::MaskReg gtMask = AscendC::MicroAPI::CreateMask<int32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::MaskReg allMask = AscendC::MicroAPI::CreateMask<int32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
    AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GE>(gtMask, dIndexReg, zeroConstReg, gtMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GT>(gtMask, dMaxReg, dIndexReg, gtMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GE>(gtMask, hIndexReg, zeroConstReg, gtMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GT>(gtMask, hMaxReg, hIndexReg, gtMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GE>(gtMask, wIndexReg, zeroConstReg, gtMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GT>(gtMask, wMaxReg, wIndexReg, gtMask);
    AscendC::MicroAPI::MaskAnd(preg, preg, gtMask, allMask);
}

template <typename T>
__aicore__ inline void GenInitial1DIndices(MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(colGenRate), preg);
}

template <typename T>
__aicore__ inline void GenInitial2DIndices(MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate, int64_t rowGenRate,
                                           int64_t colNumAligned, int64_t fullBatchColNum)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum));
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Div(segmentScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentIncReg, T(colGenRate), preg);
    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(rowGenRate * colNumAligned), preg);
    AscendC::MicroAPI::Add(indexReg, segmentScalarReg, segmentIncReg, preg);
}

template <typename T>
__aicore__ inline void DhwGenInitial2DIndices(MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate, int64_t rowGenRate,
                                              int64_t colNumAligned, int64_t fullBatchColNum)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum));
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Div(segmentScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentIncReg, T(colGenRate), preg);
    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(rowGenRate * colNumAligned), preg);
    AscendC::MicroAPI::Add(indexReg, segmentScalarReg, segmentIncReg, preg);
}

template <typename T>
__aicore__ inline void DhwGen2DIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNumAligned)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(rowGenRate * colNumAligned), preg);
}

template <typename T>
__aicore__ inline void Gen2DIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNumAligned)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(rowGenRate * colNumAligned), preg);
}

template <typename T>
__aicore__ inline void GenInitial3DIndices(MicroAPI::RegTensor<T>& indexReg, int64_t dGenRate, int64_t rowGenRate,
                                           int64_t colGenRate, int64_t fullBatchRowNum, int64_t rowNumCount,
                                           int64_t fullBatchColNum, int64_t colNumAligned)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg2;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg2;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum * fullBatchRowNum));
    AscendC::MicroAPI::Div(segmentScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(fullBatchColNum * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);
    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(dGenRate * rowNumCount * colNumAligned), preg);

    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum));
    AscendC::MicroAPI::Div(segmentScalarReg2, segmentIncReg, constReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg2, segmentScalarReg2, T(fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg2, segmentIncReg, segmentIncReg2, preg);
    AscendC::MicroAPI::Muls(segmentIncReg2, segmentIncReg2, T(colGenRate), preg);

    AscendC::MicroAPI::Muls(segmentScalarReg2, segmentScalarReg2, T(rowGenRate * colNumAligned), preg);

    AscendC::MicroAPI::Add(indexReg, segmentIncReg2, segmentScalarReg2, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segmentScalarReg, preg);
}

template <typename T>
__aicore__ inline void Gen3DIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t dGenRate, int64_t rowGenRate,
                                     int64_t colNumAligned, int64_t fullBatchRowNum, int64_t rowNumCount)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg2;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg2;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

    AscendC::MicroAPI::Duplicate(constReg, T(1 * fullBatchRowNum));
    AscendC::MicroAPI::Div(segmentScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(1 * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);
    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(dGenRate * rowNumCount * colNumAligned), preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentIncReg, T(rowGenRate * colNumAligned), preg);
    AscendC::MicroAPI::Add(indexReg, segmentIncReg, segmentScalarReg, preg);
}

template <typename T>
__aicore__ inline void GenInitial3DHighIndices(MicroAPI::RegTensor<T>& indexReg, int64_t highStride,
                                               int64_t colGenRate, int64_t rowGenRate, int64_t colNumAligned,
                                               int64_t fullBatchColNum, int64_t fullBatchRowNum)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::RegTensor<T> highReg;
    AscendC::MicroAPI::RegTensor<T> hwReg;
    AscendC::MicroAPI::RegTensor<T> hReg;
    AscendC::MicroAPI::RegTensor<T> wReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    const uint64_t hStride = rowGenRate * colNumAligned;
    const uint64_t wStride = colGenRate;

    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum * fullBatchRowNum));
    AscendC::MicroAPI::Div(highReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, highReg, T(fullBatchColNum * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(hwReg, indexReg, tmpReg, preg);

    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum));
    AscendC::MicroAPI::Div(hReg, hwReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, hReg, T(fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(wReg, hwReg, tmpReg, preg);

    AscendC::MicroAPI::RegTensor<T> highPartReg;
    AscendC::MicroAPI::RegTensor<T> hPartReg;
    AscendC::MicroAPI::RegTensor<T> wPartReg;
    AscendC::MicroAPI::Muls(highPartReg, highReg, T(highStride), preg);
    AscendC::MicroAPI::Muls(hPartReg, hReg, T(hStride), preg);
    AscendC::MicroAPI::Muls(wPartReg, wReg, T(wStride), preg);

    AscendC::MicroAPI::Add(indexReg, highPartReg, hPartReg, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, wPartReg, preg);
}

template <typename T>
__aicore__ inline void Gen3DHighIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t highStride, int64_t rowGenRate,
                                         int64_t colNumAligned, int64_t fullBatchRowNum)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::RegTensor<T> highReg;
    AscendC::MicroAPI::RegTensor<T> hReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    const uint64_t hStride = rowGenRate * colNumAligned;

    AscendC::MicroAPI::Duplicate(constReg, T(1 * fullBatchRowNum));
    AscendC::MicroAPI::Div(highReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, highReg, T(1 * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(hReg, indexReg, tmpReg, preg);

    AscendC::MicroAPI::RegTensor<T> highPartReg;
    AscendC::MicroAPI::RegTensor<T> hPartReg;
    AscendC::MicroAPI::Muls(highPartReg, highReg, T(highStride), preg);
    AscendC::MicroAPI::Muls(hPartReg, hReg, T(hStride), preg);
    AscendC::MicroAPI::Add(indexReg, highPartReg, hPartReg, preg);
}

template <typename T>
__aicore__ inline void GenInitial4DIndices(MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate, int64_t rowGenRate,
                                           int64_t colNumAligned, int64_t fullBatchColNum, int64_t fullBatchRowNum,
                                           int64_t fullBatchDepthNum, int64_t depthStride, int64_t highStride)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

    AscendC::MicroAPI::RegTensor<T> highReg;
    AscendC::MicroAPI::RegTensor<T> dReg;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::RegTensor<T> dhwReg;
    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum * fullBatchRowNum * fullBatchDepthNum));
    AscendC::MicroAPI::Div(highReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(dReg, highReg, T(fullBatchColNum * fullBatchRowNum * fullBatchDepthNum), preg);
    AscendC::MicroAPI::Sub(dhwReg, indexReg, dReg, preg);

    AscendC::MicroAPI::RegTensor<T> hwReg;
    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchRowNum * fullBatchColNum));
    AscendC::MicroAPI::Div(dReg, dhwReg, constReg, preg);
    AscendC::MicroAPI::Muls(hwReg, dReg, T(fullBatchRowNum * fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(hwReg, dhwReg, hwReg, preg);

    AscendC::MicroAPI::RegTensor<T> hReg;
    AscendC::MicroAPI::RegTensor<T> wReg;
    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum));
    AscendC::MicroAPI::Div(hReg, hwReg, constReg, preg);
    AscendC::MicroAPI::Muls(wReg, hReg, T(fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(wReg, hwReg, wReg, preg);

    AscendC::MicroAPI::RegTensor<T> highPartReg;
    AscendC::MicroAPI::RegTensor<T> dPartReg;
    AscendC::MicroAPI::RegTensor<T> hPartReg;
    AscendC::MicroAPI::RegTensor<T> wPartReg;
    AscendC::MicroAPI::Muls(highPartReg, highReg, T(highStride), preg);
    AscendC::MicroAPI::Muls(dPartReg, dReg, T(depthStride), preg);
    AscendC::MicroAPI::Muls(hPartReg, hReg, T(rowGenRate * colNumAligned), preg);
    AscendC::MicroAPI::Muls(wPartReg, wReg, T(colGenRate), preg);
    AscendC::MicroAPI::Add(indexReg, highPartReg, dPartReg, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, hPartReg, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, wPartReg, preg);
}

template <typename T>
__aicore__ inline void Gen4DIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNumAligned,
                                     int64_t fullBatchRowNum, int64_t fullBatchDepthNum, int64_t depthStride,
                                     int64_t highStride)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::RegTensor<T> highReg;
    AscendC::MicroAPI::RegTensor<T> dReg;
    AscendC::MicroAPI::RegTensor<T> dhwReg;
    AscendC::MicroAPI::RegTensor<T> constReg;

    AscendC::MicroAPI::Duplicate(constReg, T(1 * fullBatchRowNum * fullBatchDepthNum));
    AscendC::MicroAPI::Div(highReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(dReg, highReg, T(1 * fullBatchRowNum * fullBatchDepthNum), preg);
    AscendC::MicroAPI::Sub(dhwReg, indexReg, dReg, preg);

    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::RegTensor<T> hReg;
    AscendC::MicroAPI::Duplicate(constReg, T(1 * fullBatchRowNum));
    AscendC::MicroAPI::Div(dReg, dhwReg, constReg, preg);
    AscendC::MicroAPI::Muls(tmpReg, dReg, T(1 * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(hReg, dhwReg, tmpReg, preg);

    AscendC::MicroAPI::RegTensor<T> highPartReg;
    AscendC::MicroAPI::RegTensor<T> dPartReg;
    AscendC::MicroAPI::RegTensor<T> hPartReg;
    AscendC::MicroAPI::Muls(highPartReg, highReg, T(highStride), preg);
    AscendC::MicroAPI::Muls(dPartReg, dReg, T(depthStride), preg);
    AscendC::MicroAPI::Muls(hPartReg, hReg, T(rowGenRate * colNumAligned), preg);
    AscendC::MicroAPI::Add(indexReg, highPartReg, dPartReg, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, hPartReg, preg);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void DoSingleNCNcdhw(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                       __local_mem__ T2* argmaxAddr, MicroAPI::RegTensor<uint32_t>& parallelRegIndex,
                                       uint32_t argmaxMaskCount, MicroAPI::RegTensor<T3>& hwInputConstReg,
                                       MicroAPI::RegTensor<T3>& wInputConstReg, int64_t dStartCorner,
                                       int64_t hStartCorner, int64_t wStartCorner, int32_t wGradInputAligned,
                                       int32_t highOutputOffset, int32_t hGradInputActual,
                                       MicroAPI::RegTensor<int32_t>& dMaxReg,
                                       MicroAPI::RegTensor<int32_t>& hMaxReg,
                                       MicroAPI::RegTensor<int32_t>& wMaxReg)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<T3> argmaxReg;
    AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;

    uint32_t maskT1 = argmaxMaskCount;
    uint32_t maskT2 = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    AscendC::MicroAPI::MaskReg pregT2 = GenT2Mask<T2, T3>(maskT2);

    GetConCurrentInput<T1, T2, T3>(argmaxReg, gradReg, gradAddr, argmaxAddr, parallelRegIndex, pregT1, pregT2);
    AdaptiveIndexConvNcdhw<T3>(argmaxReg, dIndexReg, hIndexReg, wIndexReg, hwInputConstReg, wInputConstReg,
                               dStartCorner, hStartCorner, wStartCorner, hGradInputActual, wGradInputAligned,
                               highOutputOffset, 0, 0);
    uint32_t argmaxMask = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregArgmax = AscendC::MicroAPI::UpdateMask<int32_t>(argmaxMask);
    if constexpr (IS_CHECK_RANGE == 1) {
        FilterMask3D(pregArgmax, dIndexReg, hIndexReg, wIndexReg, dMaxReg, hMaxReg, wMaxReg);
    }
    GradientAcc<T3>(yAddr, gradReg, argmaxReg, pregArgmax);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void DoMulNCNcdhw(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr,
                                    __local_mem__ T2* argmaxAddr, MicroAPI::RegTensor<uint32_t>& parallelRegIndex,
                                    uint32_t argmaxMaskCount, MicroAPI::RegTensor<T3>& hwInputConstReg,
                                    MicroAPI::RegTensor<T3>& wInputConstReg, int64_t dStartCorner,
                                    int64_t hStartCorner, int64_t wStartCorner, int32_t wGradInputAligned,
                                    int32_t highOutputOffset, int32_t hGradInputActual,
                                    MicroAPI::RegTensor<int32_t>& dMaxReg,
                                    MicroAPI::RegTensor<int32_t>& hMaxReg,
                                    MicroAPI::RegTensor<int32_t>& wMaxReg,
                                    int32_t highOutputPlaneActual, int32_t highArgmaxPlaneActual,
                                    __local_mem__ uint32_t* helpAddr)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<T3> argmaxReg;
    AscendC::MicroAPI::RegTensor<int32_t> dIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;

    uint32_t maskT1 = argmaxMaskCount;
    uint32_t maskT2 = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    AscendC::MicroAPI::MaskReg pregT2 = GenT2Mask<T2, T3>(maskT2);

    GetConCurrentInput<T1, T2, T3>(argmaxReg, gradReg, gradAddr, argmaxAddr, parallelRegIndex, pregT1, pregT2);
    AdaptiveIndexConvNcdhw<T3, 1>(argmaxReg, dIndexReg, hIndexReg, wIndexReg, hwInputConstReg, wInputConstReg,
                                  dStartCorner, hStartCorner, wStartCorner, hGradInputActual, wGradInputAligned,
                                  highOutputOffset, highOutputPlaneActual, highArgmaxPlaneActual);

    uint32_t argmaxMask = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregArgmax = AscendC::MicroAPI::UpdateMask<int32_t>(argmaxMask);
    if constexpr (IS_CHECK_RANGE == 1) {
        FilterMask3D(pregArgmax, dIndexReg, hIndexReg, wIndexReg, dMaxReg, hMaxReg, wMaxReg);
    }
    GradientAcc<T3>(yAddr, gradReg, argmaxReg, pregArgmax);
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
class AdaptiveMaxPool3dGradNCDHWSimdKernel {
public:
    __aicore__ inline AdaptiveMaxPool3dGradNCDHWSimdKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR grad, GM_ADDR argmax, GM_ADDR y,
                                GM_ADDR usrWorkspace, TPipe& pipeIn,
                                const AdaptiveMaxPool3dNCDHWSimdTilingDataV35& tilingData);
    __aicore__ inline void ParseTilingData(
        const AdaptiveMaxPool3dNCDHWSimdTilingDataV35& tilingData);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void singleLineProcessVF(__local_mem__ computeType* yAddr, __local_mem__ T* gradAddr,
                                               __local_mem__ INDEX* argmaxAddr);
    __aicore__ inline void multipleLineHwProcessVF(__local_mem__ computeType* yAddr, __local_mem__ T* gradAddr,
                                                   __local_mem__ INDEX* argmaxAddr);
    __aicore__ inline void multipleLineDhwProcessVF(__local_mem__ computeType* yAddr, __local_mem__ T* gradAddr,
                                                    __local_mem__ INDEX* argmaxAddr);
    __aicore__ inline void multipleLineProcessVF2(__local_mem__ computeType* yAddr, __local_mem__ T* gradAddr,
                                                  __local_mem__ INDEX* argmaxAddr, __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void CopyOut();

    TPipe pipe_;
    TQue<QuePosition::VECIN, SIMD_BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECIN, SIMD_BUFFER_NUM> argmaxQue_;
    TQue<QuePosition::VECOUT, 1> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;

    GlobalTensor<T> gradGm_;
    GlobalTensor<INDEX> argmaxGm_;
    GlobalTensor<T> yGm_;

    uint32_t blockIdx_ = 0;

    int64_t dInput_ = 1;
    int64_t hInput_ = 1;
    int64_t wInput_ = 1;
    int64_t dOutput_ = 1;
    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;

    int64_t highAxisInner_ = 1;
    int64_t highAxisTail_ = 1;
    int64_t highAxisOuter_ = 1;
    int64_t highAxisActual_ = 1;

    int64_t dOutputInner_ = 1;
    int64_t dOutputTail_ = 1;
    int64_t dOutputOuter_ = 1;
    int64_t dOutputActual_ = 1;

    int64_t hOutputInner_ = 1;
    int64_t hOutputTail_ = 1;
    int64_t hOutputOuter_ = 1;
    int64_t hOutputActual_ = 1;

    int64_t wOutputInner_ = 1;
    int64_t wOutputTail_ = 1;
    int64_t wOutputOuter_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t wOutputAligned_ = 1;

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t curCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;

    int64_t outputBufferSize_ = 1;
    int64_t gradBufferSize_ = 1;
    int64_t argmaxBufferSize_ = 1;

    int64_t highAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;

    int64_t dGradInputActual_ = 0;
    int64_t hGradInputActual_ = 0;
    int64_t wGradInputActual_ = 0;
    int64_t wGradInputAligned_ = 0;

    int64_t gradInputPlaneSize_ = 0;

    int64_t dStLeftCornerIdx = 0;
    int64_t hStLeftCornerIdx = 0;
    int64_t wStLeftCornerIdx = 0;
    int64_t dEndRightCornerIdx = 0;
    int64_t hEndRightCornerIdx = 0;
    int64_t wEndRightCornerIdx = 0;

    int64_t isOverLap_ = 0;

    uint32_t wProBatchSize_ = 1;
    uint32_t hProBatchSize_ = 1;
    uint32_t dProBatchSize_ = 1;
    uint32_t curWProBatchSize_ = 1;
    uint32_t curHProBatchSize_ = 1;
    uint32_t curDProBatchSize_ = 1;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();

    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK =
        BLOCK_SIZE / sizeof(T) >= BLOCK_SIZE / sizeof(INDEX) ? BLOCK_SIZE / sizeof(T) : BLOCK_SIZE / sizeof(INDEX);
};

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::ParseTilingData(
    const AdaptiveMaxPool3dNCDHWSimdTilingDataV35& tilingData)
{
    dInput_ = tilingData.dInput;
    hInput_ = tilingData.hInput;
    wInput_ = tilingData.wInput;
    dOutput_ = tilingData.dOutput;
    hOutput_ = tilingData.hOutput;
    wOutput_ = tilingData.wOutput;

    highAxisInner_ = tilingData.highAxisInner;
    highAxisTail_ = tilingData.highAxisTail;
    highAxisOuter_ = tilingData.highAxisOuter;

    dOutputInner_ = tilingData.dOutputInner;
    dOutputTail_ = tilingData.dOutputTail;
    dOutputOuter_ = tilingData.dOutputOuter;

    hOutputInner_ = tilingData.hOutputInner;
    hOutputTail_ = tilingData.hOutputTail;
    hOutputOuter_ = tilingData.hOutputOuter;

    wOutputInner_ = tilingData.wOutputInner;
    wOutputTail_ = tilingData.wOutputTail;
    wOutputOuter_ = tilingData.wOutputOuter;

    normalCoreProcessNum_ = tilingData.normalCoreProcessNum;
    tailCoreProcessNum_ = tilingData.tailCoreProcessNum;
    usedCoreNum_ = tilingData.usedCoreNum;

    outputBufferSize_ = tilingData.outputBufferSize;
    gradBufferSize_ = tilingData.gradBufferSize;
    isOverLap_ = tilingData.isOverLap;

    wProBatchSize_ = tilingData.wProBatchSize;
    hProBatchSize_ = tilingData.hProBatchSize;
    dProBatchSize_ = tilingData.dProBatchSize;
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::Init(
    GM_ADDR x, GM_ADDR grad, GM_ADDR argmax, GM_ADDR y, GM_ADDR usrWorkspace,
    TPipe& pipeIn,
    const AdaptiveMaxPool3dNCDHWSimdTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    gradInputPlaneSize_ = dInput_ * hInput_ * wInput_;
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;
    gradGm_.SetGlobalBuffer((__gm__ T*)grad);
    argmaxGm_.SetGlobalBuffer((__gm__ INDEX*)argmax);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    if (blockIdx_ == 0) {
        int64_t totalOutputSize = highAxisOuter_ * highAxisInner_ * gradInputPlaneSize_;
        InitGlobalMemory(yGm_, totalOutputSize, (T)0);
    }
    SyncAll();

    pipe_ = pipeIn;
    pipe_.InitBuffer(outputQue_, 1, outputBufferSize_);
    pipe_.InitBuffer(gradQue_, SIMD_BUFFER_NUM, gradBufferSize_);

    int64_t indexBytes = sizeof(INDEX);
    argmaxBufferSize_ = gradBufferSize_ / sizeof(T) * indexBytes;
    pipe_.InitBuffer(argmaxQue_, SIMD_BUFFER_NUM, argmaxBufferSize_);
    pipe_.InitBuffer(helpBuf_, V_REG_SIZE * INDEX_EIGHT);
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;
    highAxisIndex_ = baseBlockIdx / (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = highAxisIndex_ == (highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_;
    int64_t tempTail = baseBlockIdx % (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    dAxisIndex_ = tempTail / (hOutputOuter_ * wOutputOuter_);
    dOutputActual_ = dAxisIndex_ == (dOutputOuter_ - 1) ? dOutputTail_ : dOutputInner_;
    int64_t tempTail2 = tempTail % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempTail2 / wOutputOuter_;
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;
    wAxisIndex_ = tempTail2 % wOutputOuter_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;

    wOutputAligned_ =
        (wOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;

    dStLeftCornerIdx = GetStartFromOutputInputSize(dAxisIndex_ * dOutputInner_, dInput_, dOutput_);
    hStLeftCornerIdx = GetStartFromOutputInputSize(hAxisIndex_ * hOutputInner_, hInput_, hOutput_);
    wStLeftCornerIdx = GetStartFromOutputInputSize(wAxisIndex_ * wOutputInner_, wInput_, wOutput_);
    dEndRightCornerIdx = GetEndFromOutputInputSize(dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dInput_, dOutput_);
    hEndRightCornerIdx = GetEndFromOutputInputSize(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hInput_, hOutput_);
    wEndRightCornerIdx = GetEndFromOutputInputSize(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wInput_, wOutput_);

    wGradInputActual_ = wEndRightCornerIdx - wStLeftCornerIdx;
    hGradInputActual_ = hEndRightCornerIdx - hStLeftCornerIdx;
    dGradInputActual_ = dEndRightCornerIdx - dStLeftCornerIdx;
    wGradInputAligned_ =
        (wGradInputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;

    curWProBatchSize_ = wProBatchSize_ > static_cast<uint32_t>(wOutputActual_) ? static_cast<uint32_t>(wOutputActual_) : wProBatchSize_;
    curHProBatchSize_ = hProBatchSize_ > static_cast<uint32_t>(hOutputActual_) ? static_cast<uint32_t>(hOutputActual_) : hProBatchSize_;
    curDProBatchSize_ = dProBatchSize_ > static_cast<uint32_t>(dOutputActual_) ? static_cast<uint32_t>(dOutputActual_) : dProBatchSize_;
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::CopyIn()
{
    LocalTensor<T> gradLocal = gradQue_.AllocTensor<T>();
    LocalTensor<INDEX> argmaxLocal = argmaxQue_.AllocTensor<INDEX>();

    int64_t gradOutputGmOffset = highAxisIndex_ * highAxisInner_ * dOutput_ * hOutput_ * wOutput_ +
                                  dAxisIndex_ * dOutputInner_ * hOutput_ * wOutput_ +
                                  hAxisIndex_ * hOutputInner_ * wOutput_ +
                                  wAxisIndex_ * wOutputInner_;

    DataCopyPadExtParams<T> paramsT1 = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = dOutputActual_;
    loopModeParamsT1.loop2Size = highAxisActual_;
    loopModeParamsT1.loop1SrcStride = hOutput_ * wOutput_ * sizeof(T);
    loopModeParamsT1.loop2SrcStride = dOutput_ * hOutput_ * wOutput_ * sizeof(T);
    loopModeParamsT1.loop1DstStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParamsT1.loop2DstStride = dOutputActual_ * hOutputActual_ * wOutputAligned_ * sizeof(T);

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyInParamT1 = {
        static_cast<uint16_t>(hOutputActual_),
        static_cast<uint32_t>(wOutputActual_ * sizeof(T)),
        static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T)),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(gradLocal, gradGm_[gradOutputGmOffset], copyInParamT1, paramsT1);

    DataCopyPadExtParams<INDEX> paramsT2 = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT2;
    loopModeParamsT2.loop1Size = dOutputActual_;
    loopModeParamsT2.loop2Size = highAxisActual_;
    loopModeParamsT2.loop1SrcStride = hOutput_ * wOutput_ * sizeof(INDEX);
    loopModeParamsT2.loop2SrcStride = dOutput_ * hOutput_ * wOutput_ * sizeof(INDEX);
    loopModeParamsT2.loop1DstStride = hOutputActual_ * wOutputAligned_ * sizeof(INDEX);
    loopModeParamsT2.loop2DstStride = dOutputActual_ * hOutputActual_ * wOutputAligned_ * sizeof(INDEX);

    uint32_t dstStrideT2 = (wOutputAligned_ - wOutputActual_) * sizeof(INDEX) / BLOCK_SIZE;
    SetLoopModePara(loopModeParamsT2, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyInParamT2 = {
        static_cast<uint16_t>(hOutputActual_),
        static_cast<uint32_t>(wOutputActual_ * sizeof(INDEX)),
        static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(INDEX)),
        static_cast<uint32_t>(dstStrideT2), static_cast<uint32_t>(0)};
    DataCopyPad(argmaxLocal, argmaxGm_[gradOutputGmOffset], copyInParamT2, paramsT2);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    gradQue_.EnQue(gradLocal);
    argmaxQue_.EnQue(argmaxLocal);
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::singleLineProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T* gradAddr, __local_mem__ INDEX* argmaxAddr)
{
    int64_t wInput = wInput_;
    int64_t hInput = hInput_;
    int64_t wGradInputAligned = wGradInputAligned_;
    int64_t wGradInputActual = wGradInputActual_;
    int64_t hGradInputActual = hGradInputActual_;
    int64_t dGradInputActual = dGradInputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);

    int64_t dStartCorner = dStLeftCornerIdx;
    int64_t hStartCorner = hStLeftCornerIdx;
    int64_t wStartCorner = wStLeftCornerIdx;

    using T3 = typename std::conditional<std::is_same<INDEX, int64_t>::value, int64_t, int32_t>::type;

    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint32_t wFullBatchCount = wOutputActual / wProBatchSize;
    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(INDEX);
    uint16_t repeatimes = wFullBatchCount / computeSizeT2;
    uint16_t wRemain = wOutputActual - repeatimes * wProBatchSize * computeSizeT2;
    uint32_t wRemainBatchCount = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain % wProBatchSize;
    uint32_t one = 1;
    uint32_t all = computeSizeT2;

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * dOutputActual * hOutputActual * wOutputAligned;
        uint32_t highOutputOffset = highIdx * dGradInputActual * hGradInputActual * wGradInputAligned;
        for (uint16_t dIdx = 0; dIdx < dOutputActual; dIdx++) {
            uint32_t dArgmaxOffset = dIdx * hOutputActual * wOutputAligned;
            for (uint16_t hIdx = 0; hIdx < hOutputActual; hIdx++) {
                {
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                        }

                        AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                        AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                        AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                        AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));

                        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

                        GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);

                        for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                                uint32_t offset = (wBatchIdx + wRepeatIdx * computeSizeT2 * wProBatchSize +
                                    hIdx * wOutputAligned + dArgmaxOffset + highArgmaxOffset);
                                AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                                DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, all, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                            }
                        }
                    }
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                        }

                        AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                        AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                        AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                        AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));

                        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

                        GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);

                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t offset = (wBatchIdx + repeatimes * computeSizeT2 * wProBatchSize +
                                hIdx * wOutputAligned + dArgmaxOffset + highArgmaxOffset);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, wRemainBatchCount, hwInputConstReg,
                                wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t offset = (wBatchIdx + wRemainBatchCount * wProBatchSize +
                                repeatimes * computeSizeT2 * wProBatchSize +
                                hIdx * wOutputAligned + dArgmaxOffset + highArgmaxOffset);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, one, hwInputConstReg,
                                wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                        }
                    }
                }
            }
        }
    }
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::multipleLineHwProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T* gradAddr, __local_mem__ INDEX* argmaxAddr)
{
    int64_t wInput = wInput_;
    int64_t hInput = hInput_;
    int64_t wGradInputAligned = wGradInputAligned_;
    int64_t wGradInputActual = wGradInputActual_;
    int64_t hGradInputActual = hGradInputActual_;
    int64_t dGradInputActual = dGradInputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);

    int64_t dStartCorner = dStLeftCornerIdx;
    int64_t hStartCorner = hStLeftCornerIdx;
    int64_t wStartCorner = wStLeftCornerIdx;

    using T3 = typename std::conditional<std::is_same<INDEX, int64_t>::value, int64_t, int32_t>::type;

    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);

    uint16_t hFullBatchCount = hOutputActual / hProBatchSize;
    uint32_t wFullBatchCount = wOutputActual / wProBatchSize;
    uint16_t wRemainTail = wOutputActual % wProBatchSize;
    uint16_t hConcurrentCount = V_REG_SIZE / (wFullBatchCount * sizeof(INDEX));

    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hOutputActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;

    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint32_t blockOne = 1 * hConcurrentCount;
    uint32_t remainBatchOne = 1 * hRemainBatchCount;
    uint32_t remainTailOne = 1;
    uint32_t maskBlock = wFullBatchCount * hConcurrentCount;
    uint32_t maskRemainBatch = wFullBatchCount * hRemainBatchCount;
    uint32_t maskRemainTail = wFullBatchCount;

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * dOutputActual * hOutputActual * wOutputAligned;
        uint32_t highOutputOffset = highIdx * dGradInputActual * hGradInputActual * wGradInputAligned;
        for (uint16_t dIdx = 0; dIdx < dOutputActual; dIdx++) {
            uint32_t dArgmaxOffset = dIdx * hOutputActual * wOutputAligned;
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                    AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                }

                AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));

                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                DhwGenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                                    wOutputAligned, wFullBatchCount);
                DhwGen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wOutputAligned);

                for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t offset = (dArgmaxOffset + highArgmaxOffset + wBatchIdx + hProBatchIdx * wOutputAligned +
                                        hIdx * wOutputAligned * hProBatchSize * hConcurrentCount);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                            DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, maskBlock, hwInputConstReg,
                                wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wOutputAligned +
                                        hIdx * wOutputAligned * hProBatchSize * hConcurrentCount + dArgmaxOffset + highArgmaxOffset);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                            DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, blockOne, hwInputConstReg,
                                wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                        }
                    }
                }
            }

            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                    AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                }

                AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));

                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                DhwGenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                                    wOutputAligned, wFullBatchCount);
                DhwGen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wOutputAligned);
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t offset =
                            (wBatchIdx + hProBatchIdx * wOutputAligned +
                            blockConcurrentCount * hConcurrentCount * hProBatchSize * wOutputAligned + dArgmaxOffset + highArgmaxOffset);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, maskRemainBatch, hwInputConstReg,
                            wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                            highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t offset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wOutputAligned +
                            blockConcurrentCount * hConcurrentCount * hProBatchSize * wOutputAligned + dArgmaxOffset + highArgmaxOffset);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, remainBatchOne, hwInputConstReg,
                            wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                            highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                }
            }
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                    AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                }
                AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));

                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                DhwGenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                                    wOutputAligned, wFullBatchCount);
                DhwGen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wOutputAligned);
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t offset =
                            (wBatchIdx + hProBatchIdx * wOutputAligned +
                            hRemainBatchCount * hProBatchSize * wOutputAligned +
                            blockConcurrentCount * hConcurrentCount * hProBatchSize * wOutputAligned + dArgmaxOffset + highArgmaxOffset);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, maskRemainTail, hwInputConstReg,
                            wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                            highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t offset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wOutputAligned +
                            hRemainBatchCount * hProBatchSize * wOutputAligned +
                            blockConcurrentCount * hConcurrentCount * hProBatchSize * wOutputAligned + dArgmaxOffset + highArgmaxOffset);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, remainTailOne, hwInputConstReg,
                            wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                            highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                }
            }
        }
    }
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::multipleLineDhwProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T* gradAddr, __local_mem__ INDEX* argmaxAddr)
{
    int64_t wInput = wInput_;
    int64_t hInput = hInput_;
    int64_t wGradInputAligned = wGradInputAligned_;
    int64_t wGradInputActual = wGradInputActual_;
    int64_t hGradInputActual = hGradInputActual_;
    int64_t dGradInputActual = dGradInputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);

    int64_t dStartCorner = dStLeftCornerIdx;
    int64_t hStartCorner = hStLeftCornerIdx;
    int64_t wStartCorner = wStLeftCornerIdx;

    using T3 = typename std::conditional<std::is_same<INDEX, int64_t>::value, int64_t, int32_t>::type;

    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);
    uint16_t dProBatchSize = static_cast<uint16_t>(curDProBatchSize_);

    uint16_t hFullBatchCount = hOutputActual / hProBatchSize;
    uint32_t wFullBatchCount = wOutputActual / wProBatchSize;
    uint16_t wRemainTail = wOutputActual % wProBatchSize;
    uint32_t hwFullBatchCount = wFullBatchCount * hFullBatchCount;

    uint16_t hwConcurrentCount = V_REG_SIZE / (hwFullBatchCount * sizeof(INDEX));

    uint16_t dFullBatchCount = dOutputActual / dProBatchSize;
    uint16_t dBlockConcurrentCount = dFullBatchCount / hwConcurrentCount;

    uint16_t dRemain = dOutputActual - dBlockConcurrentCount * hwConcurrentCount * dProBatchSize;

    uint16_t dRemainBatchCount = dRemain / dProBatchSize;
    uint16_t dRemainTail = dRemain - dRemainBatchCount * dProBatchSize;

    uint16_t hRemainTail = hOutputActual - hFullBatchCount * hProBatchSize;

    uint32_t mask0 = hwConcurrentCount * hwFullBatchCount;
    uint32_t mask1 = hwConcurrentCount * hFullBatchCount * 1;
    uint32_t mask2 = hwConcurrentCount * 1 * wFullBatchCount;
    uint32_t mask3 = hwConcurrentCount * 1 * 1;

    uint32_t mask4 = dRemainBatchCount * hwFullBatchCount;
    uint32_t mask5 = dRemainBatchCount * hFullBatchCount * 1;
    uint32_t mask6 = dRemainBatchCount * 1 * wFullBatchCount;
    uint32_t mask7 = dRemainBatchCount * 1 * 1;

    uint32_t mask8 = 1 * hwFullBatchCount;
    uint32_t mask9 = 1 * hFullBatchCount * 1;
    uint32_t mask10 = 1 * 1 * wFullBatchCount;
    uint32_t mask11 = 1 * 1 * 1;

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * dOutputActual * hOutputActual * wOutputAligned;
        uint32_t highOutputOffset = highIdx * dGradInputActual * hGradInputActual * wGradInputAligned;
        for (uint16_t dIdx = 0; dIdx < dBlockConcurrentCount; dIdx++) {
            for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                    }
                    AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                    AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                    AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                    AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexDw;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOneDw;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, dProBatchSize, hProBatchSize, wProBatchSize,
                                        hFullBatchCount, hOutputActual, wFullBatchCount, wOutputAligned);
                    Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, dProBatchSize, hProBatchSize, wOutputAligned,
                                        hFullBatchCount, hOutputActual);
                    GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexDw, dProBatchSize, hProBatchSize, wProBatchSize,
                                                1, hOutputActual, wFullBatchCount, wOutputAligned);
                    Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOneDw, dProBatchSize, hProBatchSize, wOutputAligned,
                                        1, hOutputActual);
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t offset = (wBatchIdx
                                        + hProBatchIdx * wOutputAligned
                                        + dProBatchIdx * hOutputActual * wOutputAligned
                                        + dIdx * dProBatchSize * hOutputActual * wOutputAligned * hwConcurrentCount
                                        + highArgmaxOffset);

                                AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                                DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                        }

                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                        + hProBatchIdx * wOutputAligned
                                        + dProBatchIdx * hOutputActual * wOutputAligned
                                        + dIdx * dProBatchSize * hOutputActual * wOutputAligned * hwConcurrentCount
                                        + highArgmaxOffset);

                            AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);
                            DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                        }
                    }
                }

                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                    }
                    AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                    AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                    AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                    AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexDw;
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOneDw;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, dProBatchSize, hProBatchSize, wProBatchSize,
                                        hFullBatchCount, hOutputActual, wFullBatchCount, wOutputAligned);
                    Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, dProBatchSize, hProBatchSize, wOutputAligned,
                                hFullBatchCount, hOutputActual);
                    GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexDw, dProBatchSize, hProBatchSize, wProBatchSize,
                                        1, hOutputActual, wFullBatchCount, wOutputAligned);
                    Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOneDw, dProBatchSize, hProBatchSize, wOutputAligned,
                                1, hOutputActual);
                    for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t offset = (wBatchIdx
                                        + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wOutputAligned
                                        + dProBatchIdx * hOutputActual * wOutputAligned
                                        + dIdx * dProBatchSize * hOutputActual * wOutputAligned * hwConcurrentCount
                                        + highArgmaxOffset);

                            AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexDw, offset, allMaskU32);
                            DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                        }
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                            uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                        + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wOutputAligned
                                        + dProBatchIdx * hOutputActual * wOutputAligned
                                        + dIdx * dProBatchSize * hOutputActual * wOutputAligned * hwConcurrentCount
                                        + highArgmaxOffset);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOneDw, offset, allMaskU32);
                            DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask3, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                        }
                    }
                }
            }
        }

        for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                    AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                }
                AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexDw;
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOneDw;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, dProBatchSize, hProBatchSize, wProBatchSize,
                                    hFullBatchCount, hOutputActual, wFullBatchCount, wOutputAligned);
                Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, dProBatchSize, hProBatchSize, wOutputAligned,
                            hFullBatchCount, hOutputActual);
                GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexDw, dProBatchSize, hProBatchSize, wProBatchSize,
                                    1, hOutputActual, wFullBatchCount, wOutputAligned);
                Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOneDw, dProBatchSize, hProBatchSize, wOutputAligned,
                                   1, hOutputActual);
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t offset = (wBatchIdx
                                    + hProBatchIdx * wOutputAligned
                                    + dProBatchIdx * hOutputActual * wOutputAligned
                                    + (dBlockConcurrentCount * hwConcurrentCount) * dProBatchSize * hOutputActual * wOutputAligned
                                    + highArgmaxOffset);

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask4, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                    + hProBatchIdx * wOutputAligned
                                    + dProBatchIdx * hOutputActual * wOutputAligned
                                    + (dBlockConcurrentCount * hwConcurrentCount) * dProBatchSize * hOutputActual * wOutputAligned
                                    + highArgmaxOffset);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask5, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                }
            }
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                    AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                }
                AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexDw;
                AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOneDw;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, dProBatchSize, hProBatchSize, wProBatchSize,
                                    hFullBatchCount, hOutputActual, wFullBatchCount, wOutputAligned);
                Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, dProBatchSize, hProBatchSize, wOutputAligned,
                            hFullBatchCount, hOutputActual);
                GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexDw, dProBatchSize, hProBatchSize, wProBatchSize,
                                    1, hOutputActual, wFullBatchCount, wOutputAligned);
                Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOneDw, dProBatchSize, hProBatchSize, wOutputAligned,
                                    1, hOutputActual);
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t offset = (wBatchIdx
                                    + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wOutputAligned
                                    + dProBatchIdx * hOutputActual * wOutputAligned
                                    + (dBlockConcurrentCount * hwConcurrentCount) * dProBatchSize * hOutputActual * wOutputAligned
                                    + highArgmaxOffset);

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexDw, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask6, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                    + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wOutputAligned
                                    + dProBatchIdx * hOutputActual * wOutputAligned
                                    + (dBlockConcurrentCount * hwConcurrentCount) * dProBatchSize * hOutputActual * wOutputAligned
                                    + highArgmaxOffset);

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOneDw, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask7, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                }
            }
        }
        for (uint16_t dProBatchIdx = 0; dProBatchIdx < dRemainTail; dProBatchIdx++) {
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                    AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                }
                AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));
                AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                DhwGenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, hProBatchSize,
                                    wOutputAligned, wFullBatchCount);
                DhwGen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndexOne, hProBatchSize, wOutputAligned);
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t offset = (wBatchIdx
                                    + hProBatchIdx * wOutputAligned
                                    + dProBatchIdx * hOutputActual * wOutputAligned
                                    + (dRemainBatchCount + dBlockConcurrentCount * hwConcurrentCount) * dProBatchSize * hOutputActual * wOutputAligned
                                    + highArgmaxOffset);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask8, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                    + hProBatchIdx * wOutputAligned
                                    + dProBatchIdx * hOutputActual * wOutputAligned
                                    + (dRemainBatchCount + dBlockConcurrentCount * hwConcurrentCount) * dProBatchSize * hOutputActual * wOutputAligned
                                    + highArgmaxOffset);

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask9, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                }
            }
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                    AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                }
                AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(hInput * wInput));
                AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                DhwGenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, hProBatchSize,
                                    wOutputAligned, wFullBatchCount);
                DhwGen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndexOne, hProBatchSize, wOutputAligned);
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t offset = (wBatchIdx
                                    + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wOutputAligned
                                    + dProBatchIdx * hOutputActual * wOutputAligned
                                    + (dRemainBatchCount + dBlockConcurrentCount * hwConcurrentCount) * dProBatchSize * hOutputActual * wOutputAligned
                                    + highArgmaxOffset);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask10, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                    + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wOutputAligned
                                    + dProBatchIdx * hOutputActual * wOutputAligned
                                    + (dRemainBatchCount + dBlockConcurrentCount * hwConcurrentCount) * dProBatchSize * hOutputActual * wOutputAligned
                                    + highArgmaxOffset);

                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);
                        DoSingleNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(
                                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask11, hwInputConstReg,
                                    wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned,
                                    highOutputOffset, hGradInputActual, dMaxReg, hMaxReg, wMaxReg);
                    }
                }
            }
         }
    }
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::multipleLineProcessVF2(
    __local_mem__ computeType* yAddr, __local_mem__ T* gradAddr, __local_mem__ INDEX* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    int64_t wInput = wInput_;
    int64_t hInput = hInput_;
    int64_t wGradInputAligned = wGradInputAligned_;
    int64_t wGradInputActual = wGradInputActual_;
    int64_t hGradInputActual = hGradInputActual_;
    int64_t dGradInputActual = dGradInputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;
    int64_t dOutputActual = dOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t highAxisActual = highAxisActual_;

    int64_t dStartCorner = dStLeftCornerIdx;
    int64_t hStartCorner = hStLeftCornerIdx;
    int64_t wStartCorner = wStLeftCornerIdx;

    using T3 = typename std::conditional<std::is_same<INDEX, int64_t>::value, int64_t, int32_t>::type;

    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);
    uint16_t dProBatchSize = static_cast<uint16_t>(curDProBatchSize_);

    uint32_t wFullBatchCount = wOutputActual / wProBatchSize;
    uint16_t wRemainTail = wOutputActual % wProBatchSize;
    uint32_t dFullBatchCount = dOutputActual / dProBatchSize;
    uint16_t dRemainTail = dOutputActual % dProBatchSize;
    uint32_t hFullBatchCount = hOutputActual / hProBatchSize;
    uint16_t hRemainTail = hOutputActual % hProBatchSize;
    uint32_t dhwFullBatchCount = wFullBatchCount * hFullBatchCount * dFullBatchCount;
    uint16_t highConcurrentCount = V_REG_SIZE / (dhwFullBatchCount * sizeof(INDEX));
    uint16_t highBlockConcurrentCount = highAxisActual / highConcurrentCount;
    uint16_t highBlockRemainTail = highAxisActual - highBlockConcurrentCount * highConcurrentCount;
    int64_t depthStride = hOutputActual * wOutputAligned * dProBatchSize;
    int64_t highStride = dOutputActual * hOutputActual * wOutputAligned;
    int32_t highOutputPlaneActual = dGradInputActual * hGradInputActual * wGradInputAligned;

    uint32_t mask0 = highConcurrentCount * dFullBatchCount * hFullBatchCount * wFullBatchCount;
    uint32_t mask1 = highConcurrentCount * dFullBatchCount * hFullBatchCount;
    uint32_t mask2 = highConcurrentCount * dFullBatchCount * wFullBatchCount;
    uint32_t mask3 = highConcurrentCount * dFullBatchCount;
    uint32_t mask4 = highConcurrentCount * hFullBatchCount * wFullBatchCount;
    uint32_t mask5 = highConcurrentCount * hFullBatchCount;
    uint32_t mask6 = highConcurrentCount * wFullBatchCount;
    uint32_t mask7 = highConcurrentCount;
    uint32_t mask8 = highBlockRemainTail * dFullBatchCount * hFullBatchCount * wFullBatchCount;
    uint32_t mask9 = highBlockRemainTail * dFullBatchCount * hFullBatchCount;
    uint32_t mask10 = highBlockRemainTail * dFullBatchCount * wFullBatchCount;
    uint32_t mask11 = highBlockRemainTail * dFullBatchCount;
    uint32_t mask12 = highBlockRemainTail * hFullBatchCount * wFullBatchCount;
    uint32_t mask13 = highBlockRemainTail * hFullBatchCount;
    uint32_t mask14 = highBlockRemainTail * wFullBatchCount;
    uint32_t mask15 = highBlockRemainTail;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexDW;
        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOneHD;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
        GenInitial4DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial4DRegIndex, wProBatchSize, hProBatchSize,
                            wOutputAligned, wFullBatchCount, hFullBatchCount, dFullBatchCount, depthStride, highStride);
        Gen4DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial4DRegIndexOne, hProBatchSize, wOutputAligned,
                      hFullBatchCount, dFullBatchCount, depthStride, highStride);
        GenInitial4DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial4DRegIndexDW, wProBatchSize, hProBatchSize,
                            wOutputAligned, wFullBatchCount, 1, dFullBatchCount, depthStride, highStride);
        Gen4DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial4DRegIndexOneHD, hProBatchSize, wOutputAligned,
                      1, dFullBatchCount, depthStride, highStride);
        GenInitial3DHighIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, highStride, wProBatchSize, hProBatchSize,
                            wOutputAligned, wFullBatchCount, hFullBatchCount);
        Gen3DHighIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, highStride, hProBatchSize, wOutputAligned,
                      hFullBatchCount);
        GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, dOutputActual * hOutputActual,
                            wOutputAligned, wFullBatchCount);
        Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndexOne, dOutputActual * hOutputActual, wOutputAligned);
        AscendC::MicroAPI::MaskReg allMask =
        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initial4DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initial4DRegIndexOne, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t), initial3DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t), initial3DRegIndexOne, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_FIVE * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndexOne, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_SIX * V_REG_SIZE / sizeof(uint32_t), initial4DRegIndexDW, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_SEVEN * V_REG_SIZE / sizeof(uint32_t), initial4DRegIndexOneHD, allMask);
    }

    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * dGradInputActual * hGradInputActual * wGradInputAligned;
        for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    uint32_t offset = (wBatchIdx + hProBatchIdx * wOutputAligned + dProBatchIdx * hOutputActual * wOutputAligned + highArgmaxOffset);
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                        AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                        AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                        AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial4DRegIndex, helpAddr);
                    
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndex, offset, allMaskU32);
                        DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                                hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, dFullBatchCount * hFullBatchCount * wFullBatchCount, helpAddr);
                    }
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wOutputAligned + dProBatchIdx * hOutputActual * wOutputAligned + highArgmaxOffset);
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOne;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                        AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                        AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                        AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial4DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));
                    
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexOne, offset, allMaskU32);
                        DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                                hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, dFullBatchCount * hFullBatchCount, helpAddr);
                    }
                }
            }
        }
    }

    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * dGradInputActual * hGradInputActual * wGradInputAligned;
        for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
            for (uint16_t hTailIdx = 0; hTailIdx < hRemainTail; hTailIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    uint32_t offset = (wBatchIdx + (hProBatchSize * hFullBatchCount + hTailIdx) * wOutputAligned + dProBatchIdx * hOutputActual * wOutputAligned + highArgmaxOffset);
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexDW;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                        AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                        AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                        AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial4DRegIndexDW, helpAddr + INDEX_SIX * V_REG_SIZE / sizeof(uint32_t));
                    
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexDW, offset, allMaskU32);
                        DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                                hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, dFullBatchCount * wFullBatchCount, helpAddr);
                    }
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    uint32_t offset = wBatchIdx + wProBatchSize * wFullBatchCount + (hProBatchSize * hFullBatchCount + hTailIdx) * wOutputAligned + dProBatchIdx * hOutputActual * wOutputAligned + highArgmaxOffset;
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOneHD;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                        AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                        AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                        AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial4DRegIndexOneHD, helpAddr + INDEX_SEVEN * V_REG_SIZE / sizeof(uint32_t));
                    
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexOneHD, offset, allMaskU32);
                        DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask3, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                                hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, dFullBatchCount, helpAddr);
                    }
                }
            }
        }
    }

    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * dGradInputActual * hGradInputActual * wGradInputAligned;
        for (uint16_t dTailIdx = 0; dTailIdx < dRemainTail; dTailIdx++) {
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    uint32_t offset = (wBatchIdx + hProBatchIdx * wOutputAligned + (dFullBatchCount * dProBatchSize + dTailIdx) * hOutputActual * wOutputAligned + highArgmaxOffset);
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                        AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                        AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                        AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));
                    
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                        DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask4, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, hFullBatchCount * wFullBatchCount, helpAddr);
                    }
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wOutputAligned + (dFullBatchCount * dProBatchSize + dTailIdx) * hOutputActual * wOutputAligned + highArgmaxOffset);
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                        AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                        AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                        AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t));
                        
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);
                        DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask5, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                                hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, hFullBatchCount, helpAddr);
                    }
                }
            }
        }
    }

    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * dGradInputActual * hGradInputActual * wGradInputAligned;
        for (uint16_t dTailIdx = 0; dTailIdx < dRemainTail; dTailIdx++) {
            for (uint16_t hTailIdx = 0; hTailIdx < hRemainTail; hTailIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    uint32_t offset = (wBatchIdx + (hProBatchSize * hFullBatchCount + hTailIdx) * wOutputAligned + (dFullBatchCount * dProBatchSize + dTailIdx) * hOutputActual * wOutputAligned + highArgmaxOffset);
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                        AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                        AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                        AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t));
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                        DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask6, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                            hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, wFullBatchCount, helpAddr);
                    }
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + (hProBatchSize * hFullBatchCount + hTailIdx) * wOutputAligned + (dProBatchSize * dFullBatchCount + dTailIdx) * hOutputActual * wOutputAligned + highArgmaxOffset);
                   __VEC_SCOPE__
                   {
                        AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                        if constexpr (IS_CHECK_RANGE == 1) {
                            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                            AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                        }
                        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
                        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                        AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                        AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                        AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                        AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::DataCopy(initial2DRegIndexOne, helpAddr + INDEX_FIVE * V_REG_SIZE / sizeof(uint32_t));
                            
                        AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);
                        DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask7, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                                        hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, 1, helpAddr);
                    }
                }
            }
        }
    }

    uint32_t highArgmaxOffset = highBlockConcurrentCount * highConcurrentCount * dOutputActual * hOutputActual * wOutputAligned;
    uint32_t highOutputOffset = highBlockConcurrentCount * highConcurrentCount * dGradInputActual * hGradInputActual * wGradInputAligned;
    for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                uint32_t offset = (wBatchIdx + hProBatchIdx * wOutputAligned + dProBatchIdx * hOutputActual * wOutputAligned + highArgmaxOffset);
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                    }

                    AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                    AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                    AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                    AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial4DRegIndex, helpAddr);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndex, offset, allMaskU32);
                    DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask8, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                            hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, dFullBatchCount * hFullBatchCount * wFullBatchCount, helpAddr);
                }
            }
            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wOutputAligned + dProBatchIdx * hOutputActual * wOutputAligned + highArgmaxOffset);
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                    }
                    AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                    AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                    AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                    AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial4DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));
                
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexOne, offset, allMaskU32);
                    DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask9, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                    hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, dFullBatchCount * hFullBatchCount, helpAddr);
                }
            }
        }
    }
    for (uint16_t dProBatchIdx = 0; dProBatchIdx < dProBatchSize; dProBatchIdx++) {
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                uint32_t offset = (wBatchIdx + (hProBatchSize * hFullBatchCount + hProBatchIdx) * wOutputAligned + dProBatchIdx * hOutputActual * wOutputAligned + highArgmaxOffset);
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                    }
                    AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexDW;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                    AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                    AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                    AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial4DRegIndexDW, helpAddr + INDEX_SIX * V_REG_SIZE / sizeof(uint32_t));
                
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexDW, offset, allMaskU32);
                    DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask10, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                        hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, dFullBatchCount * wFullBatchCount, helpAddr);
                }
            }
            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + (hProBatchSize * hFullBatchCount + hProBatchIdx) * wOutputAligned + dProBatchIdx * hOutputActual * wOutputAligned + highArgmaxOffset);
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                    }
                    AscendC::MicroAPI::RegTensor<uint32_t> initial4DRegIndexOneHD;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                    AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                    AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                    AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial4DRegIndexOneHD, helpAddr + INDEX_SEVEN * V_REG_SIZE / sizeof(uint32_t));
                
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial4DRegIndexOneHD, offset, allMaskU32);
                    DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask11, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                            hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, dFullBatchCount, helpAddr);
                }
            }
        }
    }

    for (uint16_t dTailIdx = 0; dTailIdx < dRemainTail; dTailIdx++) {
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                uint32_t offset = (wBatchIdx + hProBatchIdx * wOutputAligned + (dFullBatchCount * dProBatchSize + dTailIdx) * hOutputActual * wOutputAligned + highArgmaxOffset);
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                    }
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                    AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                    AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                    AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));
                
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                    DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask12, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                        hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, hFullBatchCount * wFullBatchCount, helpAddr);
                }
            }
            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wOutputAligned + (dFullBatchCount * dProBatchSize + dTailIdx) * hOutputActual * wOutputAligned + highArgmaxOffset);
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                    }
                    AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                    AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                    AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                    AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t));
                
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);
                    DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask13, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                           hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, hFullBatchCount, helpAddr);
                }
            }
        }
    }

    for (uint16_t dTailIdx = 0; dTailIdx < dRemainTail; dTailIdx++) {
        for (uint16_t hTailIdx = 0; hTailIdx < hRemainTail; hTailIdx++) {
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                uint32_t offset = (wBatchIdx + (hProBatchSize * hFullBatchCount + hTailIdx) * wOutputAligned + (dFullBatchCount * dProBatchSize + dTailIdx) * hOutputActual * wOutputAligned + highArgmaxOffset);
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                    }
                    AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                    AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                    AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                    AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t));
                
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                    DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask14, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                        hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, wFullBatchCount, helpAddr);
                }
            }
            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                uint32_t offset = (wBatchIdx + wProBatchSize * wFullBatchCount + (hProBatchSize * hFullBatchCount + hTailIdx) * wOutputAligned + (dProBatchSize * dFullBatchCount + dTailIdx) * hOutputActual * wOutputAligned + highArgmaxOffset);
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> dMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wGradInputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hGradInputActual));
                        AscendC::MicroAPI::Duplicate(dMaxReg, int32_t(dGradInputActual));
                    }
                    AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<T3> wInputConstReg;
                    AscendC::MicroAPI::Duplicate(wInputConstReg, T3(wInput));
                    AscendC::MicroAPI::RegTensor<T3> hwInputConstReg;
                    AscendC::MicroAPI::Duplicate(hwInputConstReg, T3(wInput_ * hInput_));
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::DataCopy(initial2DRegIndexOne, helpAddr + INDEX_FIVE * V_REG_SIZE / sizeof(uint32_t));
                
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);
                    DoMulNCNcdhw<T, INDEX, T3, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask15, hwInputConstReg, wInputConstReg, dStartCorner, hStartCorner, wStartCorner, wGradInputAligned, highOutputOffset,
                                                            hGradInputActual, dMaxReg, hMaxReg, wMaxReg, highOutputPlaneActual, 1, helpAddr);
                }
            }
        }
    }
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::Compute()
{
    uint32_t calCount = outputBufferSize_ / sizeof(computeType);
    LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);

    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();
    LocalTensor<INDEX> argmaxLocal = argmaxQue_.DeQue<INDEX>();

    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ T* gradAddr = (__local_mem__ T*)gradLocal.GetPhyAddr();
    __local_mem__ INDEX* argmaxAddr = (__local_mem__ INDEX*)argmaxLocal.GetPhyAddr();

    uint32_t wConcurrentCount = wOutputActual_ / curWProBatchSize_;
    uint32_t hConcurrentCount = hOutputActual_ / curHProBatchSize_;
    uint32_t dConcurrentCount = dOutputActual_ / curDProBatchSize_;

    if (wConcurrentCount * SIMD_DOUBLE * sizeof(INDEX) > V_REG_SIZE) {
        singleLineProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * SIMD_DOUBLE * sizeof(INDEX) > V_REG_SIZE) {
        multipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * dConcurrentCount * SIMD_DOUBLE * sizeof(INDEX) > V_REG_SIZE) {
        multipleLineDhwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else {
        LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
        __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
        multipleLineProcessVF2(yAddr, gradAddr, argmaxAddr, helpAddr);
    }

    PipeBarrier<PIPE_V>();

    if constexpr (std::negation<std::is_same<T, computeType>>::value) {
        Cast(yLocal.ReinterpretCast<T>(), yLocal, RoundMode::CAST_RINT, calCount);
        PipeBarrier<PIPE_V>();
    }

    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
    argmaxQue_.FreeTensor(argmaxLocal);
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::CopyOut()
{
    LocalTensor<T> yLocal = outputQue_.DeQue<T>();
    int64_t hiwiLen = hInput_ * wInput_;

    if (isOverLap_) {
        SetAtomicAdd<T>();
    }

    for (int64_t ncIdx = 0; ncIdx < highAxisActual_; ncIdx++) {
        int64_t ncGmOffset = (highAxisIndex_ * highAxisInner_ + ncIdx) * gradInputPlaneSize_ +
                              dStLeftCornerIdx * hiwiLen + hStLeftCornerIdx * wInput_ + wStLeftCornerIdx;
        int64_t ncUbOffset = ncIdx * dGradInputActual_ * hGradInputActual_ * wGradInputAligned_;

        DataCopyExtParams copyParams;
        copyParams.blockCount = dGradInputActual_ * hGradInputActual_;
        copyParams.blockLen = wGradInputActual_ * sizeof(T);
        copyParams.srcStride = (wGradInputAligned_ - wGradInputActual_) * sizeof(T);
        copyParams.dstStride = (wInput_ - wGradInputActual_) * sizeof(T);

        DataCopyPad(yGm_[ncGmOffset], yLocal[ncUbOffset], copyParams);
    }

    if (isOverLap_) {
        SetAtomicNone();
    }
    outputQue_.FreeTensor(yLocal);
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::ProcessPerLoop()
{
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T, typename INDEX, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void AdaptiveMaxPool3dGradNCDHWSimdKernel<T, INDEX, IS_CHECK_RANGE>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}

} // namespace AdaptiveMaxPool3dGradOp

#endif // ADAPTIVE_MAX_POOL3D_GRAD_NCDHW_SIMD_IMPL_H_
