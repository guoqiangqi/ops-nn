/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool3d_grad_small_kernel_scatter.h
 * \brief
 */

#ifndef MAX_POOL3D_GRAD_SMALL_KERNEL_SCATTER_H
#define MAX_POOL3D_GRAD_SMALL_KERNEL_SCATTER_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../../pool_3d_common/arch35/pool_3d_common.h"

using namespace AscendC;
using Pool3D::FastDivImpl;
constexpr uint32_t BUFFER_NUM = 2;
constexpr int64_t DOUBLE = 2;
constexpr uint32_t HELP_BUFFER = 5120;

constexpr uint32_t INDEX_TWO = 2;
constexpr uint32_t INDEX_THREE = 3;
constexpr uint32_t INDEX_FOUR = 4;
constexpr uint32_t INDEX_FIVE = 5;
constexpr uint32_t INDEX_SIX = 6;
constexpr uint32_t INDEX_SEVEN = 7;
using computeType = float;

constexpr uint32_t VER_NORMAL = 0;
constexpr uint32_t VER_V3 = 1;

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

__aicore__ inline constexpr uint32_t GetUbBlockSize() { return 32U; }

__aicore__ inline constexpr uint32_t GetVRegSize()
{
#if __CCE_AICORE__ == 310 || __NPU_ARCH == 5102
    return AscendC::VECTOR_REG_WIDTH;
#else
    return 256U;
#endif
}
template <typename T2>
__aicore__ inline MicroAPI::MaskReg GenT2Mask(uint32_t& maskCount)
{
    MicroAPI::MaskReg reg;
    if constexpr (std::is_same<T2, int64_t>::value) {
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
    MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
    AscendC::MicroAPI::RegTensor<computeType> scatterAccResReg;
    AscendC::MicroAPI::DataCopyGather(scatterAccResReg, yAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)argmaxReg,
                                      pregArgmax);
    AscendC::MicroAPI::Add(scatterAccResReg, scatterAccResReg, gradReg, pregArgmax);
    AscendC::MicroAPI::DataCopyScatter(yAddr, scatterAccResReg, (AscendC::MicroAPI::RegTensor<uint32_t>&)argmaxReg,
                                       pregArgmax);
}

template <typename T1, typename T2>
__aicore__ inline void GetConCurrentInput(MicroAPI::RegTensor<int32_t>& argmaxReg,
                                          MicroAPI::RegTensor<computeType>& gradReg, __local_mem__ T1* gradAddr,
                                          __local_mem__ T2* argmaxAddr, MicroAPI::RegTensor<uint32_t>& parallelRegIndex,
                                          MicroAPI::RegTensor<uint32_t>& parallelRegGrad, MicroAPI::MaskReg& pregT1,
                                          MicroAPI::MaskReg& pregT2)
{
    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        AscendC::MicroAPI::RegTensor<T1> gradRegT1;
        AscendC::MicroAPI::RegTensor<uint16_t> parallelRegGradU16;
        AscendC::MicroAPI::MaskReg
            allMaskU32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(parallelRegGradU16, parallelRegGrad, allMaskU32);
        AscendC::MicroAPI::Pack(parallelRegGradU16, (AscendC::MicroAPI::RegTensor<int32_t>&)parallelRegGradU16);
        AscendC::MicroAPI::DataCopyGather(gradRegT1, gradAddr, parallelRegGradU16, pregT1);
        AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT1,
                                  (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT1);
        AscendC::MicroAPI::Cast<computeType, T1, castTraitT1ComputeType>(gradReg, gradRegT1, allMaskU32);
    } else {
        AscendC::MicroAPI::DataCopyGather(gradReg, gradAddr, parallelRegGrad, pregT1);
    }

    if constexpr (std::is_same<T2, int32_t>::value) {
        AscendC::MicroAPI::DataCopyGather(argmaxReg, argmaxAddr, parallelRegIndex, pregT2);
    } else if constexpr (std::is_same<T2, int64_t>::value) {
        AscendC::MicroAPI::RegTensor<T2, AscendC::MicroAPI::RegTraitNumTwo> argmaxRegTwo;
        AscendC::MicroAPI::DataCopyGather(argmaxRegTwo, argmaxAddr, parallelRegIndex, pregT2);
        argmaxReg = (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxRegTwo.reg[0];
    }
}

namespace MaxPool3DSmallKernelNameSpace {
template <const uint32_t IS_MUL_NC = 0>
__aicore__ inline void IndexConvNcdhwFastDiv(
    MicroAPI::RegTensor<int32_t>& argmaxReg, MicroAPI::RegTensor<uint32_t>& dTmpReg,
    MicroAPI::RegTensor<uint32_t>& hTmpReg, MicroAPI::RegTensor<uint32_t>& wTmpReg,
    MicroAPI::RegTensor<uint32_t>& magicHWReg, int16_t shiftHW, MicroAPI::RegTensor<uint32_t>& magicWReg,
    int16_t shiftW, int32_t hwOutputAligned, int32_t wOutputAligned, int32_t wOutput, int32_t hwOutput,
    int32_t baseOffset, int32_t highOutputPlaneActual, int32_t highArgmaxPlaneActual,
    MicroAPI::RegTensor<uint32_t>& magicHighReg, int16_t shiftHigh)
{
    MicroAPI::MaskReg allMask = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::RegTensor<uint32_t> remU32;

    FastDivImpl(dTmpReg, (MicroAPI::RegTensor<uint32_t>&)argmaxReg, magicHWReg, shiftHW, allMask);
    MicroAPI::Muls(remU32, dTmpReg, uint32_t(hwOutput), allMask);
    MicroAPI::Sub(remU32, (MicroAPI::RegTensor<uint32_t>&)argmaxReg, remU32, allMask);

    FastDivImpl(hTmpReg, remU32, magicWReg, shiftW, allMask);
    MicroAPI::Muls(wTmpReg, hTmpReg, uint32_t(wOutput), allMask);
    MicroAPI::Sub(wTmpReg, remU32, wTmpReg, allMask);

    MicroAPI::Muls(argmaxReg, (MicroAPI::RegTensor<int32_t>&)hTmpReg, int32_t(wOutputAligned), allMask);
    MicroAPI::Add(argmaxReg, argmaxReg, (MicroAPI::RegTensor<int32_t>&)wTmpReg, allMask);
    MicroAPI::RegTensor<int32_t> dhwTmpIndexReg;
    MicroAPI::Muls(dhwTmpIndexReg, (MicroAPI::RegTensor<int32_t>&)dTmpReg, int32_t(hwOutputAligned), allMask);
    MicroAPI::Add(argmaxReg, argmaxReg, dhwTmpIndexReg, allMask);
    MicroAPI::Adds(argmaxReg, argmaxReg, baseOffset, allMask);

    if constexpr (IS_MUL_NC == 1) {
        MicroAPI::RegTensor<int32_t> highIncRegI32;
        MicroAPI::Arange(highIncRegI32, 0);
        MicroAPI::RegTensor<uint32_t> highIncReg;
        FastDivImpl((MicroAPI::RegTensor<uint32_t>&)highIncReg, (MicroAPI::RegTensor<uint32_t>&)highIncRegI32,
                    magicHighReg, shiftHigh, allMask);
        MicroAPI::Muls(highIncRegI32, (MicroAPI::RegTensor<int32_t>&)highIncReg, highOutputPlaneActual, allMask);
        MicroAPI::Add(argmaxReg, argmaxReg, highIncRegI32, allMask);
    }
}

__aicore__ inline int64_t PStart(int64_t index, int64_t pad, int64_t kernel, int64_t dilation, int64_t stride)
{
    if (stride == 0) {
        return 0;
    }
    return (index + pad < (kernel - 1) * dilation + 1) ? 0 : (index + pad - ((kernel - 1) * dilation + 1)) / stride + 1;
};
__aicore__ inline int64_t PEnd(int64_t index, int64_t pad, int64_t stride, int64_t pooledSize)
{
    if (stride == 0) {
        return 0;
    }
    return (index + pad) / stride + 1 < pooledSize ? (index + pad) / stride + 1 : pooledSize;
};

__aicore__ inline void FilterMask3D(MicroAPI::MaskReg& preg, MicroAPI::RegTensor<uint32_t>& dTmpReg,
                                    MicroAPI::RegTensor<uint32_t>& hTmpReg, MicroAPI::RegTensor<uint32_t>& wTmpReg,
                                    MicroAPI::RegTensor<int32_t>& dLowerReg, MicroAPI::RegTensor<int32_t>& hLowerReg,
                                    MicroAPI::RegTensor<int32_t>& wLowerReg, MicroAPI::RegTensor<int32_t>& dUpperReg,
                                    MicroAPI::RegTensor<int32_t>& hUpperReg, MicroAPI::RegTensor<int32_t>& wUpperReg)
{
    AscendC::MicroAPI::MaskReg allMask = AscendC::MicroAPI::CreateMask<int32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::MaskReg hMask;
    AscendC::MicroAPI::MaskReg wMask;
    AscendC::MicroAPI::MaskReg dMask;
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GE>(hMask, (AscendC::MicroAPI::RegTensor<int32_t>&)hTmpReg, hLowerReg,
                                                     allMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GE>(wMask, (AscendC::MicroAPI::RegTensor<int32_t>&)wTmpReg, wLowerReg,
                                                     allMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GE>(dMask, (AscendC::MicroAPI::RegTensor<int32_t>&)dTmpReg, dLowerReg,
                                                     allMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GT>(hMask, hUpperReg, (AscendC::MicroAPI::RegTensor<int32_t>&)hTmpReg,
                                                     hMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GT>(wMask, wUpperReg, (AscendC::MicroAPI::RegTensor<int32_t>&)wTmpReg,
                                                     wMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GT>(dMask, dUpperReg, (AscendC::MicroAPI::RegTensor<int32_t>&)dTmpReg,
                                                     dMask);
    AscendC::MicroAPI::MaskAnd(hMask, hMask, wMask, allMask);
    AscendC::MicroAPI::MaskAnd(dMask, dMask, hMask, allMask);
    AscendC::MicroAPI::MaskAnd(preg, preg, dMask, allMask);
}

template <typename T1, typename T2, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void DoSingleNCNchwFastDiv(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    MicroAPI::RegTensor<uint32_t>& parallelRegIndex, MicroAPI::RegTensor<uint32_t>& parallelRegGrad,
    uint32_t argmaxMaskCount, MicroAPI::RegTensor<uint32_t>& magicHWReg, int16_t shiftHW,
    MicroAPI::RegTensor<uint32_t>& magicWReg, int16_t shiftW, int32_t hwOutputAligned, int32_t wOutputAligned,
    int32_t wOutput, int32_t hwOutput, int32_t baseOffset, MicroAPI::RegTensor<int32_t>& dLowerReg,
    MicroAPI::RegTensor<int32_t>& hLowerReg, MicroAPI::RegTensor<int32_t>& wLowerReg,
    MicroAPI::RegTensor<int32_t>& dUpperReg, MicroAPI::RegTensor<int32_t>& hUpperReg,
    MicroAPI::RegTensor<int32_t>& wUpperReg)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<int32_t> argmaxReg;
    AscendC::MicroAPI::RegTensor<uint32_t> dTmpReg;
    AscendC::MicroAPI::RegTensor<uint32_t> hTmpReg;
    AscendC::MicroAPI::RegTensor<uint32_t> wTmpReg;

    MicroAPI::RegTensor<uint32_t> dummyMagicHighReg;
    int16_t dummyShiftHigh = 0;

    uint32_t maskT1 = argmaxMaskCount;
    uint32_t maskT2 = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    AscendC::MicroAPI::MaskReg pregT2 = GenT2Mask<T2>(maskT2);

    GetConCurrentInput<T1, T2>(argmaxReg, gradReg, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, pregT1,
                               pregT2);
    IndexConvNcdhwFastDiv<0>(argmaxReg, dTmpReg, hTmpReg, wTmpReg, magicHWReg, shiftHW, magicWReg, shiftW,
                             hwOutputAligned, wOutputAligned, wOutput, hwOutput, baseOffset, 0, 0, dummyMagicHighReg,
                             dummyShiftHigh);
    if constexpr (std::is_same<T2, int32_t>::value) {
        if constexpr (IS_CHECK_RANGE == 1) {
            FilterMask3D(pregT2, dTmpReg, hTmpReg, wTmpReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                         wUpperReg);
        }
        GradientAcc<int32_t>(yAddr, gradReg, argmaxReg, pregT2);
    } else {
        uint32_t argmaxMask = argmaxMaskCount;
        AscendC::MicroAPI::MaskReg pregArgmax = AscendC::MicroAPI::UpdateMask<int32_t>(argmaxMask);
        if constexpr (IS_CHECK_RANGE == 1) {
            FilterMask3D(pregArgmax, dTmpReg, hTmpReg, wTmpReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                         wUpperReg);
        }
        GradientAcc<int32_t>(yAddr, gradReg, argmaxReg, pregArgmax);
    }
}

template <typename T1, typename T2, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void DoSingleNCNcdhwFastDiv(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    MicroAPI::RegTensor<uint32_t>& parallelRegIndex, MicroAPI::RegTensor<uint32_t>& parallelRegGrad,
    uint32_t argmaxMaskCount, MicroAPI::RegTensor<uint32_t>& magicHWReg, int16_t shiftHW,
    MicroAPI::RegTensor<uint32_t>& magicWReg, int16_t shiftW, int32_t hwOutputAligned, int32_t wOutputAligned,
    int32_t wOutput, int32_t hwOutput, int32_t baseOffset, MicroAPI::RegTensor<int32_t>& dLowerReg,
    MicroAPI::RegTensor<int32_t>& hLowerReg, MicroAPI::RegTensor<int32_t>& wLowerReg,
    MicroAPI::RegTensor<int32_t>& dUpperReg, MicroAPI::RegTensor<int32_t>& hUpperReg,
    MicroAPI::RegTensor<int32_t>& wUpperReg)
{
    DoSingleNCNchwFastDiv<T1, T2, IS_CHECK_RANGE>(yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad,
                                                  argmaxMaskCount, magicHWReg, shiftHW, magicWReg, shiftW,
                                                  hwOutputAligned, wOutputAligned, wOutput, hwOutput, baseOffset,
                                                  dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg, wUpperReg);
}

template <typename T1, typename T2, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void DoMulNCNcdhwFastDiv(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    MicroAPI::RegTensor<uint32_t>& parallelRegIndex, MicroAPI::RegTensor<uint32_t>& parallelRegGrad,
    uint32_t argmaxMaskCount, MicroAPI::RegTensor<uint32_t>& magicHWReg, int16_t shiftHW,
    MicroAPI::RegTensor<uint32_t>& magicWReg, int16_t shiftW, int32_t hwOutputAligned, int32_t wOutputAligned,
    int32_t wOutput, int32_t hwOutput, int32_t baseOffset, MicroAPI::RegTensor<int32_t>& dLowerReg,
    MicroAPI::RegTensor<int32_t>& hLowerReg, MicroAPI::RegTensor<int32_t>& wLowerReg,
    MicroAPI::RegTensor<int32_t>& dUpperReg, MicroAPI::RegTensor<int32_t>& hUpperReg,
    MicroAPI::RegTensor<int32_t>& wUpperReg, int32_t highOutputPlaneActual, int32_t highArgmaxPlaneActual,
    MicroAPI::RegTensor<uint32_t>& magicHighReg, int16_t shiftHigh)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<int32_t> argmaxReg;
    AscendC::MicroAPI::RegTensor<uint32_t> dTmpReg;
    AscendC::MicroAPI::RegTensor<uint32_t> hTmpReg;
    AscendC::MicroAPI::RegTensor<uint32_t> wTmpReg;
    uint32_t maskT1 = argmaxMaskCount;
    uint32_t maskT2 = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    AscendC::MicroAPI::MaskReg pregT2 = GenT2Mask<T2>(maskT2);
    GetConCurrentInput<T1, T2>(argmaxReg, gradReg, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, pregT1,
                               pregT2);

    IndexConvNcdhwFastDiv<1>(argmaxReg, dTmpReg, hTmpReg, wTmpReg, magicHWReg, shiftHW, magicWReg, shiftW,
                             hwOutputAligned, wOutputAligned, wOutput, hwOutput, baseOffset, highOutputPlaneActual,
                             highArgmaxPlaneActual, magicHighReg, shiftHigh);

    if constexpr (std::is_same<T2, int32_t>::value) {
        if constexpr (IS_CHECK_RANGE == 1) {
            FilterMask3D(pregT2, dTmpReg, hTmpReg, wTmpReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                         wUpperReg);
        }
        GradientAcc<int32_t>(yAddr, gradReg, argmaxReg, pregT2);
    } else {
        uint32_t argmaxMask = argmaxMaskCount;
        AscendC::MicroAPI::MaskReg pregArgmax = AscendC::MicroAPI::UpdateMask<int32_t>(argmaxMask);
        if constexpr (IS_CHECK_RANGE == 1) {
            FilterMask3D(pregArgmax, dTmpReg, hTmpReg, wTmpReg, dLowerReg, hLowerReg, wLowerReg, dUpperReg, hUpperReg,
                         wUpperReg);
        }
        GradientAcc<int32_t>(yAddr, gradReg, argmaxReg, pregArgmax);
    }
}

template <typename T>
__aicore__ inline void GenInitial1DIndices(MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(colGenRate), preg);
}

template <typename T>
__aicore__ inline void GenInitial2DHighIndices(MicroAPI::RegTensor<T>& indexReg, int64_t highStride, int64_t colGenRate,
                                               int64_t fullBatchColNum)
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
    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(highStride), preg);
    AscendC::MicroAPI::Add(indexReg, segmentScalarReg, segmentIncReg, preg);
}

template <typename T>
__aicore__ inline void Gen2DHighIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t highStride)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(highStride), preg);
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
    GenInitial2DIndices<T>(indexReg, colGenRate, rowGenRate, colNumAligned, fullBatchColNum);
}

template <typename T>
__aicore__ inline void Gen2DIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNumAligned)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(rowGenRate * colNumAligned), preg);
}

template <typename T>
__aicore__ inline void DhwGen2DIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNumAligned)
{
    Gen2DIndexOne<T>(indexReg, rowGenRate, colNumAligned);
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
    AscendC::MicroAPI::Muls(segmentIncReg2, segmentIncReg2, colGenRate, preg);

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
__aicore__ inline void GenInitial3DHighIndices(MicroAPI::RegTensor<T>& indexReg, int64_t highStride, int64_t colGenRate,
                                               int64_t rowGenRate, int64_t colNumAligned, int64_t fullBatchColNum,
                                               int64_t fullBatchRowNum)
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

    // 组装offset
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

struct DivMagic {
    uint32_t magic;
    int16_t shift;
};

__aicore__ inline DivMagic PrecomputeDiv(uint32_t divisor)
{
    DivMagic dm;
    uint32_t m = 0, s = 0;
    GetUintDivMagicAndShift<uint32_t>(m, s, divisor);
    dm.magic = m;
    dm.shift = static_cast<int16_t>(s);
    return dm;
}

__aicore__ inline void FastDivInt32(MicroAPI::RegTensor<int32_t>& res, MicroAPI::RegTensor<int32_t>& src,
                                    const DivMagic& dm)
{
    MicroAPI::RegTensor<uint32_t> tmp;
    MicroAPI::RegTensor<uint32_t> magicReg;
    MicroAPI::Duplicate(magicReg, dm.magic);
    MicroAPI::MaskReg allMask = MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    FastDivImpl(tmp, (MicroAPI::RegTensor<uint32_t>&)src, magicReg, dm.shift, allMask);
    res = (MicroAPI::RegTensor<int32_t>&)tmp;
}

template <typename T>
__aicore__ inline void GenInitial2DHighIndicesFast(MicroAPI::RegTensor<T>& indexReg, int64_t highStride,
                                                   int64_t colGenRate, int64_t fullBatchColNum, const DivMagic& divW)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    FastDivInt32(segmentScalarReg, indexReg, divW);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentIncReg, T(colGenRate), preg);
    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(highStride), preg);
    AscendC::MicroAPI::Add(indexReg, segmentScalarReg, segmentIncReg, preg);
}

template <typename T>
__aicore__ inline void GenInitial2DIndicesFast(MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate, int64_t rowGenRate,
                                               int64_t colNumAligned, int64_t fullBatchColNum, const DivMagic& divW)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    FastDivInt32(segmentScalarReg, indexReg, divW);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentIncReg, T(colGenRate), preg);
    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(rowGenRate * colNumAligned), preg);
    AscendC::MicroAPI::Add(indexReg, segmentScalarReg, segmentIncReg, preg);
}

template <typename T>
__aicore__ inline void DhwGenInitial2DIndicesFast(MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate,
                                                  int64_t rowGenRate, int64_t colNumAligned, int64_t fullBatchColNum,
                                                  const DivMagic& divW)
{
    GenInitial2DIndicesFast<T>(indexReg, colGenRate, rowGenRate, colNumAligned, fullBatchColNum, divW);
}

template <typename T>
__aicore__ inline void GenInitial3DIndicesFast(MicroAPI::RegTensor<T>& indexReg, int64_t dGenRate, int64_t rowGenRate,
                                               int64_t colGenRate, int64_t fullBatchRowNum, int64_t rowNumCount,
                                               int64_t fullBatchColNum, int64_t colNumAligned, const DivMagic& divWH,
                                               const DivMagic& divW)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg2;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg2;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

    FastDivInt32(segmentScalarReg, indexReg, divWH);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(fullBatchColNum * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);

    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(dGenRate * rowNumCount * colNumAligned), preg);

    FastDivInt32(segmentScalarReg2, segmentIncReg, divW);
    AscendC::MicroAPI::Muls(segmentIncReg2, segmentScalarReg2, T(fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg2, segmentIncReg, segmentIncReg2, preg);
    AscendC::MicroAPI::Muls(segmentIncReg2, segmentIncReg2, colGenRate, preg);

    AscendC::MicroAPI::Muls(segmentScalarReg2, segmentScalarReg2, T(rowGenRate * colNumAligned), preg);

    AscendC::MicroAPI::Add(indexReg, segmentIncReg2, segmentScalarReg2, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segmentScalarReg, preg);
}

template <typename T>
__aicore__ inline void Gen3DIndexOneFast(MicroAPI::RegTensor<T>& indexReg, int64_t dGenRate, int64_t rowGenRate,
                                         int64_t colNumAligned, int64_t fullBatchRowNum, int64_t rowNumCount,
                                         const DivMagic& divH)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

    FastDivInt32(segmentScalarReg, indexReg, divH);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(1 * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);

    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(dGenRate * rowNumCount * colNumAligned), preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentIncReg, T(rowGenRate * colNumAligned), preg);

    AscendC::MicroAPI::Add(indexReg, segmentIncReg, segmentScalarReg, preg);
}

template <typename T>
__aicore__ inline void GenInitial3DHighIndicesFast(MicroAPI::RegTensor<T>& indexReg, int64_t highStride,
                                                   int64_t colGenRate, int64_t rowGenRate, int64_t colNumAligned,
                                                   int64_t fullBatchColNum, int64_t fullBatchRowNum,
                                                   const DivMagic& divWH, const DivMagic& divW)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> highReg;
    AscendC::MicroAPI::RegTensor<T> hwReg;
    AscendC::MicroAPI::RegTensor<T> hReg;
    AscendC::MicroAPI::RegTensor<T> wReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    const uint64_t hStride = rowGenRate * colNumAligned;
    const uint64_t wStride = colGenRate;

    FastDivInt32(highReg, indexReg, divWH);
    AscendC::MicroAPI::Muls(tmpReg, highReg, T(fullBatchColNum * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(hwReg, indexReg, tmpReg, preg);

    FastDivInt32(hReg, hwReg, divW);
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
__aicore__ inline void Gen3DHighIndexOneFast(MicroAPI::RegTensor<T>& indexReg, int64_t highStride, int64_t rowGenRate,
                                             int64_t colNumAligned, int64_t fullBatchRowNum, const DivMagic& divH)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> highReg;
    AscendC::MicroAPI::RegTensor<T> hReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    const uint64_t hStride = rowGenRate * colNumAligned;

    FastDivInt32(highReg, indexReg, divH);
    AscendC::MicroAPI::Muls(tmpReg, highReg, T(1 * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(hReg, indexReg, tmpReg, preg);

    AscendC::MicroAPI::RegTensor<T> highPartReg;
    AscendC::MicroAPI::RegTensor<T> hPartReg;
    AscendC::MicroAPI::Muls(highPartReg, highReg, T(highStride), preg);
    AscendC::MicroAPI::Muls(hPartReg, hReg, T(hStride), preg);
    AscendC::MicroAPI::Add(indexReg, highPartReg, hPartReg, preg);
}

template <typename T>
__aicore__ inline void GenInitial4DIndicesFast(MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate, int64_t rowGenRate,
                                               int64_t colNumAligned, int64_t fullBatchColNum, int64_t fullBatchRowNum,
                                               int64_t fullBatchDepthNum, int64_t depthStride, int64_t highStride,
                                               const DivMagic& divDHW, const DivMagic& divHW, const DivMagic& divW)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

    AscendC::MicroAPI::RegTensor<T> highReg;
    AscendC::MicroAPI::RegTensor<T> dReg;
    AscendC::MicroAPI::RegTensor<T> dhwReg;
    AscendC::MicroAPI::RegTensor<T> hwReg;
    AscendC::MicroAPI::RegTensor<T> hReg;
    AscendC::MicroAPI::RegTensor<T> wReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;

    FastDivInt32(highReg, indexReg, divDHW);
    AscendC::MicroAPI::Muls(dReg, highReg, T(fullBatchColNum * fullBatchRowNum * fullBatchDepthNum), preg);
    AscendC::MicroAPI::Sub(dhwReg, indexReg, dReg, preg);

    FastDivInt32(dReg, dhwReg, divHW);
    AscendC::MicroAPI::Muls(hwReg, dReg, T(fullBatchRowNum * fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(hwReg, dhwReg, hwReg, preg);

    FastDivInt32(hReg, hwReg, divW);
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
__aicore__ inline void Gen4DIndexOneFast(MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNumAligned,
                                         int64_t fullBatchRowNum, int64_t fullBatchDepthNum, int64_t depthStride,
                                         int64_t highStride, const DivMagic& divHD, const DivMagic& divH)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::RegTensor<T> highReg;
    AscendC::MicroAPI::RegTensor<T> dReg;
    AscendC::MicroAPI::RegTensor<T> dhwReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::RegTensor<T> hReg;

    FastDivInt32(highReg, indexReg, divHD);
    AscendC::MicroAPI::Muls(dReg, highReg, T(1 * fullBatchRowNum * fullBatchDepthNum), preg);
    AscendC::MicroAPI::Sub(dhwReg, indexReg, dReg, preg);

    FastDivInt32(dReg, dhwReg, divH);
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
} // namespace MaxPool3DSmallKernelNameSpace
#endif // MAX_POOL3D_GRAD_SMALL_KERNEL_SCATTER_H
