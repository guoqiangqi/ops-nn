/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_grad_nhwc_small_kernel_scatter.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_NHWC_SMALL_KERNEL_SCATTER_H
#define MAX_POOL_GRAD_NHWC_SMALL_KERNEL_SCATTER_H

#include "../pool_grad_common/arch35/max_pool_grad_with_argmax_base_common.h"
namespace MaxPoolGradNHWCSmallKernelNameSpace {

constexpr uint32_t NHWC_HELP_BUFFER = 5120;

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

// IndexConvNhwc: convert argmax (global HWC flat index) to output y UB offset.
// NHWC argmax format: argmax = h * wInput * cInput + w * cInput + c
// Decompose: h = argmax / (wInput * cInput), rem = argmax % (wInput * cInput),
//            w = rem / cInput, c = rem % cInput
// Then compute UB offset: (h - curH) * wOutputAligned * cOutputAligned + (w - curW) * cOutputAligned + (c - curC) +
// nOffset
template <typename T, const uint32_t IS_MUL_NC = 0>
__aicore__ inline void IndexConvNhwc(
    MicroAPI::RegTensor<T>& argmaxReg, MicroAPI::RegTensor<int32_t>& hIndexReg, MicroAPI::RegTensor<int32_t>& wIndexReg,
    MicroAPI::RegTensor<T>& wcInputConstReg, MicroAPI::RegTensor<T>& cInputConstReg, int64_t curHIndex,
    int64_t curWIndex, int32_t wOutputAligned, int32_t cOutputAligned, int32_t highOutputOffset,
    int32_t highOutputPlaneActual, int32_t highArgmaxPlaneActual)
{
    AscendC::MicroAPI::RegTensor<T> hTmpIndexReg;
    AscendC::MicroAPI::RegTensor<T> wTmpIndexReg;
    AscendC::MicroAPI::RegTensor<T> cTmpIndexReg;
    AscendC::MicroAPI::RegTensor<T> remReg;
    AscendC::MicroAPI::RegTensor<T> tmpReg;
    AscendC::MicroAPI::MaskReg allMask = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::MaskReg allMaskU32 =
        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

    // h = argmax / (wInput * cInput)
    AscendC::MicroAPI::Div(hTmpIndexReg, argmaxReg, wcInputConstReg, allMask);
    // rem = argmax - h * (wInput * cInput)
    AscendC::MicroAPI::Mul(remReg, hTmpIndexReg, wcInputConstReg, allMask);
    AscendC::MicroAPI::Sub(remReg, argmaxReg, remReg, allMask);
    // w = rem / cInput
    AscendC::MicroAPI::Div(wTmpIndexReg, remReg, cInputConstReg, allMask);
    // c = rem - w * cInput
    AscendC::MicroAPI::Mul(cTmpIndexReg, wTmpIndexReg, cInputConstReg, allMask);
    AscendC::MicroAPI::Sub(cTmpIndexReg, remReg, cTmpIndexReg, allMask);

    if constexpr (std::is_same<T, int64_t>::value) {
        AscendC::MicroAPI::Adds(tmpReg, hTmpIndexReg, T(-curHIndex), allMask);
        AscendC::MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(hIndexReg, tmpReg, allMask);
        AscendC::MicroAPI::Pack(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)hIndexReg, (AscendC::MicroAPI::RegTensor<int64_t>&)hIndexReg);

        AscendC::MicroAPI::Adds(tmpReg, wTmpIndexReg, T(-curWIndex), allMask);
        AscendC::MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(wIndexReg, tmpReg, allMask);
        AscendC::MicroAPI::Pack(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)wIndexReg, (AscendC::MicroAPI::RegTensor<int64_t>&)wIndexReg);

        // c index: cast to int32
        AscendC::MicroAPI::RegTensor<int32_t> cIndexReg;
        AscendC::MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(cIndexReg, cTmpIndexReg, allMask);
        AscendC::MicroAPI::Pack(
            (AscendC::MicroAPI::RegTensor<uint32_t>&)cIndexReg, (AscendC::MicroAPI::RegTensor<int64_t>&)cIndexReg);

        // UB offset = h_rel * wOutputAligned * cOutputAligned + w_rel * cOutputAligned + c
        int32_t wcOutputAligned = wOutputAligned * cOutputAligned;
        AscendC::MicroAPI::Muls(
            (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, hIndexReg, T(wcOutputAligned), allMaskU32);
        AscendC::MicroAPI::RegTensor<int32_t> wOffsetReg;
        AscendC::MicroAPI::Muls(wOffsetReg, wIndexReg, T(cOutputAligned), allMaskU32);
        AscendC::MicroAPI::Add(
            (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
            wOffsetReg, allMaskU32);
        AscendC::MicroAPI::Add(
            (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
            cIndexReg, allMaskU32);
    } else {
        AscendC::MicroAPI::Adds(hIndexReg, hTmpIndexReg, T(-curHIndex), allMask);
        AscendC::MicroAPI::Adds(wIndexReg, wTmpIndexReg, T(-curWIndex), allMask);

        // UB offset = h_rel * wOutputAligned * cOutputAligned + w_rel * cOutputAligned + c
        int32_t wcOutputAligned = wOutputAligned * cOutputAligned;
        AscendC::MicroAPI::Muls(
            (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, hIndexReg, T(wcOutputAligned), allMaskU32);
        AscendC::MicroAPI::RegTensor<int32_t> wOffsetReg;
        AscendC::MicroAPI::Muls(wOffsetReg, wIndexReg, T(cOutputAligned), allMaskU32);
        AscendC::MicroAPI::Add(
            (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
            wOffsetReg, allMaskU32);
        AscendC::MicroAPI::Add(
            (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
            (AscendC::MicroAPI::RegTensor<int32_t>&)cTmpIndexReg, allMaskU32);
    }

    AscendC::MicroAPI::Adds(
        (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
        highOutputOffset, allMaskU32);

    if constexpr (IS_MUL_NC == 1) {
        AscendC::MicroAPI::RegTensor<int32_t> highIncReg;
        AscendC::MicroAPI::Arange(highIncReg, 0);
        AscendC::MicroAPI::RegTensor<int32_t> constReg;
        AscendC::MicroAPI::Duplicate(constReg, highArgmaxPlaneActual);
        AscendC::MicroAPI::Div(highIncReg, highIncReg, constReg, allMaskU32);
        AscendC::MicroAPI::Muls(highIncReg, highIncReg, highOutputPlaneActual, allMaskU32);
        AscendC::MicroAPI::Add(
            (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg, (AscendC::MicroAPI::RegTensor<int32_t>&)argmaxReg,
            highIncReg, allMaskU32);
    }
}

// FilterMask2D: range check for H and W (no D dimension)
__aicore__ inline void FilterMask2D(
    MicroAPI::MaskReg& preg, MicroAPI::RegTensor<int32_t>& hIndexReg, MicroAPI::RegTensor<int32_t>& wIndexReg,
    MicroAPI::RegTensor<int32_t>& zeroConstReg, MicroAPI::RegTensor<int32_t>& hMaxReg,
    MicroAPI::RegTensor<int32_t>& wMaxReg)
{
    AscendC::MicroAPI::MaskReg gtMask = AscendC::MicroAPI::CreateMask<int32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::MaskReg allMask = AscendC::MicroAPI::CreateMask<int32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GE>(gtMask, hIndexReg, zeroConstReg, gtMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GT>(gtMask, hMaxReg, hIndexReg, gtMask);

    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GE>(gtMask, wIndexReg, zeroConstReg, gtMask);
    AscendC::MicroAPI::Compare<int32_t, CMPMODE::GT>(gtMask, wMaxReg, wIndexReg, gtMask);

    AscendC::MicroAPI::MaskAnd(preg, preg, gtMask, allMask);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void DoSingleNCNhwc(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    MicroAPI::RegTensor<uint32_t>& parallelRegIndex, MicroAPI::RegTensor<uint32_t>& parallelRegGrad,
    uint32_t argmaxMaskCount, MicroAPI::RegTensor<T3>& wcInputConstReg, MicroAPI::RegTensor<T3>& cInputConstReg,
    int64_t curHIndex, int64_t curWIndex, int32_t wOutputAligned, int32_t cOutputAligned, int32_t highOutputOffset,
    MicroAPI::RegTensor<int32_t>& zeroConstReg, MicroAPI::RegTensor<int32_t>& hMaxReg,
    MicroAPI::RegTensor<int32_t>& wMaxReg)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<T3> argmaxReg;
    AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;

    uint32_t maskT1 = argmaxMaskCount;
    uint32_t maskT2 = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    AscendC::MicroAPI::MaskReg pregT2 = GenT2Mask<T2, T3>(maskT2);

    GetConCurrentInput<T1, T2, T3>(
        argmaxReg, gradReg, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, pregT1, pregT2);
    IndexConvNhwc<T3>(
        argmaxReg, hIndexReg, wIndexReg, wcInputConstReg, cInputConstReg, curHIndex, curWIndex, wOutputAligned,
        cOutputAligned, highOutputOffset, 0, 0);
    uint32_t argmaxMask = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregArgmax = AscendC::MicroAPI::UpdateMask<int32_t>(argmaxMask);
    if constexpr (IS_CHECK_RANGE == 1) {
        FilterMask2D(pregArgmax, hIndexReg, wIndexReg, zeroConstReg, hMaxReg, wMaxReg);
    }
    GradientAcc<T3>(yAddr, gradReg, argmaxReg, pregArgmax);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void DoMulNCNhwc(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    MicroAPI::RegTensor<uint32_t>& parallelRegIndex, MicroAPI::RegTensor<uint32_t>& parallelRegGrad,
    uint32_t argmaxMaskCount, MicroAPI::RegTensor<T3>& wcInputConstReg, MicroAPI::RegTensor<T3>& cInputConstReg,
    int64_t curHIndex, int64_t curWIndex, int32_t wOutputAligned, int32_t cOutputAligned, int32_t highOutputOffset,
    MicroAPI::RegTensor<int32_t>& zeroConstReg, MicroAPI::RegTensor<int32_t>& hMaxReg,
    MicroAPI::RegTensor<int32_t>& wMaxReg, int32_t highOutputPlaneActual, int32_t highArgmaxPlaneActual,
    __local_mem__ uint32_t* helpAddr)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<T3> argmaxReg;
    AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;

    uint32_t maskT1 = argmaxMaskCount;
    uint32_t maskT2 = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    AscendC::MicroAPI::MaskReg pregT2 = GenT2Mask<T2, T3>(maskT2);
    GetConCurrentInput<T1, T2, T3>(
        argmaxReg, gradReg, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, pregT1, pregT2);

    IndexConvNhwc<T3, 1>(
        argmaxReg, hIndexReg, wIndexReg, wcInputConstReg, cInputConstReg, curHIndex, curWIndex, wOutputAligned,
        cOutputAligned, highOutputOffset, highOutputPlaneActual, highArgmaxPlaneActual);
    uint32_t argmaxMask = argmaxMaskCount;
    AscendC::MicroAPI::MaskReg pregArgmax = AscendC::MicroAPI::UpdateMask<int32_t>(argmaxMask);
    if constexpr (IS_CHECK_RANGE == 1) {
        FilterMask2D(pregArgmax, hIndexReg, wIndexReg, zeroConstReg, hMaxReg, wMaxReg);
    }

    GradientAcc<T3>(yAddr, gradReg, argmaxReg, pregArgmax);
}

// --- GenIndices utility functions (same as 3D, used for scatter parallel index generation) ---

template <typename T>
__aicore__ inline void GenInitial1DIndices(MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(colGenRate), preg);
}

template <typename T>
__aicore__ inline void GenInitial2DIndices(
    MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate, int64_t rowGenRate, int64_t colNumAligned,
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
    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(rowGenRate * colNumAligned), preg);
    AscendC::MicroAPI::Add(indexReg, segmentScalarReg, segmentIncReg, preg);
}

template <typename T>
__aicore__ inline void Gen2DIndexOne(MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNumAligned)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Muls(indexReg, indexReg, T(rowGenRate * colNumAligned), preg);
}

template <typename T>
__aicore__ inline void GenInitial3DHighIndices(
    MicroAPI::RegTensor<T>& indexReg, int64_t highStride, int64_t colGenRate, int64_t rowGenRate, int64_t colNumAligned,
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
__aicore__ inline void Gen3DHighIndexOne(
    MicroAPI::RegTensor<T>& indexReg, int64_t highStride, int64_t rowGenRate, int64_t colNumAligned,
    int64_t fullBatchRowNum)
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
} // namespace MaxPoolGradNHWCSmallKernelNameSpace
#endif // MAX_POOL_GRAD_NHWC_SMALL_KERNEL_SCATTER_H