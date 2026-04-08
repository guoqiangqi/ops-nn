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
 * \file max_pool_grad_nhwc_small_kernel_impl_gather.h
 * \brief
 */

 #ifndef MAX_POOL_GRAD_NHWC_SMALL_KERNEL_IMPL_GATHER_H
#define MAX_POOL_GRAD_NHWC_SMALL_KERNEL_IMPL_GATHER_H

#include "max_pool_grad_nhwc_small_kernel_gather.h"
#include "max_pool_grad_nhwc_small_kernel.h"

namespace MaxPoolGradNHWCSmallKernelNameSpace {

// ConvertIndexWithoutPadAlign: convert flat UB index to global argmax format (h*wInput + w)
// No D dimension compared to 3D version.
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ConvertIndexWithoutPadAlign(
    MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, uint32_t hInputActualPad, TYPE_ARGMAX left, TYPE_ARGMAX wInput,
    TYPE_ARGMAX hIndexBase, TYPE_ARGMAX hInput, MicroAPI::RegTensor<TYPE_ARGMAX>& dstReg, int32_t ncInputOffset)
{
    MicroAPI::RegTensor<TYPE_ARGMAX> hIndexReg;
    MicroAPI::RegTensor<int32_t> constReg;
    MicroAPI::RegTensor<int32_t> divResultReg;
    MicroAPI::RegTensor<int32_t> t2Reg;
    MicroAPI::RegTensor<TYPE_ARGMAX> divResultRegUnpack;
    MicroAPI::RegTensor<TYPE_ARGMAX> wIndexReg;
    MicroAPI::RegTensor<int32_t> wIndexRegUnpack;
    MicroAPI::RegTensor<TYPE_ARGMAX> zeroReg;
    MicroAPI::MaskReg negInfMask;
    MicroAPI::MaskReg allMaskB32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg allMaskT2 = MicroAPI::CreateMask<TYPE_ARGMAX, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Duplicate(constReg, static_cast<int32_t>(wStrideOffset));
    MicroAPI::Duplicate(zeroReg, static_cast<TYPE_ARGMAX>(0));
    MicroAPI::Adds(srcReg, srcReg, -ncInputOffset, allMaskB32);
    // h = srcReg / wStrideOffset, w = srcReg % wStrideOffset
    MicroAPI::Div(divResultReg, srcReg, constReg, allMaskB32);
    MicroAPI::Mul(t2Reg, divResultReg, constReg, allMaskB32);
    MicroAPI::Sub(wIndexRegUnpack, srcReg, t2Reg, allMaskB32);
    if constexpr (std::is_same<TYPE_ARGMAX, int64_t>::value) {
        MicroAPI::UnPack(divResultRegUnpack, divResultReg);
        MicroAPI::UnPack(wIndexReg, wIndexRegUnpack);
        MicroAPI::Adds(hIndexReg, divResultRegUnpack, hIndexBase, allMaskT2);
        MicroAPI::Adds(wIndexReg, wIndexReg, left, allMaskT2);
    } else {
        MicroAPI::Adds(hIndexReg, divResultReg, hIndexBase, allMaskB32);
        MicroAPI::Adds(wIndexReg, wIndexRegUnpack, left, allMaskB32);
    }
    if (IS_PAD) {
        MicroAPI::Compare<TYPE_ARGMAX, CMPMODE::LT>(negInfMask, hIndexReg, zeroReg, allMaskT2);
        MicroAPI::Select(hIndexReg, zeroReg, hIndexReg, negInfMask);
        MicroAPI::Compare<TYPE_ARGMAX, CMPMODE::LT>(negInfMask, wIndexReg, zeroReg, allMaskT2);
        MicroAPI::Select(wIndexReg, zeroReg, wIndexReg, negInfMask);
    }
    // argmax = h * wInput + w
    MicroAPI::Muls(hIndexReg, hIndexReg, wInput, allMaskT2);
    MicroAPI::Add(dstReg, hIndexReg, wIndexReg, allMaskT2);
    return;
}
// ProcessW: iterate over hKernel × wKernel (no dKernel) to find max and argmax
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ProcessW(
    __local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset, uint16_t wStrideOffset, uint16_t hInputActualPad,
    MicroAPI::RegTensor<int32_t>& indexReg, uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem,
    MicroAPI::RegTensor<int32_t>& maxIndexReg, uint32_t hDilation, uint32_t wDilation)
{
    MicroAPI::RegTensor<int32_t> indexWithOffset;
    MicroAPI::RegTensor<TYPE_ORIG_X> calcReg;
    MicroAPI::RegTensor<int32_t> calcMaxIndexReg;
    uint32_t maskCount = repeatElem;
    MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg gatherMask = MicroAPI::UpdateMask<TYPE_ORIG_X>(maskCount);
    MicroAPI::RegTensor<TYPE_ORIG_X> maxReg;
    MicroAPI::MaskReg neMask;
    MicroAPI::MaskReg gtMask;
    MicroAPI::MaskReg tmpMask;
    MicroAPI::UnalignReg u0;

    SetNegInfReg<TYPE_ORIG_X>(maxReg);
    MicroAPI::Adds(maxIndexReg, indexReg, hOffset, allMaskU32);

    for (uint16_t i = 0; i < hKernel; i++) {
        for (uint16_t j = 0; j < wKernel; j++) {
            int32_t relIndex = i * wStrideOffset * hDilation + j * wDilation;
            int32_t offset = static_cast<int32_t>(hOffset + relIndex);
            MicroAPI::Adds(indexWithOffset, indexReg, offset, allMaskU32);
            if constexpr (std::is_same<TYPE_ORIG_X, float>::value) {
                MicroAPI::DataCopyGather(calcReg, computeAddr, (MicroAPI::RegTensor<uint32_t>&)indexWithOffset,
                                        gatherMask);
            } else {
                MicroAPI::RegTensor<uint16_t> indexConvert;
                MicroAPI::Pack(indexConvert, indexWithOffset);
                MicroAPI::DataCopyGather(calcReg, computeAddr, indexConvert, gatherMask);
            }
            MicroAPI::Compare<TYPE_ORIG_X, CMPMODE::GT>(gtMask, calcReg, maxReg, gatherMask);
            MicroAPI::Compare<TYPE_ORIG_X, CMPMODE::NE>(neMask, calcReg, calcReg, gatherMask);
            MicroAPI::MaskOr(gtMask, gtMask, neMask, gatherMask);
            if constexpr (sizeof(int32_t) / sizeof(TYPE_ORIG_X) == 1) {
                MicroAPI::Select(maxIndexReg, indexWithOffset, maxIndexReg, gtMask);
            } else {
                MicroAPI::MaskUnPack(tmpMask, gtMask);
                MicroAPI::Select(maxIndexReg, indexWithOffset, maxIndexReg, tmpMask);
            }
            MicroAPI::Max(maxReg, maxReg, calcReg, gatherMask);
        }
    }
    return;
}

// ConvertIndexWithoutPadAlignNc: multi-NC version of ConvertIndexWithoutPadAlign
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ConvertIndexWithoutPadAlignNc(
    MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, int32_t hInputActualPad, TYPE_ARGMAX left, TYPE_ARGMAX wInput,
    TYPE_ARGMAX hIndexBase, TYPE_ARGMAX hInput, MicroAPI::RegTensor<TYPE_ARGMAX>& dstReg, int32_t ncInputOffset,
    int32_t ncOutputCount, int32_t inputNcSize)
{
    MicroAPI::RegTensor<int32_t> ncIndexReg;
    MicroAPI::RegTensor<int32_t> divResultReg;
    MicroAPI::RegTensor<int32_t> constReg;
    MicroAPI::MaskReg allMaskB32 = MicroAPI::CreateMask<int32_t, MicroAPI::MaskPattern::ALL>();
    MicroAPI::Arange(ncIndexReg, static_cast<int32_t>(0));
    MicroAPI::Duplicate(constReg, static_cast<int32_t>(ncOutputCount));
    MicroAPI::Div(divResultReg, ncIndexReg, constReg, allMaskB32);
    MicroAPI::Muls(divResultReg, divResultReg, inputNcSize, allMaskB32);
    MicroAPI::Sub(srcReg, srcReg, divResultReg, allMaskB32);
    ConvertIndexWithoutPadAlign(srcReg, wStrideOffset, hInputActualPad, left, wInput, hIndexBase, hInput,
                                dstReg, ncInputOffset);
}

// MultiNcGather: multiple N batches fit in one VReg
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::MultiNcGather(
    __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
{
    uint16_t hKernel = tilingData_.common.hKernel;
    uint16_t wKernel = tilingData_.common.wKernel;
    uint32_t wStride = tilingData_.common.wStride;
    uint16_t rate3D = hInputActualPad_ * wInputActualAlignedPad_;
    uint16_t num2D = hArgmaxActual_ * wArgmaxActual_;
    uint16_t rate2D = tilingData_.common.hStride * wInputActualAlignedPad_;
    uint16_t wOutputActual = wArgmaxActual_;
    uint16_t eachBatchCount = hArgmaxActual_ * wArgmaxActual_;
    uint16_t ncBatchCount = vlT2_ / eachBatchCount;
    uint16_t ncLoopTimes = highAxisActual_ / ncBatchCount;
    uint16_t ncTail = highAxisActual_ - ncLoopTimes * ncBatchCount;
    if (ncTail == 0) {
        ncLoopTimes = ncLoopTimes - 1;
        ncTail = ncBatchCount;
    }
    uint16_t repeatsElem = ncBatchCount * eachBatchCount;
    uint16_t tailRepeatsElem = ncTail * eachBatchCount;
    TYPE_ARGMAX left = wArgmaxActualStart * tilingData_.common.wStride - tilingData_.common.padW;
    TYPE_ARGMAX hIndexBase = hArgmaxActualStart * tilingData_.common.hStride - tilingData_.common.padH;
    TYPE_ARGMAX hInput = tilingData_.hInput;
    TYPE_ARGMAX wInput = tilingData_.wInput;
    uint32_t hInputActualPad = hInputActualPad_;
    uint32_t wInputActualAlignedPad = wInputActualAlignedPad_;
    uint32_t hOutputActual = hArgmaxActual_;
    uint32_t wOutputActualAligned = wOutputAligned_;
    uint32_t hDilation = dilationH_;
    uint32_t wDilation = dilationW_;
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> indexReg;
        MicroAPI::RegTensor<int32_t> maxIndexReg;
        MicroAPI::RegTensor<TYPE_ARGMAX> maxIndexConvertReg;
        MicroAPI::UnalignReg u1;
        __local_mem__ TYPE_ARGMAX* argmaxAddrLocal = argmaxAddr;
        CalGatherIndex3D<int32_t>(indexReg, rate3D, num2D, rate2D, wOutputActual, wStride);
        for (uint16_t nc = 0; nc < ncLoopTimes; nc++) {
            uint32_t wOffset = nc * ncBatchCount * hInputActualPad * wInputActualAlignedPad;
            ProcessW(computeAddr, wOffset, wInputActualAlignedPad, hInputActualPad,
                     indexReg, hKernel, wKernel, repeatsElem,
                     maxIndexReg, hDilation, wDilation);
            ConvertIndexWithoutPadAlignNc(maxIndexReg, wInputActualAlignedPad, hInputActualPad, left, wInput, hIndexBase, hInput,
                                          maxIndexConvertReg, wOffset, num2D, rate3D);
            MicroAPI::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, repeatsElem);
            MicroAPI::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
        }
        uint32_t wOffsetTail = ncLoopTimes * ncBatchCount * hInputActualPad * wInputActualAlignedPad;
        ProcessW(computeAddr, wOffsetTail, wInputActualAlignedPad, hInputActualPad,
                 indexReg, hKernel, wKernel, tailRepeatsElem,
                 maxIndexReg, hDilation, wDilation);
        ConvertIndexWithoutPadAlignNc(maxIndexReg, wInputActualAlignedPad, hInputActualPad, left, wInput, hIndexBase, hInput,
                                      maxIndexConvertReg, wOffsetTail, num2D, rate3D);
        MicroAPI::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, tailRepeatsElem);
        MicroAPI::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
    }
    return;
}

// MultiRowGather: multiple H rows fit in one VReg
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::MultiRowGather(
    __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
{
    uint32_t wStride = tilingData_.common.wStride;
    uint32_t wOutputActual = wArgmaxActual_;
    uint16_t wKernel = tilingData_.common.wKernel;
    uint16_t hKernel = tilingData_.common.hKernel;

    uint16_t hBatchCount = vlT2_ / wArgmaxActual_;
    uint32_t rate2D = wInputActualAlignedPad_ * tilingData_.common.hStride;
    uint16_t hLoopTimes = hArgmaxActual_ / hBatchCount;
    uint16_t hTail = hArgmaxActual_ - hLoopTimes * hBatchCount;
    if (hTail == 0) {
        hLoopTimes = hLoopTimes - 1;
        hTail = hBatchCount;
    }
    uint16_t repeatsElem = hBatchCount * wArgmaxActual_;
    uint16_t tailRepeatsElem = hTail * wArgmaxActual_;
    TYPE_ARGMAX left = wArgmaxActualStart * tilingData_.common.wStride - tilingData_.common.padW;
    TYPE_ARGMAX hIndexBase = hArgmaxActualStart * tilingData_.common.hStride - tilingData_.common.padH;
    TYPE_ARGMAX hInput = tilingData_.hInput;
    TYPE_ARGMAX wInput = tilingData_.wInput;
    uint32_t highAxisActual = highAxisActual_;
    uint32_t hInputActualPad = hInputActualPad_;
    uint32_t wInputActualAlignedPad = wInputActualAlignedPad_;
    uint32_t hOutputActual = hArgmaxActual_;
    uint32_t hStride = tilingData_.common.hStride;
    uint32_t hDilation = dilationH_;
    uint32_t wDilation = dilationW_;
    for (uint16_t nc = 0; nc < static_cast<uint16_t>(highAxisActual); nc++) {
        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<int32_t> indexReg;
            MicroAPI::RegTensor<int32_t> maxIndexReg;
            MicroAPI::RegTensor<TYPE_ARGMAX> maxIndexConvertReg;
            MicroAPI::UnalignReg u1;
            __local_mem__ TYPE_ARGMAX* argmaxAddrLocal;
            int32_t ncInputOffset = nc * hInputActualPad * wInputActualAlignedPad;
            argmaxAddrLocal = argmaxAddr + nc * hOutputActual * wOutputActual;
            CalGatherIndex2D<int32_t>(indexReg, rate2D, wOutputActual, wStride);
            for (uint16_t hLoop = 0; hLoop < hLoopTimes; hLoop++) {
                int32_t wOffset = ncInputOffset +
                    hLoop * hBatchCount * hStride * wInputActualAlignedPad;
                ProcessW(computeAddr, wOffset, wInputActualAlignedPad, hInputActualPad,
                         indexReg, hKernel, wKernel, repeatsElem,
                         maxIndexReg, hDilation, wDilation);
                ConvertIndexWithoutPadAlign(maxIndexReg, wInputActualAlignedPad, hInputActualPad, left, wInput, hIndexBase, hInput,
                                            maxIndexConvertReg, ncInputOffset);
                MicroAPI::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, repeatsElem);
                MicroAPI::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
            }
            int32_t wOffsetTail = ncInputOffset +
                hLoopTimes * hBatchCount * hStride * wInputActualAlignedPad;
            ProcessW(computeAddr, wOffsetTail, wInputActualAlignedPad, hInputActualPad,
                     indexReg, hKernel, wKernel, tailRepeatsElem,
                     maxIndexReg, hDilation, wDilation);
            ConvertIndexWithoutPadAlign(maxIndexReg, wInputActualAlignedPad, hInputActualPad, left, wInput, hIndexBase, hInput,
                                        maxIndexConvertReg, ncInputOffset);
            MicroAPI::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, tailRepeatsElem);
            MicroAPI::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
        }
    }
    return;
}

// SingleRowGather: one W row at a time
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::SingleRowGather(
    __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
{
    uint16_t loopW = wArgmaxActual_ / vlT2_;
    uint16_t repeatsElem = vlT2_;
    uint16_t tailRepeatsElem = wArgmaxActual_ - loopW * vlT2_;
    uint16_t hKernel = tilingData_.common.hKernel;
    uint16_t wKernel = tilingData_.common.wKernel;
    if (tailRepeatsElem == 0) {
        loopW = loopW - 1;
        tailRepeatsElem = repeatsElem;
    }
    uint32_t hStride = tilingData_.common.hStride;
    uint32_t wStride = tilingData_.common.wStride;
    TYPE_ARGMAX left = wArgmaxActualStart * tilingData_.common.wStride - tilingData_.common.padW;
    TYPE_ARGMAX wInput = tilingData_.wInput;
    TYPE_ARGMAX hInput = tilingData_.hInput;
    TYPE_ARGMAX hIndexBase = hArgmaxActualStart * tilingData_.common.hStride - tilingData_.common.padH;
    uint32_t highAxisActual = highAxisActual_;
    uint32_t hOutputActual = hArgmaxActual_;
    uint32_t wOutputActual = wArgmaxActual_;
    uint32_t hInputActualPad = hInputActualPad_;
    uint32_t wInputActualAlignedPad = wInputActualAlignedPad_;
    uint32_t hDilation = dilationH_;
    uint32_t wDilation = dilationW_;
    for (uint16_t nc = 0; nc < static_cast<uint16_t>(highAxisActual); nc++) {
        for (uint16_t hLoop = 0; hLoop < static_cast<uint16_t>(hOutputActual); hLoop++) {
            __VEC_SCOPE__
            {
                MicroAPI::RegTensor<int32_t> indexReg;
                MicroAPI::RegTensor<int32_t> maxIndexReg;
                MicroAPI::RegTensor<TYPE_ARGMAX> maxIndexConvertReg;
                MicroAPI::UnalignReg u1;
                MicroAPI::Arange(indexReg, static_cast<int32_t>(0));
                MicroAPI::MaskReg preg = MicroAPI::CreateMask<TYPE_ORIG_X, MicroAPI::MaskPattern::ALL>();
                MicroAPI::Muls(indexReg, indexReg, static_cast<int32_t>(wStride), preg);

                int32_t ncInOffset = nc * hInputActualPad * wInputActualAlignedPad;
                int32_t ncOutOffset = nc * hOutputActual * wOutputActual;
                int32_t vfMaxAddrOffset = ncOutOffset + hLoop * wOutputActual;
                __local_mem__ TYPE_ARGMAX* argmaxAddrLocal = argmaxAddr + vfMaxAddrOffset;
                for (uint16_t wLoop = 0; wLoop < loopW; wLoop++) {
                    int32_t wOffset =
                        ncInOffset + hLoop * wInputActualAlignedPad * hStride
                        + wLoop * repeatsElem * wStride;
                    ProcessW(
                        computeAddr, wOffset, wInputActualAlignedPad, hInputActualPad, indexReg, hKernel,
                        wKernel, repeatsElem, maxIndexReg, hDilation, wDilation);
                    ConvertIndexWithoutPadAlign(maxIndexReg, wInputActualAlignedPad, hInputActualPad, left, wInput, hIndexBase, hInput,
                                                maxIndexConvertReg, ncInOffset);
                    MicroAPI::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, repeatsElem);
                    MicroAPI::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
                }
                int32_t wOffsetTail =
                    ncInOffset + hLoop * wInputActualAlignedPad * hStride
                    + loopW * repeatsElem * wStride;
                ProcessW(
                    computeAddr, wOffsetTail, wInputActualAlignedPad, hInputActualPad, indexReg, hKernel,
                    wKernel, tailRepeatsElem, maxIndexReg, hDilation, wDilation);
                ConvertIndexWithoutPadAlign(maxIndexReg, wInputActualAlignedPad, hInputActualPad, left, wInput, hIndexBase, hInput,
                                            maxIndexConvertReg, ncInOffset);
                MicroAPI::DataCopyUnAlign(argmaxAddrLocal, maxIndexConvertReg, u1, tailRepeatsElem);
                MicroAPI::DataCopyUnAlignPost(argmaxAddrLocal, u1, 0);
            }
        }
    }
    return;
}

// DupBufferNegInf: fill buffer with -inf
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::DupBufferNegInf(
    __local_mem__ TYPE_ORIG_X* dstAddr, uint32_t repeatElm, uint16_t loop, uint32_t tail)
{
    MicroAPI::RegTensor<TYPE_ORIG_X> v0;
    SetNegInfReg<TYPE_ORIG_X>(v0);
    MicroAPI::MaskReg preg = MicroAPI::CreateMask<TYPE_ORIG_X, MicroAPI::MaskPattern::ALL>();
    uint32_t maskCount = tail;
    for (uint16_t i = 0; i < loop; i++) {
        MicroAPI::DataCopy<TYPE_ORIG_X, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dstAddr, v0, repeatElm, preg);
    }
    preg = MicroAPI::UpdateMask<TYPE_ORIG_X>(maskCount);
    MicroAPI::DataCopy<TYPE_ORIG_X, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dstAddr, v0, repeatElm, preg);
}

// CopyToCalcBuffer: copy valid data into padded calc buffer (no D dimension)
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::CopyToCalcBuffer(
    __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr, uint16_t batch, uint16_t rows,
    uint16_t loopCols, uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride,
    uint32_t srcRowStride, uint32_t dstBatchStride,
    uint32_t dstRowStride, uint32_t dstRowOffset, uint32_t dstColOffset)
{
    MicroAPI::RegTensor<TYPE_ORIG_X> v0;
    MicroAPI::UnalignReg u0;
    for (uint16_t i = 0; i < batch; i++) {
        for (uint16_t j = 0; j < rows; j++) {
            __local_mem__ TYPE_ORIG_X* curSrcAddr = srcAddr + i * srcBatchStride + j * srcRowStride;
            __local_mem__ TYPE_ORIG_X* curDstAddr =
                dstAddr + i * dstBatchStride + (j + dstRowOffset) * dstRowStride + dstColOffset;
            for (uint16_t k = 0; k < loopCols; k++) {
                MicroAPI::DataCopy<TYPE_ORIG_X, MicroAPI::PostLiteral::POST_MODE_UPDATE>(v0, curSrcAddr, repeatElm);
                MicroAPI::DataCopyUnAlign(curDstAddr, v0, u0, repeatElm);
            }
            MicroAPI::DataCopy<TYPE_ORIG_X, MicroAPI::PostLiteral::POST_MODE_UPDATE>(v0, curSrcAddr, repeatElm);
            MicroAPI::DataCopyUnAlign(curDstAddr, v0, u0, tailCols);
            MicroAPI::DataCopyUnAlignPost(curDstAddr, u0, 0);
        }
    }
}

// DupAndCopyToCalcBuffer: fill -inf then copy valid data (no D dimension)
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::DupAndCopyToCalcBuffer(
    __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr)
{
    uint16_t loopCols = wInputActualNoPad_ / vlT1_;
    uint16_t tailCols = wInputActualNoPad_ - loopCols * vlT1_;
    uint32_t wInputActualNoPadAlign =
        CeilDivision(wInputActualNoPad_, BLOCK_SIZE / sizeof(TYPE_ORIG_X)) * BLOCK_SIZE / sizeof(TYPE_ORIG_X);
    uint32_t totalInputPad = tilingData_.common.nOutputInner * hInputActualPad_ * wInputActualAlignedPad_;
    uint16_t loopDup = totalInputPad / vlT1_;
    uint32_t tailDup = totalInputPad - loopDup * vlT1_;
    uint32_t dstRowOffset = topOffsetToInputTop_;
    uint32_t dstColOffset = leftOffsetToInputLeft_;
    uint32_t srcBatchStride = hInputActualNoPad_ * wInputActualNoPadAlign;
    uint32_t dstBatchStride = hInputActualPad_ * wInputActualAlignedPad_;
    __VEC_SCOPE__
    {
        DupBufferNegInf(dstAddr, vlT1_, loopDup, tailDup);
        CopyToCalcBuffer(
            dstAddr, srcAddr, highAxisActual_, hInputActualNoPad_, loopCols, tailCols, vlT1_,
            srcBatchStride, wInputActualNoPadAlign, dstBatchStride, wInputActualAlignedPad_,
            dstRowOffset, dstColOffset);
    }
    return;
}
}
#endif // MAX_POOL_GRAD_NHWC_SMALL_KERNEL_IMPL_GATHER_H