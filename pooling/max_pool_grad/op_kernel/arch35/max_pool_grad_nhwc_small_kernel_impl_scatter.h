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
 * \file max_pool_grad_nhwc_small_kernel_impl_scatter.h
 * \brief
 */

 #ifndef MAX_POOL_GRAD_NHWC_SMALL_KERNEL_IMPL_SCATTER_H
#define MAX_POOL_GRAD_NHWC_SMALL_KERNEL_IMPL_SCATTER_H

#include "max_pool_grad_nhwc_small_kernel_scatter.h"
#include "max_pool_grad_nhwc_small_kernel.h"

namespace MaxPoolGradNHWCSmallKernelNameSpace
{

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(outputBufferSize_) / sizeof(TYPE_ORIG_X);
    LocalTensor<TYPE_ORIG_X> yLocal = outputQue_.AllocTensor<TYPE_ORIG_X>();
    Duplicate(yLocal, TYPE_ORIG_X(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
    return;
}

// singleLineProcessVF: W dimension exceeds VReg capacity, process one W-line at a time
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::singleLineProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wArgmaxActual = wArgmaxActual_;
    int64_t wArgmaxAligned = wArgmaxAligned_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    uint16_t wProBatchSize = curWProBatchSize_;
    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(TYPE_ARGMAX);
    uint16_t repeatimes = wFullBatchCount / computeSizeT2;
    uint16_t wRemain = wArgmaxActual - repeatimes * wProBatchSize * computeSizeT2;
    uint32_t wRemainBatchCount = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain % wProBatchSize;
    uint32_t one = 1;
    uint32_t all = computeSizeT2;
    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
        uint32_t highIndexOffset = highIdx * hArgmaxActual * wArgmaxActual;
        uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
        for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
            {
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                    }
                    AscendC::MicroAPI::RegTensor<T3> cInputConstReg;
                    AscendC::MicroAPI::Duplicate(cInputConstReg, T3(cInput_));
                    AscendC::MicroAPI::RegTensor<T3> wcInputConstReg;
                    AscendC::MicroAPI::Duplicate(wcInputConstReg, T3(wInput_ * cInput_));
                    AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);
                    GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad, wProBatchSize);
                    for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                        for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                            uint32_t offset = (wBatchIdx + wRepeatIdx * computeSizeT2 * wProBatchSize +
                                            hIdx * wArgmaxAligned + highArgmaxOffset);
                            uint32_t indexOffset = (wBatchIdx + wRepeatIdx * computeSizeT2 * wProBatchSize +
                                            hIdx * wArgmaxActual + highIndexOffset);
                            AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                            AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                            DoSingleNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                                yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, all,
                                wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                                wOutputAligned, 1, highOutputOffset, zeroConstReg, hMaxReg, wMaxReg);
                        }
                    }
                }
                __VEC_SCOPE__
                {
                    AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                    AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                    AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                    if constexpr (IS_CHECK_RANGE == 1) {
                        AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                        AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                        AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                    }
                    AscendC::MicroAPI::RegTensor<T3> cInputConstReg;
                    AscendC::MicroAPI::Duplicate(cInputConstReg, T3(cInput_));
                    AscendC::MicroAPI::RegTensor<T3> wcInputConstReg;
                    AscendC::MicroAPI::Duplicate(wcInputConstReg, T3(wInput_ * cInput_));
                    AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                    AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
                    AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
                    AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);
                    GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad, wProBatchSize);
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t offset = (wBatchIdx + repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned +
                                    highArgmaxOffset);
                        uint32_t indexOffset = (wBatchIdx + repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxActual +
                                    highIndexOffset);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                        DoSingleNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, wRemainBatchCount,
                            wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                            wOutputAligned, 1, highOutputOffset, zeroConstReg, hMaxReg, wMaxReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        uint32_t offset = (wBatchIdx + wRemainBatchCount * wProBatchSize +
                                    repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned + highArgmaxOffset);
                        uint32_t indexOffset = (wBatchIdx + wRemainBatchCount * wProBatchSize +
                                    repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxActual + highIndexOffset);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                        DoSingleNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, one,
                            wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                            wOutputAligned, 1, highOutputOffset, zeroConstReg, hMaxReg, wMaxReg);
                    }
                }
            }
        }
    }
}
// multipleLineHwProcessVF: H×W fits in VReg with batching, process H rows concurrently
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::multipleLineHwProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wArgmaxAligned = wArgmaxAligned_;
    int64_t wArgmaxActual = wArgmaxActual_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;
    uint16_t hConcurrentCount = V_REG_SIZE / (wFullBatchCount * sizeof(TYPE_ARGMAX));
    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hArgmaxActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;
    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;
    uint32_t blockOne = 1 * hConcurrentCount;
    uint32_t remainBatchOne = 1 * hRemainBatchCount;
    uint32_t remainTailOne = 1;
    uint32_t maskBlock = wFullBatchCount * hConcurrentCount;
    uint32_t maskRemainBatch = wFullBatchCount * hRemainBatchCount;
    uint32_t maskRemainTail = wFullBatchCount;

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
        uint32_t highIndexOffset = highIdx * hArgmaxActual * wArgmaxActual;
        uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
        // Block concurrent part
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }
            AscendC::MicroAPI::RegTensor<T3> cInputConstReg;
            AscendC::MicroAPI::Duplicate(cInputConstReg, T3(cInput_));
            AscendC::MicroAPI::RegTensor<T3> wcInputConstReg;
            AscendC::MicroAPI::Duplicate(wcInputConstReg, T3(wInput_ * cInput_));
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGradOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                                wArgmaxActual, wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual);
            GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad, wProBatchSize, hProBatchSize,
                                wArgmaxAligned, wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGradOne, hProBatchSize, wArgmaxAligned);
            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        TYPE_ARGMAX offset = (highArgmaxOffset + wBatchIdx + hProBatchIdx * wArgmaxAligned +
                                    hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount);
                        TYPE_ARGMAX indexOffset = (highIndexOffset + wBatchIdx + hProBatchIdx * wArgmaxActual +
                                    hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                        DoSingleNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, maskBlock,
                            wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                            wOutputAligned, 1, highOutputOffset, zeroConstReg, hMaxReg, wMaxReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        TYPE_ARGMAX offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                                    hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount + highArgmaxOffset);
                        TYPE_ARGMAX indexOffset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                    hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount + highIndexOffset);
                        AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, offset, allMaskU32);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                        DoSingleNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, blockOne,
                            wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                            wOutputAligned, 1, highOutputOffset, zeroConstReg, hMaxReg, wMaxReg);
                    }
                }
            }
        }
        // Remain batch part
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }
            AscendC::MicroAPI::RegTensor<T3> cInputConstReg;
            AscendC::MicroAPI::Duplicate(cInputConstReg, T3(cInput_));
            AscendC::MicroAPI::RegTensor<T3> wcInputConstReg;
            AscendC::MicroAPI::Duplicate(wcInputConstReg, T3(wInput_ * cInput_));
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGradOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                                wArgmaxActual, wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual);
            GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad, wProBatchSize, hProBatchSize,
                                wArgmaxAligned, wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGradOne, hProBatchSize, wArgmaxAligned);
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    TYPE_ARGMAX offset =
                        (wBatchIdx + hProBatchIdx * wArgmaxAligned +
                        blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxAligned + highArgmaxOffset);
                    TYPE_ARGMAX indexOffset =
                        (wBatchIdx + hProBatchIdx * wArgmaxActual +
                        blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual + highIndexOffset);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                    DoSingleNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, maskRemainBatch,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, highOutputOffset, zeroConstReg, hMaxReg, wMaxReg);
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    TYPE_ARGMAX offset =
                        (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                        blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxAligned + highArgmaxOffset);
                    TYPE_ARGMAX indexOffset =
                        (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                        blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual + highIndexOffset);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, offset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                    DoSingleNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, remainBatchOne,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, highOutputOffset, zeroConstReg, hMaxReg, wMaxReg);
                }
            }
        }
        // Remain tail part
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }
            AscendC::MicroAPI::RegTensor<T3> cInputConstReg;
            AscendC::MicroAPI::Duplicate(cInputConstReg, T3(cInput_));
            AscendC::MicroAPI::RegTensor<T3> wcInputConstReg;
            AscendC::MicroAPI::Duplicate(wcInputConstReg, T3(wInput_ * cInput_));
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegGradOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                                wArgmaxActual, wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual);
            GenInitial2DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad, wProBatchSize, hProBatchSize,
                                wArgmaxAligned, wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGradOne, hProBatchSize, wArgmaxAligned);
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    TYPE_ARGMAX offset =
                        (wBatchIdx + hProBatchIdx * wArgmaxAligned +
                        hRemainBatchCount * hProBatchSize * wArgmaxAligned +
                        blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxAligned + highArgmaxOffset);
                    TYPE_ARGMAX indexOffset =
                        (wBatchIdx + hProBatchIdx * wArgmaxActual +
                        hRemainBatchCount * hProBatchSize * wArgmaxActual +
                        blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual + highIndexOffset);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, offset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                    DoSingleNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, maskRemainTail,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, highOutputOffset, zeroConstReg, hMaxReg, wMaxReg);
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    TYPE_ARGMAX offset =
                        (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                        hRemainBatchCount * hProBatchSize * wArgmaxAligned +
                        blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxAligned + highArgmaxOffset);
                    TYPE_ARGMAX indexOffset =
                        (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                        hRemainBatchCount * hProBatchSize * wArgmaxActual +
                        blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual + highIndexOffset);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, offset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                    DoSingleNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, remainTailOne,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, highOutputOffset, zeroConstReg, hMaxReg, wMaxReg);
                }
            }
        }
    }
}
// multipleLineProcessVF2: multiple N×H×W fit in VReg, process N batches concurrently
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::multipleLineProcessVF2(
    __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr,
    __local_mem__ TYPE_ARGMAX* argmaxAddr, __local_mem__ uint32_t* helpAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wArgmaxAligned = wArgmaxAligned_;
    int64_t wArgmaxActual = wArgmaxActual_;
    uint16_t hArgmaxActual = hArgmaxActual_;
    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;
    uint32_t hwFullBatchCount = wFullBatchCount * hFullBatchCount;
    uint16_t hwConcurrentCount = V_REG_SIZE / (hwFullBatchCount * sizeof(TYPE_ARGMAX));
    uint16_t hRemainTail = hArgmaxActual - hFullBatchCount * hProBatchSize;
    int32_t highOutputPlaneActual = hOutputActual * wOutputAligned;
    int32_t highArgmaxPlaneActual = hArgmaxActual * wArgmaxActual;
    int64_t highStride = hArgmaxActual * wArgmaxAligned;

    uint16_t nBlockConcurrentCount = highAxisActual / hwConcurrentCount;
    uint16_t nRemain = highAxisActual - nBlockConcurrentCount * hwConcurrentCount;

    // Block concurrent part: process hwConcurrentCount N-batches at a time
    for (uint16_t nIdx = 0; nIdx < nBlockConcurrentCount; nIdx++) {
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                }
                AscendC::MicroAPI::RegTensor<T3> cInputConstReg;
                AscendC::MicroAPI::Duplicate(cInputConstReg, T3(cInput_));
                AscendC::MicroAPI::RegTensor<T3> wcInputConstReg;
                AscendC::MicroAPI::Duplicate(wcInputConstReg, T3(wInput_ * cInput_));
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegGradOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                uint32_t mask0 = hwConcurrentCount * hwFullBatchCount;
                uint32_t mask1 = hwConcurrentCount * hFullBatchCount;
                GenInitial3DHighIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex,
                    highArgmaxPlaneActual, wProBatchSize, hProBatchSize, wArgmaxActual, wFullBatchCount, hFullBatchCount);
                Gen3DHighIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne,
                    highArgmaxPlaneActual, hProBatchSize, wArgmaxActual, hFullBatchCount);
                GenInitial3DHighIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad,
                    highStride, wProBatchSize, hProBatchSize, wArgmaxAligned, wFullBatchCount, hFullBatchCount);
                Gen3DHighIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGradOne,
                    highStride, hProBatchSize, wArgmaxAligned, hFullBatchCount);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    TYPE_ARGMAX gradOffset = (wBatchIdx
                                + hProBatchIdx * wArgmaxAligned
                                + nIdx * hwConcurrentCount * highStride);
                    TYPE_ARGMAX indexOffset = (wBatchIdx
                                + hProBatchIdx * wArgmaxActual
                                + nIdx * hwConcurrentCount * highArgmaxPlaneActual);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, gradOffset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                    DoMulNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, mask0,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, nIdx * hwConcurrentCount * highOutputPlaneActual,
                        zeroConstReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, highArgmaxPlaneActual, helpAddr);
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    TYPE_ARGMAX gradOffset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                + hProBatchIdx * wArgmaxAligned
                                + nIdx * hwConcurrentCount * highStride);
                    TYPE_ARGMAX indexOffset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                + hProBatchIdx * wArgmaxActual
                                + nIdx * hwConcurrentCount * highArgmaxPlaneActual);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, gradOffset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                    DoMulNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, mask1,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, nIdx * hwConcurrentCount * highOutputPlaneActual,
                        zeroConstReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, highArgmaxPlaneActual, helpAddr);
                }
            }
        }
        // hRemainTail part
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                }
                AscendC::MicroAPI::RegTensor<T3> cInputConstReg;
                AscendC::MicroAPI::Duplicate(cInputConstReg, T3(cInput_));
                AscendC::MicroAPI::RegTensor<T3> wcInputConstReg;
                AscendC::MicroAPI::Duplicate(wcInputConstReg, T3(wInput_ * cInput_));
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegGradOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                uint32_t mask2 = hwConcurrentCount * wFullBatchCount;
                uint32_t mask3 = hwConcurrentCount;
                GenInitial3DHighIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex,
                    highArgmaxPlaneActual, wProBatchSize, 1, wArgmaxActual, wFullBatchCount, 1);
                Gen3DHighIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne,
                    highArgmaxPlaneActual, 1, wArgmaxActual, 1);
                GenInitial3DHighIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad,
                    highStride, wProBatchSize, 1, wArgmaxAligned, wFullBatchCount, 1);
                Gen3DHighIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGradOne,
                    highStride, 1, wArgmaxAligned, 1);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    TYPE_ARGMAX gradOffset = (wBatchIdx
                                + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxAligned
                                + nIdx * hwConcurrentCount * highStride);
                    TYPE_ARGMAX indexOffset = (wBatchIdx
                                + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual
                                + nIdx * hwConcurrentCount * highArgmaxPlaneActual);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, gradOffset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                    DoMulNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, mask2,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, nIdx * hwConcurrentCount * highOutputPlaneActual,
                        zeroConstReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, highArgmaxPlaneActual, helpAddr);
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    TYPE_ARGMAX gradOffset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxAligned
                                + nIdx * hwConcurrentCount * highStride);
                    TYPE_ARGMAX indexOffset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual
                                + nIdx * hwConcurrentCount * highArgmaxPlaneActual);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, gradOffset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                    DoMulNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, mask3,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, nIdx * hwConcurrentCount * highOutputPlaneActual,
                        zeroConstReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, highArgmaxPlaneActual, helpAddr);
                }
            }
        }
    }

    // Remaining N batches (nRemain < hwConcurrentCount)
    if (nRemain > 0) {
        uint32_t nRemainHwBatch = nRemain * hwFullBatchCount;
        uint32_t nRemainHBatch = nRemain * hFullBatchCount;
        uint32_t nRemainWBatch = nRemain * wFullBatchCount;
        uint32_t nRemainOne = nRemain;
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                }
                AscendC::MicroAPI::RegTensor<T3> cInputConstReg;
                AscendC::MicroAPI::Duplicate(cInputConstReg, T3(cInput_));
                AscendC::MicroAPI::RegTensor<T3> wcInputConstReg;
                AscendC::MicroAPI::Duplicate(wcInputConstReg, T3(wInput_ * cInput_));
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegGradOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                GenInitial3DHighIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex,
                    highArgmaxPlaneActual, wProBatchSize, hProBatchSize, wArgmaxActual, wFullBatchCount, hFullBatchCount);
                Gen3DHighIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne,
                    highArgmaxPlaneActual, hProBatchSize, wArgmaxActual, hFullBatchCount);
                GenInitial3DHighIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad,
                    highStride, wProBatchSize, hProBatchSize, wArgmaxAligned, wFullBatchCount, hFullBatchCount);
                Gen3DHighIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGradOne,
                    highStride, hProBatchSize, wArgmaxAligned, hFullBatchCount);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    TYPE_ARGMAX gradOffset = (wBatchIdx
                                + hProBatchIdx * wArgmaxAligned
                                + nBlockConcurrentCount * hwConcurrentCount * highStride);
                    TYPE_ARGMAX indexOffset = (wBatchIdx
                                + hProBatchIdx * wArgmaxActual
                                + nBlockConcurrentCount * hwConcurrentCount * highArgmaxPlaneActual);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, gradOffset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                    DoMulNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, nRemainHwBatch,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, nBlockConcurrentCount * hwConcurrentCount * highOutputPlaneActual,
                        zeroConstReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, highArgmaxPlaneActual, helpAddr);
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    TYPE_ARGMAX gradOffset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                + hProBatchIdx * wArgmaxAligned
                                + nBlockConcurrentCount * hwConcurrentCount * highStride);
                    TYPE_ARGMAX indexOffset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                + hProBatchIdx * wArgmaxActual
                                + nBlockConcurrentCount * hwConcurrentCount * highArgmaxPlaneActual);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, gradOffset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                    DoMulNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, nRemainHBatch,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, nBlockConcurrentCount * hwConcurrentCount * highOutputPlaneActual,
                        zeroConstReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, highArgmaxPlaneActual, helpAddr);
                }
            }
        }
        // hRemainTail for nRemain
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
                AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
                AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
                if constexpr (IS_CHECK_RANGE == 1) {
                    AscendC::MicroAPI::Duplicate(zeroConstReg, TYPE_ARGMAX(0));
                    AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                    AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
                }
                AscendC::MicroAPI::RegTensor<T3> cInputConstReg;
                AscendC::MicroAPI::Duplicate(cInputConstReg, T3(cInput_));
                AscendC::MicroAPI::RegTensor<T3> wcInputConstReg;
                AscendC::MicroAPI::Duplicate(wcInputConstReg, T3(wInput_ * cInput_));
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegGrad;
                AscendC::MicroAPI::RegTensor<uint32_t> initialRegGradOne;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegGrad;
                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                GenInitial3DHighIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex,
                    highArgmaxPlaneActual, wProBatchSize, 1, wArgmaxActual, wFullBatchCount, 1);
                Gen3DHighIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne,
                    highArgmaxPlaneActual, 1, wArgmaxActual, 1);
                GenInitial3DHighIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGrad,
                    highStride, wProBatchSize, 1, wArgmaxAligned, wFullBatchCount, 1);
                Gen3DHighIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegGradOne,
                    highStride, 1, wArgmaxAligned, 1);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    TYPE_ARGMAX gradOffset = (wBatchIdx
                                + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxAligned
                                + nBlockConcurrentCount * hwConcurrentCount * highStride);
                    TYPE_ARGMAX indexOffset = (wBatchIdx
                                + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual
                                + nBlockConcurrentCount * hwConcurrentCount * highArgmaxPlaneActual);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGrad, gradOffset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, indexOffset, allMaskU32);
                    DoMulNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, nRemainWBatch,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, nBlockConcurrentCount * hwConcurrentCount * highOutputPlaneActual,
                        zeroConstReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, highArgmaxPlaneActual, helpAddr);
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    TYPE_ARGMAX gradOffset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxAligned
                                + nBlockConcurrentCount * hwConcurrentCount * highStride);
                    TYPE_ARGMAX indexOffset = (wBatchIdx + wProBatchSize * wFullBatchCount
                                + (hProBatchIdx + hFullBatchCount * hProBatchSize) * wArgmaxActual
                                + nBlockConcurrentCount * hwConcurrentCount * highArgmaxPlaneActual);
                    AscendC::MicroAPI::Adds(parallelRegGrad, initialRegGradOne, gradOffset, allMaskU32);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, indexOffset, allMaskU32);
                    DoMulNCNhwc<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegGrad, nRemainOne,
                        wcInputConstReg, cInputConstReg, curHIndex, curWIndex,
                        wOutputAligned, 1, nBlockConcurrentCount * hwConcurrentCount * highOutputPlaneActual,
                        zeroConstReg, hMaxReg, wMaxReg,
                        highOutputPlaneActual, highArgmaxPlaneActual, helpAddr);
                }
            }
        }
    }
}
}
#endif  // MAX_POOL_GRAD_NHWC_SMALL_KERNEL_IMPL_SCATTER_H