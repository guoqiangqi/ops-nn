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
 * \file max_pool_grad_nchw_big_kernel_all.h
 * \brief MaxPoolGrad NCHW BigKernel single-file version
 *
 * 说明：
 * 1. 本文件将 backward scatter base 与 big-kernel 实现放到同一个文件中；
 * 2. 该版本与“pure-overlap、HW 不切、只切 NC”的 big-kernel tiling 对齐；
 * 3. common tiling 字段完全按 BackwardBase 的 block 语义消费；
 * 4. big-kernel 侧按 block 粒度逐块 forward 产整 NC 面 argmax，再转 backward scatter。
 */

#ifndef MAX_POOL_GRAD_NCHW_BIG_KERNEL_ALL_H_
#define MAX_POOL_GRAD_NCHW_BIG_KERNEL_ALL_H_

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool_grad_struct.h"
#include "./inc/platform.h"
#include "./././pool_grad_common/op_kernel/arch35/max_pool_grad_with_argmax_base_common.h"
#include "./././pool_grad_common/op_kernel/arch35/max_pool_grad_nchw_scatter_common.h"
#include "./././max_pool_with_argmax_v3/op_kernel/arch35/max_pool_with_argmax_v3_big_kernel.h"

namespace MaxPoolGradNCHWBackwardBaseNameSpace {
using namespace AscendC;
using MaxPoolGradNCHWTilingCommonData =
    MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;

using MaxPoolGradNCHWNameSpace::DoMulNCNchw;
using MaxPoolGradNCHWNameSpace::DoSingleNCNchw;
using MaxPoolGradNCHWNameSpace::Gen2DIndexOne;
using MaxPoolGradNCHWNameSpace::Gen3DIndexOne;
using MaxPoolGradNCHWNameSpace::GenInitial1DIndices;
using MaxPoolGradNCHWNameSpace::GenInitial2DIndices;
using MaxPoolGradNCHWNameSpace::GenInitial3DIndices;
using MaxPoolGradWithArgmaxNHWCNameSpace::PEnd;
using MaxPoolGradWithArgmaxNHWCNameSpace::PStart;

constexpr int32_t BK_BUFFER_NUM = 2;
constexpr int64_t RATIO = 2;
constexpr int32_t HELP_BUFFER = 1024;
constexpr uint32_t DOUBLE = 2;

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
class MaxPoolGradNCHWBackwardBase {
public:
    __aicore__ inline MaxPoolGradNCHWBackwardBase()
    {}

protected:
    __aicore__ inline void ParseTilingData(const MaxPoolGradNCHWTilingCommonData& tilingData);
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void CopyInGrad();
    __aicore__ inline void CopyOut();
    __aicore__ inline void ProcessNoArgmaxBlock();
    __aicore__ inline void BackwardCompute(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void singleLineProcessVF(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void multipleLineHwProcessVF(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr);
    __aicore__ inline void multipleLineProcessVF2(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);

    TQue<QuePosition::VECIN, BK_BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BK_BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> argmaxBuf_;
    TBuf<QuePosition::VECCALC> helpBuf_;

    GlobalTensor<T1> gradGm_;
    GlobalTensor<T1> yGm_;

    uint32_t blockIdx_ = 0;

    int64_t hArgmax_ = 1;
    int64_t wArgmax_ = 1;
    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;
    int64_t kernelH_ = 1;
    int64_t kernelW_ = 1;
    int64_t strideH_ = 1;
    int64_t strideW_ = 1;
    int64_t padH_ = 0;
    int64_t padW_ = 0;
    int64_t dilationH_ = 1;
    int64_t dilationW_ = 1;
    int64_t highAxisInner_ = 1;
    int64_t highAxisTail_ = 1;
    int64_t highAxisOuter_ = 1;
    int64_t highAxisActual_ = 1;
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
    int64_t hArgmaxActual_ = 0;
    int64_t wArgmaxActual_ = 0;
    int64_t wArgmaxAligned_ = 0;
    int64_t hArgmaxActualStart_ = 0;
    int64_t wArgmaxActualStart_ = 0;
    int64_t highAxisArgmaxOffset_ = 0;
    int64_t hAxisArgmaxOffset_ = 0;
    int64_t wAxisArgmaxOffset_ = 0;
    int64_t argmaxPlaneSize_ = 1;
    int64_t hProBatchSize_ = 1;
    int64_t wProBatchSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T1);
    constexpr static uint16_t vlT2_ = platform::GetVRegSize() / sizeof(T2);
};

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::ParseTilingData(
    const MaxPoolGradNCHWTilingCommonData& tilingData)
{
    hArgmax_ = tilingData.hArgmax;
    wArgmax_ = tilingData.wArgmax;
    hOutput_ = tilingData.hOutput;
    wOutput_ = tilingData.wOutput;
    kernelH_ = tilingData.hKernel;
    kernelW_ = tilingData.wKernel;
    strideH_ = tilingData.hStride;
    strideW_ = tilingData.wStride;
    padH_ = tilingData.padH;
    padW_ = tilingData.padW;
    dilationH_ = tilingData.dilationH;
    dilationW_ = tilingData.dilationW;
    highAxisInner_ = tilingData.highAxisInner;
    highAxisTail_ = tilingData.highAxisTail;
    highAxisOuter_ = tilingData.highAxisOuter;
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
    argmaxBufferSize_ = tilingData.argmaxBufferSize;
    hProBatchSize_ = tilingData.hProBatchSize;
    wProBatchSize_ = tilingData.wProBatchSize;
    argmaxPlaneSize_ = hArgmax_ * wArgmax_;
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;
    highAxisIndex_ = baseBlockIdx / (hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = highAxisIndex_ == (highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_;

    int64_t tempTail = baseBlockIdx % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempTail / wOutputOuter_;
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;
    wAxisIndex_ = tempTail % wOutputOuter_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;

    wOutputAligned_ =
        (wOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;

    int64_t hArgmaxActualStart = PStart(hAxisIndex_ * hOutputInner_, padH_, kernelH_, dilationH_, strideH_);
    int64_t hArgmaxActualEnd = PEnd(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, padH_, strideH_, hArgmax_);
    int64_t wArgmaxActualStart = PStart(wAxisIndex_ * wOutputInner_, padW_, kernelW_, dilationW_, strideW_);
    int64_t wArgmaxActualEnd = PEnd(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, padW_, strideW_, wArgmax_);

    wArgmaxActual_ = wArgmaxActualEnd - wArgmaxActualStart;
    wArgmaxAligned_ =
        (wArgmaxActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    hArgmaxActual_ = hArgmaxActualEnd - hArgmaxActualStart;

    hArgmaxActualStart_ = hArgmaxActualStart;
    wArgmaxActualStart_ = wArgmaxActualStart;

    curHProBatchSize_ = hProBatchSize_ > hArgmaxActual_ ? hArgmaxActual_ : hProBatchSize_;
    curWProBatchSize_ = wProBatchSize_ > wArgmaxActual_ ? wArgmaxActual_ : wProBatchSize_;

    highAxisArgmaxOffset_ = highAxisIndex_ * highAxisInner_ * argmaxPlaneSize_;
    hAxisArgmaxOffset_ = hArgmaxActualStart * wArgmax_;
    wAxisArgmaxOffset_ = wArgmaxActualStart;
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::CopyInGrad()
{
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();
    int64_t argmaxGmOffset = highAxisArgmaxOffset_ + hAxisArgmaxOffset_ + wAxisArgmaxOffset_;

    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = highAxisActual_;
    loopModeParamsT1.loop1SrcStride = argmaxPlaneSize_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = hArgmaxActual_ * wArgmaxAligned_ * sizeof(T1);
    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);

    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(hArgmaxActual_),
        static_cast<uint32_t>(wArgmaxActual_ * sizeof(T1)),
        static_cast<uint32_t>((wArgmax_ - wArgmaxActual_) * sizeof(T1)),
        0,
        0};
    DataCopyPad(gradLocal, gradGm_[argmaxGmOffset], copyOutParamT1, paramsT1);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::CopyOut()
{
    LocalTensor<T1> yLocal = outputQue_.DeQue<T1>();
    int64_t outputPlaneSize = hOutput_ * wOutput_;
    int64_t highOutputAxisOffset = highAxisIndex_ * highAxisInner_ * outputPlaneSize;
    int64_t hOutputAxisOffset = hAxisIndex_ * hOutputInner_ * wOutput_;
    int64_t wOutputAxisOffset = wAxisIndex_ * wOutputInner_;
    int64_t outputGmOffset = highOutputAxisOffset + hOutputAxisOffset + wOutputAxisOffset;

    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = highAxisActual_;
    loopModeParamsT1.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = outputPlaneSize * sizeof(T1);
    SetLoopModePara(loopModeParamsT1, DataCopyMVType::UB_TO_OUT);

    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(hOutputActual_),
        static_cast<uint32_t>(wOutputActual_ * sizeof(T1)),
        0,
        static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T1)),
        0};
    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT1);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(outputBufferSize_) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    Duplicate(yLocal, T1(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::BackwardCompute(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr)
{
    uint32_t wConcurrentCount = wArgmaxActual_ / curWProBatchSize_;
    uint32_t hConcurrentCount = hArgmaxActual_ / curHProBatchSize_;
    if (wConcurrentCount * DOUBLE * sizeof(T2) > V_REG_SIZE) {
        singleLineProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * DOUBLE * sizeof(T2) > V_REG_SIZE) {
        multipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else {
        LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
        __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
        multipleLineProcessVF2(yAddr, gradAddr, argmaxAddr, helpAddr);
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::singleLineProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr)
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
    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(T2);
    uint16_t repeatimes = wFullBatchCount / computeSizeT2;
    uint16_t wRemain = wArgmaxActual - repeatimes * wProBatchSize * computeSizeT2;
    uint32_t wRemainBatchCount = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain % wProBatchSize;
    uint32_t one = 1;
    uint32_t all = computeSizeT2;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
        }

        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
        AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

        GenInitial1DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);

        for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
            uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
            uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
                for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        uint32_t offset =
                            (wBatchIdx + wRepeatIdx * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned +
                             highArgmaxOffset);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, all, wOutputConstReg,
                            curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg);
                    }
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    uint32_t offset =
                        (wBatchIdx + repeatimes * computeSizeT2 * wProBatchSize + hIdx * wArgmaxAligned +
                         highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, wRemainBatchCount,
                        wOutputConstReg, curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg,
                        hMaxReg);
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    uint32_t offset =
                        (wBatchIdx + wRemainBatchCount * wProBatchSize + repeatimes * computeSizeT2 * wProBatchSize +
                         hIdx * wArgmaxAligned + highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, one, wOutputConstReg,
                        curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg);
                }
            }
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::multipleLineHwProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr)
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

    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;

    uint16_t hConcurrentCount = V_REG_SIZE / (wFullBatchCount * sizeof(T2));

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

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
        }

        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
        AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        GenInitial2DIndices(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wArgmaxAligned,
            wFullBatchCount);
        Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxAligned);

        for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
            uint32_t highArgmaxOffset = highIdx * hArgmaxActual * wArgmaxAligned;
            uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 offset =
                            (wBatchIdx + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount + highArgmaxOffset);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, maskBlock, wOutputConstReg,
                            curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg);
                    }

                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T2 offset =
                            (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                             hIdx * wArgmaxAligned * hProBatchSize * hConcurrentCount + highArgmaxOffset);
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, blockOne, wOutputConstReg,
                            curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg);
                    }
                }
            }

            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset =
                        (wBatchIdx + hProBatchIdx * wArgmaxAligned +
                         blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxAligned + highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, maskRemainBatch,
                        wOutputConstReg, curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg,
                        hMaxReg);
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset =
                        (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                         blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxAligned + highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                    DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, remainBatchOne,
                        wOutputConstReg, curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg,
                        hMaxReg);
                }
            }

            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset =
                        (wBatchIdx + hProBatchIdx * wArgmaxAligned +
                         hRemainBatchCount * hProBatchSize * wArgmaxAligned +
                         blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxAligned + highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, maskRemainTail,
                        wOutputConstReg, curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg,
                        hMaxReg);
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset =
                        (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                         hRemainBatchCount * hProBatchSize * wArgmaxAligned +
                         blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxAligned + highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                    DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, remainTailOne, wOutputConstReg,
                        curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg);
                }
            }
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::multipleLineProcessVF2(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    int32_t highOutputPlaneActual = wOutputAligned * hOutputActual;
    int64_t highAxisActual = highAxisActual_;
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wArgmaxAligned = wArgmaxAligned_;
    int64_t wArgmaxActual = wArgmaxActual_;
    uint16_t hArgmaxActual = hArgmaxActual_;

    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;
    uint32_t whFullBatchCount = wFullBatchCount * hFullBatchCount;

    uint16_t highConcurrentCount = V_REG_SIZE / (whFullBatchCount * sizeof(T2));

    uint16_t highBlockConcurrentCount = highAxisActual / highConcurrentCount;
    uint16_t highBlockRemainTail = highAxisActual - highBlockConcurrentCount * highConcurrentCount;

    uint16_t hRemainTail = hArgmaxActual - hFullBatchCount * hProBatchSize;

    uint32_t mask0 = highConcurrentCount * whFullBatchCount;
    uint32_t mask1 = highConcurrentCount * hFullBatchCount * 1;
    uint32_t mask2 = highConcurrentCount * 1 * wFullBatchCount;
    uint32_t mask3 = highConcurrentCount * 1 * 1;
    uint32_t mask4 = highBlockRemainTail * whFullBatchCount;
    uint32_t mask5 = highBlockRemainTail * hFullBatchCount * 1;
    uint32_t mask6 = highBlockRemainTail * 1 * wFullBatchCount;
    uint32_t mask7 = highBlockRemainTail * 1 * 1;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::MicroAPI::Duplicate(zeroConstReg, T2(0));
            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
        }

        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
        AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        GenInitial3DIndices(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, wProBatchSize, hProBatchSize, wArgmaxAligned,
            wFullBatchCount, hFullBatchCount, hArgmaxActual);
        Gen3DIndexOne(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, hProBatchSize, wArgmaxAligned,
            hFullBatchCount, hArgmaxActual);

        GenInitial2DIndices(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, hArgmaxActual, wArgmaxAligned,
            wFullBatchCount);
        Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndexOne, hArgmaxActual, wArgmaxAligned);

        for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
            uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * hArgmaxActual * wArgmaxAligned;
            uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * hOutputActual * wOutputAligned;
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxAligned + highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                    DoMulNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, mask0, wOutputConstReg,
                        curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg,
                        highOutputPlaneActual, whFullBatchCount);
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset =
                        (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned +
                         highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);
                    DoMulNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, mask1, wOutputConstReg,
                        curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg,
                        highOutputPlaneActual, hFullBatchCount);
                }
            }

            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset =
                        (wBatchIdx + (hProBatchSize * hFullBatchCount + hProBatchIdx) * wArgmaxAligned +
                         highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                    DoMulNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, mask2, wOutputConstReg,
                        curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg,
                        highOutputPlaneActual, wFullBatchCount);
                }

                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset =
                        (wBatchIdx + wProBatchSize * wFullBatchCount +
                         (hProBatchSize * hFullBatchCount + hProBatchIdx) * wArgmaxAligned + highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);
                    DoMulNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, mask3, wOutputConstReg,
                        curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg,
                        highOutputPlaneActual, 1);
                }
            }
        }

        uint32_t highArgmaxOffset = highBlockConcurrentCount * highConcurrentCount * hArgmaxActual * wArgmaxAligned;
        uint32_t highOutputOffset = highBlockConcurrentCount * highConcurrentCount * hOutputActual * wOutputAligned;
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxAligned + highArgmaxOffset);
                AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                DoMulNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, mask4, wOutputConstReg, curHIndex,
                    curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg, highOutputPlaneActual,
                    whFullBatchCount);
            }

            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                T2 offset =
                    (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxAligned + highArgmaxOffset);
                AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);
                DoMulNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, mask5, wOutputConstReg, curHIndex,
                    curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg, highOutputPlaneActual,
                    hFullBatchCount);
            }
        }

        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                T2 offset =
                    (wBatchIdx + (hFullBatchCount * hProBatchSize + hProBatchIdx) * wArgmaxAligned + highArgmaxOffset);
                AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                DoMulNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, mask6, wOutputConstReg, curHIndex,
                    curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg, highOutputPlaneActual,
                    wFullBatchCount);
            }

            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                T2 offset =
                    (wBatchIdx + wProBatchSize * wFullBatchCount +
                     (hFullBatchCount * hProBatchSize + hProBatchIdx) * wArgmaxAligned + highArgmaxOffset);
                AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);
                DoMulNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                    yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, mask7, wOutputConstReg, curHIndex,
                    curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg, highOutputPlaneActual,
                    1);
            }
        }
    }
}

} // namespace MaxPoolGradNCHWBackwardBaseNameSpace

namespace MaxPoolGradNCHWBigKernelNameSpace {
using namespace AscendC;
using MaxPoolGradNCHWTilingCommonData =
    MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;

using MaxPoolWithArgmaxV3BigKernel::CalcRealIndex;
using MaxPoolWithArgmaxV3BigKernel::DuplicateNegInf;
using MaxPoolWithArgmaxV3BigKernel::DuplicateNegInfReg;
using MaxPoolWithArgmaxV3BigKernel::LoadOneElement;
using MaxPoolWithArgmaxV3BigKernel::LoadOneTensor;
using MaxPoolWithArgmaxV3BigKernel::ReduceMaxWithIndex;
using MaxPoolWithArgmaxV3BigKernel::StoreOneElement;

constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
constexpr int32_t BK_BUFFER_NUM = 2;
constexpr int32_t MAX_KERNEL_COUNT = 512;
constexpr int32_t MERGE_BUF_ALIGN = 32;

template <typename T1, typename T2, typename T3>
class MaxPoolGradNCHWBigKernel
    : public MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<T1, T2, T3, 0> {
    using Base = MaxPoolGradNCHWBackwardBaseNameSpace::MaxPoolGradNCHWBackwardBase<T1, T2, T3, 0>;

public:
    __aicore__ inline MaxPoolGradNCHWBigKernel()
    {}

    __aicore__ inline void Init(
        GM_ADDR x, GM_ADDR grad, GM_ADDR y, TPipe& pipeIn, const MaxPoolGradNCHWBigKernelTilingData& tilingData)
    {
        Base::ParseTilingData(tilingData.common);

        ncPerCore_ = tilingData.ncPerCore;
        ncPerUb_ = tilingData.ncPerUb;
        ncOuter_ = tilingData.ncOuter;

        Base::blockIdx_ = GetBlockIdx();
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }

        /*
         * 注意：
         * normalCoreProcessNum_/tailCoreProcessNum_ 在这里按“block 数”语义使用，
         * 不能再当成 NC 数。
         */
        localCoreProcessNum_ =
            (Base::blockIdx_ == Base::usedCoreNum_ - 1) ? Base::tailCoreProcessNum_ : Base::normalCoreProcessNum_;

        xGm_.SetGlobalBuffer((__gm__ T1*)x);
        Base::gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
        Base::yGm_.SetGlobalBuffer((__gm__ T1*)y);

        inHW_ = Base::hOutput_ * Base::wOutput_;
        fullWArgmaxAligned_ =
            Ops::Base::CeilAlign(Base::wArgmax_, Base::MAX_DATA_NUM_IN_ONE_BLOCK);

        int64_t fullKernelCount = Base::kernelH_ * Base::kernelW_;
        maxCount_ = fullKernelCount > MAX_KERNEL_COUNT ? MAX_KERNEL_COUNT : fullKernelCount;

        pipeIn.InitBuffer(inputQue_, BK_BUFFER_NUM, maxCount_ * sizeof(T1));
        pipeIn.InitBuffer(maxValBuf_, MERGE_BUF_ALIGN);
        pipeIn.InitBuffer(Base::argmaxBuf_, Base::argmaxBufferSize_);
        pipeIn.InitBuffer(curArgmaxBuf_, Base::argmaxBufferSize_);
        pipeIn.InitBuffer(Base::outputQue_, BK_BUFFER_NUM, Base::outputBufferSize_);
        pipeIn.InitBuffer(Base::gradQue_, BK_BUFFER_NUM, Base::gradBufferSize_);
        pipeIn.InitBuffer(Base::helpBuf_, HELP_BUFFER);
    }

    __aicore__ inline void Process()
    {
        if (Base::blockIdx_ >= Base::usedCoreNum_) {
            return;
        }

        for (int64_t loopNum = 0; loopNum < localCoreProcessNum_; ++loopNum) {
            Base::ScalarCompute(loopNum);

            if (Base::hArgmaxActual_ <= 0 || Base::wArgmaxActual_ <= 0) {
                Base::ProcessNoArgmaxBlock();
                continue;
            }

            ForwardComputeCurrentBlock();
            CopyArgmax();
            Base::CopyInGrad();
            BackwardScatter();
            Base::CopyOut();
        }
    }

private:
    TQue<QuePosition::VECIN, BK_BUFFER_NUM> inputQue_;
    TBuf<TPosition::VECCALC> maxValBuf_;
    TBuf<TPosition::VECCALC> curArgmaxBuf_;
    GlobalTensor<T1> xGm_;

    int64_t inHW_ = 1;
    int64_t maxCount_ = 1;
    int64_t fullWArgmaxAligned_ = 1;
    int64_t localCoreProcessNum_ = 0;

    /* 保留这几个字段，和 tiling struct 对齐 */
    int64_t ncPerCore_ = 0;
    int64_t ncPerUb_ = 0;
    int64_t ncOuter_ = 0;

    __aicore__ inline void ForwardComputeCurrentBlock()
    {
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.Get<T2>();

        const int64_t srcPlaneStride = Base::hArgmax_ * fullWArgmaxAligned_;
        const int64_t clearCount = Base::highAxisActual_ * srcPlaneStride;

        Duplicate(argmaxLocal, T2(0), clearCount);

        for (int64_t highIdx = 0; highIdx < Base::highAxisActual_; ++highIdx) {
            for (int64_t hIdx = 0; hIdx < Base::hArgmax_; ++hIdx) {
                for (int64_t wIdx = 0; wIdx < Base::wArgmax_; ++wIdx) {
                    int64_t curkH = 0;
                    int64_t curkW = 0;
                    int64_t curInOffset = 0;
                    int64_t curOriginIndex = 0;
                    CalcKernelSizeFromOutputPoint(
                        highIdx, hIdx, wIdx, curkH, curkW, curInOffset, curOriginIndex);

                    const int64_t bufferOffset =
                        highIdx * srcPlaneStride + hIdx * fullWArgmaxAligned_ + wIdx;

                    if (curkH * curkW <= maxCount_) {
                        NoSplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset);
                    } else {
                        SplitKernelProcess(curkH, curkW, curInOffset, curOriginIndex, bufferOffset);
                    }
                }
            }
        }
    }

    __aicore__ inline void CopyArgmax()
    {
        LocalTensor<T2> srcArgmax = Base::argmaxBuf_.Get<T2>();
        LocalTensor<T2> dstArgmax = curArgmaxBuf_.Get<T2>();

        __local_mem__ T2* srcAddr = (__local_mem__ T2*)srcArgmax.GetPhyAddr();
        __local_mem__ T2* dstAddr = (__local_mem__ T2*)dstArgmax.GetPhyAddr();

        const int64_t srcPlaneStride = Base::hArgmax_ * fullWArgmaxAligned_;
        const int64_t dstPlaneStride = Base::hArgmaxActual_ * Base::wArgmaxAligned_;

        for (int64_t highIdx = 0; highIdx < Base::highAxisActual_; ++highIdx) {
            for (int64_t hIdx = 0; hIdx < Base::hArgmaxActual_; ++hIdx) {
                const int64_t srcOffset =
                    highIdx * srcPlaneStride +
                    (Base::hArgmaxActualStart_ + hIdx) * fullWArgmaxAligned_ +
                    Base::wArgmaxActualStart_;
                const int64_t dstOffset =
                    highIdx * dstPlaneStride + hIdx * Base::wArgmaxAligned_;

                MicroAPI::DataCopy(dstAddr + dstOffset, srcAddr + srcOffset, Base::wArgmaxActual_);
            }
        }
    }

    __aicore__ inline void BackwardScatter()
    {
        uint32_t calCount = Base::outputBufferSize_ / sizeof(computeType);
        LocalTensor<computeType> yLocal = Base::outputQue_.AllocTensor<computeType>();
        Duplicate(yLocal, computeType(0), calCount);

        LocalTensor<T1> gradLocal = Base::gradQue_.DeQue<T1>();
        LocalTensor<T2> argmaxLocal = curArgmaxBuf_.Get<T2>();

        __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
        __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

        Base::BackwardCompute(yAddr, gradAddr, argmaxAddr);

        if constexpr (std::negation<std::is_same<T1, float>>::value) {
            Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
        }

        Base::outputQue_.EnQue(yLocal);
        Base::gradQue_.FreeTensor(gradLocal);
    }

    __aicore__ inline void CalcKernelSizeFromOutputPoint(
        int64_t highIdx, int64_t hIdx, int64_t wIdx,
        int64_t& curkH, int64_t& curkW, int64_t& curInOffset, int64_t& curOriginIndex)
    {
        const int64_t globalNcIdx = Base::highAxisIndex_ * Base::highAxisInner_ + highIdx;

        const int64_t ho = Base::hArgmaxActualStart_ + hIdx;
        const int64_t wo = Base::wArgmaxActualStart_ + wIdx;

        int64_t curOriginH = ho * Base::strideH_ - Base::padH_;
        int64_t curOriginW = wo * Base::strideW_ - Base::padW_;

        curkH = Base::kernelH_;
        curkW = Base::kernelW_;

        if (curOriginH < 0) {
            curkH += curOriginH;
            curOriginH = 0;
        }
        curkH = (curOriginH + curkH > Base::hOutput_) ? (Base::hOutput_ - curOriginH) : curkH;

        if (curOriginW < 0) {
            curkW += curOriginW;
            curOriginW = 0;
        }
        curkW = (curOriginW + curkW > Base::wOutput_) ? (Base::wOutput_ - curOriginW) : curkW;

        curOriginIndex = curOriginH * Base::wOutput_ + curOriginW;
        curInOffset = globalNcIdx * inHW_ + curOriginIndex;
    }

    __aicore__ inline void CopyInMultiRows(int64_t offset, int64_t blockLen, int64_t blockCount)
    {
        LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
        DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
        DataCopyExtParams extParams;
        extParams.blockCount = blockCount;
        extParams.blockLen = blockLen * sizeof(T1);
        extParams.srcStride = (Base::wOutput_ - blockLen) * sizeof(T1);
        extParams.dstStride = 0;
        DataCopyPad<T1, PaddingMode::Compact>(xLocal, xGm_[offset], extParams, padExtParams);
        inputQue_.EnQue(xLocal);
    }

    __aicore__ inline void CopyInSingleRow(int64_t offset, int64_t blockLen)
    {
        LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
        DataCopyPadExtParams<T1> padExtParams = {false, 0, 0, 0};
        DataCopyExtParams extParams;
        extParams.blockCount = 1;
        extParams.blockLen = blockLen * sizeof(T1);
        extParams.srcStride = 0;
        extParams.dstStride = 0;
        DataCopyPad(xLocal, xGm_[offset], extParams, padExtParams);
        inputQue_.EnQue(xLocal);
    }

    __aicore__ inline void NoSplitKernelProcess(
        int64_t curkH, int64_t curkW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset)
    {
        CopyInMultiRows(curInOffset, curkW, curkH);
        ComputeSingleArgmax<false, false>(curkW * curkH, curkW, curOriginIndex, bufferOffset);
    }

    __aicore__ inline void SplitKernelProcess(
        int64_t curkH, int64_t curkW, int64_t curInOffset, int64_t curOriginIndex, int64_t bufferOffset)
    {
        InitMergeBuffer(bufferOffset);

        if (curkW <= maxCount_) {
            int64_t hFactor = maxCount_ / curkW;
            int64_t hLoops = (curkH + hFactor - 1) / hFactor;
            int64_t hTail = curkH - (hLoops - 1) * hFactor;
            int64_t inputOffset = curInOffset;
            int64_t kernelOffset = curOriginIndex;

            for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
                int64_t curhFactor = (hLoop == hLoops - 1) ? hTail : hFactor;
                CopyInMultiRows(inputOffset, curkW, curhFactor);
                ComputeSingleArgmax<true, false>(curkW * curhFactor, curkW, kernelOffset, bufferOffset);
                inputOffset += curhFactor * Base::wOutput_;
                kernelOffset += curhFactor * Base::wOutput_;
            }
        } else {
            int64_t hLoops = curkH;
            int64_t wFactor = maxCount_;
            int64_t wLoops = (curkW + wFactor - 1) / wFactor;
            int64_t wTail = curkW - (wLoops - 1) * wFactor;

            for (int64_t hLoop = 0; hLoop < hLoops; ++hLoop) {
                int64_t inputOffset = curInOffset + hLoop * Base::wOutput_;
                int64_t kernelOffset = curOriginIndex + hLoop * Base::wOutput_;
                for (int64_t wLoop = 0; wLoop < wLoops; ++wLoop) {
                    int64_t curFactor = (wLoop == wLoops - 1) ? wTail : wFactor;
                    CopyInSingleRow(inputOffset, curFactor);
                    ComputeSingleArgmax<true, true>(curFactor, curkW, kernelOffset, bufferOffset);
                    inputOffset += curFactor;
                    kernelOffset += curFactor;
                }
            }
        }
    }

    __aicore__ inline void InitMergeBuffer(int64_t bufferOffset)
    {
        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.Get<T2>();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
        LocalTensor<float> maxValLocal = maxValBuf_.Get<float>();
        __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<float> negInfVal;
            DuplicateNegInfReg<float>(negInfVal);
            MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            StoreOneElement<float, float>(maxValAddr, negInfVal, pregOne, 0);

            MicroAPI::RegTensor<T2> negOneIndex;
            MicroAPI::Duplicate(negOneIndex, T2(-1));
            StoreOneElement<T2, T2>(argmaxAddr, negOneIndex, pregOne, bufferOffset);
        }
    }

    template <bool MERGE, bool SPLITKW>
    __aicore__ inline void ComputeSingleArgmax(
        int64_t dataCount, int64_t curKw, int64_t curOriginIndex, int64_t bufferOffset)
    {
        LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
        __local_mem__ T1* xLocalAddr = (__local_mem__ T1*)xLocal.GetPhyAddr();

        LocalTensor<T2> argmaxLocal = Base::argmaxBuf_.Get<T2>();
        __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

        LocalTensor<float> maxValLocal = maxValBuf_.Get<float>();
        __local_mem__ float* maxValAddr = (__local_mem__ float*)maxValLocal.GetPhyAddr();

        int64_t adjustedCount = dataCount;
        union {
            float f;
            unsigned int i;
        } minValue;
        minValue.i = FLOAT32_NEG_INF;

        constexpr uint32_t repeatElm = platform::GetVRegSize() / sizeof(float);
        uint16_t repeatTimes = CeilDivision(adjustedCount, repeatElm);
        uint32_t num = repeatTimes * repeatElm;
        uint32_t padNum = num - adjustedCount;

        constexpr int32_t padIndex = -1;

        __VEC_SCOPE__
        {
            DuplicateNegInf<T1>(xLocalAddr, padNum, adjustedCount);

            MicroAPI::RegTensor<float> res;
            MicroAPI::RegTensor<int32_t> resIndex;
            MicroAPI::RegTensor<int32_t> index;
            MicroAPI::RegTensor<float> vd0;
            MicroAPI::MaskReg cmpMaskNanReg;
            MicroAPI::MaskReg cmpMaskReg;
            MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();

            MicroAPI::Duplicate(resIndex, padIndex);
            MicroAPI::Duplicate(res, minValue.f);
            MicroAPI::Arange(index, 0);

            for (uint16_t i = 0; i < repeatTimes; ++i) {
                MicroAPI::MaskReg p0 = MicroAPI::UpdateMask<float>(num);
                MicroAPI::AddrReg offset = MicroAPI::CreateAddrReg<T1>(i, repeatElm);
                LoadOneTensor<T1>(xLocalAddr, vd0, p0, offset);
                MicroAPI::Compare<float, CMPMODE::NE>(cmpMaskNanReg, vd0, vd0, maskAll);
                MicroAPI::Compare<float, CMPMODE::GT>(cmpMaskReg, vd0, res, maskAll);
                MicroAPI::MaskXor(cmpMaskReg, cmpMaskReg, cmpMaskNanReg, maskAll);
                MicroAPI::Select(res, vd0, res, cmpMaskReg);
                MicroAPI::Select(resIndex, index, resIndex, cmpMaskReg);
                MicroAPI::Adds(index, index, repeatElm, maskAll);
            }

            ReduceMaxWithIndex<float>(res, index, res, resIndex, padIndex);

            MicroAPI::MaskReg pregOne = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            MicroAPI::RegTensor<T2> realResIndex;
            CalcRealIndex<T2, SPLITKW>(realResIndex, index, curKw, Base::wOutput_, curOriginIndex);

            if constexpr (MERGE) {
                MicroAPI::RegTensor<T2> lastResIndex;
                LoadOneElement<T2, T2>(argmaxAddr, lastResIndex, pregOne, bufferOffset);
                MicroAPI::RegTensor<float> lastRes;
                LoadOneElement<float, float>(maxValAddr, lastRes, pregOne, 0);

                MicroAPI::MaskReg nanMaskReg;
                MicroAPI::MaskReg notNanMaskReg;
                MicroAPI::Compare<float, CMPMODE::NE>(nanMaskReg, res, res, maskAll);
                MicroAPI::Compare<float, CMPMODE::GT>(notNanMaskReg, res, lastRes, maskAll);
                MicroAPI::MaskXor(notNanMaskReg, notNanMaskReg, nanMaskReg, maskAll);
                MicroAPI::Select(res, res, lastRes, notNanMaskReg);
                MicroAPI::Select(realResIndex, realResIndex, lastResIndex, notNanMaskReg);
                MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_LOAD, MicroAPI::MemType::VEC_STORE>();
            }

            StoreOneElement<T2, T2>(argmaxAddr, realResIndex, pregOne, bufferOffset);
            if constexpr (MERGE) {
                StoreOneElement<float, float>(maxValAddr, res, pregOne, 0);
            }
        }

        inputQue_.FreeTensor(xLocal);
    }
};

} // namespace MaxPoolGradNCHWBigKernelNameSpace

#endif // MAX_POOL_GRAD_NCHW_BIG_KERNEL_ALL_H_