/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL_GRAD_NCHW_BACKWARD_BASE_H_
#define MAX_POOL_GRAD_NCHW_BACKWARD_BASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool_grad_struct.h"
#include "../inc/platform.h"
#include "../pool_grad_common/arch35/max_pool_grad_with_argmax_base_common.h"
#include "../pool_grad_common/arch35/max_pool_grad_nchw_scatter_common.h"

namespace MaxPoolGradNCHWBackwardBaseNameSpace {
using namespace AscendC;
using MaxPoolGradNCHWTilingCommonData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNCHWTilingCommonData;

using ::PEnd;
using ::PStart;
using MaxPoolGradNCHWNameSpace::DoMulNCNchw;
using MaxPoolGradNCHWNameSpace::DoSingleNCNchw;
using MaxPoolGradNCHWNameSpace::Gen2DIndexOne;
using MaxPoolGradNCHWNameSpace::Gen3DIndexOne;
using MaxPoolGradNCHWNameSpace::GenInitial1DIndices;
using MaxPoolGradNCHWNameSpace::GenInitial2DIndices;
using MaxPoolGradNCHWNameSpace::GenInitial3DIndices;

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
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void multipleLineHwProcessVF(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);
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

    if (blockIdx_ == 0 && loopNum < 4) {
        AscendC::PRINTF("[DBG][ScalarCompute] blockIdx=%d loop=%d baseBlockIdx=%d",
            (int)blockIdx_, (int)loopNum, (int)baseBlockIdx);
        AscendC::PRINTF("[DBG][ScalarCompute] highAxisIndex=%d highAxisActual=%d highAxisInner=%d highAxisTail=%d highAxisOuter=%d",
            (int)highAxisIndex_, (int)highAxisActual_, (int)highAxisInner_, (int)highAxisTail_, (int)highAxisOuter_);
        AscendC::PRINTF("[DBG][ScalarCompute] hAxisIndex=%d hOutputActual=%d hOutputInner=%d hOutputTail=%d hOutputOuter=%d",
            (int)hAxisIndex_, (int)hOutputActual_, (int)hOutputInner_, (int)hOutputTail_, (int)hOutputOuter_);
        AscendC::PRINTF("[DBG][ScalarCompute] wAxisIndex=%d wOutputActual=%d wOutputInner=%d wOutputTail=%d wOutputOuter=%d wOutputAligned=%d",
            (int)wAxisIndex_, (int)wOutputActual_, (int)wOutputInner_, (int)wOutputTail_, (int)wOutputOuter_,
            (int)wOutputAligned_);
        AscendC::PRINTF("[DBG][ScalarCompute] hArgmaxStart=%d hArgmaxEnd=%d hArgmaxActual=%d wArgmaxStart=%d wArgmaxEnd=%d wArgmaxActual=%d wArgmaxAligned=%d",
            (int)hArgmaxActualStart, (int)hArgmaxActualEnd, (int)hArgmaxActual_, (int)wArgmaxActualStart,
            (int)wArgmaxActualEnd, (int)wArgmaxActual_, (int)wArgmaxAligned_);
        AscendC::PRINTF("[DBG][ScalarCompute] curHProBatchSize=%d curWProBatchSize=%d highAxisArgmaxOffset=%d hAxisArgmaxOffset=%d wAxisArgmaxOffset=%d",
            (int)curHProBatchSize_, (int)curWProBatchSize_, (int)highAxisArgmaxOffset_, (int)hAxisArgmaxOffset_,
            (int)wAxisArgmaxOffset_);
    }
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
        static_cast<uint16_t>(hArgmaxActual_), static_cast<uint32_t>(wArgmaxActual_ * sizeof(T1)),
        static_cast<uint32_t>((wArgmax_ - wArgmaxActual_) * sizeof(T1)), 0, 0};
    DataCopyPad(gradLocal, gradGm_[argmaxGmOffset], copyOutParamT1, paramsT1);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        __local_mem__ T1* gradAddrDbg = (__local_mem__ T1*)gradLocal.GetPhyAddr();
        int32_t dbgCount = 32;
        int64_t totalCount = hArgmaxActual_ * wArgmaxActual_;
        if (totalCount < dbgCount) {
            dbgCount = static_cast<int32_t>(totalCount);
        }
        AscendC::PRINTF("[DBG][CopyInGrad] argmaxGmOffset=%d hArgmaxActual=%d wArgmaxActual=%d wArgmaxAligned=%d dbgCount=%d",
            (int)argmaxGmOffset, (int)hArgmaxActual_, (int)wArgmaxActual_, (int)wArgmaxAligned_, (int)dbgCount);
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][CopyInGrad] gradLocal[%d]=%f", i, (float)gradAddrDbg[i]);
        }
    }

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

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        __local_mem__ T1* yAddrDbg = (__local_mem__ T1*)yLocal.GetPhyAddr();
        int32_t dbgCount = 32;
        int64_t totalCount = hOutputActual_ * wOutputActual_;
        if (totalCount < dbgCount) {
            dbgCount = static_cast<int32_t>(totalCount);
        }
        AscendC::PRINTF("[DBG][CopyOut] outputGmOffset=%d highOutputAxisOffset=%d hOutputAxisOffset=%d wOutputAxisOffset=%d dbgCount=%d",
            (int)outputGmOffset, (int)highOutputAxisOffset, (int)hOutputAxisOffset, (int)wOutputAxisOffset,
            (int)dbgCount);
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][CopyOut] yLocal[%d]=%f", i, (float)yAddrDbg[i]);
        }
    }

    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = highAxisActual_;
    loopModeParamsT1.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = outputPlaneSize * sizeof(T1);
    __VEC_SCOPE__ {
        MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
    }

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(hOutputActual_), static_cast<uint32_t>(wOutputActual_ * sizeof(T1)), 0,
        static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T1)), 0};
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
    LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
    __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        AscendC::PRINTF("[DBG][BackwardCompute] wConcurrentCount=%d hConcurrentCount=%d curWProBatchSize=%d curHProBatchSize=%d sizeofT2=%d V_REG_SIZE=%d",
            (int)wConcurrentCount, (int)hConcurrentCount, (int)curWProBatchSize_, (int)curHProBatchSize_,
            (int)sizeof(T2), (int)V_REG_SIZE);
    }

    if (wConcurrentCount * DOUBLE * sizeof(T2) > V_REG_SIZE) {
        if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
            AscendC::PRINTF("[DBG][BackwardCompute] path=singleLineProcessVF");
        }
        singleLineProcessVF(yAddr, gradAddr, argmaxAddr, helpAddr);
    } else if (wConcurrentCount * hConcurrentCount * DOUBLE * sizeof(T2) > V_REG_SIZE) {
        if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
            AscendC::PRINTF("[DBG][BackwardCompute] path=multipleLineHwProcessVF");
        }
        multipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr, helpAddr);
    } else {
        if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
            AscendC::PRINTF("[DBG][BackwardCompute] path=multipleLineProcessVF2");
        }
        multipleLineProcessVF2(yAddr, gradAddr, argmaxAddr, helpAddr);
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::singleLineProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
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

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        AscendC::PRINTF("[DBG][singleLineProcessVF] highAxisActual=%d hArgmaxActual=%d wArgmaxActual=%d wArgmaxAligned=%d wProBatchSize=%d wFullBatchCount=%d computeSizeT2=%d repeatimes=%d wRemainBatchCount=%d wRemainTail=%d",
            (int)highAxisActual, (int)hArgmaxActual, (int)wArgmaxActual, (int)wArgmaxAligned, (int)wProBatchSize,
            (int)wFullBatchCount, (int)computeSizeT2, (int)repeatimes, (int)wRemainBatchCount, (int)wRemainTail);
    }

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
        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMaskU32);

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
                        if (highIdx == 0 && hIdx == 0 && wRepeatIdx == 0 && wBatchIdx == 0) {
                            AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), parallelRegIndex,
                                allMaskU32);
                        }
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
                    if (highIdx == 0 && hIdx == 0 && repeatimes == 0 && wBatchIdx == 0) {
                        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), parallelRegIndex,
                            allMaskU32);
                    }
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
                    if (highIdx == 0 && hIdx == 0 && repeatimes == 0 && wRemainBatchCount == 0 && wBatchIdx == 0) {
                        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), parallelRegIndex,
                            allMaskU32);
                    }
                    DoSingleNCNchw<T1, T2, T3, IS_CHECK_RANGE>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, parallelRegIndex, one, wOutputConstReg,
                        curHIndex, curWIndex, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg, hMaxReg);
                }
            }
        }
    }

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        int32_t dbgCount = 32;
        if (computeSizeT2 < dbgCount) {
            dbgCount = computeSizeT2;
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][singleLineProcessVF] initialRegIndex[%d]=%d", i, (int)helpAddr[i]);
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][singleLineProcessVF] firstParallelRegIndex[%d]=%d", i,
                (int)helpAddr[V_REG_SIZE / sizeof(uint32_t) + i]);
        }
        dbgCount = 32;
        int64_t totalCount = hArgmaxActual_ * wArgmaxActual_;
        if (totalCount < dbgCount) {
            dbgCount = static_cast<int32_t>(totalCount);
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][singleLineProcessVF] argmaxAddr[%d]=%d gradAddr[%d]=%f", i, (int)argmaxAddr[i], i,
                (float)gradAddr[i]);
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNCHWBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::multipleLineHwProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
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

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        AscendC::PRINTF("[DBG][multipleLineHwProcessVF] highAxisActual=%d hArgmaxActual=%d wArgmaxActual=%d wArgmaxAligned=%d hProBatchSize=%d wProBatchSize=%d",
            (int)highAxisActual, (int)hArgmaxActual, (int)wArgmaxActual, (int)wArgmaxAligned, (int)hProBatchSize,
            (int)wProBatchSize);
        AscendC::PRINTF("[DBG][multipleLineHwProcessVF] wFullBatchCount=%d hFullBatchCount=%d hConcurrentCount=%d blockConcurrentCount=%d hRemainBatchCount=%d hRemainTail=%d wRemainTail=%d",
            (int)wFullBatchCount, (int)hFullBatchCount, (int)hConcurrentCount, (int)blockConcurrentCount,
            (int)hRemainBatchCount, (int)hRemainTail, (int)wRemainTail);
    }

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
        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMaskU32);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initialRegIndexOne, allMaskU32);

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
                        if (highIdx == 0 && hIdx == 0 && hProBatchIdx == 0 && wBatchIdx == 0) {
                            AscendC::MicroAPI::DataCopy(helpAddr + 2 * V_REG_SIZE / sizeof(uint32_t), parallelRegIndex,
                                allMaskU32);
                        }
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

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        int32_t dbgCount = 32;
        int32_t initCount = V_REG_SIZE / (int32_t)sizeof(uint32_t);
        if (initCount < dbgCount) {
            dbgCount = initCount;
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineHwProcessVF] initialRegIndex[%d]=%d", i, (int)helpAddr[i]);
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineHwProcessVF] initialRegIndexOne[%d]=%d", i,
                (int)helpAddr[V_REG_SIZE / sizeof(uint32_t) + i]);
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineHwProcessVF] firstParallelRegIndex[%d]=%d", i,
                (int)helpAddr[2 * V_REG_SIZE / sizeof(uint32_t) + i]);
        }
        dbgCount = 32;
        int64_t totalCount = hArgmaxActual_ * wArgmaxActual_;
        if (totalCount < dbgCount) {
            dbgCount = static_cast<int32_t>(totalCount);
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineHwProcessVF] argmaxAddr[%d]=%d gradAddr[%d]=%f", i, (int)argmaxAddr[i], i,
                (float)gradAddr[i]);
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

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        AscendC::PRINTF("[DBG][multipleLineProcessVF2] highAxisActual=%d highConcurrentCount=%d highBlockConcurrentCount=%d highBlockRemainTail=%d",
            (int)highAxisActual, (int)highConcurrentCount, (int)highBlockConcurrentCount, (int)highBlockRemainTail);
        AscendC::PRINTF("[DBG][multipleLineProcessVF2] hArgmaxActual=%d wArgmaxActual=%d wArgmaxAligned=%d hProBatchSize=%d wProBatchSize=%d",
            (int)hArgmaxActual, (int)wArgmaxActual, (int)wArgmaxAligned, (int)hProBatchSize, (int)wProBatchSize);
        AscendC::PRINTF("[DBG][multipleLineProcessVF2] wFullBatchCount=%d hFullBatchCount=%d hRemainTail=%d wRemainTail=%d mask0=%d mask1=%d mask2=%d mask3=%d",
            (int)wFullBatchCount, (int)hFullBatchCount, (int)hRemainTail, (int)wRemainTail, (int)mask0, (int)mask1,
            (int)mask2, (int)mask3);
        AscendC::PRINTF("[DBG][multipleLineProcessVF2] mask4=%d mask5=%d mask6=%d mask7=%d",
            (int)mask4, (int)mask5, (int)mask6, (int)mask7);
    }

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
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
        AscendC::MicroAPI::MaskReg allMaskStore =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initial3DRegIndex, allMaskStore);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initial3DRegIndexOne, allMaskStore);
        AscendC::MicroAPI::DataCopy(helpAddr + 2 * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndex, allMaskStore);
        AscendC::MicroAPI::DataCopy(helpAddr + 3 * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndexOne, allMaskStore);
    }

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        int32_t dbgCount = 16;
        int32_t initCount = V_REG_SIZE / (int32_t)sizeof(uint32_t);
        if (initCount < dbgCount) {
            dbgCount = initCount;
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineProcessVF2] initial3DRegIndex[%d]=%d", i, (int)helpAddr[i]);
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineProcessVF2] initial3DRegIndexOne[%d]=%d", i,
                (int)helpAddr[V_REG_SIZE / sizeof(uint32_t) + i]);
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineProcessVF2] initial2DRegIndex[%d]=%d", i,
                (int)helpAddr[2 * V_REG_SIZE / sizeof(uint32_t) + i]);
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineProcessVF2] initial2DRegIndexOne[%d]=%d", i,
                (int)helpAddr[3 * V_REG_SIZE / sizeof(uint32_t) + i]);
        }
    }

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
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr);
        AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

        for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
            uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * hArgmaxActual * wArgmaxAligned;
            uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * hOutputActual * wOutputAligned;
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxAligned + highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);
                    if (highBlockIdx == 0 && hProBatchIdx == 0 && wBatchIdx == 0) {
                        AscendC::MicroAPI::DataCopy(helpAddr, parallelRegIndex, allMaskU32);
                    }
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
        }
    }

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        int32_t dbgCount = 32;
        int32_t initCount = V_REG_SIZE / (int32_t)sizeof(uint32_t);
        if (initCount < dbgCount) {
            dbgCount = initCount;
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineProcessVF2] firstParallel3D[%d]=%d", i, (int)helpAddr[i]);
        }
    }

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

        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + 2 * V_REG_SIZE / sizeof(uint32_t));
        AscendC::MicroAPI::DataCopy(initial2DRegIndexOne, helpAddr + 3 * V_REG_SIZE / sizeof(uint32_t));

        for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
            uint32_t highArgmaxOffset = highBlockIdx * highConcurrentCount * hArgmaxActual * wArgmaxAligned;
            uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * hOutputActual * wOutputAligned;
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset =
                        (wBatchIdx + (hProBatchSize * hFullBatchCount + hProBatchIdx) * wArgmaxAligned +
                         highArgmaxOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);
                    if (highBlockIdx == 0 && hProBatchIdx == 0 && wBatchIdx == 0) {
                        AscendC::MicroAPI::DataCopy(helpAddr + 2 * V_REG_SIZE / sizeof(uint32_t), parallelRegIndex,
                            allMaskU32);
                    }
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
    }

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        int32_t dbgCount = 32;
        int32_t initCount = V_REG_SIZE / (int32_t)sizeof(uint32_t);
        if (initCount < dbgCount) {
            dbgCount = initCount;
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineProcessVF2] firstParallel2D[%d]=%d", i,
                (int)helpAddr[2 * V_REG_SIZE / sizeof(uint32_t) + i]);
        }
    }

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
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr);
        AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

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
    }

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

        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + 2 * V_REG_SIZE / sizeof(uint32_t));
        AscendC::MicroAPI::DataCopy(initial2DRegIndexOne, helpAddr + 3 * V_REG_SIZE / sizeof(uint32_t));

        uint32_t highArgmaxOffset = highBlockConcurrentCount * highConcurrentCount * hArgmaxActual * wArgmaxAligned;
        uint32_t highOutputOffset = highBlockConcurrentCount * highConcurrentCount * hOutputActual * wOutputAligned;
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

    if (blockIdx_ == 0 && highAxisIndex_ == 0 && hAxisIndex_ == 0 && wAxisIndex_ == 0) {
        int32_t dbgCount = 32;
        int64_t totalCount = hArgmaxActual_ * wArgmaxActual_;
        if (totalCount < dbgCount) {
            dbgCount = static_cast<int32_t>(totalCount);
        }
        for (int32_t i = 0; i < dbgCount; ++i) {
            AscendC::PRINTF("[DBG][multipleLineProcessVF2] argmaxAddr[%d]=%d gradAddr[%d]=%f", i, (int)argmaxAddr[i], i,
                (float)gradAddr[i]);
        }
    }
}

} // namespace MaxPoolGradNCHWBackwardBaseNameSpace
#endif // MAX_POOL_GRAD_BACKWARD_BASE_H_