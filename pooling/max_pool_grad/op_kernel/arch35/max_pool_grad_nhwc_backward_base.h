/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL_GRAD_NHWC_BACKWARD_BASE_H_
#define MAX_POOL_GRAD_NHWC_BACKWARD_BASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool_grad_struct.h"
#include "../inc/platform.h"
#include "../pool_grad_common/arch35/max_pool_grad_with_argmax_base_common.h"
#include "../pool_grad_common/arch35/max_pool_grad_with_argmax_nhwc_kernel_common.h"

namespace MaxPoolGradNHWCBackwardBaseNameSpace {
using namespace AscendC;
using NHWCTilingData = MaxPoolGradWithArgmaxNHWCNameSpace::MaxPoolGradWithArgmaxNHWCTilingCommonData;

using ::PEnd;
using ::PStart;
using MaxPoolGradWithArgmaxNHWCNameSpace::DoMulCNhwc;
using MaxPoolGradWithArgmaxNHWCNameSpace::DoSingleCNhwc;
using MaxPoolGradWithArgmaxNHWCNameSpace::Gen3DIndexOne;
using MaxPoolGradWithArgmaxNHWCNameSpace::GenInitial3DIndices;

constexpr int32_t BK_BUFFER_NUM = 2;
constexpr int64_t RATIO = 2;
constexpr int32_t HELP_BUFFER = 1024;
constexpr uint32_t DOUBLE = 2;

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
class MaxPoolGradNHWCBackwardBase {
public:
    __aicore__ inline MaxPoolGradNHWCBackwardBase()
    {}

protected:
    __aicore__ inline void ParseTilingData(const NHWCTilingData& tilingData);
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
    __aicore__ inline void mergeWCProcessVF(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr, __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void mergeHWCProcessVFInt64(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr);
    TQue<QuePosition::VECIN, BK_BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BK_BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> argmaxBuf_;
    TBuf<QuePosition::VECCALC> helpBuf_;

    GlobalTensor<T1> gradGm_;
    GlobalTensor<T2> argmaxGm_;
    GlobalTensor<T1> yGm_;

    uint32_t blockIdx_ = 0;

    int64_t hArgmax_ = 1;
    int64_t wArgmax_ = 1;
    int64_t cOutput_ = 1;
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

    int64_t nOutputInner_ = 1;
    int64_t nOutputTail_ = 1;
    int64_t nOutputOuter_ = 1;
    int64_t nOutputActual_ = 1;

    int64_t hOutputInner_ = 1;
    int64_t hOutputTail_ = 1;
    int64_t hOutputOuter_ = 1;
    int64_t hOutputActual_ = 1;

    int64_t wOutputInner_ = 1;
    int64_t wOutputTail_ = 1;
    int64_t wOutputOuter_ = 1;
    int64_t wOutputActual_ = 1;

    int64_t cOutputInner_ = 1;
    int64_t cOutputTail_ = 1;
    int64_t cOutputOuter_ = 1;
    int64_t cOutputActual_ = 1;
    int64_t cOutputAligned_ = 1;

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t curCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;

    int64_t outputBufferSize_ = 1;
    int64_t gradBufferSize_ = 1;
    int64_t argmaxBufferSize_ = 1;

    int64_t nAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t cAxisIndex_ = 0;

    int64_t hArgmaxActual_ = 0;
    int64_t wArgmaxActual_ = 0;
    int64_t hArgmaxActualStart_ = 0;
    int64_t wArgmaxActualStart_ = 0;

    int64_t nOutputArgmaxOffset_ = 0;
    int64_t hAxisArgmaxOffset_ = 0;
    int64_t wAxisArgmaxOffset_ = 0;
    int64_t cAxisArgmaxOffset_ = 0;

    int64_t argmaxPlaneSize_ = 1;
    int64_t hProBatchSize_ = 1;
    int64_t wProBatchSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;

    int64_t hInputActual_ = 0;
    int64_t wInputActual_ = 0;
    // int64_t hInputActualPad_ = 0;
    // int64_t wInputActualPad_ = 0;
    int64_t cOutputActualAlign_ = 0;
    int64_t hInputActualNoPad_ = 0;
    int64_t wInputActualNoPad_ = 0;

    int64_t nInputOffset_ = 0;
    int64_t hInputOffset_ = 0;
    int64_t wInputOffset_ = 0;
    int64_t cInputOffset_ = 0;

    int64_t topOffsetToInputTop_ = 0;
    int64_t downOffsetToInputDown_ = 0;
    int64_t leftOffsetToInputLeft_ = 0;
    int64_t rightOffsetToInputRight_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T1);  // wsunmoon
    constexpr static uint16_t vlT2_ = platform::GetVRegSize() / sizeof(T2);
};

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::ParseTilingData(
    const NHWCTilingData& tilingData)
{
    hArgmax_ = tilingData.hArgmax;
    wArgmax_ = tilingData.wArgmax;
    cOutput_ = tilingData.cOutput;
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
    nOutputInner_ = tilingData.nOutputInner;
    nOutputTail_ = tilingData.nOutputTail;
    nOutputOuter_ = tilingData.nOutputOuter;
    hOutputInner_ = tilingData.hOutputInner;
    hOutputTail_ = tilingData.hOutputTail;
    hOutputOuter_ = tilingData.hOutputOuter;
    wOutputInner_ = tilingData.wOutputInner;
    wOutputTail_ = tilingData.wOutputTail;
    wOutputOuter_ = tilingData.wOutputOuter;
    cOutputInner_ = tilingData.cOutputInner;
    cOutputTail_ = tilingData.cOutputTail;
    cOutputOuter_ = tilingData.cOutputOuter;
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
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;

    nAxisIndex_ = baseBlockIdx / (hOutputOuter_ * wOutputOuter_ * cOutputOuter_);
    nOutputActual_ = nAxisIndex_ == (nOutputOuter_ - 1) ? nOutputTail_ : nOutputInner_;

    int64_t tempNTail = baseBlockIdx % (hOutputOuter_ * wOutputOuter_ * cOutputOuter_);
    cAxisIndex_ = tempNTail / (hOutputOuter_ * wOutputOuter_);
    cOutputActual_ = cAxisIndex_ == (cOutputOuter_ - 1) ? cOutputTail_ : cOutputInner_;
    cOutputAligned_ =
        (cOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;

    int64_t tempCTail = tempNTail % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempCTail / wOutputOuter_;
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;

    wAxisIndex_ = tempCTail % wOutputOuter_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;

    hArgmaxActualStart_ = PStart(hAxisIndex_ * hOutputInner_, padH_, kernelH_, dilationH_, strideH_);
    int64_t hArgmaxActualEnd = PEnd(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, padH_, strideH_, hArgmax_);
    wArgmaxActualStart_ = PStart(wAxisIndex_ * wOutputInner_, padW_, kernelW_, dilationW_, strideW_);
    int64_t wArgmaxActualEnd = PEnd(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, padW_, strideW_, wArgmax_);
    hArgmaxActual_ = hArgmaxActualEnd - hArgmaxActualStart_; // 正向h轴的范围
    wArgmaxActual_ = wArgmaxActualEnd - wArgmaxActualStart_;

    curHProBatchSize_ = hProBatchSize_ > hArgmaxActual_ ? hArgmaxActual_ : hProBatchSize_;
    curWProBatchSize_ = wProBatchSize_ > wArgmaxActual_ ? wArgmaxActual_ : wProBatchSize_;

    nOutputArgmaxOffset_ = nAxisIndex_ * nOutputInner_ * argmaxPlaneSize_ * cOutput_;
    hAxisArgmaxOffset_ = hArgmaxActualStart_ * wArgmax_ * cOutput_;
    wAxisArgmaxOffset_ = wArgmaxActualStart_ * cOutput_;
    cAxisArgmaxOffset_ = cAxisIndex_ * cOutputInner_;

    hInputActual_ = (hArgmaxActual_ - 1) * strideH_ + kernelH_;
    wInputActual_ = (wArgmaxActual_ - 1) * strideW_ + kernelW_;
    cOutputActualAlign_ = cOutputAligned_;

    int64_t hInputStartIndex_ = hArgmaxActualStart_ * strideH_ <= padH_ ? 0 :  hArgmaxActualStart_ * strideH_ -padH_;
    int64_t wInputStartIndex_ = wArgmaxActualStart_ * strideW_ <= padW_ ? 0 :  wArgmaxActualStart_ * strideW_ -padW_;

    nInputOffset_ = nAxisIndex_ * nOutputInner_ * hOutput_ * wOutput_ * cOutput_;
    hInputOffset_ = hInputStartIndex_ * wOutput_ * cOutput_;
    wInputOffset_ = wInputStartIndex_ * cOutput_;
    cInputOffset_ = cAxisIndex_ * cOutputInner_;

    if constexpr (IS_CHECK_RANGE == 1) {
        int64_t tRelBoundDistance = hAxisIndex_ * hOutputInner_ * strideH_ - padH_;
        int64_t bRelBoundDistance = hAxisIndex_ * hOutputInner_ * strideH_ + (hInputActual_ - 1) * strideH_ + kernelH_ - hOutput_ - padH_;
        int64_t lRelBoundDistance = wAxisIndex_ * wOutputInner_ * strideW_ - padW_;
        int64_t rRelBoundDistance = wAxisIndex_ * wOutputInner_ * strideW_ + (wInputActual_ - 1) * strideW_ + kernelW_ - wOutput_ - padW_;
        topOffsetToInputTop_ = tRelBoundDistance >= 0 ? 0 : -tRelBoundDistance;
        downOffsetToInputDown_ = bRelBoundDistance >= 0 ? bRelBoundDistance : 0;
        leftOffsetToInputLeft_ = lRelBoundDistance >= 0 ? 0 : -lRelBoundDistance;
        rightOffsetToInputRight_ = rRelBoundDistance >= 0 ? rRelBoundDistance : 0;
        hInputActualNoPad_ = hInputActual_ - topOffsetToInputTop_ - downOffsetToInputDown_;
        wInputActualNoPad_ = wInputActual_ - leftOffsetToInputLeft_ - rightOffsetToInputRight_;
        hInputOffset_ = topOffsetToInputTop_ == 0 ? hInputOffset_ - padH_ * wOutput_ * cOutput_ : 0;
        wInputOffset_ = leftOffsetToInputLeft_ == 0 ? wInputOffset_ - padW_ * cOutput_ : 0;
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::CopyInGrad()
{
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();
    LocalTensor<T2> argmaxLocal = argmaxBuf_.Get<T2>();

    int64_t argmaxGmOffset = nOutputArgmaxOffset_ + hAxisArgmaxOffset_ + wAxisArgmaxOffset_ + cAxisArgmaxOffset_;

    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = hArgmaxActual_;
    loopModeParamsT1.loop2Size = nOutputActual_;
    loopModeParamsT1.loop1SrcStride = wArgmax_ * cOutput_ * sizeof(T1);
    loopModeParamsT1.loop2SrcStride = argmaxPlaneSize_ * cOutput_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = wArgmaxActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop2DstStride = hArgmaxActual_ * wArgmaxActual_ * cOutputAligned_ * sizeof(T1);
    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyParamT1 = {
        static_cast<uint16_t>(wArgmaxActual_), static_cast<uint32_t>(cOutputActual_ * sizeof(T1)),
        static_cast<uint32_t>((cOutput_ - cOutputActual_) * sizeof(T1)), 0, 0};
    DataCopyPad(gradLocal, gradGm_[argmaxGmOffset], copyParamT1, paramsT1);

    DataCopyPadExtParams<T2> paramsT2 = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT2;
    loopModeParamsT2.loop1Size = hArgmaxActual_;
    loopModeParamsT2.loop2Size = nOutputActual_;
    loopModeParamsT2.loop1SrcStride = wArgmax_ * cOutput_ * sizeof(T2);
    loopModeParamsT2.loop2SrcStride = argmaxPlaneSize_ * cOutput_ * sizeof(T2);
    loopModeParamsT2.loop1DstStride = wArgmaxActual_ * cOutputAligned_ * sizeof(T2);
    loopModeParamsT2.loop2DstStride = hArgmaxActual_ * wArgmaxActual_ * cOutputAligned_ * sizeof(T2);
    uint32_t dstStrideT2 = (cOutputAligned_ - cOutputActual_) * sizeof(T2) / BLOCK_SIZE;
    SetLoopModePara(loopModeParamsT2, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyParamT2 = {
        static_cast<uint16_t>(wArgmaxActual_), static_cast<uint32_t>(cOutputActual_ * sizeof(T2)),
        static_cast<uint32_t>((cOutput_ - cOutputActual_) * sizeof(T2)), static_cast<uint32_t>(dstStrideT2), 0};
    DataCopyPad(argmaxLocal, argmaxGm_[argmaxGmOffset], copyParamT2, paramsT2);

    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::CopyOut()
{
    LocalTensor<T1> yLocal = outputQue_.DeQue<T1>();
    int64_t outputPlaneSize = hOutput_ * wOutput_ * cOutput_;
    int64_t nOutputAxisOffset = nAxisIndex_ * nOutputInner_ * outputPlaneSize;
    int64_t hOutputAxisOffset = hAxisIndex_ * hOutputInner_ * wOutput_ * cOutput_;
    int64_t wOutputAxisOffset = wAxisIndex_ * wOutputInner_ * cOutput_;
    int64_t cOutputAxisOffset = cAxisIndex_ * cOutputInner_;
    int64_t outputGmOffset = nOutputAxisOffset + hOutputAxisOffset + wOutputAxisOffset + cOutputAxisOffset;

    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = hOutputActual_;
    loopModeParamsT1.loop2Size = nOutputActual_;
    loopModeParamsT1.loop1SrcStride = wOutputActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop2SrcStride = hOutputActual_ * wOutputActual_ * cOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = wOutput_ * cOutput_ * sizeof(T1);
    loopModeParamsT1.loop2DstStride = outputPlaneSize * sizeof(T1);
    SetLoopModePara(loopModeParamsT1, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(wOutputActual_), static_cast<uint32_t>(cOutputActual_ * sizeof(T1)), 0,
        static_cast<uint32_t>((cOutput_ - cOutputActual_) * sizeof(T1)), 0};
    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT1);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(outputBufferSize_) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    Duplicate(yLocal, T1(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::BackwardCompute(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(T2);
    uint32_t wConcurrentCount = wArgmaxActual_ / curWProBatchSize_;
    uint32_t hConcurrentCount = hArgmaxActual_ / curHProBatchSize_;
    if (wConcurrentCount * cOutputActual_ > computeSizeT2) {
        LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
        __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
        mergeWCProcessVF(yAddr, gradAddr, argmaxAddr, helpAddr);
    } else if (wConcurrentCount * hConcurrentCount * cOutputActual_ > computeSizeT2) {
        // multipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else {
        LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
        __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
        mergeHWCProcessVFInt64(yAddr, gradAddr, argmaxAddr, helpAddr);
        // LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
        // __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
        // multipleLineProcessVF2(yAddr, gradAddr, argmaxAddr, helpAddr);
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::singleLineProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr)
{
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(wArgmaxActual_);
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);
    int32_t cOutputAligned = static_cast<int32_t>(cOutputAligned_);
    int32_t cOutput = static_cast<int32_t>(cOutput_);
    int64_t wOutput = wOutput_;

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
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

            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
                for (uint16_t wIdx = 0; wIdx < wArgmaxActual; wIdx++) {
                    uint32_t argmaxOffset = (hIdx * wArgmaxActual + wIdx) * cOutputAligned + nArgmaxOffset;
                    DoSingleCNhwc<T1, T2, T3, IS_CHECK_RANGE, 1>(
                        yAddr, gradAddr, argmaxAddr, argmaxOffset, static_cast<uint32_t>(cOutputActual), curHIndex,
                        curWIndex, static_cast<int32_t>(wOutputActual), cOutputAligned, 0,
                        static_cast<int32_t>(nOffset), cOutputActual, cOutput, zeroConstReg, wMaxReg, hMaxReg,
                        wOutputConstReg);
                }
            }
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::multipleLineHwProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr)
{
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(wArgmaxActual_);
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);
    int32_t cOutputAligned = static_cast<int32_t>(cOutputAligned_);
    int64_t wOutput = wOutput_;

    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);
    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);

    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;

    uint32_t maskFull = wFullBatchCount * cOutputActual;
    uint32_t maskOne = 1 * cOutputActual;

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(wOutputConstReg, int32_t(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            GenInitial3DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, 1, wArgmaxActual,
                wFullBatchCount, cOutputActual, cOutputAligned);
            Gen3DIndexOne(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, 1, wArgmaxActual, cOutputActual,
                cOutputAligned);

            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = (wBatchIdx + hIdx * wArgmaxActual) * cOutputAligned + nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, 1>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, maskFull, curHIndex, curWIndex,
                        static_cast<int32_t>(wOutputActual), static_cast<int32_t>(hOutputActual), cOutputAligned, 0,
                        static_cast<int32_t>(nOffset), cOutputActual, wOutputConstReg);
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = (wBatchIdx + wFullBatchCount * wProBatchSize + hIdx * wArgmaxActual) * cOutputAligned +
                                nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, 1>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, maskOne, curHIndex, curWIndex,
                        static_cast<int32_t>(wOutputActual), static_cast<int32_t>(hOutputActual), cOutputAligned, 0,
                        static_cast<int32_t>(nOffset), cOutputActual, wOutputConstReg);
                }
            }
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::multipleLineProcessVF2(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(wArgmaxActual_);
    int32_t cOutputActual = static_cast<int32_t>(cOutputActual_);
    int32_t cOutputAligned = static_cast<int32_t>(cOutputAligned_);
    int64_t wOutput = wOutput_;

    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);
    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);

    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;

    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(T2);
    uint16_t concurrencyCount = computeSizeT2 / cOutputActual;

    uint16_t hConcurrentCount = concurrencyCount / wFullBatchCount;

    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hArgmaxActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;
    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint32_t mask0 = wFullBatchCount * hConcurrentCount * cOutputActual;
    uint32_t mask1 = 1 * hConcurrentCount * cOutputActual;
    uint32_t mask2 = wFullBatchCount * hRemainBatchCount * cOutputActual;
    uint32_t mask3 = 1 * hRemainBatchCount * cOutputActual;
    uint32_t mask4 = wFullBatchCount * cOutputActual;
    uint32_t mask5 = 1 * cOutputActual;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
        GenInitial3DIndices(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wArgmaxActual,
            wFullBatchCount, cOutputActual, cOutputAligned);
        Gen3DIndexOne(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual, cOutputActual,
            cOutputAligned);

        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initialRegIndexOne, allMask);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(wOutputConstReg, int32_t(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(initialRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                     hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                        cOutputAligned +
                                    nArgmaxOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, 1>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex,
                            static_cast<int32_t>(wOutputActual), static_cast<int32_t>(hOutputActual), cOutputAligned, 0,
                            static_cast<int32_t>(nOffset), cOutputActual, wOutputConstReg);
                    }
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                     hIdx * wArgmaxActual * hProBatchSize * hConcurrentCount) *
                                        cOutputAligned +
                                    nArgmaxOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, 1>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex,
                            static_cast<int32_t>(wOutputActual), static_cast<int32_t>(hOutputActual), cOutputAligned, 0,
                            static_cast<int32_t>(nOffset), cOutputActual, wOutputConstReg);
                    }
                }
            }

            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = (wBatchIdx + hProBatchIdx * wArgmaxActual +
                                 blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, 1>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex,
                        static_cast<int32_t>(wOutputActual), static_cast<int32_t>(hOutputActual), cOutputAligned, 0,
                        static_cast<int32_t>(nOffset), cOutputActual, wOutputConstReg);
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                 blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, 1>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask3, curHIndex, curWIndex,
                        static_cast<int32_t>(wOutputActual), static_cast<int32_t>(hOutputActual), cOutputAligned, 0,
                        static_cast<int32_t>(nOffset), cOutputActual, wOutputConstReg);
                }
            }

            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset =
                        (wBatchIdx + hProBatchIdx * wArgmaxActual + hRemainBatchCount * hProBatchSize * wArgmaxActual +
                         blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                            cOutputAligned +
                        nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, 1>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask4, curHIndex, curWIndex,
                        static_cast<int32_t>(wOutputActual), static_cast<int32_t>(hOutputActual), cOutputAligned, 0,
                        static_cast<int32_t>(nOffset), cOutputActual, wOutputConstReg);
                }
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wArgmaxActual +
                                 hRemainBatchCount * hProBatchSize * wArgmaxActual +
                                 blockConcurrentCount * hConcurrentCount * hProBatchSize * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, int32_t, IS_CHECK_RANGE, 1>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask5, curHIndex, curWIndex,
                        static_cast<int32_t>(wOutputActual), static_cast<int32_t>(hOutputActual), cOutputAligned, 0,
                        static_cast<int32_t>(nOffset), cOutputActual, wOutputConstReg);
                }
            }
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::mergeWCProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr, 
    __local_mem__ uint32_t* helpAddr)
{
    // 等价于调用 MaxPoolGradWithArgmaxKernelNHWCMergeWCBase::ProcessPerLoop() 的计算核心
    // ProcessPerLoop() -> Compute() -> ConCMergeWProcVF()
    LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
    __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();

    int64_t wOutput = wOutput_;
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputAligned_);
    // constexpr int64_t mergeBlockNum =
    //     (BLOCK_SIZE / sizeof(T1) <= BLOCK_SIZE / sizeof(T2)) ? BLOCK_SIZE / sizeof(T1) : BLOCK_SIZE / sizeof(T2);
    // uint16_t cOutputAligned = static_cast<uint16_t>(
    //     (cOutputActual_ + mergeBlockNum - 1) / mergeBlockNum * mergeBlockNum);

    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t wOutputActual = wOutputActual_;
    int64_t hOutputActual = hOutputActual_;

    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wArgmaxActual = wArgmaxActual_;
    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);

    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);
    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);
    uint32_t wFullBatchCount = static_cast<uint32_t>(wArgmaxActual / wProBatchSize);

    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(T2);
    uint16_t concurrencyCount = computeSizeT2 / cOutputActual;

    uint16_t repeatimes = wFullBatchCount / concurrencyCount;
    uint16_t wRemain = static_cast<uint16_t>(wArgmaxActual - repeatimes * wProBatchSize * concurrencyCount);
    uint32_t wRemainBatch = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain % wProBatchSize;

    // uint32_t mask0 = concurrencyCount * cOutputActual;
    uint32_t mask0 = wFullBatchCount * cOutputActual;
    uint32_t mask1 = wRemainBatch * cOutputActual;
    uint32_t mask2 = 1 * cOutputActual;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        GenInitial3DIndices(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wArgmaxActual,
            wFullBatchCount, cOutputActual, cOutputAligned);
        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMask);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;

        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
                for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 offset =
                            (wBatchIdx + wRepeatIdx * concurrencyCount * wProBatchSize + hIdx * wArgmaxActual) *
                                cOutputAligned +
                            nArgmaxOffset;

                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE, 1>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex,
                            wOutputActual, hOutputActual, cOutputAligned, 0, nOffset, cOutputActual,
                            wOutputConstReg);
                    }
                }
            }
        }
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
        uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;

        for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
            __VEC_SCOPE__
            {
                AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
                AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

                AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
                AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

                AscendC::MicroAPI::MaskReg allMaskU32 =
                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = (wBatchIdx + repeatimes * concurrencyCount * wProBatchSize + hIdx * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;

                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE, 1>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex, wOutputActual,
                        hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
        }
    }

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T3> wOutputConstReg;
        AscendC::MicroAPI::Duplicate(wOutputConstReg, T3(wOutput));

        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);

        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
            for (uint16_t hIdx = 0; hIdx < hArgmaxActual; hIdx++) {
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = (wBatchIdx + wRemainBatch * wProBatchSize +
                                 repeatimes * concurrencyCount * wProBatchSize + hIdx * wArgmaxActual) *
                                    cOutputAligned +
                                nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, T3, IS_CHECK_RANGE, 1>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex, wOutputActual,
                        hOutputActual, cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBackwardBase<T1, T2, T3, IS_CHECK_RANGE>::mergeHWCProcessVFInt64(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr,
    __local_mem__ uint32_t* helpAddr)
{
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;

    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;

    uint16_t hArgmaxActual = static_cast<uint16_t>(hArgmaxActual_);
    uint16_t wArgmaxActual = static_cast<uint16_t>(wArgmaxActual_);
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputAligned_);

    uint16_t computeSizeT2 = V_REG_SIZE / sizeof(T2);
    uint16_t concurrencyCount = computeSizeT2 / cOutputActual;

    uint16_t hProBatchSize = static_cast<uint16_t>(curHProBatchSize_);
    uint16_t wProBatchSize = static_cast<uint16_t>(curWProBatchSize_);

    int64_t wOutput = wOutput_;
    int64_t cOutput = cOutput_;

    uint32_t wFullBatchCount = wArgmaxActual / wProBatchSize;
    uint16_t hFullBatchCount = hArgmaxActual / hProBatchSize;
    uint16_t wRemainTail = wArgmaxActual % wProBatchSize;

    uint16_t hConcurrentCount = concurrencyCount / wFullBatchCount;

    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hArgmaxActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;

    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint32_t mask0 = wFullBatchCount * hConcurrentCount * cOutputActual;
    uint32_t mask1 = 1 * hConcurrentCount * cOutputActual;
    uint32_t mask2 = wFullBatchCount * hRemainBatchCount * cOutputActual;
    uint32_t mask3 = 1 * hRemainBatchCount * cOutputActual;
    uint32_t mask4 = wFullBatchCount * cOutputActual;
    uint32_t mask5 = 1 * cOutputActual;

    uint32_t wSize = wProBatchSize * wFullBatchCount;
    uint32_t hSize = static_cast<uint32_t>(hOutputActual * wOutputActual * cOutputAligned);
    uint32_t wOffset = wArgmaxActual * hProBatchSize * hConcurrentCount;
    uint32_t hRemainOffset = hRemainBatchCount * hProBatchSize * wArgmaxActual;
    uint32_t hBlockSize = blockConcurrentCount * hConcurrentCount * wArgmaxActual;
    uint32_t hProBlockSize = hBlockSize * hProBatchSize;
    uint32_t hProSize = hRemainOffset + hProBlockSize;

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
        GenInitial3DIndices((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize,
                            wArgmaxActual, wFullBatchCount, cOutputActual, cOutputAligned);
        Gen3DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wArgmaxActual,
                      cOutputActual, cOutputAligned);

        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initialRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initialRegIndexOne, allMask);
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hSize;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int64_t> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(wOutputConstReg, int64_t(wOutput));
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::MaskReg allMaskU32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                uint32_t hIdxOffset = hIdx * wOffset;
                uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    uint32_t hBatch = hProBatchIdx * wArgmaxActual;
                    uint32_t hOffset = hBatch + hIdxOffset;
                    // 整batch
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T2 offset = (wBatchIdx + hOffset) * cOutputAligned + nArgmaxOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, int64_t, IS_CHECK_RANGE, VER_NORMAL>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask0, curHIndex, curWIndex, wOutputActual, hOutputActual,
                            cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }
                }
            }
        }
    }

    for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
        uint32_t nOffset = nIdx * hSize;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int64_t> wOutputConstReg;
            AscendC::MicroAPI::Duplicate(wOutputConstReg, int64_t(wOutput));
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::MaskReg allMaskU32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr + V_REG_SIZE / sizeof(uint32_t));
            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                uint32_t hIdxOffset = hIdx * wOffset;
                uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    uint32_t hBatch = hProBatchIdx * wArgmaxActual;
                    uint32_t hOffset = hBatch + hIdxOffset;
                    // 尾段零散点
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T2 offset = (wBatchIdx + wSize + hBatch +
                                     hIdx * wOffset) *
                                        cOutputAligned +
                                    nArgmaxOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                        DoMulCNhwc<T1, T2, int64_t, IS_CHECK_RANGE, VER_NORMAL>(
                            yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask1, curHIndex, curWIndex, wOutputActual, hOutputActual,
                            cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                    }
                }
            }
        }
    }

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int64_t> wOutputConstReg;
        AscendC::MicroAPI::Duplicate(wOutputConstReg, int64_t(wOutput));
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
        AscendC::MicroAPI::MaskReg allMaskU32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
            // 尾行  完整hProBatch
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                uint32_t hBatchSize = hProBatchSize * hBlockSize;
                uint32_t hBatch = hProBatchIdx * wArgmaxActual + hBatchSize;
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = (wBatchIdx + hBatch) * cOutputAligned + nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, int64_t, IS_CHECK_RANGE, VER_NORMAL>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask2, curHIndex, curWIndex, wOutputActual, hOutputActual,
                        cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
        }
    }
        __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int64_t> wOutputConstReg;
        AscendC::MicroAPI::Duplicate(wOutputConstReg, int64_t(wOutput));
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
        AscendC::MicroAPI::MaskReg allMaskU32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr + V_REG_SIZE / sizeof(uint32_t));
        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
            // 尾行  完整hProBatch
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                uint32_t hBatchSize = hProBatchSize * hBlockSize;
                uint32_t hBatch = hProBatchIdx * wArgmaxActual + hBatchSize;
                // 尾段零散点
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = (wBatchIdx + wSize + hBatch) * cOutputAligned + nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, int64_t, IS_CHECK_RANGE, VER_NORMAL>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask3, curHIndex, curWIndex, wOutputActual, hOutputActual,
                        cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
        }
    }
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int64_t> wOutputConstReg;
        AscendC::MicroAPI::Duplicate(wOutputConstReg, int64_t(wOutput));
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
        AscendC::MicroAPI::MaskReg allMaskU32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr);
        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
            // 尾行  零散hProBatch
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                uint32_t hOffset = hProBatchIdx * wArgmaxActual;
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T2 offset = (wBatchIdx + hOffset + hProSize) * cOutputAligned + nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, int64_t, IS_CHECK_RANGE, VER_NORMAL>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask4, curHIndex, curWIndex, wOutputActual, hOutputActual,
                        cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
        }
    }
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int64_t> wOutputConstReg;
        AscendC::MicroAPI::Duplicate(wOutputConstReg, int64_t(wOutput));
        AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
        AscendC::MicroAPI::MaskReg allMaskU32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(initialRegIndex, helpAddr + V_REG_SIZE / sizeof(uint32_t));
        for (uint16_t nIdx = 0; nIdx < nOutputActual; ++nIdx) {
            uint32_t nOffset = nIdx * hOutputActual * wOutputActual * cOutputAligned;
            uint32_t nArgmaxOffset = nIdx * hArgmaxActual * wArgmaxActual * cOutputAligned;
            // 尾行  零散hProBatch
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                // 尾段零散点
                uint32_t hOffset = hProBatchIdx * wArgmaxActual + wSize;
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T2 offset = (wBatchIdx + hOffset + hRemainOffset + hProBlockSize) * cOutputAligned + nArgmaxOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);
                    DoMulCNhwc<T1, T2, int64_t, IS_CHECK_RANGE, VER_NORMAL>(
                        yAddr, gradAddr, argmaxAddr, parallelRegIndex, mask5, curHIndex, curWIndex, wOutputActual, hOutputActual,
                        cOutputAligned, 0, nOffset, cOutputActual, wOutputConstReg);
                }
            }
        }
    }
}
} // namespace MaxPoolGradNHWCBackwardBaseNameSpace
#endif // MAX_POOL_GRAD_NHWC_BACKWARD_BASE_H_
