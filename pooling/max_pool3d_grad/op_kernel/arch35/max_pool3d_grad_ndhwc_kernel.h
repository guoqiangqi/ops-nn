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
 * \file max_pool3d_grad_ndhwc_kernel.h
 * \brief
 */

#ifndef MAX_POOL3D_GRAD_NDHWC_KERNEL_H
#define MAX_POOL3D_GRAD_NDHWC_KERNEL_H
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"

using namespace AscendC;
namespace MaxPool3DGradNdhwcKernelNameSpace {
constexpr uint32_t BUFFER_NUM = 2;

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
class MaxPool3DGradNdhwcKernel {
public:
    __aicore__ inline MaxPool3DGradNdhwcKernel(TPipe& pipeIn, const MaxPool3DGradNDHWCTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData)
    {}
    __aicore__ inline void Init(GM_ADDR origX, GM_ADDR origY, GM_ADDR grads, GM_ADDR y);

private:
    __aicore__ inline int64_t PStart(int64_t index, int64_t pad, int64_t kernel, int64_t dilation, int64_t stride)
    {
        return (index + pad < (kernel - 1) * dilation + 1) ? 0 :
                                                             (index + pad - ((kernel - 1) * dilation + 1)) / stride + 1;
    };
    __aicore__ inline int64_t PEnd(int64_t index, int64_t pad, int64_t stride, int64_t pooledSize)
    {
        return (index + pad) / stride + 1 < pooledSize ? (index + pad) / stride + 1 : pooledSize;
    };

    template <typename T>
    __aicore__ inline void DuplicateNegInfReg(MicroAPI::RegTensor<T>& negInfReg)
    {
        // -inf
        constexpr uint32_t FLOAT32_NEG_INF = 0xFF800000;
        constexpr uint16_t FLOAT16_NEG_INF = 0xFC00;
        constexpr uint16_t BFLOAT16_NEG_INF = 0xFF80;
        using computeType = std::conditional_t<std::is_same<T, float>::value, uint32_t, uint16_t>;

        if constexpr (std::is_same<T, float>::value) {
            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT32_NEG_INF));
        } else if constexpr (std::is_same<T, half>::value) {
            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (FLOAT16_NEG_INF));
        } else {
            AscendC::MicroAPI::Duplicate((AscendC::MicroAPI::RegTensor<computeType>&)negInfReg, (BFLOAT16_NEG_INF));
        }
    }

private:
    TPipe& pipe_;
    const MaxPool3DGradNDHWCTilingData& tilingData_;

    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TBuf<TPosition::VECCALC> argmaxBuff_;

    GlobalTensor<TYPE_ORIG_X> gradGm_;
    GlobalTensor<TYPE_ORIG_X> yGm_;
    GlobalTensor<TYPE_ORIG_X> xGm_;
    constexpr static uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static uint32_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static uint32_t VL_INPUT = platform::GetVRegSize() / sizeof(TYPE_ORIG_X);
    bool isPad_ = false;
    int64_t curCoreProcessNum_ = 1;
    int64_t blockIdx_ = 0;
    int64_t nAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t cAxisIndex_ = 0;

    int64_t currNOutputInner_ = 0;
    int64_t currDOutputInner_ = 0;
    int64_t currHOutputInner_ = 0;
    int64_t currWOutputInner_ = 0;
    int64_t currCOutputInner_ = 0;
    int64_t currCOutputInnerAlign_ = 0;
    int64_t curDProBatchSize_ = 0;
    int64_t curHProBatchSize_ = 0;
    int64_t curWProBatchSize_ = 0;

    int64_t dInputActual_ = 0;
    int64_t hInputActual_ = 0;
    int64_t wInputActual_ = 0;

    int64_t dGradActual_ = 0;
    int64_t hGradActual_ = 0;
    int64_t wGradActual_ = 0;

    int64_t dInputStartIndex_ = 0;
    int64_t hInputStartIndex_ = 0;
    int64_t wInputStartIndex_ = 0;

    int64_t nGradGmOffset_ = 0;
    int64_t dGradGmOffset_ = 0;
    int64_t hGradGmOffset_ = 0;
    int64_t wGradGmOffset_ = 0;
    int64_t cGradGmOffset_ = 0;

    int64_t nInputGmOffset_ = 0;
    int64_t dInputGmOffset_ = 0;
    int64_t hInputGmOffset_ = 0;
    int64_t wInputGmOffset_ = 0;
    int64_t cInputGmOffset_ = 0;

    int64_t xLocalUbOffset_ = 0;
    int64_t baseBlockFrontOffsetInOcean_ = 0;
    int64_t baseBlockBackOffsetInOcean_ = 0;
    int64_t baseBlockLeftOffsetInOcean_ = 0;
    int64_t baseBlockRightOffsetInOcean_ = 0;
    int64_t baseBlockTopOffsetInOcean_ = 0;
    int64_t baseBlockDownOffsetInOcean_ = 0;
};

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
__aicore__ inline void MaxPool3DGradNdhwcKernel<TYPE_ORIG_X, TYPE_ARGMAX, IS_CHECK_RANGE, isSplitN>::Init(
    GM_ADDR origX, GM_ADDR origY, GM_ADDR grads, GM_ADDR y)
{
    xGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)origX);
    gradGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)grads);
    yGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)y);
    isPad_ = tilingData_.padD != 0 || tilingData_.padH != 0 || tilingData_.padW != 0;
    blockIdx_ = GetBlockIdx();
    pipe_.InitBuffer(inputQue_, BUFFER_NUM, tilingData_.inputBufferSize);
    pipe_.InitBuffer(argmaxBuff_, tilingData_.argmaxBufferSize);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, tilingData_.outputBufferSize);
    pipe_.InitBuffer(gradQue_, BUFFER_NUM, tilingData_.gradBufferSize);
    curCoreProcessNum_ = (blockIdx_ + 1 == tilingData_.usedCoreNum) ? tilingData_.tailCoreProcessNum : tilingData_.normalCoreProcessNum;
    return ;
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
__aicore__ inline void MaxPool3DGradNdhwcKernel<TYPE_ORIG_X, TYPE_ARGMAX, IS_CHECK_RANGE, isSplitN>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(tilingData_.outputBufferSize) / sizeof(TYPE_ORIG_X);
    LocalTensor<TYPE_ORIG_X> yLocal = outputQue_.AllocTensor<TYPE_ORIG_X>();
    Duplicate(yLocal, static_cast<TYPE_ORIG_X>(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
    return;
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
__aicore__ inline void MaxPool3DGradNdhwcKernel<TYPE_ORIG_X, TYPE_ARGMAX, IS_CHECK_RANGE, isSplitN>::CopyInMultiN()
{
    // copy in GRAD
    LocalTensor<TYPE_ORIG_X> gradLocal = gradQue_.AllocTensor<TYPE_ORIG_X>();
    int64_t gradGmOffset = nGradGmOffset_ + dGradGmOffset_ + hGradGmOffset_ + wGradGmOffset_ + cGradGmOffset_;

    DataCopyPadExtParams<TYPE_ORIG_X> paramsGrad = {false, 0, 0, 0};
    DataCopyExtParams copyOutParamGrad = {
        static_cast<uint16_t>(currNOutputInner_ * tilingData_.dGrad * tilingData_.hGrad * tilingData_.wGrad),
        static_cast<uint32_t>(tilingData_.cGrad * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyOutParamGrad, paramsGrad);
    gradQue_.EnQue(gradLocal);

    // copy in input
    LocalTensor<TYPE_ORIG_X> inputLocal = inputQue_.AllocTensor<TYPE_ORIG_X>();
    int64_t inputGmOffset = nInputGmOffset_ + dInputGmOffset_ + hInputGmOffset_ + wInputGmOffset_ + cInputGmOffset_;

    DataCopyPadExtParams<TYPE_ORIG_X> paramsInput = {false, 0, 0, 0};
    DataCopyExtParams copyOutParamInput = {
        static_cast<uint16_t>(currNOutputInner_ * tilingData_.dInput * tilingData_.hInput * tilingData_.wInput),
        static_cast<uint32_t>(tilingData_.cInput * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(inputLocal[xLocalUbOffset_], xGm_[inputGmOffset], copyOutParamInput, paramsInput);
    inputQue_.EnQue(inputLocal);
    return ;
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
__aicore__ inline void MaxPool3DGradNdhwcKernel<TYPE_ORIG_X, TYPE_ARGMAX, IS_CHECK_RANGE, isSplitN>::CopyInSingleN()
{
    LocalTensor<TYPE_ORIG_X> gradLocal = gradQue_.AllocTensor<TYPE_ORIG_X>();
    int64_t gradGmOffset = nGradGmOffset_ + dGradGmOffset_ + hGradGmOffset_ + wGradGmOffset_ + cGradGmOffset_;

    DataCopyPadExtParams<TYPE_ORIG_X> paramsGrad = {false, 0, 0, 0};
    LoopModeParams loopModeParamsGrad;
    loopModeParamsGrad.loop1Size = hGradActual_;
    loopModeParamsGrad.loop2Size = dGradActual_;
    loopModeParamsGrad.loop1SrcStride = tilingData_.wGrad * tilingData_.cGrad * sizeof(TYPE_ORIG_X);
    loopModeParamsGrad.loop2SrcStride = tilingData_.hGrad * tilingData_.wGrad * tilingData_.cGrad * sizeof(TYPE_ORIG_X);
    loopModeParamsGrad.loop1DstStride = wGradActual_ * currCOutputInnerAlign_ * sizeof(TYPE_ORIG_X);
    loopModeParamsGrad.loop2DstStride = hGradActual_ * wGradActual_ * currCOutputInnerAlign_ * sizeof(TYPE_ORIG_X);

    SetLoopModePara(loopModeParamsGrad, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyOutParamGrad = {
        static_cast<uint16_t>(wGradActual_),
        static_cast<uint32_t>(currCOutputInner_ * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>((tilingData_.cGrad - currCOutputInner_) * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyOutParamGrad, paramsGrad);
    gradQue_.EnQue(gradLocal);

    // copy in input
    LocalTensor<TYPE_ORIG_X> inputLocal = inputQue_.AllocTensor<TYPE_ORIG_X>();
    int64_t inputGmOffset = nInputGmOffset_ + dInputGmOffset_ + hInputGmOffset_ + wInputGmOffset_ + cInputGmOffset_;
    
    DataCopyPadExtParams<TYPE_ORIG_X> paramsInput = {false, 0, 0, 0};
    LoopModeParams loopModeParamsInput;
    loopModeParamsInput.loop1Size = hInputActual_;
    loopModeParamsInput.loop2Size = dInputActual_;
    loopModeParamsInput.loop1SrcStride = tilingData_.wInput * tilingData_.cInput * sizeof(TYPE_ORIG_X);
    loopModeParamsInput.loop2SrcStride = tilingData_.hInput * tilingData_.wInput * tilingData_.cInput * sizeof(TYPE_ORIG_X);
    loopModeParamsInput.loop1DstStride = wInputActual_ * currCOutputInnerAlign_ * sizeof(TYPE_ORIG_X);
    loopModeParamsInput.loop2DstStride = hInputActual_ * wInputActual_ * currCOutputInnerAlign_ * sizeof(TYPE_ORIG_X);

    SetLoopModePara(loopModeParamsInput, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyOutParamInput = {
        static_cast<uint16_t>(wInputActual_),
        static_cast<uint32_t>(currCOutputInner_ * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>((tilingData_.cInput - currCOutputInner_) * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(inputLocal[xLocalUbOffset_], xGm_[inputGmOffset], copyOutParamInput, paramsInput);
    inputQue_.EnQue(inputLocal);

    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    return ;
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
__aicore__ inline void MaxPool3DGradNdhwcKernel<TYPE_ORIG_X, TYPE_ARGMAX, IS_CHECK_RANGE, isSplitN>::CopyOutMultiN()
{
    LocalTensor<TYPE_ORIG_X> yLocal = outputQue_.DeQue<TYPE_ORIG_X>();
    int64_t outputPlaneSize = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput * tilingData_.cOutput;
    int64_t outputGmOffset = nAxisIndex_ * tilingData_.nOutputInner * outputPlaneSize;

    DataCopyExtParams copyOutParamOutput = {
        static_cast<uint16_t>(
            currNOutputInner_ * tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput),
        static_cast<uint32_t>(tilingData_.cOutput * sizeof(TYPE_ORIG_X)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};
    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamOutput);
    outputQue_.FreeTensor(yLocal);
    return ;
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
__aicore__ inline void MaxPool3DGradNdhwcKernel<TYPE_ORIG_X, TYPE_ARGMAX, IS_CHECK_RANGE, isSplitN>::CopyOutSingleN()
{
    LocalTensor<TYPE_ORIG_X> yLocal = outputQue_.DeQue<TYPE_ORIG_X>();
    int64_t outputPlaneSize = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput * tilingData_.cOutput;
    int64_t nOutputAxisOffset = nAxisIndex_ * tilingData_.nOutputInner * outputPlaneSize;
    int64_t dOutputAxisOffset =
        dAxisIndex_ * tilingData_.dOutputInner * tilingData_.hOutput * tilingData_.wOutput * tilingData_.cOutput;
    int64_t hOutputAxisOffset = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.wOutput * tilingData_.cOutput;
    int64_t wOutputAxisOffset = wAxisIndex_ * tilingData_.wOutputInner_ * tilingData_.cOutput;
    int64_t cOutputAxisOffset = cAxisIndex_ * tilingData_.cOutputInner_;
    int64_t outputGmOffset =
        nOutputAxisOffset + dOutputAxisOffset + hOutputAxisOffset + wOutputAxisOffset + cOutputAxisOffset;

    LoopModeParams loopModeParamsOutput;
    loopModeParamsOutput.loop1Size = currHOutputInner_;
    loopModeParamsOutput.loop2Size = currDOutputInner_;
    loopModeParamsOutput.loop1SrcStride = currWOutputInner_ * currCOutputInnerAlign_ * sizeof(TYPE_ORIG_X);
    loopModeParamsOutput.loop2SrcStride = currHOutputInner_ * currWOutputInner_ * currCOutputInnerAlign_ * sizeof(TYPE_ORIG_X);
    loopModeParamsOutput.loop1DstStride = tilingData_.wOutput * tilingData_.cOutput * sizeof(TYPE_ORIG_X);
    loopModeParamsOutput.loop2DstStride =
        tilingData_.hOutput * tilingData_.wOutput * tilingData_.cOutput * sizeof(TYPE_ORIG_X);

    SetLoopModePara(loopModeParamsOutput, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamOutput = {
        static_cast<uint16_t>(currWOutputInner_), static_cast<uint32_t>(currCOutputInner_ * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>(0), static_cast<uint32_t>((tilingData_.cOutput - currCOutputInner_) * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>(0)};

    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamOutput);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
    return ;
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
__aicore__ inline void MaxPool3DGradNdhwcKernel<TYPE_ORIG_X, TYPE_ARGMAX, IS_CHECK_RANGE, isSplitN>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * tilingData_.normalCoreProcessNum + loopNum;
    int64_t dhwc = tilingData_.dOutputOuter * tilingData_.hOutputOuter * tilingData_.wOutputOuter * tilingData_.cOutputOuter;
    int64_t hwc = tilingData_.hOutputOuter * tilingData_.wOutputOuter * tilingData_.cOutputOuter;
    int64_t wc = tilingData_.wOutputOuter * tilingData_.cOutputOuter;

    nAxisIndex_ = baseBlockIdx / dhwc;
    baseBlockIdx = baseBlockIdx - nAxisIndex_ * dhwc;

    dAxisIndex_ = baseBlockIdx / hwc;
    baseBlockIdx = baseBlockIdx - dAxisIndex_ * hwc;

    hAxisIndex_ = baseBlockIdx / wc;
    baseBlockIdx = baseBlockIdx - hAxisIndex_ * wc;

    wAxisIndex_ = baseBlockIdx / tilingData_.cOutputOuter;
    cAxisIndex_ = baseBlockIdx - wAxisIndex_ * tilingData_.cOutputOuter;

    currNOutputInner_ = nAxisIndex_ == (tilingData_.nOutputOuter - 1) ? tilingData_.nOutputTail : tilingData_.nOutputInner;
    currDOutputInner_ = dAxisIndex_ == (tilingData_.dOutputOuter - 1) ? tilingData_.dOutputTail : tilingData_.dOutputInner;
    currHOutputInner_ = hAxisIndex_ == (tilingData_.hOutputOuter - 1) ? tilingData_.hOutputTail : tilingData_.hOutputInner;
    currWOutputInner_ = wAxisIndex_ == (tilingData_.wOutputOuter - 1) ? tilingData_.wOutputTail : tilingData_.wOutputInner;
    currCOutputInner_ = cAxisIndex_ == (tilingData_.cOutputOuter - 1) ? tilingData_.cOutputTail : tilingData_.cOutputInner;
    currCOutputInnerAlign_ = ops::Aligned(currCOutputInner_, int64_t(BLOCK_SIZE / sizeof(TYPE_ORIG_X)));

    int64_t dGradActualStart = PStart(
        dAxisIndex_ * tilingData_.dOutputInner, tilingData_.padD, tilingData_.dKernel, tilingData_.dDilation,
        tilingData_.dStride);
    int64_t dGradActualEnd = PEnd(
        dAxisIndex_ * tilingData_.dOutputInner + currDOutputInner_ - 1, tilingData_.padD, tilingData_.dStride,
        tilingData_.dGrad);

    int64_t hGradActualStart = PStart(
        hAxisIndex_ * tilingData_.dOutputInner, tilingData_.padH, tilingData_.hKernel, tilingData_.hDilation,
        tilingData_.hStride);
    int64_t hGradActualEnd = PEnd(
        hAxisIndex_ * tilingData_.dOutputInner + currHOutputInner_ - 1, tilingData_.padH, tilingData_.hStride,
        tilingData_.hGrad);

    int64_t wGradActualStart = PStart(wAxisIndex_ * tilingData_.wOutputInner, tilingData_.padW, tilingData_.wKernel, tilingData_.wDilation, tilingData_.wStride);
    int64_t wGradActualEnd = PEnd(wAxisIndex_ * tilingData_.wOutputInner + currWOutputInner_ - 1, tilingData_.padW, tilingData_.wStride, tilingData_.wGrad);
    
    dGradActual_ = dGradActualEnd - dGradActualStart;
    hGradActual_ = hGradActualEnd - hGradActualStart;
    wGradActual_ = wGradActualEnd - wGradActualStart;

    curDProBatchSize_ = tilingData_.dProBatchSize > dGradActual_ ? dGradActual_ : tilingData_.dProBatchSize;
    curHProBatchSize_ = tilingData_.hProBatchSize > hGradActual_ ? hGradActual_ : tilingData_.hProBatchSize;
    curWProBatchSize_ = tilingData_.wProBatchSize > wGradActual_ ? wGradActual_ : tilingData_.wProBatchSize;

    dInputActual_ = (dGradActual_ - 1) * tilingData_.dStride + tilingData_.dKernel;
    hInputActual_ = (hGradActual_ - 1) * tilingData_.hStride + tilingData_.hKernel;
    wInputActual_ = (wGradActual_ - 1) * tilingData_.wStride + tilingData_.wKernel;

    dInputStartIndex_ = dGradActualStart * tilingData_.dStride <= tilingData_.padD ? 0 : dGradActualStart * tilingData_.dStride - tilingData_.padD;
    hInputStartIndex_ = hGradActualStart * tilingData_.hStride <= tilingData_.padH ? 0 : hGradActualStart * tilingData_.hStride - tilingData_.padH;
    wInputStartIndex_ = wGradActualStart * tilingData_.wStride <= tilingData_.padW ? 0 : wGradActualStart * tilingData_.wStride - tilingData_.padW;

    // grad offset
    nGradGmOffset_ = nAxisIndex_ * tilingData_.nOutputInner * tilingData_.dGrad * tilingData_.hGrad * tilingData_.wGrad * tilingData_.cGrad;
    dGradGmOffset_ = dGradActualStart * tilingData_.hGrad * tilingData_.wGrad * tilingData_.cGrad;
    hGradGmOffset_ = hGradActualStart * tilingData_.wGrad * tilingData_.cGrad;
    wGradGmOffset_ = wGradActualStart * tilingData_.cGrad;
    cGradGmOffset_ = cAxisIndex_ * tilingData_.cOutputInner;
    
    //input offset
    nInputGmOffset_ = nAxisIndex_ * tilingData_.nOutputInner * tilingData_.dInput * tilingData_.hInput * tilingData_.wInput * tilingData_.cInput;
    dInputGmOffset_ = dInputStartIndex_ * tilingData_.hInput * tilingData_.wInput * tilingData_.cInput;
    hInputGmOffset_ = hInputStartIndex_ * tilingData_.wInput * tilingData_.cInput;
    wInputGmOffset_ = wInputStartIndex_ * tilingData_.cInput;
    cInputGmOffset_ = cAxisIndex_ * tilingData_.cOutputInner;

    if (isPad_) {
        int64_t frontOffset = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride - tilingData_.padD;
        int64_t backOffset = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride +
                             (dInputActual_ - 1) * tilingData_.dStride + tilingData_.dKernel - tilingData_.dInput -
                             tilingData_.padD;

        int64_t topOffset = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride - tilingData_.padH;
        int64_t downOffset = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride +
                             (hInputActual_ - 1) * tilingData_.hStride + tilingData_.hKernel - tilingData_.hInput -
                             tilingData_.padH;

        int64_t leftOffset = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride - tilingData_.padW;
        int64_t rightOffset = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride +
                              (wInputActual_ - 1) * tilingData_.wStride + tilingData_.wKernel - tilingData_.wInput -
                              tilingData_.padW;

        baseBlockFrontOffsetInOcean_ = frontOffset >= 0 ? 0 : -frontOffset;
        baseBlockBackOffsetInOcean_ = backOffset >= 0 ? backOffset : 0;

        baseBlockLeftOffsetInOcean_ = leftOffset >= 0 ? 0 : -leftOffset;
        baseBlockRightOffsetInOcean_ = rightOffset >= 0 ? rightOffset : 0;

        baseBlockTopOffsetInOcean_ = topOffset >= 0 ? 0 : -topOffset;
        baseBlockDownOffsetInOcean_ = downOffset >= 0 ? downOffset : 0;
        // PAD时输入偏移
        xLocalUbOffset_ = baseBlockFrontOffsetInOcean_ * hInputActual_ * wInputActual_ * currCOutputInnerAlign_ +
                         baseBlockTopOffsetInOcean_ * wInputActual_ * currCOutputInnerAlign_ +
                         baseBlockLeftOffsetInOcean_ * currCOutputInnerAlign_;

        // modify acutal GM d/h/w length
        dInputActual_ = dInputActual_ - baseBlockFrontOffsetInOcean_ - baseBlockBackOffsetInOcean_;
        hInputActual_ = hInputActual_ - baseBlockTopOffsetInOcean_ - baseBlockDownOffsetInOcean_;
        wInputActual_ = wInputActual_ - baseBlockLeftOffsetInOcean_ - baseBlockRightOffsetInOcean_;

        dInputAxisOffset_ = baseBlockFrontOffsetInOcean_ == 0 ? dInputGmOffset_ - tilingData_.padD * tilingData_.hInput * tilingData_.wInput * tilingData_.cInput: 0;
        hInputAxisOffset_ = baseBlockTopOffsetInOcean_ == 0 ? hInputGmOffset_ - tilingData_.padH * tilingData_.wInput * tilingData_.cInput : 0;
        wInputAxisOffset_ = baseBlockLeftOffsetInOcean_ == 0 ? wInputAxisOffset_ - tilingData_.padW * tilingData_.cInput : 0;
    }
    return ;
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
__aicore__ inline void MaxPool3DGradNdhwcKernel<TYPE_ORIG_X, TYPE_ARGMAX, IS_CHECK_RANGE, isSplitN>::Process()
{
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        if (dGradActual_ <= 0 || hGradActual_ <= 0 || wGradActual_ <= 0) {
            ProcessNoArgmaxBlock();
            continue;
        }
        if (isPad_) {
            // pad -inf for input
            FillPadNegVF(inputAddr);
        }
        if constexpr (isSplitN) {
            CopyInMultiN();
        } else {
            CopyInSingleN();
        }
        Compute();
        if constexpr (isSplitN) {
            CopyOutMultiN();
        } else {
            CopyOutSingleN();
        }
    }
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
__aicore__ inline void MaxPool3DGradNdhwcKernel<TYPE_ORIG_X, TYPE_ARGMAX, IS_CHECK_RANGE, isSplitN>::FillPadNegVF(__local_mem__ T1* inputLocalAddr)
{
    LocalTensor<TYPE_ORIG_X> inputLocal = inputQue_.AllocTensor<TYPE_ORIG_X>();
    __local_mem__ TYPE_ORIG_X* inputAddr = (__local_mem__ TYPE_ORIG_X*)xLocal.GetPhyAddr();
    int32_t inputTotal = tilingData_.inputBufferSize / sizeof(TYPE_ORIG_X);
    uint16_t loop = ops::CeilDiv(inputTotal, VL_INPUT);
    uint16_t repeatElement = VL_INPUT;
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<TYPE_ORIG_X> negInf;
        DuplicateNegInfReg<TYPE_ORIG_X>(negInf);
        for (uint16_t i = 0; i < loop; i++) {
            MicroAPI::MaskReg preg = MicroAPI::UpdateMask<TYPE_ORIG_X>(inputTotal);
            MicroAPI::DataCopy<TYPE_ORIG_X, MicroAPI::PostLiteral::POST_MODE_UPDATE>(inputAddr, negInf, repeatElement, preg);
        }
    }
    inputQue_.FreeTensor(inputLocal);
}

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, const uint32_t IS_CHECK_RANGE, bool isSplitN>
__aicore__ inline void MaxPool3DGradNdhwcKernel<TYPE_ORIG_X, TYPE_ARGMAX, IS_CHECK_RANGE, isSplitN>::Compute()
{
}
} // namespace MaxPool3DGradNdhwcKernelNameSpace

#endif  // MAX_POOL3D_GRAD_NDHWC_KERNEL_H