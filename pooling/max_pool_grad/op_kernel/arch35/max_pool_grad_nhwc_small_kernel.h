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
 * \file max_pool_grad_nhwc_small_kernel.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_NHWC_SMALL_KERNEL_H_
#define MAX_POOL_GRAD_NHWC_SMALL_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "max_pool_grad_struct.h"

namespace MaxPoolGradNHWCSmallKernelNameSpace {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
constexpr int64_t RATIO = 2;

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
class MaxPoolGradNHWCScatterKernel {
public:
    __aicore__ inline MaxPoolGradNHWCScatterKernel(
        TPipe& pipeIn, const MaxPoolGradNHWCSmallKernelTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void CopyOut();
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void Process();
    __aicore__ inline void ConvertIndexWithoutPadAlign(
        MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, uint32_t hInputActualPad, TYPE_ARGMAX left,
        TYPE_ARGMAX wInput, TYPE_ARGMAX hIndexBase, TYPE_ARGMAX hInput, MicroAPI::RegTensor<TYPE_ARGMAX>& dstReg,
        int32_t ncInputOffset);
    __aicore__ inline void ProcessW(
        __local_mem__ TYPE_ORIG_X* computeAddr, int32_t hOffset, uint16_t wStrideOffset, uint16_t hInputActualPad,
        MicroAPI::RegTensor<int32_t>& indexReg, uint16_t hKernel, uint16_t wKernel, uint16_t repeatElem,
        MicroAPI::RegTensor<int32_t>& maxIndexReg, uint32_t hDilation, uint32_t wDilation);
    __aicore__ inline void ConvertIndexWithoutPadAlignNc(
        MicroAPI::RegTensor<int32_t>& srcReg, uint32_t wStrideOffset, int32_t hInputActualPad, TYPE_ARGMAX left,
        TYPE_ARGMAX wInput, TYPE_ARGMAX hIndexBase, TYPE_ARGMAX hInput, MicroAPI::RegTensor<TYPE_ARGMAX>& dstReg,
        int32_t ncInputOffset, int32_t ncOutputCount, int32_t inputNcSize);
    __aicore__ inline void MultiNcGather(__local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr);
    __aicore__ inline void MultiRowGather(
        __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr);
    __aicore__ inline void SingleRowGather(
        __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr);
    __aicore__ inline void DupBufferNegInf(
        __local_mem__ TYPE_ORIG_X* dstAddr, uint32_t repeatElm, uint16_t loop, uint32_t tail);
    __aicore__ inline void CopyToCalcBuffer(
        __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr, uint16_t batch, uint16_t rows,
        uint16_t loopCols, uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride, uint32_t srcRowStride,
        uint32_t dstBatchStride, uint32_t dstRowStride, uint32_t dstRowOffset, uint32_t dstColOffset);
    __aicore__ inline void DupAndCopyToCalcBuffer(
        __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr);

    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ParseTilingData(const MaxPoolGradNHWCSmallKernelTilingData& tilingData);
    __aicore__ inline void singleLineProcessVF(
        __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr);
    __aicore__ inline void multipleLineProcessVF2(
        __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr,
        __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void multipleLineHwProcessVF(
        __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr);
    __aicore__ inline void ProcessNoArgmaxBlock();

    TPipe& pipe_;
    const MaxPoolGradNHWCSmallKernelTilingData& tilingData_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TBuf<TPosition::VECCALC> inputCalcBuff_;
    TBuf<TPosition::VECCALC> argmaxBuff_;

    GlobalTensor<TYPE_ORIG_X> gradGm_;
    GlobalTensor<TYPE_ORIG_X> yGm_;
    GlobalTensor<TYPE_ORIG_X> xGm_;

    uint32_t blockIdx_ = 0;

    int64_t hArgmax_ = 1;
    int64_t wArgmax_ = 1;

    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;
    int64_t cOutput_ = 1;

    int64_t kernelH_ = 1;
    int64_t kernelW_ = 1;

    int64_t strideH_ = 1;
    int64_t strideW_ = 1;

    int64_t padH_ = 0;
    int64_t padW_ = 0;

    int64_t dilationH_ = 1;
    int64_t dilationW_ = 1;

    // tiling axes: N -> H -> W (highAxis = N)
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

    int64_t highAxisArgmaxOffset_ = 0;
    int64_t hAxisArgmaxOffset_ = 0;
    int64_t wAxisArgmaxOffset_ = 0;

    int64_t argmaxPlaneSize_ = 1;

    int64_t hProBatchSize_ = 1;
    int64_t wProBatchSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;

    int64_t hInputActualPad_ = 0;
    int64_t wInputActualPad_ = 0;
    int64_t wInputActualAlignedPad_ = 0;
    int64_t leftOffsetToInputLeft_ = 0;
    int64_t rightOffsetToInputRight_ = 0;
    int64_t topOffsetToInputTop_ = 0;
    int64_t downOffsetToInputDown_ = 0;

    int64_t highInputOffset_ = 0;
    int64_t forwardhInputOffset_ = 0;
    int64_t forwardwInputOffset_ = 0;

    int64_t hInputActualNoPad_ = 0;
    int64_t wInputActualNoPad_ = 0;
    int64_t wOutputActualAligned_ = 0;

    int64_t forwardHighAxisIndex_ = 0;
    int64_t forwardhighAxisActual_ = 0;
    int64_t forwardHAxisIndex_ = 0;
    int64_t hOutputReal_ = 0;
    int64_t forwardWAxisIndex_ = 0;
    int64_t wOutputReal_ = 0;

    int64_t hArgmaxActualStart = 0;
    int64_t hArgmaxActualEnd = 0;
    int64_t wArgmaxActualStart = 0;
    int64_t wArgmaxActualEnd = 0;

    bool IS_PAD = false;

    // NHWC-specific: input spatial dims and C
    int64_t hInput_ = 1;
    int64_t wInput_ = 1;
    int64_t cInput_ = 1;

    constexpr static int32_t BLOCK_SIZE = 32;
    constexpr static int32_t V_REG_SIZE = 256;

    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK =
        BLOCK_SIZE / sizeof(TYPE_ORIG_X) >= BLOCK_SIZE / sizeof(TYPE_ARGMAX) ? BLOCK_SIZE / sizeof(TYPE_ORIG_X) :
                                                                               BLOCK_SIZE / sizeof(TYPE_ARGMAX);
    constexpr static uint16_t vlT2_ = V_REG_SIZE / sizeof(TYPE_ARGMAX);
    constexpr static uint16_t vlT1_ = V_REG_SIZE / sizeof(TYPE_ORIG_X);
};

// ==============================  ParseTilingData  ==============================
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ParseTilingData(
    const MaxPoolGradNHWCSmallKernelTilingData& tilingData)
{
    const auto& common = tilingData.common;
    hArgmax_ = common.hArgmax;
    wArgmax_ = common.wArgmax;

    cOutput_ = common.cOutput;
    hOutput_ = common.hOutput;
    wOutput_ = common.wOutput;

    kernelH_ = common.hKernel;
    kernelW_ = common.wKernel;

    strideH_ = common.hStride;
    strideW_ = common.wStride;

    padH_ = common.padH;
    padW_ = common.padW;

    dilationH_ = 1;
    dilationW_ = 1;

    highAxisInner_ = common.nOutputInner;
    highAxisTail_ = common.nOutputTail;
    highAxisOuter_ = common.nOutputOuter;

    hOutputInner_ = common.hOutputInner;
    hOutputTail_ = common.hOutputTail;
    hOutputOuter_ = common.hOutputOuter;

    wOutputInner_ = common.wOutputInner;
    wOutputTail_ = common.wOutputTail;
    wOutputOuter_ = common.wOutputOuter;

    normalCoreProcessNum_ = common.normalCoreProcessNum;
    tailCoreProcessNum_ = common.tailCoreProcessNum;
    usedCoreNum_ = common.usedCoreNum;

    outputBufferSize_ = common.outputBufferSize;
    gradBufferSize_ = common.gradBufferSize;
    argmaxBufferSize_ = common.argmaxBufferSize;

    hProBatchSize_ = common.hProBatchSize;
    wProBatchSize_ = common.wProBatchSize;

    hInput_ = tilingData.hInput;
    wInput_ = tilingData.wInput;
    cInput_ = tilingData.cInput;

    IS_PAD = tilingData.isPad != 0;
}

// ==============================  Init  ==============================
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::Init(
    GM_ADDR orig_x, GM_ADDR grads, GM_ADDR y)
{
    ParseTilingData(tilingData_);
    blockIdx_ = GetBlockIdx();
    argmaxPlaneSize_ = hArgmax_ * wArgmax_;
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }
    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;
    xGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)orig_x);
    gradGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)grads);
    yGm_.SetGlobalBuffer((__gm__ TYPE_ORIG_X*)y);

    pipe_.InitBuffer(inputQue_, BUFFER_NUM, tilingData_.inputBufferSize);
    if (IS_PAD) {
        pipe_.InitBuffer(inputCalcBuff_, tilingData_.inputBufferSize);
    }
    pipe_.InitBuffer(argmaxBuff_, tilingData_.argmaxBufferSize);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(gradQue_, BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(helpBuf_, HELP_BUFFER);
}

// ==============================  ScalarCompute  ==============================
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::ScalarCompute(
    int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;
    // NHWC tiling order: N -> H -> W (no D, no C tiling in scatter mode)
    highAxisIndex_ = baseBlockIdx / (hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = highAxisIndex_ == (highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_;
    int64_t tempTail = baseBlockIdx % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempTail / wOutputOuter_;
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;
    wAxisIndex_ = tempTail % wOutputOuter_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;

    wOutputAligned_ =
        (wOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    hArgmaxActualStart = PStart(hAxisIndex_ * hOutputInner_, padH_, kernelH_, dilationH_, strideH_);
    hArgmaxActualEnd = PEnd(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, padH_, strideH_, hArgmax_);
    wArgmaxActualStart = PStart(wAxisIndex_ * wOutputInner_, padW_, kernelW_, dilationW_, strideW_);
    wArgmaxActualEnd = PEnd(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, padW_, strideW_, wArgmax_);
    wArgmaxActual_ = wArgmaxActualEnd - wArgmaxActualStart;
    wArgmaxAligned_ =
        (wArgmaxActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    hArgmaxActual_ = hArgmaxActualEnd - hArgmaxActualStart;

    curHProBatchSize_ = hProBatchSize_ > hArgmaxActual_ ? hArgmaxActual_ : hProBatchSize_;
    curWProBatchSize_ = wProBatchSize_ > wArgmaxActual_ ? wArgmaxActual_ : wProBatchSize_;
    highAxisArgmaxOffset_ = highAxisIndex_ * highAxisInner_ * argmaxPlaneSize_;
    hAxisArgmaxOffset_ = hArgmaxActualStart * wArgmax_;
    wAxisArgmaxOffset_ = wArgmaxActualStart;

    int64_t gradHOuter = hArgmax_ / hArgmaxActual_;
    int64_t gradWOuter = wArgmax_ / wArgmaxActual_;
    int64_t h_w_outer = gradHOuter * gradWOuter;
    int64_t w_outer = gradWOuter;

    forwardHighAxisIndex_ = baseBlockIdx / h_w_outer;
    forwardhighAxisActual_ = forwardHighAxisIndex_ == (tilingData_.common.nOutputOuter - 1) ?
                                 tilingData_.common.nOutputTail :
                                 tilingData_.common.nOutputInner;

    int64_t forwardtempTail = baseBlockIdx - h_w_outer * (baseBlockIdx / h_w_outer);
    forwardHAxisIndex_ = forwardtempTail / w_outer;
    hOutputReal_ = hArgmaxActual_;

    forwardWAxisIndex_ = forwardtempTail - w_outer * (forwardtempTail / w_outer);
    wOutputReal_ = wArgmaxActual_;

    wOutputActualAligned_ = CeilDivision(wOutputReal_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
    hInputActualPad_ = (hOutputReal_ - 1) * strideH_ + (kernelH_ - 1) * dilationH_ + 1;
    wInputActualPad_ = (wOutputReal_ - 1) * strideW_ + (kernelW_ - 1) * dilationW_ + 1;

    wInputActualAlignedPad_ =
        CeilDivision(wInputActualPad_, BLOCK_SIZE / sizeof(TYPE_ORIG_X)) * (BLOCK_SIZE / sizeof(TYPE_ORIG_X));
    int64_t inputPlaneSize = hOutput_ * wOutput_;
    highInputOffset_ = highAxisIndex_ * highAxisInner_ * inputPlaneSize;
    forwardhInputOffset_ = hArgmaxActualStart * strideH_ * wOutput_;
    forwardwInputOffset_ = wArgmaxActualStart * strideW_;

    if (IS_PAD) {
        int64_t tRelBoundDistance = hArgmaxActualStart * strideH_ - padH_;
        int64_t dRelBoundDistance =
            hArgmaxActualStart * strideH_ + (hOutputReal_ - 1) * strideH_ + kernelH_ - hOutput_ - padH_;
        int64_t lRelBoundDistance = wArgmaxActualStart * strideW_ - padW_;
        int64_t rRelBoundDistance =
            wArgmaxActualStart * strideW_ + (wOutputReal_ - 1) * strideW_ + kernelW_ - wOutput_ - padW_;
        leftOffsetToInputLeft_ = lRelBoundDistance >= 0 ? 0 : -lRelBoundDistance;
        rightOffsetToInputRight_ = rRelBoundDistance >= 0 ? rRelBoundDistance : 0;
        topOffsetToInputTop_ = tRelBoundDistance >= 0 ? 0 : -tRelBoundDistance;
        downOffsetToInputDown_ = dRelBoundDistance >= 0 ? dRelBoundDistance : 0;
        hInputActualNoPad_ = hInputActualPad_ - topOffsetToInputTop_ - downOffsetToInputDown_;
        wInputActualNoPad_ = wInputActualPad_ - leftOffsetToInputLeft_ - rightOffsetToInputRight_;
        forwardhInputOffset_ = topOffsetToInputTop_ == 0 ? forwardhInputOffset_ - padH_ * wOutput_ : 0;
        forwardwInputOffset_ = leftOffsetToInputLeft_ == 0 ? forwardwInputOffset_ - padW_ : 0;
    }
}

// ==============================  Compute  ==============================
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::Compute()
{
    LocalTensor<TYPE_ORIG_X> inputLocal = inputQue_.DeQue<TYPE_ORIG_X>();
    LocalTensor<TYPE_ORIG_X> caclBuffLocal;
    __local_mem__ TYPE_ORIG_X* inputBuffAddr;
    __local_mem__ TYPE_ORIG_X* inputQueAddr = (__local_mem__ TYPE_ORIG_X*)inputLocal.GetPhyAddr();
    __local_mem__ TYPE_ORIG_X* computeAddr = inputQueAddr;
    if (IS_PAD) {
        caclBuffLocal = inputCalcBuff_.Get<TYPE_ORIG_X>();
        inputBuffAddr = (__local_mem__ TYPE_ORIG_X*)caclBuffLocal.GetPhyAddr();
        DupAndCopyToCalcBuffer(inputBuffAddr, inputQueAddr);
        computeAddr = inputBuffAddr;
    }
    uint32_t calCount = outputBufferSize_ / sizeof(computeType);
    LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);
    LocalTensor<TYPE_ORIG_X> gradLocal = gradQue_.DeQue<TYPE_ORIG_X>();
    LocalTensor<TYPE_ARGMAX> argmaxLocal = argmaxBuff_.Get<TYPE_ARGMAX>();
    Duplicate(argmaxLocal, TYPE_ARGMAX(0), tilingData_.argmaxBufferSize / sizeof(TYPE_ARGMAX));
    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ TYPE_ORIG_X* gradAddr = (__local_mem__ TYPE_ORIG_X*)gradLocal.GetPhyAddr();
    __local_mem__ TYPE_ARGMAX* argmaxAddr = (__local_mem__ TYPE_ARGMAX*)argmaxLocal.GetPhyAddr();
    uint32_t wConcurrentCount = wArgmaxActual_ / curWProBatchSize_;
    uint32_t hConcurrentCount = hArgmaxActual_ / curHProBatchSize_;

    // Gather phase: 3-way selection (no D dimension)
    if (wOutputActual_ * RATIO > vlT2_) {
        SingleRowGather(computeAddr, argmaxAddr);
    } else if (hOutputActual_ * wOutputActual_ * RATIO > vlT2_) {
        MultiRowGather(computeAddr, argmaxAddr);
    } else {
        MultiNcGather(computeAddr, argmaxAddr);
    }

    // Scatter phase: 3-way selection (no D dimension)
    if (wConcurrentCount * DOUBLE * sizeof(TYPE_ARGMAX) > V_REG_SIZE) {
        singleLineProcessVF(yAddr, gradAddr, argmaxAddr);
    } else if (wConcurrentCount * hConcurrentCount * DOUBLE * sizeof(TYPE_ARGMAX) > V_REG_SIZE) {
        multipleLineHwProcessVF(yAddr, gradAddr, argmaxAddr);
    } else {
        LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
        __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
        multipleLineProcessVF2(yAddr, gradAddr, argmaxAddr, helpAddr);
    }

    inputQue_.FreeTensor(inputLocal);
    if constexpr (std::negation<std::is_same<TYPE_ORIG_X, float>>::value) {
        Cast(yLocal.ReinterpretCast<TYPE_ORIG_X>(), yLocal, RoundMode::CAST_RINT, calCount);
    }
    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
}

// ==============================  CopyIn  ==============================
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::CopyIn()
{
    LocalTensor<TYPE_ORIG_X> gradLocal = gradQue_.AllocTensor<TYPE_ORIG_X>();
    LocalTensor<TYPE_ORIG_X> xLocal = inputQue_.AllocTensor<TYPE_ORIG_X>();
    int64_t xGmOffset = highInputOffset_ + forwardhInputOffset_ + forwardwInputOffset_;
    int64_t argmaxGmOffset = highAxisArgmaxOffset_ + hAxisArgmaxOffset_ + wAxisArgmaxOffset_;

    // CopyIn grad
    DataCopyPadExtParams<TYPE_ORIG_X> paramsT1 = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = highAxisActual_;
    loopModeParamsT1.loop2Size = 1;
    loopModeParamsT1.loop1SrcStride = argmaxPlaneSize_ * sizeof(TYPE_ORIG_X);
    loopModeParamsT1.loop2SrcStride = 0;
    loopModeParamsT1.loop1DstStride = hArgmaxActual_ * wArgmaxAligned_ * sizeof(TYPE_ORIG_X);
    loopModeParamsT1.loop2DstStride = 0;

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(hArgmaxActual_), static_cast<uint32_t>(wArgmaxActual_ * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>((wArgmax_ - wArgmaxActual_) * sizeof(TYPE_ORIG_X)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};
    DataCopyPad(gradLocal, gradGm_[argmaxGmOffset], copyOutParamT1, paramsT1);

    // CopyIn x1
    LoopModeParams loopModeParamsT2;
    int64_t wInputActualAlignedNoPadTmp;
    if (IS_PAD) {
        int64_t wInputActualAlignedNoPad =
            CeilDivision(wInputActualNoPad_, BLOCK_SIZE / sizeof(TYPE_ORIG_X)) * (BLOCK_SIZE / sizeof(TYPE_ORIG_X));
        wInputActualAlignedNoPadTmp = wInputActualAlignedNoPad;
        loopModeParamsT2.loop1Size = highAxisActual_;
        loopModeParamsT2.loop2Size = 1;
        loopModeParamsT2.loop1SrcStride = hOutput_ * wOutput_ * sizeof(TYPE_ORIG_X);
        loopModeParamsT2.loop2SrcStride = 0;
        loopModeParamsT2.loop1DstStride = hInputActualNoPad_ * wInputActualAlignedNoPad * sizeof(TYPE_ORIG_X);
        loopModeParamsT2.loop2DstStride = 0;
    } else {
        loopModeParamsT2.loop1Size = highAxisActual_;
        loopModeParamsT2.loop2Size = 1;
        loopModeParamsT2.loop1SrcStride = hOutput_ * wOutput_ * sizeof(TYPE_ORIG_X);
        loopModeParamsT2.loop2SrcStride = 0;
        loopModeParamsT2.loop1DstStride = hInputActualPad_ * wInputActualAlignedPad_ * sizeof(TYPE_ORIG_X);
        loopModeParamsT2.loop2DstStride = 0;
    }

    SetLoopModePara(loopModeParamsT2, DataCopyMVType::OUT_TO_UB);
    DataCopyPadExtParams<TYPE_ORIG_X> paramsT2 = {false, 0, 0, 0};
    DataCopyExtParams copyOutParamT2;
    if (IS_PAD) {
        copyOutParamT2.blockCount = static_cast<uint16_t>(hInputActualNoPad_);
        copyOutParamT2.blockLen = static_cast<uint32_t>(wInputActualNoPad_ * sizeof(TYPE_ORIG_X));
        copyOutParamT2.srcStride = static_cast<uint32_t>((wOutput_ - wInputActualNoPad_) * sizeof(TYPE_ORIG_X));
        copyOutParamT2.dstStride = 0;
        copyOutParamT2.rsv = 0;
    } else {
        copyOutParamT2.blockCount = static_cast<uint16_t>(hInputActualPad_);
        copyOutParamT2.blockLen = static_cast<uint32_t>(wInputActualPad_ * sizeof(TYPE_ORIG_X));
        copyOutParamT2.srcStride = static_cast<uint32_t>((wOutput_ - wInputActualPad_) * sizeof(TYPE_ORIG_X));
        copyOutParamT2.dstStride = 0;
        copyOutParamT2.rsv = 0;
    }
    DataCopyPad(xLocal, xGm_[xGmOffset], copyOutParamT2, paramsT2);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
    inputQue_.EnQue(xLocal);
}

// ==============================  CopyOut  ==============================
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::CopyOut()
{
    LocalTensor<TYPE_ORIG_X> yLocal = outputQue_.DeQue<TYPE_ORIG_X>();
    int64_t outputPlaneSize = hOutput_ * wOutput_;
    int64_t ncBase = highAxisIndex_ * highAxisInner_ * outputPlaneSize;
    int64_t hBase = hAxisIndex_ * hOutputInner_ * wOutput_;
    int64_t wBase = wAxisIndex_ * wOutputInner_;
    int64_t outputGmOffset = ncBase + hBase + wBase;

    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = highAxisActual_;
    loopModeParamsT1.loop2Size = 1;
    loopModeParamsT1.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(TYPE_ORIG_X);
    loopModeParamsT1.loop2SrcStride = 0;
    loopModeParamsT1.loop1DstStride = outputPlaneSize * sizeof(TYPE_ORIG_X);
    loopModeParamsT1.loop2DstStride = 0;

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(hOutputActual_), static_cast<uint32_t>(wOutputActual_ * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>(0), static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(TYPE_ORIG_X)),
        static_cast<uint32_t>(0)};

    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT1);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}

// ==============================  Process  ==============================
template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCScatterKernel<TYPE_ORIG_X, TYPE_ARGMAX, T3, IS_CHECK_RANGE>::Process()
{
    if (blockIdx_ >= tilingData_.common.usedCoreNum) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        if (hArgmaxActual_ <= 0 || wArgmaxActual_ <= 0) {
            ProcessNoArgmaxBlock();
            continue;
        }
        CopyIn();
        Compute();
        CopyOut();
    }
}
} // namespace MaxPoolGradNHWCSmallKernelNameSpace
#endif // MAX_POOL_GRAD_NHWC_SMALL_KERNEL_H_