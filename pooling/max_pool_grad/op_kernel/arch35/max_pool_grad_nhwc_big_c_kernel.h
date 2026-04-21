/**
 * Copyright (tilingData) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_grad_nhwc_bigc_kernel.h
 * \brief
 */

#ifndef MAX_POOL_GRAD_NHWC_BIGC_KERNEL_H_
#define MAX_POOL_GRAD_NHWC_BIGC_KERNEL_H_

#include "max_pool_grad_nhwc_small_kernel_scatter.h"
#include "max_pool_grad_nhwc_small_kernel_gather.h"
#include "max_pool_grad_struct.h"

namespace MaxPoolGradNHWCSmallKernelNameSpace {
using namespace AscendC;
using PoolGradNameSpace::MaxPoolGradNHWCSmallKernelTilingData;

constexpr uint32_t BIGC_BUFFER_NUM = 2;

template <typename TYPE_ORIG_X, typename TYPE_ARGMAX, typename T3, const uint32_t IS_CHECK_RANGE>
class MaxPoolGradNHWCBigCKernel {
public:
    __aicore__ inline MaxPoolGradNHWCBigCKernel(TPipe& pipeIn, const MaxPoolGradNHWCSmallKernelTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR orig_x, GM_ADDR grads, GM_ADDR y);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ParseTilingData(const MaxPoolGradNHWCSmallKernelTilingData& tilingData);
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void CopyIn();
    __aicore__ inline void CopyOut();
    __aicore__ inline void Compute();
    __aicore__ inline void ProcessNoArgmaxBlock();

    // Forward gather
    __aicore__ inline void ForwardGatherNHWC(
        __local_mem__ TYPE_ORIG_X* computeAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr);
    __aicore__ inline void DupBufferNegInf(
        __local_mem__ TYPE_ORIG_X* dstAddr, uint32_t repeatElm, uint16_t loop, uint32_t tail);
    __aicore__ inline void CopyToCalcBuffer(
        __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr, uint16_t batch, uint16_t rows,
        uint16_t loopCols, uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride, uint32_t srcRowStride,
        uint32_t dstBatchStride, uint32_t dstRowStride, uint32_t dstRowOffset, uint32_t dstColOffset);
    __aicore__ inline void DupAndCopyToCalcBuffer(
        __local_mem__ TYPE_ORIG_X* dstAddr, __local_mem__ TYPE_ORIG_X* srcAddr);

    // Backward scatter
    __aicore__ inline void ConCProcVF(
        __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr);
    __aicore__ inline void DoSingleCScatter(
        __local_mem__ computeType* yAddr, __local_mem__ TYPE_ORIG_X* gradAddr, __local_mem__ TYPE_ARGMAX* argmaxAddr,
        uint32_t argmaxOffset, uint32_t argmaxMaskCount, int64_t curHIndex, int64_t curWIndex, int32_t wOutputActual,
        int32_t cOutputAligned, int32_t cOffset, int32_t nOffset, int32_t cOutputActual, int32_t cOutput,
        MicroAPI::RegTensor<int32_t>& zeroConstReg, MicroAPI::RegTensor<int32_t>& wMaxReg,
        MicroAPI::RegTensor<int32_t>& hMaxReg, MicroAPI::RegTensor<T3>& wOutputConstReg);

    TPipe& pipe_;
    const MaxPoolGradNHWCSmallKernelTilingData& tilingData_;
    TQue<QuePosition::VECIN, BIGC_BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BIGC_BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    TQue<QuePosition::VECIN, BIGC_BUFFER_NUM> inputQue_;
    TBuf<TPosition::VECCALC> inputCalcBuff_;
    TBuf<TPosition::VECCALC> argmaxBuff_;

    GlobalTensor<TYPE_ORIG_X> gradGm_, yGm_, xGm_;
    uint32_t blockIdx_ = 0;

    int64_t hGrad_ = 1, wGrad_ = 1;
    int64_t hOutput_ = 1, wOutput_ = 1, cOutput_ = 1;
    int64_t kernelH_ = 1, kernelW_ = 1;
    int64_t strideH_ = 1, strideW_ = 1;
    int64_t padH_ = 0, padW_ = 0;
    int64_t dilationH_ = 1, dilationW_ = 1;

    int64_t highAxisInner_ = 1, highAxisTail_ = 1, highAxisOuter_ = 1, nOutputActual_ = 1;
    int64_t cOutputInner_ = 1, cOutputTail_ = 1, cOutputOuter_ = 1, cOutputActual_ = 1;
    int64_t hOutputInner_ = 1, hOutputTail_ = 1, hOutputOuter_ = 1, hOutputActual_ = 1;
    int64_t wOutputInner_ = 1, wOutputTail_ = 1, wOutputOuter_ = 1, wOutputActual_ = 1;
    int64_t wOutputAligned_ = 1;

    int64_t normalCoreProcessNum_ = 1, tailCoreProcessNum_ = 1, curCoreProcessNum_ = 1, usedCoreNum_ = 1;
    int64_t outputBufferSize_ = 1, gradBufferSize_ = 1, argmaxBufferSize_ = 1;

    int64_t highAxisIndex_ = 0, cAxisIndex_ = 0, hAxisIndex_ = 0, wAxisIndex_ = 0;
    int64_t hGradActual_ = 0, wGradActual_ = 0, wGradAligned_ = 0;
    int64_t highAxisArgmaxOffset_ = 0, hAxisArgmaxOffset_ = 0, wAxisArgmaxOffset_ = 0;
    int64_t gradPlaneSize_ = 1;
    int64_t hProBatchSize_ = 1, wProBatchSize_ = 1, curHProBatchSize_ = 1, curWProBatchSize_ = 1;

    int64_t hInputActualPad_ = 0, wInputActualPad_ = 0, wInputActualAlignedPad_ = 0;
    int64_t leftOffsetToInputLeft_ = 0, rightOffsetToInputRight_ = 0;
    int64_t topOffsetToInputTop_ = 0, downOffsetToInputDown_ = 0;
    int64_t highInputOffset_ = 0, forwardhInputOffset_ = 0, forwardwInputOffset_ = 0;
    int64_t hInputActualNoPad_ = 0, wInputActualNoPad_ = 0, wOutputActualAligned_ = 0;
    int64_t hOutputReal_ = 0, wOutputReal_ = 0;
    int64_t hGradActualStart = 0, hGradActualEnd = 0, wGradActualStart = 0, wGradActualEnd = 0;
    bool IS_PAD = false;

    int64_t hInput_ = 1, wInput_ = 1, cInput_ = 1, cOutputAligned_ = 1;
    int64_t cGlobalOffset_ = 0;

    constexpr static int32_t BLOCK_SIZE = 32;
    constexpr static int32_t V_REG_SIZE = 256;
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK =
        BLOCK_SIZE / sizeof(TYPE_ORIG_X) >= BLOCK_SIZE / sizeof(TYPE_ARGMAX) ? BLOCK_SIZE / sizeof(TYPE_ORIG_X) :
                                                                               BLOCK_SIZE / sizeof(TYPE_ARGMAX);
    constexpr static uint16_t vlT2_ = V_REG_SIZE / sizeof(TYPE_ARGMAX);
    constexpr static uint16_t vlT1_ = V_REG_SIZE / sizeof(TYPE_ORIG_X);
};

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::ParseTilingData(
    const MaxPoolGradNHWCSmallKernelTilingData& NHWCtilingData)
{
    const auto& tilingData = NHWCtilingData.common;
    hGrad_ = tilingData.hArgmax;
    wGrad_ = tilingData.wArgmax;
    cOutput_ = tilingData.cOutput;
    hOutput_ = tilingData.hOutput;
    wOutput_ = tilingData.wOutput;
    kernelH_ = tilingData.hKernel;
    kernelW_ = tilingData.wKernel;
    strideH_ = tilingData.hStride;
    strideW_ = tilingData.wStride;
    padH_ = tilingData.padH;
    padW_ = tilingData.padW;
    dilationH_ = 1;
    dilationW_ = 1;
    highAxisInner_ = tilingData.nOutputInner;
    highAxisTail_ = tilingData.nOutputTail;
    highAxisOuter_ = tilingData.nOutputOuter;
    cOutputInner_ = tilingData.cOutputInner;
    cOutputTail_ = tilingData.cOutputTail;
    cOutputOuter_ = tilingData.cOutputOuter;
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
    hInput_ = NHWCtilingData.hInput;
    wInput_ = NHWCtilingData.wInput;
    cInput_ = NHWCtilingData.cInput;
    cOutputAligned_ =
        (cOutput_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    IS_PAD = NHWCtilingData.isPad != 0;
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::Init(GM_ADDR orig_x, GM_ADDR grads, GM_ADDR y)
{
    ParseTilingData(tilingData_);
    blockIdx_ = GetBlockIdx();
    gradPlaneSize_ = hGrad_ * wGrad_;
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;
    xGm_.SetGlobalBuffer((__gm__ T1*)orig_x);
    gradGm_.SetGlobalBuffer((__gm__ T1*)grads);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);
    pipe_.InitBuffer(inputQue_, BIGC_BUFFER_NUM, tilingData_.inputBufferSize);
    if (IS_PAD) {
        pipe_.InitBuffer(inputCalcBuff_, tilingData_.inputBufferSize);
    }
    pipe_.InitBuffer(argmaxBuff_, argmaxBufferSize_);
    pipe_.InitBuffer(outputQue_, BIGC_BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(gradQue_, BIGC_BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(helpBuf_, NHWC_HELP_BUFFER);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;

    highAxisIndex_ = baseBlockIdx / (cOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    nOutputActual_ = highAxisIndex_ == (highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_;
    int64_t tempNTail = baseBlockIdx % (cOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    cAxisIndex_ = tempNTail / (hOutputOuter_ * wOutputOuter_);
    cOutputActual_ = cAxisIndex_ == (cOutputOuter_ - 1) ? cOutputTail_ : cOutputInner_;
    cOutputAligned_ =
        (cOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    cGlobalOffset_ = cAxisIndex_ * cOutputInner_;
    int64_t tempCTail = tempNTail % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempCTail / wOutputOuter_;
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;
    wAxisIndex_ = tempCTail % wOutputOuter_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;

    wOutputAligned_ =
        (wOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;

    hGradActualStart = PStart(hAxisIndex_ * hOutputInner_, padH_, kernelH_, dilationH_, strideH_);
    hGradActualEnd = PEnd(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, padH_, strideH_, hGrad_);
    wGradActualStart = PStart(wAxisIndex_ * wOutputInner_, padW_, kernelW_, dilationW_, strideW_);
    wGradActualEnd = PEnd(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, padW_, strideW_, wGrad_);
    wGradActual_ = wGradActualEnd - wGradActualStart;
    wGradAligned_ =
        (wGradActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    hGradActual_ = hGradActualEnd - hGradActualStart;

    curHProBatchSize_ = hProBatchSize_ > hGradActual_ ? hGradActual_ : hProBatchSize_;
    curWProBatchSize_ = wProBatchSize_ > wGradActual_ ? wGradActual_ : wProBatchSize_;

    int64_t cAxisArgmaxOffset = cAxisIndex_ * cOutputInner_;
    highAxisArgmaxOffset_ = highAxisIndex_ * highAxisInner_ * gradPlaneSize_ * cOutput_;
    hAxisArgmaxOffset_ = hGradActualStart * wGrad_ * cOutput_;
    wAxisArgmaxOffset_ = wGradActualStart * cOutput_ + cAxisArgmaxOffset;

    hOutputReal_ = hGradActual_;
    wOutputReal_ = wGradActual_;
    wOutputActualAligned_ = CeilDivision(wOutputReal_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
    hInputActualPad_ = (hOutputReal_ - 1) * strideH_ + (kernelH_ - 1) * dilationH_ + 1;
    wInputActualPad_ = (wOutputReal_ - 1) * strideW_ + (kernelW_ - 1) * dilationW_ + 1;
    wInputActualAlignedPad_ = CeilDivision(wInputActualPad_, BLOCK_SIZE / sizeof(T1)) * (BLOCK_SIZE / sizeof(T1));

    int64_t inputPlaneSize = hOutput_ * wOutput_ * cOutput_;
    highInputOffset_ = highAxisIndex_ * highAxisInner_ * inputPlaneSize;
    forwardhInputOffset_ = hGradActualStart * strideH_ * wOutput_ * cOutput_;
    forwardwInputOffset_ = wGradActualStart * strideW_ * cOutput_ + cGlobalOffset_;
    if (IS_PAD) {
        int64_t tRel = hGradActualStart * strideH_ - padH_;
        int64_t dRel = hGradActualStart * strideH_ + (hOutputReal_ - 1) * strideH_ + kernelH_ - hOutput_ - padH_;
        int64_t lRel = wGradActualStart * strideW_ - padW_;
        int64_t rRel = wGradActualStart * strideW_ + (wOutputReal_ - 1) * strideW_ + kernelW_ - wOutput_ - padW_;
        leftOffsetToInputLeft_ = lRel >= 0 ? 0 : -lRel;
        rightOffsetToInputRight_ = rRel >= 0 ? rRel : 0;
        topOffsetToInputTop_ = tRel >= 0 ? 0 : -tRel;
        downOffsetToInputDown_ = dRel >= 0 ? dRel : 0;
        hInputActualNoPad_ = hInputActualPad_ - topOffsetToInputTop_ - downOffsetToInputDown_;
        wInputActualNoPad_ = wInputActualPad_ - leftOffsetToInputLeft_ - rightOffsetToInputRight_;
        forwardhInputOffset_ = topOffsetToInputTop_ == 0 ? forwardhInputOffset_ - padH_ * wOutput_ * cOutput_ : 0;
        forwardwInputOffset_ = leftOffsetToInputLeft_ == 0 ? forwardwInputOffset_ - padW_ * cOutput_ : cGlobalOffset_;
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::Compute()
{
    LocalTensor<T1> inputLocal = inputQue_.template DeQue<T1>();
    __local_mem__ T1* inputQueAddr = (__local_mem__ T1*)inputLocal.GetPhyAddr();
    __local_mem__ T1* computeAddr = inputQueAddr;
    LocalTensor<T1> caclBuffLocal;
    if (IS_PAD) {
        caclBuffLocal = inputCalcBuff_.template Get<T1>();
        __local_mem__ T1* inputBuffAddr = (__local_mem__ T1*)caclBuffLocal.GetPhyAddr();
        DupAndCopyToCalcBuffer(inputBuffAddr, inputQueAddr);
        computeAddr = inputBuffAddr;
    }
    LocalTensor<T2> argmaxLocal = argmaxBuff_.template Get<T2>();
    Duplicate(argmaxLocal, T2(0), argmaxBufferSize_ / sizeof(T2));
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();
    ForwardGatherNHWC(computeAddr, argmaxAddr);
    inputQue_.FreeTensor(inputLocal);

    uint32_t calCount = outputBufferSize_ / sizeof(computeType);
    LocalTensor<computeType> yLocal = outputQue_.template AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);
    LocalTensor<T1> gradLocal = gradQue_.template DeQue<T1>();
    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
    ConCProcVF(yAddr, gradAddr, argmaxAddr);
    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.template ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
    }
    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::CopyIn()
{
    LocalTensor<T1> gradLocal = gradQue_.template AllocTensor<T1>();
    LocalTensor<T1> xLocal = inputQue_.template AllocTensor<T1>();
    int64_t xGmOffset = highInputOffset_ + forwardhInputOffset_ + forwardwInputOffset_;
    int64_t gradGmOffset = highAxisArgmaxOffset_ + hAxisArgmaxOffset_ + wAxisArgmaxOffset_;
    int64_t cOutputAligned = cOutputAligned_;
    int64_t cOutputActual = cOutputActual_;

    // === Copy grad: only current C chunk per spatial position ===
    // LoopMode: loop1=N batches, loop2=H rows; DataCopyPad: W positions * C chunk
    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = nOutputActual_;
    loopModeParamsT1.loop2Size = hGradActual_;
    loopModeParamsT1.loop1SrcStride = gradPlaneSize_ * cOutput_ * sizeof(T1);
    loopModeParamsT1.loop2SrcStride = wGrad_ * cOutput_ * sizeof(T1);
    loopModeParamsT1.loop1DstStride = hGradActual_ * wGradActual_ * cOutputAligned * sizeof(T1);
    loopModeParamsT1.loop2DstStride = wGradActual_ * cOutputAligned * sizeof(T1);
    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyGradParam = {
        static_cast<uint16_t>(wGradActual_),
        static_cast<uint32_t>(cOutputActual * sizeof(T1)),
        static_cast<uint32_t>((cOutput_ - cOutputActual) * sizeof(T1)),
        0, 0};
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyGradParam, paramsT1);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    // === Copy input (orig_x): only current C chunk per spatial position ===
    // LoopMode: loop1=N batches, loop2=H rows; DataCopyPad: W positions * C chunk
    LoopModeParams loopModeParamsT2;
    if (IS_PAD) {
        int64_t wNPCA = CeilDivision(wInputActualNoPad_ * cOutputAligned, BLOCK_SIZE / sizeof(T1)) * (BLOCK_SIZE / sizeof(T1));
        loopModeParamsT2.loop1Size = nOutputActual_;
        loopModeParamsT2.loop2Size = hInputActualNoPad_;
        loopModeParamsT2.loop1SrcStride = hOutput_ * wOutput_ * cOutput_ * sizeof(T1);
        loopModeParamsT2.loop2SrcStride = wOutput_ * cOutput_ * sizeof(T1);
        loopModeParamsT2.loop1DstStride = hInputActualNoPad_ * wNPCA * sizeof(T1);
        loopModeParamsT2.loop2DstStride = wNPCA * sizeof(T1);
    } else {
        loopModeParamsT2.loop1Size = nOutputActual_;
        loopModeParamsT2.loop2Size = hInputActualPad_;
        loopModeParamsT2.loop1SrcStride = hOutput_ * wOutput_ * cOutput_ * sizeof(T1);
        loopModeParamsT2.loop2SrcStride = wOutput_ * cOutput_ * sizeof(T1);
        loopModeParamsT2.loop1DstStride = hInputActualPad_ * wInputActualAlignedPad_ * cOutputAligned * sizeof(T1);
        loopModeParamsT2.loop2DstStride = wInputActualAlignedPad_ * cOutputAligned * sizeof(T1);
    }
    SetLoopModePara(loopModeParamsT2, DataCopyMVType::OUT_TO_UB);
    DataCopyPadExtParams<T1> paramsT2 = {false, 0, 0, 0};
    DataCopyExtParams copyInParam;
    if (IS_PAD) {
        copyInParam = {
            static_cast<uint16_t>(wInputActualNoPad_),
            static_cast<uint32_t>(cOutputActual * sizeof(T1)),
            static_cast<uint32_t>((cOutput_ - cOutputActual) * sizeof(T1)),
            0, 0};
    } else {
        copyInParam = {
            static_cast<uint16_t>(wInputActualPad_),
            static_cast<uint32_t>(cOutputActual * sizeof(T1)),
            static_cast<uint32_t>((cOutput_ - cOutputActual) * sizeof(T1)),
            0, 0};
    }
    DataCopyPad(xLocal, xGm_[xGmOffset], copyInParam, paramsT2);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
    inputQue_.EnQue(xLocal);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::CopyOut()
{
    LocalTensor<T1> yLocal = outputQue_.template DeQue<T1>();
    int64_t cOutputAligned = cOutputAligned_;
    int64_t cOutputActual = cOutputActual_;
    int64_t outPlane = hOutput_ * wOutput_ * cOutput_;
    int64_t ncBase = highAxisIndex_ * highAxisInner_ * outPlane;
    int64_t hBase = hAxisIndex_ * hOutputInner_ * wOutput_ * cOutput_;
    int64_t wBase = wAxisIndex_ * wOutputInner_ * cOutput_ + cGlobalOffset_;
    int64_t outputGmOffset = ncBase + hBase + wBase;

    // LoopMode: loop1=N batches, loop2=H rows; DataCopyPad: W positions * C chunk
    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = nOutputActual_;
    loopModeParams.loop2Size = hOutputActual_;
    loopModeParams.loop1SrcStride = hOutputActual_ * wOutputActual_ * cOutputAligned * sizeof(T1);
    loopModeParams.loop2SrcStride = wOutputActual_ * cOutputAligned * sizeof(T1);
    loopModeParams.loop1DstStride = outPlane * sizeof(T1);
    loopModeParams.loop2DstStride = wOutput_ * cOutput_ * sizeof(T1);
    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParam = {
        static_cast<uint16_t>(wOutputActual_),
        static_cast<uint32_t>(cOutputActual * sizeof(T1)),
        0,
        static_cast<uint32_t>((cOutput_ - cOutputActual) * sizeof(T1)), 0};
    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParam);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(outputBufferSize_) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.template AllocTensor<T1>();
    Duplicate(yLocal, T1(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        if (hGradActual_ <= 0 || wGradActual_ <= 0) {
            ProcessNoArgmaxBlock();
            continue;
        }
        CopyIn();
        Compute();
        CopyOut();
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::ConCProcVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr)
{
    int64_t wOutput = wOutput_;
    int64_t cOutput = cOutput_;
    uint16_t nOutputActual = static_cast<uint16_t>(nOutputActual_);
    int64_t hOutputActual = hOutputActual_;
    int64_t wOutputActual = wOutputActual_;
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    uint16_t hGradActual = static_cast<uint16_t>(hGradActual_);
    uint16_t wGradActual = static_cast<uint16_t>(wGradActual_);
    uint16_t cOutputAligned = static_cast<uint16_t>(cOutputAligned_);
    uint16_t cOutputActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t computeSize = V_REG_SIZE / sizeof(T2);
    uint16_t cRepeatimes = cOutputActual / computeSize;
    uint16_t cRemain = cOutputActual - cRepeatimes * computeSize;
    uint16_t cRemainLoopTimes = cRemain == 0 ? 0 : 1;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> zeroR, wMaxR, hMaxR;
        if constexpr (IS_CHECK_RANGE == 1) {
            MicroAPI::Duplicate(zeroR, 0);
            MicroAPI::Duplicate(wMaxR, int32_t(wOutputActual));
            MicroAPI::Duplicate(hMaxR, int32_t(hOutputActual));
        }
        MicroAPI::RegTensor<T3> wOutR;
        MicroAPI::Duplicate(wOutR, T3(wOutput));
        for (uint16_t cIndex = 0; cIndex < cRepeatimes; ++cIndex) {
            uint32_t cOff = cIndex * computeSize;
            for (uint16_t nIndex = 0; nIndex < nOutputActual; ++nIndex) {
                uint32_t nOff = nIndex * hOutputActual * wOutputActual * cOutputAligned;
                for (uint16_t hIndex = 0; hIndex < hGradActual; ++hIndex)
                    for (uint16_t wIndex = 0; wIndex < wGradActual; ++wIndex)
                        DoSingleCScatter(
                            yAddr, gradAddr, argmaxAddr, ((nIndex * hGradActual + hIndex) * wGradActual + wIndex) * cOutputAligned + cOff, computeSize, curHIndex,
                            curWIndex, wOutputActual, cOutputAligned, cOff, nOff, cOutputActual, cOutput, zeroR, wMaxR, hMaxR, wOutR);
            }
        }
    }
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> zeroR, wMaxR, hMaxR;
        if constexpr (IS_CHECK_RANGE == 1) {
            MicroAPI::Duplicate(zeroR, 0);
            MicroAPI::Duplicate(wMaxR, int32_t(wOutputActual));
            MicroAPI::Duplicate(hMaxR, int32_t(hOutputActual));
        }
        MicroAPI::RegTensor<T3> wOutR;
        MicroAPI::Duplicate(wOutR, T3(wOutput));
        for (uint16_t cIndex = 0; cIndex < cRemainLoopTimes; ++cIndex) {
            uint32_t cOff = cRepeatimes * computeSize;
            for (uint16_t nIndex = 0; nIndex < nOutputActual; ++nIndex) {
                uint32_t nOff = nIndex * hOutputActual * wOutputActual * cOutputAligned;
                for (uint16_t hIndex = 0; hIndex < hGradActual; ++hIndex)
                    for (uint16_t wIndex = 0; wIndex < wGradActual; ++wIndex)
                        DoSingleCScatter(
                            yAddr, gradAddr, argmaxAddr, ((nIndex * hGradActual + hIndex) * wGradActual + wIndex) * cOutputAligned + cOff, cRemain, curHIndex, curWIndex,
                            wOutputActual, cOutputAligned, cOff, nOff, cOutputActual, cOutput, zeroR, wMaxR, hMaxR, wOutR);
            }
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::DoSingleCScatter(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr, uint32_t argmaxOffset,
    uint32_t argmaxMaskCount, int64_t curHIndex, int64_t curWIndex, int32_t wOutputActual, int32_t cOutputAligned,
    int32_t cOffset, int32_t nOffset, int32_t cOutputActual, int32_t cOutput,
    MicroAPI::RegTensor<int32_t>& zeroConstReg, MicroAPI::RegTensor<int32_t>& wMaxReg,
    MicroAPI::RegTensor<int32_t>& hMaxReg, MicroAPI::RegTensor<T3>& wOutputConstReg)
{
    MicroAPI::RegTensor<computeType> gradReg;
    MicroAPI::RegTensor<T3> argmaxReg;
    MicroAPI::MaskReg allMask = MicroAPI::CreateMask<T3, MicroAPI::MaskPattern::ALL>();
    MicroAPI::MaskReg allMaskU32 = MicroAPI::CreateMask<uint32_t, MicroAPI::MaskPattern::ALL>();

    // Load grad
    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        MicroAPI::RegTensor<T1> gradRegT1;
        MicroAPI::DataCopy(gradRegT1, gradAddr + argmaxOffset);
        MicroAPI::UnPack((MicroAPI::RegTensor<uint32_t>&)gradRegT1, (MicroAPI::RegTensor<uint16_t>&)gradRegT1);
        MicroAPI::Cast<computeType, T1, castTraitT1ComputeType>(gradReg, gradRegT1, allMaskU32);
    } else {
        MicroAPI::DataCopy(gradReg, gradAddr + argmaxOffset);
    }
    // Load argmax
    if constexpr (std::is_same<T3, int32_t>::value && std::is_same<T2, int64_t>::value) {
        MicroAPI::RegTensor<T2, MicroAPI::RegTraitNumTwo> argmaxRegTwo;
        MicroAPI::DataCopy(argmaxRegTwo, argmaxAddr + argmaxOffset);
        argmaxReg = (MicroAPI::RegTensor<T3>&)argmaxRegTwo.reg[0];
    } else {
        MicroAPI::DataCopy(argmaxReg, argmaxAddr + argmaxOffset);
    }

    // TransHWC2HW: strip C
    MicroAPI::RegTensor<T3> cConstReg;
    MicroAPI::Duplicate(cConstReg, T3(cOutput));
    MicroAPI::Div(argmaxReg, argmaxReg, cConstReg, allMask);

    // IndexConvNhwc: decompose and compute UB offset
    MicroAPI::RegTensor<T3> hTmp, wTmp;
    MicroAPI::RegTensor<int32_t> hIdx, wIdx;
    MicroAPI::Div(hTmp, argmaxReg, wOutputConstReg, allMask);
    MicroAPI::Mul(wTmp, hTmp, wOutputConstReg, allMask);
    MicroAPI::Sub(wTmp, argmaxReg, wTmp, allMask);
    if constexpr (std::is_same<T3, int64_t>::value) {
        MicroAPI::RegTensor<T3> tmpR;
        MicroAPI::Adds(tmpR, hTmp, T3(-curHIndex), allMask);
        MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(hIdx, tmpR, allMask);
        MicroAPI::Pack((MicroAPI::RegTensor<uint32_t>&)hIdx, (MicroAPI::RegTensor<int64_t>&)hIdx);
        MicroAPI::Adds(tmpR, wTmp, T3(-curWIndex), allMask);
        MicroAPI::Cast<int32_t, int64_t, castTraitI64I32>(wIdx, tmpR, allMask);
        MicroAPI::Pack((MicroAPI::RegTensor<uint32_t>&)wIdx, (MicroAPI::RegTensor<int64_t>&)wIdx);
    } else {
        MicroAPI::Adds(hIdx, hTmp, T3(-curHIndex), allMask);
        MicroAPI::Adds(wIdx, wTmp, T3(-curWIndex), allMask);
    }

    MicroAPI::Muls((MicroAPI::RegTensor<int32_t>&)argmaxReg, hIdx, wOutputActual, allMaskU32);
    MicroAPI::Add((MicroAPI::RegTensor<int32_t>&)argmaxReg, (MicroAPI::RegTensor<int32_t>&)argmaxReg, wIdx, allMaskU32);
    MicroAPI::Muls(
        (MicroAPI::RegTensor<int32_t>&)argmaxReg, (MicroAPI::RegTensor<int32_t>&)argmaxReg, cOutputAligned, allMaskU32);
    MicroAPI::RegTensor<int32_t> cIncReg;
    MicroAPI::Arange(cIncReg, cOffset);
    MicroAPI::Add(
        (MicroAPI::RegTensor<int32_t>&)argmaxReg, (MicroAPI::RegTensor<int32_t>&)argmaxReg, cIncReg, allMaskU32);
    MicroAPI::Adds(
        (MicroAPI::RegTensor<int32_t>&)argmaxReg, (MicroAPI::RegTensor<int32_t>&)argmaxReg, nOffset, allMaskU32);

    uint32_t argmaxMask = argmaxMaskCount;
    MicroAPI::MaskReg pregArgmax = MicroAPI::UpdateMask<int32_t>(argmaxMask);
    if constexpr (IS_CHECK_RANGE == 1) {
        FilterMask2D(pregArgmax, hIdx, wIdx, zeroConstReg, hMaxReg, wMaxReg);
    }
    GradientAcc<T3>(yAddr, gradReg, argmaxReg, pregArgmax);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::ForwardGatherNHWC(
    __local_mem__ T1* computeAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t kH = kernelH_, kW = kernelW_, sH = strideH_, sW = strideW_;
    int32_t wInput = wInput_, cInput = cInput_;
    uint16_t cOutputAligned = cOutputAligned_;
    uint16_t hGradActual = hGradActual_, wGradActual = wGradActual_, nOutputActual = nOutputActual_;
    int64_t cGlobalOffset = cGlobalOffset_;

    constexpr uint16_t epvT1 = V_REG_SIZE / sizeof(T1);
    constexpr uint16_t epvT2 = V_REG_SIZE / sizeof(T2);
    constexpr uint16_t chunk = epvT1 < epvT2 ? epvT1 : epvT2;
    uint16_t cActual = static_cast<uint16_t>(cOutputActual_);
    uint16_t cRepeatimes = cActual / chunk, cRemain = cActual - cRepeatimes * chunk;

    uint32_t inRowStr = wInputActualAlignedPad_ * cOutputAligned;
    uint32_t argRowStr = wGradActual * cOutputAligned;
    int64_t hGBase = hGradActualStart * strideH_ - padH_;
    int64_t wGBase = wGradActualStart * strideW_ - padW_;

    for (uint16_t cIndex = 0; cIndex <= cRepeatimes; ++cIndex) {
        uint16_t curChunk = (cIndex < cRepeatimes) ? chunk : cRemain;
        if (curChunk == 0) {
            break;
        }
        uint32_t cOff = cIndex * chunk;
        for (uint16_t nIndex = 0; nIndex < nOutputActual; ++nIndex) {
            uint32_t nInBase = nIndex * hInputActualPad_ * inRowStr;
            uint32_t nArgBase = nIndex * hGradActual * argRowStr;
            for (uint16_t hIndex = 0; hIndex < hGradActual; ++hIndex) {
                for (uint16_t wIndex = 0; wIndex < wGradActual; ++wIndex) {
                    __VEC_SCOPE__
                    {
                        MicroAPI::RegTensor<T1> maxR, valR;
                        MicroAPI::RegTensor<T2> bestArg, newArg;
                        MicroAPI::MaskReg gtM;
                        uint32_t maskCount = curChunk;
                        MicroAPI::MaskReg dM = MicroAPI::UpdateMask<T1>(maskCount);
                        SetNegInfReg<T1>(maxR);
                        // Initialize bestArg to the first kernel position (kh=0, kw=0) of the current
                        // grad element, so that even when all comparisons fail (e.g. NaN inputs where
                        // NaN > -inf is false), the argmax points to a valid position inside the
                        // current output tile instead of global position 0.
                        {
                            int64_t hG0 = hGBase + hIndex * sH;
                            int64_t wG0 = wGBase + wIndex * sW;
                            T2 initBase = static_cast<T2>((hG0 * wInput + wG0) * cInput + cGlobalOffset + cOff);
                            MicroAPI::Arange(bestArg, initBase);
                        }
                        for (uint16_t kh = 0; kh < kH; ++kh) {
                            for (uint16_t kw = 0; kw < kW; ++kw) {
                                uint32_t hUb = hIndex * sH + kh * dilationH_;
                                uint32_t wUb = wIndex * sW + kw * dilationW_;
                                MicroAPI::DataCopy(valR, computeAddr + nInBase + hUb * inRowStr + wUb * cOutputAligned + cOff);
                                MicroAPI::Compare<T1, CMPMODE::GT>(gtM, valR, maxR, dM);
                                int64_t hG = hGBase + hIndex * sH + kh * dilationH_;
                                int64_t wG = wGBase + wIndex * sW + kw * dilationW_;
                                T2 aBase = static_cast<T2>((hG * wInput + wG) * cInput + cGlobalOffset + cOff);
                                MicroAPI::Arange(newArg, aBase);
                                if constexpr (sizeof(T2) == sizeof(T1)) {
                                    MicroAPI::Select(bestArg, newArg, bestArg, gtM);
                                } else if constexpr (sizeof(T2) > sizeof(T1)) {
                                    MicroAPI::MaskReg eM;
                                    MicroAPI::MaskUnPack(eM, gtM);
                                    MicroAPI::Select(bestArg, newArg, bestArg, eM);
                                } else {
                                    MicroAPI::Select(bestArg, newArg, bestArg, gtM);
                                }
                                MicroAPI::Max(maxR, maxR, valR, dM);
                            }
                        }
                        if (IS_PAD) {
                            uint32_t amc = curChunk;
                            MicroAPI::MaskReg aM = MicroAPI::UpdateMask<T2>(amc);
                            MicroAPI::RegTensor<T2> zR;
                            MicroAPI::Duplicate(zR, T2(0));
                            MicroAPI::MaskReg nM;
                            MicroAPI::Compare<T2, CMPMODE::LT>(nM, bestArg, zR, aM);
                            MicroAPI::Select(bestArg, zR, bestArg, nM);
                        }
                        __local_mem__ T2* storeAddr = argmaxAddr + nArgBase + hIndex * argRowStr + wIndex * cOutputAligned + cOff;
                        MicroAPI::UnalignReg u0;
                        MicroAPI::DataCopyUnAlign(storeAddr, bestArg, u0, curChunk);
                        MicroAPI::DataCopyUnAlignPost(storeAddr, u0, 0);
                    }
                }
            }
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::DupBufferNegInf(
    __local_mem__ T1* dstAddr, uint32_t repeatElm, uint16_t loop, uint32_t tail)
{
    MicroAPI::RegTensor<T1> v0;
    SetNegInfReg<T1>(v0);
    MicroAPI::MaskReg preg = MicroAPI::CreateMask<T1, MicroAPI::MaskPattern::ALL>();
    for (uint16_t i = 0; i < loop; i++)
        MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dstAddr, v0, repeatElm, preg);
    uint32_t maskCount = tail;
    preg = MicroAPI::UpdateMask<T1>(maskCount);
    MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dstAddr, v0, repeatElm, preg);
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::CopyToCalcBuffer(
    __local_mem__ T1* dstAddr, __local_mem__ T1* srcAddr, uint16_t batch, uint16_t rows, uint16_t loopCols,
    uint16_t tailCols, uint32_t repeatElm, uint32_t srcBatchStride, uint32_t srcRowStride, uint32_t dstBatchStride,
    uint32_t dstRowStride, uint32_t dstRowOffset, uint32_t dstColOffset)
{
    MicroAPI::RegTensor<T1> v0;
    MicroAPI::UnalignReg u0;
    for (uint16_t i = 0; i < batch; i++) {
        for (uint16_t j = 0; j < rows; j++) {
            __local_mem__ T1* src = srcAddr + i * srcBatchStride + j * srcRowStride;
            __local_mem__ T1* dst = dstAddr + i * dstBatchStride + (j + dstRowOffset) * dstRowStride + dstColOffset;
            for (uint16_t k = 0; k < loopCols; k++) {
                MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(v0, src, repeatElm);
                MicroAPI::DataCopyUnAlign(dst, v0, u0, repeatElm);
            }
            MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(v0, src, repeatElm);
            MicroAPI::DataCopyUnAlign(dst, v0, u0, tailCols);
            MicroAPI::DataCopyUnAlignPost(dst, u0, 0);
        }
    }
}

template <typename T1, typename T2, typename T3, const uint32_t IS_CHECK_RANGE>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, IS_CHECK_RANGE>::DupAndCopyToCalcBuffer(
    __local_mem__ T1* dstAddr, __local_mem__ T1* srcAddr)
{
    uint16_t cOutputAligned = cOutputAligned_;
    uint32_t wNPC = wInputActualNoPad_ * cOutputAligned;
    uint16_t loopCols = wNPC / vlT1_;
    uint16_t tailCols = wNPC - loopCols * vlT1_;
    uint32_t wNPCA = CeilDivision(wNPC, BLOCK_SIZE / sizeof(T1)) * BLOCK_SIZE / sizeof(T1);
    uint32_t rowStr = wInputActualAlignedPad_ * cOutputAligned;
    uint32_t totalPad = nOutputActual_ * hInputActualPad_ * rowStr;
    uint16_t loopDup = totalPad / vlT1_;
    uint32_t tailDup = totalPad - loopDup * vlT1_;
    __VEC_SCOPE__
    {
        DupBufferNegInf(dstAddr, vlT1_, loopDup, tailDup);
        CopyToCalcBuffer(
            dstAddr, srcAddr, nOutputActual_, hInputActualNoPad_, loopCols, tailCols, vlT1_,
            hInputActualNoPad_ * wNPCA, wNPCA, hInputActualPad_ * rowStr, rowStr, topOffsetToInputTop_,
            leftOffsetToInputLeft_ * cOutputAligned);
    }
}

} // namespace MaxPoolGradNHWCSmallKernelNameSpace
#endif // MAX_POOL_GRAD_NHWC_BIGC_KERNEL_H_