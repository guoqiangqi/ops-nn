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
using MaxPoolGradNHWCNameSpace::MaxPoolGradNHWCSmallKernelTilingData;

constexpr uint32_t BIGC_BUFFER_NUM = 2;

// ============================================================================
// Class Definition
// ============================================================================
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

    // Members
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

    int64_t hArgmax_ = 1, wArgmax_ = 1;
    int64_t hOutput_ = 1, wOutput_ = 1, cOutput_ = 1;
    int64_t kernelH_ = 1, kernelW_ = 1;
    int64_t strideH_ = 1, strideW_ = 1;
    int64_t padH_ = 0, padW_ = 0;
    int64_t dilationH_ = 1, dilationW_ = 1;

    // Tiling axes: N -> C -> H -> W
    int64_t highAxisInner_ = 1, highAxisTail_ = 1, highAxisOuter_ = 1, highAxisActual_ = 1;
    int64_t cOutputInner_ = 1, cOutputTail_ = 1, cOutputOuter_ = 1, cOutputActual_ = 1;
    int64_t hOutputInner_ = 1, hOutputTail_ = 1, hOutputOuter_ = 1, hOutputActual_ = 1;
    int64_t wOutputInner_ = 1, wOutputTail_ = 1, wOutputOuter_ = 1, wOutputActual_ = 1;
    int64_t wOutputAligned_ = 1;

    int64_t normalCoreProcessNum_ = 1, tailCoreProcessNum_ = 1, curCoreProcessNum_ = 1, usedCoreNum_ = 1;
    int64_t outputBufferSize_ = 1, gradBufferSize_ = 1, argmaxBufferSize_ = 1;

    int64_t highAxisIndex_ = 0, cAxisIndex_ = 0, hAxisIndex_ = 0, wAxisIndex_ = 0;
    int64_t hArgmaxActual_ = 0, wArgmaxActual_ = 0, wArgmaxAligned_ = 0;
    int64_t highAxisArgmaxOffset_ = 0, hAxisArgmaxOffset_ = 0, wAxisArgmaxOffset_ = 0;
    int64_t argmaxPlaneSize_ = 1;
    int64_t hProBatchSize_ = 1, wProBatchSize_ = 1, curHProBatchSize_ = 1, curWProBatchSize_ = 1;

    int64_t hInputActualPad_ = 0, wInputActualPad_ = 0, wInputActualAlignedPad_ = 0;
    int64_t leftOffsetToInputLeft_ = 0, rightOffsetToInputRight_ = 0;
    int64_t topOffsetToInputTop_ = 0, downOffsetToInputDown_ = 0;
    int64_t highInputOffset_ = 0, forwardhInputOffset_ = 0, forwardwInputOffset_ = 0;
    int64_t hInputActualNoPad_ = 0, wInputActualNoPad_ = 0, wOutputActualAligned_ = 0;
    int64_t hOutputReal_ = 0, wOutputReal_ = 0;
    int64_t hArgmaxActualStart = 0, hArgmaxActualEnd = 0, wArgmaxActualStart = 0, wArgmaxActualEnd = 0;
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

// APPEND_METHODS_HERE

// ==============================  ParseTilingData  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::ParseTilingData(
    const MaxPoolGradNHWCSmallKernelTilingData& td)
{
    const auto& c = td.common;
    hArgmax_ = c.hArgmax;
    wArgmax_ = c.wArgmax;
    cOutput_ = c.cOutput;
    hOutput_ = c.hOutput;
    wOutput_ = c.wOutput;
    kernelH_ = c.hKernel;
    kernelW_ = c.wKernel;
    strideH_ = c.hStride;
    strideW_ = c.wStride;
    padH_ = c.padH;
    padW_ = c.padW;
    dilationH_ = 1;
    dilationW_ = 1;
    highAxisInner_ = c.nOutputInner;
    highAxisTail_ = c.nOutputTail;
    highAxisOuter_ = c.nOutputOuter;
    cOutputInner_ = c.cOutputInner;
    cOutputTail_ = c.cOutputTail;
    cOutputOuter_ = c.cOutputOuter;
    hOutputInner_ = c.hOutputInner;
    hOutputTail_ = c.hOutputTail;
    hOutputOuter_ = c.hOutputOuter;
    wOutputInner_ = c.wOutputInner;
    wOutputTail_ = c.wOutputTail;
    wOutputOuter_ = c.wOutputOuter;
    normalCoreProcessNum_ = c.normalCoreProcessNum;
    tailCoreProcessNum_ = c.tailCoreProcessNum;
    usedCoreNum_ = c.usedCoreNum;
    outputBufferSize_ = c.outputBufferSize;
    gradBufferSize_ = c.gradBufferSize;
    argmaxBufferSize_ = c.argmaxBufferSize;
    hProBatchSize_ = c.hProBatchSize;
    wProBatchSize_ = c.wProBatchSize;
    hInput_ = td.hInput;
    wInput_ = td.wInput;
    cInput_ = td.cInput;
    cOutputAligned_ =
        (cOutput_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    IS_PAD = td.isPad != 0;
}

// ==============================  Init  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::Init(GM_ADDR orig_x, GM_ADDR grads, GM_ADDR y)
{
    ParseTilingData(tilingData_);
    blockIdx_ = GetBlockIdx();
    argmaxPlaneSize_ = hArgmax_ * wArgmax_;
    if (blockIdx_ >= usedCoreNum_)
        return;
    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;
    xGm_.SetGlobalBuffer((__gm__ T1*)orig_x);
    gradGm_.SetGlobalBuffer((__gm__ T1*)grads);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);
    pipe_.InitBuffer(inputQue_, BIGC_BUFFER_NUM, tilingData_.inputBufferSize);
    if (IS_PAD)
        pipe_.InitBuffer(inputCalcBuff_, tilingData_.inputBufferSize);
    pipe_.InitBuffer(argmaxBuff_, argmaxBufferSize_);
    pipe_.InitBuffer(outputQue_, BIGC_BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(gradQue_, BIGC_BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(helpBuf_, HELP_BUFFER);
}

// APPEND_SCALAR_COMPUTE

// ==============================  ScalarCompute  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;
    // N -> C -> H -> W
    highAxisIndex_ = baseBlockIdx / (cOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = highAxisIndex_ == (highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_;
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

    int64_t cAxisArgmaxOffset = cAxisIndex_ * cOutputInner_;
    highAxisArgmaxOffset_ = highAxisIndex_ * highAxisInner_ * argmaxPlaneSize_ * cOutput_;
    hAxisArgmaxOffset_ = hArgmaxActualStart * wArgmax_ * cOutput_;
    wAxisArgmaxOffset_ = wArgmaxActualStart * cOutput_ + cAxisArgmaxOffset;

    hOutputReal_ = hArgmaxActual_;
    wOutputReal_ = wArgmaxActual_;
    wOutputActualAligned_ = CeilDivision(wOutputReal_, MAX_DATA_NUM_IN_ONE_BLOCK) * MAX_DATA_NUM_IN_ONE_BLOCK;
    hInputActualPad_ = (hOutputReal_ - 1) * strideH_ + (kernelH_ - 1) * dilationH_ + 1;
    wInputActualPad_ = (wOutputReal_ - 1) * strideW_ + (kernelW_ - 1) * dilationW_ + 1;
    wInputActualAlignedPad_ = CeilDivision(wInputActualPad_, BLOCK_SIZE / sizeof(T1)) * (BLOCK_SIZE / sizeof(T1));

    int64_t inputPlaneSize = hOutput_ * wOutput_ * cOutput_;
    highInputOffset_ = highAxisIndex_ * highAxisInner_ * inputPlaneSize;
    forwardhInputOffset_ = hArgmaxActualStart * strideH_ * wOutput_ * cOutput_;
    forwardwInputOffset_ = wArgmaxActualStart * strideW_ * cOutput_ + cGlobalOffset_;
    if (IS_PAD) {
        int64_t tRel = hArgmaxActualStart * strideH_ - padH_;
        int64_t dRel = hArgmaxActualStart * strideH_ + (hOutputReal_ - 1) * strideH_ + kernelH_ - hOutput_ - padH_;
        int64_t lRel = wArgmaxActualStart * strideW_ - padW_;
        int64_t rRel = wArgmaxActualStart * strideW_ + (wOutputReal_ - 1) * strideW_ + kernelW_ - wOutput_ - padW_;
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

// APPEND_COMPUTE_COPYIN_COPYOUT

// ==============================  Compute  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::Compute()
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

// APPEND_COPYIN

// ==============================  CopyIn  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::CopyIn()
{
    LocalTensor<T1> gradLocal = gradQue_.template AllocTensor<T1>();
    LocalTensor<T1> xLocal = inputQue_.template AllocTensor<T1>();
    int64_t xGmOffset = highInputOffset_ + forwardhInputOffset_ + forwardwInputOffset_;
    int64_t argmaxGmOffset = highAxisArgmaxOffset_ + hAxisArgmaxOffset_ + wAxisArgmaxOffset_;
    int64_t cAl = cOutputAligned_;
    int64_t cAct = cOutputActual_;

    // === Copy grad: only current C chunk per spatial position ===
    // LoopMode: loop1=N batches, loop2=H rows; DataCopyPad: W positions * C chunk
    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    LoopModeParams lm1;
    lm1.loop1Size = highAxisActual_;
    lm1.loop2Size = hArgmaxActual_;
    lm1.loop1SrcStride = argmaxPlaneSize_ * cOutput_ * sizeof(T1);
    lm1.loop2SrcStride = wArgmax_ * cOutput_ * sizeof(T1);
    lm1.loop1DstStride = hArgmaxActual_ * wArgmaxActual_ * cAl * sizeof(T1);
    lm1.loop2DstStride = wArgmaxActual_ * cAl * sizeof(T1);
    SetLoopModePara(lm1, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams cp1 = {
        static_cast<uint16_t>(wArgmaxActual_),
        static_cast<uint32_t>(cAct * sizeof(T1)),
        static_cast<uint32_t>((cOutput_ - cAct) * sizeof(T1)),
        static_cast<uint32_t>((cAl - cAct) * sizeof(T1)), 0};
    DataCopyPad(gradLocal, gradGm_[argmaxGmOffset], cp1, paramsT1);

    // === Copy input (orig_x): only current C chunk per spatial position ===
    // LoopMode: loop1=N batches, loop2=H rows; DataCopyPad: W positions * C chunk
    LoopModeParams lm2;
    if (IS_PAD) {
        int64_t wNPCA = CeilDivision(wInputActualNoPad_ * cAl, BLOCK_SIZE / sizeof(T1)) * (BLOCK_SIZE / sizeof(T1));
        lm2.loop1Size = highAxisActual_;
        lm2.loop2Size = hInputActualNoPad_;
        lm2.loop1SrcStride = hOutput_ * wOutput_ * cOutput_ * sizeof(T1);
        lm2.loop2SrcStride = wOutput_ * cOutput_ * sizeof(T1);
        lm2.loop1DstStride = hInputActualNoPad_ * wNPCA * sizeof(T1);
        lm2.loop2DstStride = wNPCA * sizeof(T1);
    } else {
        lm2.loop1Size = highAxisActual_;
        lm2.loop2Size = hInputActualPad_;
        lm2.loop1SrcStride = hOutput_ * wOutput_ * cOutput_ * sizeof(T1);
        lm2.loop2SrcStride = wOutput_ * cOutput_ * sizeof(T1);
        lm2.loop1DstStride = hInputActualPad_ * wInputActualAlignedPad_ * cAl * sizeof(T1);
        lm2.loop2DstStride = wInputActualAlignedPad_ * cAl * sizeof(T1);
    }
    SetLoopModePara(lm2, DataCopyMVType::OUT_TO_UB);
    DataCopyPadExtParams<T1> paramsT2 = {false, 0, 0, 0};
    DataCopyExtParams cp2;
    if (IS_PAD) {
        cp2 = {
            static_cast<uint16_t>(wInputActualNoPad_),
            static_cast<uint32_t>(cAct * sizeof(T1)),
            static_cast<uint32_t>((cOutput_ - cAct) * sizeof(T1)),
            static_cast<uint32_t>((cAl - cAct) * sizeof(T1)), 0};
    } else {
        cp2 = {
            static_cast<uint16_t>(wInputActualPad_),
            static_cast<uint32_t>(cAct * sizeof(T1)),
            static_cast<uint32_t>((cOutput_ - cAct) * sizeof(T1)),
            static_cast<uint32_t>((cAl - cAct) * sizeof(T1)), 0};
    }
    DataCopyPad(xLocal, xGm_[xGmOffset], cp2, paramsT2);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
    inputQue_.EnQue(xLocal);
}

// APPEND_COPYOUT_PROCESS

// ==============================  CopyOut  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::CopyOut()
{
    LocalTensor<T1> yLocal = outputQue_.template DeQue<T1>();
    int64_t cAl = cOutputAligned_;
    int64_t cAct = cOutputActual_;
    int64_t outPlane = hOutput_ * wOutput_ * cOutput_;
    int64_t ncBase = highAxisIndex_ * highAxisInner_ * outPlane;
    int64_t hBase = hAxisIndex_ * hOutputInner_ * wOutput_ * cOutput_;
    int64_t wBase = wAxisIndex_ * wOutputInner_ * cOutput_ + cGlobalOffset_;
    int64_t outputGmOffset = ncBase + hBase + wBase;

    // LoopMode: loop1=N batches, loop2=H rows; DataCopyPad: W positions * C chunk
    LoopModeParams lm;
    lm.loop1Size = highAxisActual_;
    lm.loop2Size = hOutputActual_;
    lm.loop1SrcStride = hOutputActual_ * wOutputActual_ * cAl * sizeof(T1);
    lm.loop2SrcStride = wOutputActual_ * cAl * sizeof(T1);
    lm.loop1DstStride = outPlane * sizeof(T1);
    lm.loop2DstStride = wOutput_ * cOutput_ * sizeof(T1);
    SetLoopModePara(lm, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams cp = {
        static_cast<uint16_t>(wOutputActual_),
        static_cast<uint32_t>(cAct * sizeof(T1)),
        static_cast<uint32_t>((cAl - cAct) * sizeof(T1)),
        static_cast<uint32_t>((cOutput_ - cAct) * sizeof(T1)), 0};
    DataCopyPad(yGm_[outputGmOffset], yLocal, cp);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}

// ==============================  ProcessNoArgmaxBlock  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(outputBufferSize_) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.template AllocTensor<T1>();
    Duplicate(yLocal, T1(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
}

// ==============================  Process  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::Process()
{
    if (blockIdx_ >= usedCoreNum_)
        return;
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

// APPEND_SCATTER_METHODS

// ==============================  ConCProcVF  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::ConCProcVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ T2* argmaxAddr)
{
    int64_t wOut = wOutput_;
    int64_t cOut = cOutput_;
    uint16_t nAct = static_cast<uint16_t>(highAxisActual_);
    int64_t hAct = hOutputActual_;
    int64_t wAct = wOutputActual_;
    int64_t curH = hAxisIndex_ * hOutputInner_;
    int64_t curW = wAxisIndex_ * wOutputInner_;
    uint16_t hArg = static_cast<uint16_t>(hArgmaxActual_);
    uint16_t wArg = static_cast<uint16_t>(wArgmaxActual_);
    uint16_t cAl = static_cast<uint16_t>(cOutputAligned_);
    uint16_t cAct = static_cast<uint16_t>(cOutput_);
    uint16_t compSize = V_REG_SIZE / sizeof(T2);
    uint16_t cRep = cAct / compSize;
    uint16_t cRem = cAct - cRep * compSize;
    uint16_t cRemLoop = cRem == 0 ? 0 : 1;

    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> zeroR, wMaxR, hMaxR;
        if constexpr (CR == 1) {
            MicroAPI::Duplicate(zeroR, 0);
            MicroAPI::Duplicate(wMaxR, int32_t(wAct));
            MicroAPI::Duplicate(hMaxR, int32_t(hAct));
        }
        MicroAPI::RegTensor<T3> wOutR;
        MicroAPI::Duplicate(wOutR, T3(wOut));
        for (uint16_t ci = 0; ci < cRep; ++ci) {
            uint32_t cOff = ci * compSize;
            for (uint16_t ni = 0; ni < nAct; ++ni) {
                uint32_t nOff = ni * hAct * wAct * cAl;
                for (uint16_t hi = 0; hi < hArg; ++hi)
                    for (uint16_t wi = 0; wi < wArg; ++wi)
                        DoSingleCScatter(
                            yAddr, gradAddr, argmaxAddr, ((ni * hArg + hi) * wArg + wi) * cAl + cOff, compSize, curH,
                            curW, wAct, cAl, cOff, nOff, cAct, cOut, zeroR, wMaxR, hMaxR, wOutR);
            }
        }
    }
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<int32_t> zeroR, wMaxR, hMaxR;
        if constexpr (CR == 1) {
            MicroAPI::Duplicate(zeroR, 0);
            MicroAPI::Duplicate(wMaxR, int32_t(wAct));
            MicroAPI::Duplicate(hMaxR, int32_t(hAct));
        }
        MicroAPI::RegTensor<T3> wOutR;
        MicroAPI::Duplicate(wOutR, T3(wOut));
        for (uint16_t ci = 0; ci < cRemLoop; ++ci) {
            uint32_t cOff = cRep * compSize;
            for (uint16_t ni = 0; ni < nAct; ++ni) {
                uint32_t nOff = ni * hAct * wAct * cAl;
                for (uint16_t hi = 0; hi < hArg; ++hi)
                    for (uint16_t wi = 0; wi < wArg; ++wi)
                        DoSingleCScatter(
                            yAddr, gradAddr, argmaxAddr, ((ni * hArg + hi) * wArg + wi) * cAl + cOff, cRem, curH, curW,
                            wAct, cAl, cOff, nOff, cAct, cOut, zeroR, wMaxR, hMaxR, wOutR);
            }
        }
    }
}

// APPEND_DO_SINGLE_C_SCATTER

// ==============================  DoSingleCScatter  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::DoSingleCScatter(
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
    if constexpr (CR == 1) {
        FilterMask2D(pregArgmax, hIdx, wIdx, zeroConstReg, hMaxReg, wMaxReg);
    }
    GradientAcc<T3>(yAddr, gradReg, argmaxReg, pregArgmax);
}

// APPEND_GATHER_METHODS

// ==============================  ForwardGatherNHWC  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::ForwardGatherNHWC(
    __local_mem__ T1* computeAddr, __local_mem__ T2* argmaxAddr)
{
    uint16_t kH = kernelH_, kW = kernelW_, hStr = strideH_, wStr = strideW_;
    int32_t wInVal = wInput_, cInVal = cInput_;
    uint16_t cAl = cOutputAligned_;
    uint16_t hArg = hArgmaxActual_, wArg = wArgmaxActual_, nAct = highAxisActual_;
    int64_t cGOff = cGlobalOffset_;

    constexpr uint16_t epvT1 = V_REG_SIZE / sizeof(T1);
    constexpr uint16_t epvT2 = V_REG_SIZE / sizeof(T2);
    constexpr uint16_t chunk = epvT1 < epvT2 ? epvT1 : epvT2;
    uint16_t cActual_ = static_cast<uint16_t>(cOutputActual_);
    uint16_t cRep = cInVal / chunk, cRem = cInVal - cRep * chunk;

    uint32_t inRowStr = wInputActualAlignedPad_ * cAl;
    uint32_t argRowStr = wArg * cAl;
    int64_t hGBase = hArgmaxActualStart * strideH_ - padH_;
    int64_t wGBase = wArgmaxActualStart * strideW_ - padW_;

    for (uint16_t ci = 0; ci <= cRep; ++ci) {
        uint16_t curChunk = (ci < cRep) ? chunk : cRem;
        if (curChunk == 0)
            break;
        uint32_t cOff = ci * chunk;
        for (uint16_t ni = 0; ni < nAct; ++ni) {
            uint32_t nInBase = ni * hInputActualPad_ * inRowStr;
            uint32_t nArgBase = ni * hArg * argRowStr;
            for (uint16_t hi = 0; hi < hArg; ++hi) {
                for (uint16_t wi = 0; wi < wArg; ++wi) {
                    __VEC_SCOPE__
                    {
                        MicroAPI::RegTensor<T1> maxR, valR;
                        MicroAPI::RegTensor<T2> bestArg, newArg;
                        MicroAPI::MaskReg gtM;
                        uint32_t mc = curChunk;
                        MicroAPI::MaskReg dM = MicroAPI::UpdateMask<T1>(mc);
                        SetNegInfReg<T1>(maxR);
                        MicroAPI::Duplicate(bestArg, T2(0));
                        for (uint16_t kh = 0; kh < kH; ++kh) {
                            for (uint16_t kw = 0; kw < kW; ++kw) {
                                uint32_t hUb = hi * hStr + kh * dilationH_;
                                uint32_t wUb = wi * wStr + kw * dilationW_;
                                MicroAPI::DataCopy(valR, computeAddr + nInBase + hUb * inRowStr + wUb * cAl + cOff);
                                MicroAPI::Compare<T1, CMPMODE::GT>(gtM, valR, maxR, dM);
                                int64_t hG = hGBase + hi * hStr + kh * dilationH_;
                                int64_t wG = wGBase + wi * wStr + kw * dilationW_;
                                T2 aBase = static_cast<T2>((hG * wInVal + wG) * cInVal + cGOff + cOff);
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
                        __local_mem__ T2* storeAddr = argmaxAddr + nArgBase + hi * argRowStr + wi * cAl + cOff;
                        MicroAPI::UnalignReg u0;
                        MicroAPI::DataCopyUnAlign(storeAddr, bestArg, u0, curChunk);
                        MicroAPI::DataCopyUnAlignPost(storeAddr, u0, 0);
                    }
                }
            }
        }
    }
}

// APPEND_PAD_HELPERS

// ==============================  DupBufferNegInf  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::DupBufferNegInf(
    __local_mem__ T1* dstAddr, uint32_t repeatElm, uint16_t loop, uint32_t tail)
{
    MicroAPI::RegTensor<T1> v0;
    SetNegInfReg<T1>(v0);
    MicroAPI::MaskReg preg = MicroAPI::CreateMask<T1, MicroAPI::MaskPattern::ALL>();
    for (uint16_t i = 0; i < loop; i++)
        MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dstAddr, v0, repeatElm, preg);
    uint32_t mc = tail;
    preg = MicroAPI::UpdateMask<T1>(mc);
    MicroAPI::DataCopy<T1, MicroAPI::PostLiteral::POST_MODE_UPDATE>(dstAddr, v0, repeatElm, preg);
}

// ==============================  CopyToCalcBuffer  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::CopyToCalcBuffer(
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

// ==============================  DupAndCopyToCalcBuffer  ==============================
template <typename T1, typename T2, typename T3, const uint32_t CR>
__aicore__ inline void MaxPoolGradNHWCBigCKernel<T1, T2, T3, CR>::DupAndCopyToCalcBuffer(
    __local_mem__ T1* dstAddr, __local_mem__ T1* srcAddr)
{
    uint16_t cAl = cOutputAligned_;
    uint32_t wNPC = wInputActualNoPad_ * cAl;
    uint16_t loopCols = wNPC / vlT1_;
    uint16_t tailCols = wNPC - loopCols * vlT1_;
    uint32_t wNPCA = CeilDivision(wNPC, BLOCK_SIZE / sizeof(T1)) * BLOCK_SIZE / sizeof(T1);
    uint32_t rowStr = wInputActualAlignedPad_ * cAl;
    uint32_t totalPad = highAxisActual_ * hInputActualPad_ * rowStr;
    uint16_t loopDup = totalPad / vlT1_;
    uint32_t tailDup = totalPad - loopDup * vlT1_;
    __VEC_SCOPE__
    {
        DupBufferNegInf(dstAddr, vlT1_, loopDup, tailDup);
        CopyToCalcBuffer(
            dstAddr, srcAddr, highAxisActual_, hInputActualNoPad_, loopCols, tailCols, vlT1_,
            hInputActualNoPad_ * wNPCA, wNPCA, hInputActualPad_ * rowStr, rowStr, topOffsetToInputTop_,
            leftOffsetToInputLeft_ * cAl);
    }
}

} // namespace MaxPoolGradNHWCSmallKernelNameSpace
#endif // MAX_POOL_GRAD_NHWC_BIGC_KERNEL_H_