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
 * \file avg_pool_v2_grad_nchw_kernel.h
 * \brief
 */

#ifndef AVG_POOL_V2_GRAD_NCHW_KERNEL_H_
#define AVG_POOL_V2_GRAD_NCHW_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "avg_pool_v2_grad_base.h"
#include "avg_pool_v2_grad_tiling_data.h"

namespace AvgPoolV2GradNCHWNameSpace {
using namespace AscendC;
using namespace AvgPoolV2Grad;

template <typename T1, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void DoSingleNCNchw(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, MicroAPI::RegTensor<uint32_t>& parallelRegIndex,
    uint32_t gradMaskCount, int32_t wOutputAligned, int32_t highOutputOffset,
    MicroAPI::RegTensor<int32_t>& zeroConstReg, MicroAPI::RegTensor<int32_t>& wMaxReg,
    MicroAPI::RegTensor<int32_t>& hMaxReg, uint16_t kH, uint16_t kW, int32_t divisorOverride,
    MicroAPI::RegTensor<int32_t>& wIndexReg, MicroAPI::RegTensor<int32_t>& hIndexReg)
{
    AscendC::MicroAPI::RegTensor<computeType> gradReg;
    AscendC::MicroAPI::RegTensor<int32_t> scatterIndexReg;
    AscendC::MicroAPI::RegTensor<int32_t> divisorReg;

    uint32_t maskT1 = gradMaskCount;
    AscendC::MicroAPI::MaskReg pregT1 = AscendC::MicroAPI::UpdateMask<T1>(maskT1);
    uint32_t maskI32 = gradMaskCount;
    AscendC::MicroAPI::MaskReg pregI32 = AscendC::MicroAPI::UpdateMask<int32_t>(maskI32);
    GetConCurrentInput<T1>(gradReg, gradAddr, parallelRegIndex, pregT1);

    if constexpr (HAS_DIVISOR == 1) {
        AscendC::MicroAPI::Duplicate(divisorReg, divisorOverride);
    } else if constexpr (COUNT_PAD == 1 || IS_PAD == 0) {
        AscendC::MicroAPI::Duplicate(divisorReg, int32_t(kH * kW));
    } else {
        ComputeDivisor(divisorReg, wIndexReg, hIndexReg, zeroConstReg, wMaxReg, hMaxReg, kH, kW, pregI32);
    }

    for (uint16_t hIdx = 0; hIdx < kH; hIdx++) {
        int32_t hKernelOffset = hIdx * wOutputAligned;

        for (uint16_t wIdx = 0; wIdx < kW; wIdx++) {
            uint32_t num1 = gradMaskCount;
            AscendC::MicroAPI::MaskReg computeI32 = AscendC::MicroAPI::UpdateMask<int32_t>(num1);

            int32_t scatterIndexOffsetTotal = highOutputOffset + hKernelOffset + wIdx;
            AscendC::MicroAPI::Adds(scatterIndexReg, hIndexReg, wOutputAligned, computeI32);
            AscendC::MicroAPI::Add(scatterIndexReg, scatterIndexReg, wIndexReg, computeI32);
            AscendC::MicroAPI::Adds(scatterIndexReg, scatterIndexReg, scatterIndexOffsetTotal, computeI32);

            AscendC::MicroAPI::Adds(wIndexReg, wIndexReg, int32_t(wIdx), computeI32);
            AscendC::MicroAPI::Adds(hIndexReg, hIndexReg, int32_t(hIdx), computeI32);

            uint32_t gradMask = gradMaskCount;
            AscendC::MicroAPI::MaskReg pregRes = AscendC::MicroAPI::UpdateMask<int32_t>(gradMask);
            if constexpr (IS_CHECK_RANGE == 1) {
                FilterMask(pregRes, hIndexReg, wIndexReg, zeroConstReg, wMaxReg, hMaxReg);
            }

            GradientAcc(yAddr, gradReg, scatterIndexReg, divisorReg, pregRes);
        }
    }
}

template <typename T, const MicroAPI::RegTrait& Trait = MicroAPI::RegTraitNumOne>
__aicore__ inline void ComputeOutRegStart(
    MicroAPI::RegTensor<T, Trait>& outRegStart, MicroAPI::RegTensor<T, Trait>& initialRegIndex, T wGradOffset,
    T strideW)
{
    AscendC::MicroAPI::MaskReg allMask = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
    // grad绝对索引
    AscendC::MicroAPI::Adds(outRegStart, initialRegIndex, wGradOffset, allMask);
    // 输出绝对索引
    AscendC::MicroAPI::Muls(outRegStart, outRegStart, strideW, allMask);
}

template <typename T, const uint32_t IS_PAD, const MicroAPI::RegTrait& Trait = MicroAPI::RegTraitNumOne>
__aicore__ inline void ComputeOutWHIndex(
    MicroAPI::RegTensor<int32_t>& wIndexReg, MicroAPI::RegTensor<int32_t>& hIndexReg,
    MicroAPI::RegTensor<T, Trait>& outWStart, MicroAPI::RegTensor<T, Trait>& outHStart, T curWIndex, T curHIndex,
    uint16_t padH, uint16_t padW, uint32_t count)
{
    uint32_t numT = count;
    uint32_t numI32 = count;
    AscendC::MicroAPI::MaskReg maskT = AscendC::MicroAPI::UpdateMask<T, Trait>(numT);
    AscendC::MicroAPI::MaskReg maskI32 = AscendC::MicroAPI::UpdateMask<int32_t>(numI32);
    AscendC::MicroAPI::Adds(wIndexReg, outWStart, T(-curWIndex), maskT);
    AscendC::MicroAPI::Adds(hIndexReg, outHStart, T(-curHIndex), maskT);
    if constexpr (IS_PAD == 1) {
        AscendC::MicroAPI::Adds(wIndexReg, hIndexReg, int32_t(-padW), maskI32);
        AscendC::MicroAPI::Adds(hIndexReg, hIndexReg, int32_t(-padH), maskI32);
    }
}

template <typename T, const MicroAPI::RegTrait& Trait = MicroAPI::RegTraitNumOne>
__aicore__ inline void GenInitial1DIndices(MicroAPI::RegTensor<T, Trait>& indexReg, int64_t colGenRate)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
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
__aicore__ inline void GenInitial3DIndices(
    MicroAPI::RegTensor<T>& indexReg, int64_t colGenRate, int64_t rowGenRate, int64_t colNumAligned,
    int64_t fullBatchColNum, int64_t fullBatchRowNum, int64_t rowNumCount)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg2;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg2;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum * fullBatchRowNum));
    AscendC::MicroAPI::Div(segmentScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(fullBatchColNum * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);

    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(rowNumCount * colNumAligned), preg);

    AscendC::MicroAPI::Duplicate(constReg, T(fullBatchColNum));
    AscendC::MicroAPI::Div(segmentScalarReg2, segmentIncReg, constReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg2, segmentScalarReg2, T(fullBatchColNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg2, segmentIncReg, segmentIncReg2, preg);
    AscendC::MicroAPI::Muls(segmentIncReg2, segmentIncReg2, colGenRate, preg);

    AscendC::MicroAPI::Muls(segmentScalarReg2, segmentScalarReg2, T(rowGenRate * colNumAligned), preg);

    AscendC::MicroAPI::Add(indexReg, segmentIncReg2, segmentScalarReg2, preg);
    AscendC::MicroAPI::Add(indexReg, indexReg, segmentScalarReg, preg);
}

template <typename T>
__aicore__ inline void Gen3DIndexOne(
    MicroAPI::RegTensor<T>& indexReg, int64_t rowGenRate, int64_t colNumAligned, int64_t fullBatchRowNum,
    int64_t rowNumCount)
{
    AscendC::MicroAPI::Arange(indexReg, 0);
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg;
    AscendC::MicroAPI::RegTensor<T> segmentScalarReg2;
    AscendC::MicroAPI::RegTensor<T> segmentIncReg2;
    AscendC::MicroAPI::RegTensor<T> constReg;
    AscendC::MicroAPI::MaskReg preg = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

    AscendC::MicroAPI::Duplicate(constReg, T(1 * fullBatchRowNum));
    AscendC::MicroAPI::Div(segmentScalarReg, indexReg, constReg, preg);
    AscendC::MicroAPI::Muls(segmentIncReg, segmentScalarReg, T(1 * fullBatchRowNum), preg);
    AscendC::MicroAPI::Sub(segmentIncReg, indexReg, segmentIncReg, preg);

    AscendC::MicroAPI::Muls(segmentScalarReg, segmentScalarReg, T(rowNumCount * colNumAligned), preg);

    AscendC::MicroAPI::Muls(segmentIncReg, segmentIncReg, T(rowGenRate * colNumAligned), preg);

    AscendC::MicroAPI::Add(indexReg, segmentIncReg, segmentScalarReg, preg);
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
class AvgPoolV2GradNCHWKernel {
public:
    __aicore__ inline AvgPoolV2GradNCHWKernel(void){};
    __aicore__ inline void Init(
        GM_ADDR grad, GM_ADDR y, TPipe& pipeIn, const AvgPoolV2GradNCHWTilingData& tilingData);
    __aicore__ inline void ParseTilingData(const AvgPoolV2GradNCHWTilingData& tilingData);
    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void singleLineProcessVF(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void multipleLineProcessVF1(__local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void multipleLineProcessVF2(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr);
    template <const MicroAPI::RegTrait& Trait>
    __aicore__ inline void multipleLineProcessVF2Int64(
        __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr);
    __aicore__ inline void ProcessNoArgmaxBlock();
    __aicore__ inline void CopyOut();

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;

    GlobalTensor<T1> gradGm_;
    GlobalTensor<T1> yGm_;

    uint32_t blockIdx_ = 0;

    int64_t hGrad_ = 1;
    int64_t wGrad_ = 1;

    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;

    int64_t kernelH_ = 1;
    int64_t kernelW_ = 1;

    int64_t strideH_ = 1;
    int64_t strideW_ = 1;

    int64_t padH_ = 0;
    int64_t padW_ = 0;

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

    int64_t highAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    int64_t hGradActual_ = 0;
    int64_t wGradActual_ = 0;
    int64_t wGradAligned_ = 0;
    int64_t hGradActualStart_ = 0;
    int64_t wGradActualStart_ = 0;

    int64_t highAxisGradOffset_ = 0;
    int64_t hAxisGradOffset_ = 0;
    int64_t wAxisGradOffset_ = 0;

    int64_t gradPlaneSize_ = 1;

    int64_t hProBatchSize_ = 1;
    int64_t wProBatchSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;

    int64_t divisorOverride_ = 1;
    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();

    constexpr static int64_t DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T1);
};

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ParseTilingData(
    const AvgPoolV2GradNCHWTilingData& tilingData)
{
    hGrad_ = tilingData.hGrad;
    wGrad_ = tilingData.wGrad;

    hOutput_ = tilingData.hOutput;
    wOutput_ = tilingData.wOutput;

    kernelH_ = tilingData.hKernel;
    kernelW_ = tilingData.wKernel;

    strideH_ = tilingData.hStride;
    strideW_ = tilingData.wStride;

    padH_ = tilingData.padH;
    padW_ = tilingData.padW;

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

    hProBatchSize_ = tilingData.hProBatchSize;
    wProBatchSize_ = tilingData.wProBatchSize;
    divisorOverride_ = tilingData.divisorOverride;
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Init(
    GM_ADDR grad, GM_ADDR y, TPipe& pipeIn, const AvgPoolV2GradNCHWTilingData& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    gradPlaneSize_ = hGrad_ * wGrad_;
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;
    gradGm_.SetGlobalBuffer((__gm__ T1*)grad);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);

    pipe_ = pipeIn;
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(gradQue_, BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(helpBuf_, HELP_BUFFER);
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ScalarCompute(
    int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;
    highAxisIndex_ = baseBlockIdx / (hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = highAxisIndex_ == (highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_;

    int64_t tempTail = baseBlockIdx % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempTail / wOutputOuter_;
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;

    wAxisIndex_ = tempTail % wOutputOuter_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;
    wOutputAligned_ = (wOutputActual_ + DATA_NUM_IN_ONE_BLOCK - 1) / DATA_NUM_IN_ONE_BLOCK * DATA_NUM_IN_ONE_BLOCK;

    hGradActualStart_ = PStart(hAxisIndex_ * hOutputInner_, padH_, kernelH_, strideH_);
    int64_t hGradActualEnd = PEnd(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, padH_, strideH_, hGrad_);
    wGradActualStart_ = PStart(wAxisIndex_ * wOutputInner_, padW_, kernelW_, strideW_);
    int64_t wGradActualEnd = PEnd(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, padW_, strideW_, wGrad_);
    wGradActual_ = wGradActualEnd - wGradActualStart_;
    wGradAligned_ = (wGradActual_ + DATA_NUM_IN_ONE_BLOCK - 1) / DATA_NUM_IN_ONE_BLOCK * DATA_NUM_IN_ONE_BLOCK;
    hGradActual_ = hGradActualEnd - hGradActualStart_;

    curHProBatchSize_ = hProBatchSize_ > hGradActual_ ? hGradActual_ : hProBatchSize_;
    curWProBatchSize_ = wProBatchSize_ > wGradActual_ ? wGradActual_ : wProBatchSize_;

    highAxisGradOffset_ = highAxisIndex_ * highAxisInner_ * gradPlaneSize_;
    hAxisGradOffset_ = hGradActualStart_ * wGrad_;
    wAxisGradOffset_ = wGradActualStart_;
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::Compute()
{
    uint32_t calCount = outputBufferSize_ / sizeof(computeType);
    LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);

    LocalTensor<T1> gradLocal = gradQue_.DeQue<T1>();

    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();

    uint32_t wConcurrentCount = wGradActual_ / curWProBatchSize_;
    uint32_t hConcurrentCount = hGradActual_ / curHProBatchSize_;
    if (wConcurrentCount * DOUBLE * sizeof(float) > V_REG_SIZE) {
        if constexpr (std::is_same<T3, int64_t>::value) {
            singleLineProcessVF<AscendC::MicroAPI::RegTraitNumTwo>(yAddr, gradAddr);
        } else {
            singleLineProcessVF<AscendC::MicroAPI::RegTraitNumOne>(yAddr, gradAddr);
        }
    } else if (wConcurrentCount * hConcurrentCount * DOUBLE * sizeof(float) > V_REG_SIZE) {
        if constexpr (std::is_same<T3, int64_t>::value) {
            multipleLineProcessVF1<AscendC::MicroAPI::RegTraitNumTwo>(yAddr, gradAddr); // HW 并发处理
        } else {
            multipleLineProcessVF1<AscendC::MicroAPI::RegTraitNumOne>(yAddr, gradAddr); // HW 并发处理
        }
    } else {
        // NCHW 并发处理
        LocalTensor<uint32_t> helpTensor = helpBuf_.Get<uint32_t>();
        __local_mem__ uint32_t* helpAddr = (__local_mem__ uint32_t*)helpTensor.GetPhyAddr();
        if constexpr (std::is_same<T3, int64_t>::value) {
            multipleLineProcessVF2Int64<AscendC::MicroAPI::RegTraitNumTwo>(yAddr, gradAddr, helpAddr);
        } else {
            multipleLineProcessVF2<AscendC::MicroAPI::RegTraitNumOne>(yAddr, gradAddr, helpAddr);
        }
    }

    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
    }

    outputQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessNoArgmaxBlock()
{
    uint32_t calcCount = static_cast<uint32_t>(outputBufferSize_) / sizeof(T1);
    LocalTensor<T1> yLocal = outputQue_.AllocTensor<T1>();
    Duplicate(yLocal, T1(0), calcCount);
    outputQue_.EnQue(yLocal);
    CopyOut();
    return;
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::ProcessPerLoop()
{
    if (hGradActual_ <= 0 || wGradActual_ <= 0) {
        ProcessNoArgmaxBlock(); // ceilMode为false时，最后的尾块可能是这种情况
        return;
    }

    CopyIn();
    Compute();
    CopyOut();
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::CopyIn()
{
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();

    int64_t gradGmOffset = highAxisGradOffset_ + hAxisGradOffset_ + wAxisGradOffset_;
    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = highAxisActual_;
    loopModeParamsT1.loop2Size = 1;
    loopModeParamsT1.loop1SrcStride = gradPlaneSize_ * sizeof(T1);
    loopModeParamsT1.loop2SrcStride = 0;
    loopModeParamsT1.loop1DstStride = hGradActual_ * wGradAligned_ * sizeof(T1);
    loopModeParamsT1.loop2DstStride = 0;

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(hGradActual_), static_cast<uint32_t>(wGradActual_ * sizeof(T1)),
        static_cast<uint32_t>((wGrad_ - wGradActual_) * sizeof(T1)), static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)};

    DataCopyPad(gradLocal, gradGm_[gradGmOffset], copyOutParamT1, paramsT1);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::singleLineProcessVF(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wGradActual = wGradActual_;
    int64_t wGradAligned = wGradAligned_;
    uint16_t hGradActual = hGradActual_;
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradActualStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradActualStart_);
    int32_t divisorOverride = static_cast<int32_t>(divisorOverride_);

    uint16_t kH = static_cast<uint16_t>(kernelH_);
    uint16_t kW = static_cast<uint16_t>(kernelW_);
    uint16_t padH = static_cast<uint16_t>(padH_);
    uint16_t padW = static_cast<uint16_t>(padW_);
    uint32_t strideH = static_cast<uint32_t>(strideH_);
    uint32_t strideW = static_cast<uint32_t>(strideW_);

    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint32_t wFullBatchCount = wGradActual / wProBatchSize;

    uint16_t computeSizeFp32 = V_REG_SIZE / sizeof(float);

    uint16_t repeatimes = wFullBatchCount / computeSizeFp32;
    uint16_t wRemain = wGradActual - repeatimes * wProBatchSize * computeSizeFp32;

    uint32_t wRemainBatchCount = wRemain / wProBatchSize;
    uint16_t wRemainTail = wRemain % wProBatchSize;

    uint32_t one = 1;
    uint32_t all = computeSizeFp32;

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highGradOffset = highIdx * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
            AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

            AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            GenInitial1DIndices<int32_t>((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize);
            GenInitial1DIndices<T3, Trait>(initialWRegIdx, wProBatchSize);

            for (uint16_t hIdx = 0; hIdx < hGradActual; hIdx++) {
                T3 hGradOffset = hIdx + hGradActualStart;
                AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
                for (uint16_t wRepeatIdx = 0; wRepeatIdx < repeatimes; wRepeatIdx++) {
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wRepeatIdx * computeSizeFp32 * wProBatchSize + wGradActualStart;
                        uint32_t offset = wBatchIdx + wRepeatIdx * computeSizeFp32 * wProBatchSize +
                                          hIdx * wGradAligned + highGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

                        ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                        ComputeOutWHIndex<T3, IS_PAD, Trait>(
                            wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, all);
                        DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            yAddr, gradAddr, parallelRegIndex, all, wOutputAligned, highOutputOffset, zeroConstReg,
                            wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                    }
                }
                // 尾段整batch  用不满mask
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + repeatimes * computeSizeFp32 * wProBatchSize + wGradActualStart;
                    uint32_t offset =
                        wBatchIdx + repeatimes * computeSizeFp32 * wProBatchSize + hIdx * wGradAligned + highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

                    ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW,
                        wRemainBatchCount);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, wRemainBatchCount, wOutputAligned, highOutputOffset,
                        zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }

                // 尾段零散点
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    uint32_t wGradOffset = wBatchIdx + wRemainBatchCount * wProBatchSize +
                                           repeatimes * computeSizeFp32 * wProBatchSize + wGradActualStart;
                    uint32_t offset = wBatchIdx + wRemainBatchCount * wProBatchSize +
                                      repeatimes * computeSizeFp32 * wProBatchSize + hIdx * wGradAligned +
                                      highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

                    ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, one);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, one, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg,
                        hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }
            }
        }
    }
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::multipleLineProcessVF1(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    uint16_t highAxisActual = static_cast<uint16_t>(highAxisActual_);
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wGradAligned = wGradAligned_;
    int64_t wGradActual = wGradActual_;
    uint16_t hGradActual = hGradActual_;
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradActualStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradActualStart_);
    int32_t divisorOverride = static_cast<int32_t>(divisorOverride_);

    uint16_t kH = static_cast<uint16_t>(kernelH_);
    uint16_t kW = static_cast<uint16_t>(kernelW_);
    uint16_t padH = static_cast<uint16_t>(padH_);
    uint16_t padW = static_cast<uint16_t>(padW_);
    uint32_t strideH = static_cast<uint32_t>(strideH_);
    uint32_t strideW = static_cast<uint32_t>(strideW_);

    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint16_t hFullBatchCount = hGradActual / hProBatchSize;
    uint16_t wRemainTail = wGradActual % wProBatchSize;

    uint16_t hConcurrentCount = V_REG_SIZE / (wFullBatchCount * sizeof(float));

    uint16_t blockConcurrentCount = hFullBatchCount / hConcurrentCount;
    uint16_t hRemain = hGradActual - blockConcurrentCount * hConcurrentCount * hProBatchSize;

    uint16_t hRemainBatchCount = hRemain / hProBatchSize;
    uint16_t hRemainTail = hRemain - hRemainBatchCount * hProBatchSize;

    uint32_t blockOne = 1 * hConcurrentCount;
    uint32_t remainBatchOne = 1 * hRemainBatchCount;
    uint32_t remainTailOne = 1;
    uint32_t maskBlock = wFullBatchCount * hConcurrentCount;
    uint32_t maskRemainBatch = wFullBatchCount * hRemainBatchCount;
    uint32_t maskRemainTail = wFullBatchCount;

    for (uint16_t highIdx = 0; highIdx < highAxisActual; ++highIdx) {
        uint32_t highGradOffset = highIdx * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highIdx * hOutputActual * wOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }

            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
            AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

            AscendC::MicroAPI::RegTensor<T3, Trait> initialWRegIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initialHRegIdxOne;
            AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            GenInitial2DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndex, wProBatchSize, hProBatchSize, wGradAligned,
                wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initialRegIndexOne, hProBatchSize, wGradAligned);

            GenGatterIndex2D<T3, Trait>(initialWRegIdx, 0, wFullBatchCount, wProBatchSize);
            GenGatterIndex2D<T3, Trait>(initialHRegIdx, hProBatchSize, wFullBatchCount, 0);
            GenInitial1DIndices<T3, Trait>(initialHRegIdxOne, hProBatchSize);

            for (uint16_t hIdx = 0; hIdx < blockConcurrentCount; hIdx++) {
                for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                    // 整batch
                    T3 hGradOffset = hProBatchIdx + hIdx * hProBatchSize * hConcurrentCount + hGradActualStart;
                    ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdx, hGradOffset, strideH);
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wGradActualStart;
                        uint32_t offset = wBatchIdx + hProBatchIdx * wGradAligned +
                                          hIdx * wGradAligned * hProBatchSize * hConcurrentCount + highGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

                        ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                        ComputeOutWHIndex<T3, IS_PAD, Trait>(
                            wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, maskBlock);
                        DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            yAddr, gradAddr, parallelRegIndex, maskBlock, wOutputAligned, highOutputOffset,
                            zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                    }

                    // 尾段零散点
                    ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdxOne, hGradOffset, strideH);
                    for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                        T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                        uint32_t offset = wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradAligned +
                                          hIdx * wGradAligned * hProBatchSize * hConcurrentCount + highGradOffset;
                        AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);

                        AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                        ComputeOutWHIndex<T3, IS_PAD, Trait>(
                            wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, blockOne);
                        DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                            yAddr, gradAddr, parallelRegIndex, blockOne, wOutputAligned, highOutputOffset, zeroConstReg,
                            wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                    }
                }
            }

            // 尾行  完整hProBatch
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                T3 hGradOffset =
                    hProBatchIdx + blockConcurrentCount * hProBatchSize * hConcurrentCount + hGradActualStart;
                ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdx, hGradOffset, strideH);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wGradActualStart;
                    uint32_t offset = wBatchIdx + hProBatchIdx * wGradAligned +
                                      blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradAligned +
                                      highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

                    ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, maskRemainBatch);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, maskRemainBatch, wOutputAligned, highOutputOffset,
                        zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }

                // 尾段零散点
                ComputeOutRegStart<T3, Trait>(outHStart, initialHRegIdxOne, hGradOffset, strideH);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                    uint32_t offset = wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradAligned +
                                      blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradAligned +
                                      highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);

                    AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, remainBatchOne);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, remainBatchOne, wOutputAligned, highOutputOffset,
                        zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }
            }
            // 尾行  零散hProBatch
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                T3 hGradOffset = hProBatchIdx + hRemainBatchCount * hProBatchSize +
                                 blockConcurrentCount * hProBatchSize * hConcurrentCount + hGradActualStart;
                AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wGradActualStart;
                    uint32_t offset =
                        wBatchIdx + hProBatchIdx * wGradAligned + hRemainBatchCount * hProBatchSize * wGradAligned +
                        blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradAligned + highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndex, offset, allMaskU32);

                    ComputeOutRegStart<T3, Trait>(outWStart, initialWRegIdx, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, maskRemainTail);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, maskRemainTail, wOutputAligned, highOutputOffset,
                        zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }

                // 尾段零散点
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                    uint32_t offset = wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradAligned +
                                      hRemainBatchCount * hProBatchSize * wGradAligned +
                                      blockConcurrentCount * hConcurrentCount * hProBatchSize * wGradAligned +
                                      highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initialRegIndexOne, offset, allMaskU32);

                    AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, remainTailOne);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, remainTailOne, wOutputAligned, highOutputOffset,
                        zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }
            }
        }
    }
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::multipleLineProcessVF2(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    int64_t highAxisActual = highAxisActual_;
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wGradAligned = wGradAligned_;
    int64_t wGradActual = wGradActual_;
    uint16_t hGradActual = hGradActual_;
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradActualStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradActualStart_);
    int32_t divisorOverride = static_cast<int32_t>(divisorOverride_);

    uint16_t kH = static_cast<uint16_t>(kernelH_);
    uint16_t kW = static_cast<uint16_t>(kernelW_);
    uint16_t padH = static_cast<uint16_t>(padH_);
    uint16_t padW = static_cast<uint16_t>(padW_);
    uint32_t strideH = static_cast<uint32_t>(strideH_);
    uint32_t strideW = static_cast<uint32_t>(strideW_);

    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint16_t hFullBatchCount = hGradActual / hProBatchSize;
    uint16_t wRemainTail = wGradActual % wProBatchSize;
    uint32_t whFullBatchCount = wFullBatchCount * hFullBatchCount;

    uint16_t highConcurrentCount = V_REG_SIZE / (whFullBatchCount * sizeof(float));

    uint16_t highBlockConcurrentCount = highAxisActual / highConcurrentCount;
    uint16_t highBlockRemainTail = highAxisActual - highBlockConcurrentCount * highConcurrentCount;

    uint16_t hRemainTail = hGradActual - hFullBatchCount * hProBatchSize;

    uint32_t mask0 = highConcurrentCount * whFullBatchCount;
    uint32_t mask1 = highConcurrentCount * hFullBatchCount * 1;
    uint32_t mask2 = highConcurrentCount * 1 * wFullBatchCount;
    uint32_t mask3 = highConcurrentCount * 1 * 1;
    uint32_t mask4 = highBlockRemainTail * whFullBatchCount;
    uint32_t mask5 = highBlockRemainTail * hFullBatchCount * 1;
    uint32_t mask6 = highBlockRemainTail * 1 * wFullBatchCount;
    uint32_t mask7 = highBlockRemainTail * 1 * 1;

    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highGradOffset = highBlockIdx * highConcurrentCount * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * hOutputActual * wOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }

            AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
            AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdxOne;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial2DRegWIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            GenInitial3DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, wProBatchSize, hProBatchSize, wGradAligned,
                wFullBatchCount, hFullBatchCount, hGradActual);
            Gen3DIndexOne(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, hProBatchSize, wGradAligned,
                hFullBatchCount, hGradActual);

            GenInitial2DIndices(
                (AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, hGradActual, wGradAligned,
                wFullBatchCount);
            Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndexOne, hGradActual, wGradAligned);

            GenGatterIndex3D<T3, Trait>(initial3DRegWIdx, 0, whFullBatchCount, 0, wFullBatchCount, wProBatchSize);
            GenGatterIndex3D<T3, Trait>(initial3DRegHIdx, 0, whFullBatchCount, hProBatchSize, wFullBatchCount, 0);
            GenGatterIndex2D<T3, Trait>(initial3DRegHIdxOne, 0, hFullBatchCount, hProBatchSize);
            GenGatterIndex2D<T3, Trait>(initial2DRegWIdx, 0, wFullBatchCount, wProBatchSize);

            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                // 整batch
                T3 hGradOffset = hProBatchIdx + hGradActualStart;
                ComputeOutRegStart<T3, Trait>(outHStart, initial3DRegHIdx, hGradOffset, strideH);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wGradActualStart;
                    uint32_t offset = wBatchIdx + hProBatchIdx * wGradAligned + highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);

                    ComputeOutRegStart<T3, Trait>(outWStart, initial3DRegWIdx, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask0);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask0, wOutputAligned, highOutputOffset, zeroConstReg,
                        wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }

                // 尾段零散点
                ComputeOutRegStart<T3, Trait>(outHStart, initial3DRegHIdxOne, hGradOffset, strideH);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                    uint32_t offset =
                        wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradAligned + highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);

                    AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask1);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask1, wOutputAligned, highOutputOffset, zeroConstReg,
                        wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }
            }

            // hRemainTail
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                T3 hGradOffset = hProBatchIdx + hProBatchSize * hFullBatchCount + hGradActualStart;
                AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
                // 整batch
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wGradActualStart;
                    uint32_t offset =
                        wBatchIdx + (hProBatchSize * hFullBatchCount + hProBatchIdx) * wGradAligned + highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);

                    ComputeOutRegStart<T3, Trait>(outWStart, initial2DRegWIdx, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask2);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask2, wOutputAligned, highOutputOffset, zeroConstReg,
                        wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }

                // 尾段零散点
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                    uint32_t offset = wBatchIdx + wProBatchSize * wFullBatchCount +
                                      (hProBatchSize * hFullBatchCount + hProBatchIdx) * wGradAligned + highGradOffset;
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);

                    AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask3);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask3, wOutputAligned, highOutputOffset, zeroConstReg,
                        wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }
            }
        }
    }

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
        }

        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
        AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
        AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdxOne;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial2DRegWIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        GenInitial3DIndices(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, wProBatchSize, hProBatchSize, wGradAligned,
            wFullBatchCount, hFullBatchCount, hGradActual);
        Gen3DIndexOne(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, hProBatchSize, wGradAligned, hFullBatchCount,
            hGradActual);

        GenInitial2DIndices(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, hGradActual, wGradAligned,
            wFullBatchCount);
        Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndexOne, hGradActual, wGradAligned);

        GenGatterIndex3D<T3, Trait>(initial3DRegWIdx, 0, whFullBatchCount, 0, wFullBatchCount, wProBatchSize);
        GenGatterIndex3D<T3, Trait>(initial3DRegHIdx, 0, whFullBatchCount, hProBatchSize, wFullBatchCount, 0);
        GenGatterIndex2D<T3, Trait>(initial3DRegHIdxOne, 0, hFullBatchCount, hProBatchSize);
        GenGatterIndex2D<T3, Trait>(initial2DRegWIdx, 0, wFullBatchCount, wProBatchSize);

        // highBlockRemainTail
        uint32_t highGradOffset = highBlockConcurrentCount * highConcurrentCount * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highBlockConcurrentCount * highConcurrentCount * hOutputActual * wOutputAligned;
        // 整H batch
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
            // 整batch
            T3 hGradOffset = hProBatchIdx + hGradActualStart;
            ComputeOutRegStart<T3, Trait>(outHStart, initial3DRegHIdx, hGradOffset, strideH);
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                T3 wGradOffset = wBatchIdx + wGradActualStart;
                uint32_t offset = wBatchIdx + hProBatchIdx * wGradAligned + highGradOffset;
                AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);

                ComputeOutRegStart<T3, Trait>(outWStart, initial3DRegWIdx, wGradOffset, strideW);
                ComputeOutWHIndex<T3, IS_PAD, Trait>(
                    wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask4);
                DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                    yAddr, gradAddr, parallelRegIndex, mask4, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg,
                    hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
            }

            // 尾段零散点
            ComputeOutRegStart<T3, Trait>(outHStart, initial3DRegHIdxOne, hGradOffset, strideH);
            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                uint32_t offset =
                    wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradAligned + highGradOffset;
                AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);

                AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                ComputeOutWHIndex<T3, IS_PAD, Trait>(
                    wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask5);
                DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                    yAddr, gradAddr, parallelRegIndex, mask5, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg,
                    hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
            }
        }

        // hRemainTail
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
            T3 hGradOffset = hProBatchIdx + hProBatchSize * hFullBatchCount + hGradActualStart;
            AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
            // 整batch
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                T3 wGradOffset = wBatchIdx + wGradActualStart;
                uint32_t offset =
                    wBatchIdx + (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradAligned + highGradOffset;
                AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);

                ComputeOutRegStart<T3, Trait>(outWStart, initial2DRegWIdx, wGradOffset, strideW);
                ComputeOutWHIndex<T3, IS_PAD, Trait>(
                    wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask6);
                DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                    yAddr, gradAddr, parallelRegIndex, mask6, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg,
                    hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
            }

            // 尾段零散点
            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                uint32_t offset = wBatchIdx + wProBatchSize * wFullBatchCount +
                                  (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradAligned + highGradOffset;
                AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);

                AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                ComputeOutWHIndex<T3, IS_PAD, Trait>(
                    wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask7);
                DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                    yAddr, gradAddr, parallelRegIndex, mask7, wOutputAligned, highOutputOffset, zeroConstReg, wMaxReg,
                    hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
            }
        }
    }
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
template <const MicroAPI::RegTrait& Trait>
__aicore__ inline void
AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::multipleLineProcessVF2Int64(
    __local_mem__ computeType* yAddr, __local_mem__ T1* gradAddr, __local_mem__ uint32_t* helpAddr)
{
    int64_t wOutput = wOutput_;
    int64_t wOutputActual = wOutputActual_;
    int64_t wOutputAligned = wOutputAligned_;
    int64_t hOutputActual = hOutputActual_;
    int64_t highAxisActual = highAxisActual_;
    int64_t curHIndex = hAxisIndex_ * hOutputInner_;
    int64_t curWIndex = wAxisIndex_ * wOutputInner_;
    int64_t wGradAligned = wGradAligned_;
    int64_t wGradActual = wGradActual_;
    uint16_t hGradActual = hGradActual_;
    uint32_t hGradActualStart = static_cast<uint32_t>(hGradActualStart_);
    uint32_t wGradActualStart = static_cast<uint32_t>(wGradActualStart_);
    int32_t divisorOverride = static_cast<int32_t>(divisorOverride_);

    uint16_t kH = static_cast<uint16_t>(kernelH_);
    uint16_t kW = static_cast<uint16_t>(kernelW_);
    uint16_t padH = static_cast<uint16_t>(padH_);
    uint16_t padW = static_cast<uint16_t>(padW_);
    uint32_t strideH = static_cast<uint32_t>(strideH_);
    uint32_t strideW = static_cast<uint32_t>(strideW_);

    uint16_t hProBatchSize = curHProBatchSize_;
    uint16_t wProBatchSize = curWProBatchSize_;

    uint32_t wFullBatchCount = wGradActual / wProBatchSize;
    uint16_t hFullBatchCount = hGradActual / hProBatchSize;
    uint16_t wRemainTail = wGradActual % wProBatchSize;
    uint32_t whFullBatchCount = wFullBatchCount * hFullBatchCount;

    uint16_t highConcurrentCount = V_REG_SIZE / (whFullBatchCount * sizeof(float));

    uint16_t highBlockConcurrentCount = highAxisActual / highConcurrentCount;
    uint16_t highBlockRemainTail = highAxisActual - highBlockConcurrentCount * highConcurrentCount;

    uint16_t hRemainTail = hGradActual - hFullBatchCount * hProBatchSize;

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
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;

        GenInitial3DIndices(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndex, wProBatchSize, hProBatchSize, wGradAligned,
            wFullBatchCount, hFullBatchCount, hGradActual);
        Gen3DIndexOne(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initial3DRegIndexOne, hProBatchSize, wGradAligned, hFullBatchCount,
            hGradActual);

        GenInitial2DIndices(
            (AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndex, wProBatchSize, hGradActual, wGradAligned,
            wFullBatchCount);
        Gen2DIndexOne((AscendC::MicroAPI::RegTensor<int32_t>&)initial2DRegIndexOne, hGradActual, wGradAligned);

        AscendC::MicroAPI::MaskReg allMask =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::DataCopy(helpAddr, initial3DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + V_REG_SIZE / sizeof(uint32_t), initial3DRegIndexOne, allMask);
        AscendC::MicroAPI::DataCopy(helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndex, allMask);
        AscendC::MicroAPI::DataCopy(
            helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t), initial2DRegIndexOne, allMask);
    }

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdxOne;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial2DRegWIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

        GenGatterIndex3D<T3, Trait>(initial3DRegWIdx, 0, whFullBatchCount, 0, wFullBatchCount, wProBatchSize);
        GenGatterIndex3D<T3, Trait>(initial3DRegHIdx, 0, whFullBatchCount, hProBatchSize, wFullBatchCount, 0);
        GenGatterIndex2D<T3, Trait>(initial3DRegHIdxOne, 0, hFullBatchCount, hProBatchSize);
        GenGatterIndex2D<T3, Trait>(initial2DRegWIdx, 0, wFullBatchCount, wProBatchSize);

        AscendC::MicroAPI::MaskReg allMaskT3 =
            AscendC::MicroAPI::CreateMask<T3, AscendC::MicroAPI::MaskPattern::ALL, Trait>();
        uint32_t offset = INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t);
        AscendC::MicroAPI::DataCopy(helpAddr + offset, initial3DRegWIdx, allMaskT3);
        AscendC::MicroAPI::DataCopy(
            helpAddr + offset + INDEX_TWO * V_REG_SIZE / sizeof(T3), initial3DRegHIdx, allMaskT3);
        AscendC::MicroAPI::DataCopy(
            helpAddr + offset + INDEX_TWO * INDEX_TWO * V_REG_SIZE / sizeof(T3), initial3DRegHIdxOne, allMaskT3);
        AscendC::MicroAPI::DataCopy(
            helpAddr + offset + INDEX_THREE * INDEX_TWO * V_REG_SIZE / sizeof(T3), initial2DRegWIdx, allMaskT3);
    }

    for (uint16_t highBlockIdx = 0; highBlockIdx < highBlockConcurrentCount; ++highBlockIdx) {
        uint32_t highGradOffset = highBlockIdx * highConcurrentCount * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highBlockIdx * highConcurrentCount * hOutputActual * wOutputAligned;
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
            AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
            AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
            if constexpr (IS_CHECK_RANGE == 1) {
                AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
                AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
                AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
            }

            AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
            AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
            AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
            AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
            AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdxOne;
            AscendC::MicroAPI::RegTensor<T3, Trait> initial2DRegWIdx;
            AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
            AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

            AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr);
            AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));
            AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));
            AscendC::MicroAPI::DataCopy(initial2DRegIndexOne, helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t));

            uint32_t offset = INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t);
            AscendC::MicroAPI::DataCopy(initial3DRegWIdx, helpAddr + offset);
            AscendC::MicroAPI::DataCopy(initial3DRegHIdx, helpAddr + offset + INDEX_TWO * V_REG_SIZE / sizeof(T3));
            AscendC::MicroAPI::DataCopy(
                initial3DRegHIdxOne, helpAddr + offset + INDEX_TWO * INDEX_TWO * V_REG_SIZE / sizeof(T3));
            AscendC::MicroAPI::DataCopy(
                initial2DRegWIdx, helpAddr + offset + INDEX_THREE * INDEX_TWO * V_REG_SIZE / sizeof(T3));

            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
                // 整batch
                T3 hGradOffset = hProBatchIdx + hGradActualStart;
                ComputeOutRegStart<T3, Trait>(outHStart, initial3DRegHIdx, hGradOffset, strideH);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wGradActualStart;
                    uint32_t offset = (wBatchIdx + hProBatchIdx * wGradAligned + highGradOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);

                    ComputeOutRegStart<T3, Trait>(outWStart, initial3DRegWIdx, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask0);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask0, wOutputAligned, highOutputOffset,
                        zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }

                // 尾段零散点
                ComputeOutRegStart<T3, Trait>(outHStart, initial3DRegHIdxOne, hGradOffset, strideH);
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                    uint32_t offset =
                        (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradAligned + highGradOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);

                    AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask1);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask1, wOutputAligned, highOutputOffset,
                        zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }
            }

            // hRemainTail
            for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
                T3 hGradOffset = hProBatchIdx + hProBatchSize * hFullBatchCount + hGradActualStart;
                AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
                // 整batch
                for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wGradActualStart;
                    uint32_t offset =
                        (wBatchIdx + (hProBatchSize * hFullBatchCount + hProBatchIdx) * wGradAligned + highGradOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);

                    ComputeOutRegStart<T3, Trait>(outWStart, initial2DRegWIdx, wGradOffset, strideW);
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask2);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask2, wOutputAligned, highOutputOffset,
                        zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }

                // 尾段零散点
                for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                    T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                    uint32_t offset =
                        (wBatchIdx + wProBatchSize * wFullBatchCount +
                         (hProBatchSize * hFullBatchCount + hProBatchIdx) * wGradAligned + highGradOffset);
                    AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);

                    AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                    ComputeOutWHIndex<T3, IS_PAD, Trait>(
                        wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask3);
                    DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                        yAddr, gradAddr, parallelRegIndex, mask3, wOutputAligned, highOutputOffset,
                        zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
                }
            }
        }
    }

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
        }

        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial3DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
        AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
        AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegWIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> initial3DRegHIdxOne;
        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::DataCopy(initial3DRegIndex, helpAddr);
        AscendC::MicroAPI::DataCopy(initial3DRegIndexOne, helpAddr + V_REG_SIZE / sizeof(uint32_t));

        uint32_t offset = INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t);
        AscendC::MicroAPI::DataCopy(initial3DRegWIdx, helpAddr + offset);
        AscendC::MicroAPI::DataCopy(initial3DRegHIdx, helpAddr + offset + INDEX_TWO * V_REG_SIZE / sizeof(T3));
        AscendC::MicroAPI::DataCopy(
            initial3DRegHIdxOne, helpAddr + offset + INDEX_TWO * INDEX_TWO * V_REG_SIZE / sizeof(T3));

        // highBlockRemainTail
        uint32_t highGradOffset = highBlockConcurrentCount * highConcurrentCount * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highBlockConcurrentCount * highConcurrentCount * hOutputActual * wOutputAligned;
        // 整H batch
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hProBatchSize; hProBatchIdx++) {
            // 整batch
            T3 hGradOffset = hProBatchIdx + hGradActualStart;
            ComputeOutRegStart<T3, Trait>(outHStart, initial3DRegHIdx, hGradOffset, strideH);
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                T3 wGradOffset = wBatchIdx + wGradActualStart;
                uint32_t offset = (wBatchIdx + hProBatchIdx * wGradAligned + highGradOffset);
                AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndex, offset, allMaskU32);

                ComputeOutRegStart<T3, Trait>(outWStart, initial3DRegWIdx, wGradOffset, strideW);
                ComputeOutWHIndex<T3, IS_PAD, Trait>(
                    wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask4);
                DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                    yAddr, gradAddr, parallelRegIndex, mask4, wOutputAligned, highOutputOffset,
                    zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
            }

            // 尾段零散点
            ComputeOutRegStart<T3, Trait>(outHStart, initial3DRegHIdxOne, hGradOffset, strideH);
            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                uint32_t offset =
                    (wBatchIdx + wProBatchSize * wFullBatchCount + hProBatchIdx * wGradAligned + highGradOffset);
                AscendC::MicroAPI::Adds(parallelRegIndex, initial3DRegIndexOne, offset, allMaskU32);

                AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                ComputeOutWHIndex<T3, IS_PAD, Trait>(
                    wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask5);
                DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                    yAddr, gradAddr, parallelRegIndex, mask5, wOutputAligned, highOutputOffset,
                    zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
            }
        }
    }

    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int32_t> zeroConstReg;
        AscendC::MicroAPI::RegTensor<int32_t> wMaxReg;
        AscendC::MicroAPI::RegTensor<int32_t> hMaxReg;
        if constexpr (IS_CHECK_RANGE == 1) {
            AscendC::MicroAPI::Duplicate(zeroConstReg, int32_t(0));
            AscendC::MicroAPI::Duplicate(wMaxReg, int32_t(wOutputActual));
            AscendC::MicroAPI::Duplicate(hMaxReg, int32_t(hOutputActual));
        }

        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndex;
        AscendC::MicroAPI::RegTensor<uint32_t> initial2DRegIndexOne;
        AscendC::MicroAPI::RegTensor<uint32_t> parallelRegIndex;
        AscendC::MicroAPI::RegTensor<int32_t> wIndexReg;
        AscendC::MicroAPI::RegTensor<int32_t> hIndexReg;

        AscendC::MicroAPI::RegTensor<T3, Trait> initial2DRegWIdx;
        AscendC::MicroAPI::RegTensor<T3, Trait> outWStart;
        AscendC::MicroAPI::RegTensor<T3, Trait> outHStart;

        AscendC::MicroAPI::MaskReg allMaskU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::DataCopy(initial2DRegIndex, helpAddr + INDEX_TWO * V_REG_SIZE / sizeof(uint32_t));
        AscendC::MicroAPI::DataCopy(initial2DRegIndexOne, helpAddr + INDEX_THREE * V_REG_SIZE / sizeof(uint32_t));

        uint32_t offset = INDEX_FOUR * V_REG_SIZE / sizeof(uint32_t);
        AscendC::MicroAPI::DataCopy(
            initial2DRegWIdx, helpAddr + offset + INDEX_THREE * INDEX_TWO * V_REG_SIZE / sizeof(T3));

        // highBlockRemainTail
        uint32_t highGradOffset = highBlockConcurrentCount * highConcurrentCount * hGradActual * wGradAligned;
        uint32_t highOutputOffset = highBlockConcurrentCount * highConcurrentCount * hOutputActual * wOutputAligned;
        // hRemainTail
        for (uint16_t hProBatchIdx = 0; hProBatchIdx < hRemainTail; hProBatchIdx++) {
            T3 hGradOffset = hProBatchIdx + hProBatchSize * hFullBatchCount + hGradActualStart;
            AscendC::MicroAPI::Duplicate(outHStart, T3(hGradOffset * strideH));
            // 整batch
            for (uint16_t wBatchIdx = 0; wBatchIdx < wProBatchSize; wBatchIdx++) {
                T3 wGradOffset = wBatchIdx + wGradActualStart;
                uint32_t offset =
                    (wBatchIdx + (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradAligned + highGradOffset);
                AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndex, offset, allMaskU32);

                ComputeOutRegStart<T3, Trait>(outWStart, initial2DRegWIdx, wGradOffset, strideW);
                ComputeOutWHIndex<T3, IS_PAD, Trait>(
                    wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask6);
                DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                    yAddr, gradAddr, parallelRegIndex, mask6, wOutputAligned, highOutputOffset,
                    zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
            }

            // 尾段零散点
            for (uint16_t wBatchIdx = 0; wBatchIdx < wRemainTail; wBatchIdx++) {
                T3 wGradOffset = wBatchIdx + wProBatchSize * wFullBatchCount + wGradActualStart;
                uint32_t offset =
                    (wBatchIdx + wProBatchSize * wFullBatchCount +
                     (hFullBatchCount * hProBatchSize + hProBatchIdx) * wGradAligned + highGradOffset);
                AscendC::MicroAPI::Adds(parallelRegIndex, initial2DRegIndexOne, offset, allMaskU32);

                AscendC::MicroAPI::Duplicate(outWStart, T3(wGradOffset * strideW));
                ComputeOutWHIndex<T3, IS_PAD, Trait>(
                    wIndexReg, hIndexReg, outWStart, outHStart, curWIndex, curHIndex, padH, padW, mask7);
                DoSingleNCNchw<T1, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>(
                    yAddr, gradAddr, parallelRegIndex, mask7, wOutputAligned, highOutputOffset,
                    zeroConstReg, wMaxReg, hMaxReg, kH, kW, divisorOverride, wIndexReg, hIndexReg);
            }
        }
    }
}

template <typename T1, typename T3, const uint32_t IS_PAD, const uint32_t HAS_DIVISOR, const uint32_t IS_CHECK_RANGE, const uint32_t COUNT_PAD>
__aicore__ inline void AvgPoolV2GradNCHWKernel<T1, T3, IS_PAD, HAS_DIVISOR, IS_CHECK_RANGE, COUNT_PAD>::CopyOut()
{
    LocalTensor<T1> yLocal = outputQue_.DeQue<T1>();

    int64_t outputPlaneSize = hOutput_ * wOutput_;
    int64_t highOutputAxisOffset = highAxisIndex_ * highAxisInner_ * outputPlaneSize;
    int64_t hOutputAxisOffset = hAxisIndex_ * hOutputInner_ * wOutput_;
    int64_t wOutputAxisOffset = wAxisIndex_ * wOutputInner_;
    int64_t outputGmOffset = highOutputAxisOffset + hOutputAxisOffset + wOutputAxisOffset;

    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = highAxisActual_;
    loopModeParamsT1.loop2Size = 1;
    loopModeParamsT1.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T1);
    loopModeParamsT1.loop2SrcStride = 0;
    loopModeParamsT1.loop1DstStride = hOutput_ * wOutput_ * sizeof(T1);
    loopModeParamsT1.loop2DstStride = 0;

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(hOutputActual_), static_cast<uint32_t>(wOutputActual_ * sizeof(T1)),
        static_cast<uint32_t>(0), static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T1)),
        static_cast<uint32_t>(0)};

    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT1);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}
} // namespace AvgPoolV2GradNCHWNameSpace
#endif // AVG_POOL_V2_GRAD_NCHW_KERNEL_H_
