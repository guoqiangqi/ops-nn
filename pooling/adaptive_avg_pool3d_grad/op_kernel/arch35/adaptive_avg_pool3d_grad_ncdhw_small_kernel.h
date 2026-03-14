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
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel_impl.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool3d_grad_struct.h"

namespace AdaptiveAvgPool3dGradOp {
using namespace AscendC;
using namespace ops;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint64_t TRANS_ADDR_LEN = 16;
constexpr uint64_t TRANS_LEN_B32 = 8;
using COMPUTE_TYPE = float;

template<typename T>
__aicore__ inline T GetStartFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return (idx * sizeA) / sizeB;
}

template<typename T>
__aicore__ inline T GetEndFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return ((idx + 1) * sizeA + sizeB - 1) / sizeB;
}

constexpr AscendC::MicroAPI::CastTrait castTraitI32TF32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::MicroAPI::CastTrait castTraitI64TF32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::MicroAPI::CastTrait castTraitTF32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

template <typename T, typename INDEX>
class AdaptiveAvgPool3dGradNCDHWSmallKernel {
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() {}

    __aicore__ inline void Init(
        GM_ADDR grad, GM_ADDR dx, TPipe& pipeIn,
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void Process();
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void ScalarCompute(int64_t loopNum);

    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();

    __aicore__ inline void InitOutputLocal(LocalTensor<COMPUTE_TYPE>& outputLocal);

    __aicore__ inline void TransposeB16(
        LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum);

    template <typename I>
    __aicore__ inline void TransposeB32(
        LocalTensor<I> xLocalTrans, LocalTensor<I> xLocal, uint32_t rowNum, uint32_t colNum);

    __aicore__ inline void TransInput();

    __aicore__ inline void BuildOutputLocalIndex(
        AscendC::MicroAPI::RegTensor<int32_t>& localIdx,
        uint32_t baseOffset,
        uint32_t planeStride,
        AscendC::MicroAPI::MaskReg& pregU32);

    __aicore__ inline void ScatterCopyLocalReg2Ub(
        AscendC::MicroAPI::RegTensor<int32_t>& localIdx,
        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& valueReg,
        __local_mem__ COMPUTE_TYPE* localAddr,
        AscendC::MicroAPI::MaskReg& pregU32);

    __aicore__ inline void LoadGradRowToReg(
        __local_mem__ T* gradTransAddr,
        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradRowValue,
        uint32_t rowBase,
        AscendC::MicroAPI::MaskReg& pregU32,
        AscendC::MicroAPI::MaskReg& pregIndex);

    __aicore__ inline void ScaleGradRow(
        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradRowValue,
        INDEX kernelSizeValue,
        AscendC::MicroAPI::MaskReg& pregU32,
        AscendC::MicroAPI::MaskReg& pregIndex);

    __aicore__ inline void ComputePerOutput(
        __local_mem__ T* gradTransAddr,
        __local_mem__ COMPUTE_TYPE* outAddr);

    __aicore__ inline void ComputeOneOutputValue(
        __local_mem__ T* gradTransAddr,
        __local_mem__ COMPUTE_TYPE* outAddr,
        INDEX odGlobal, INDEX ohGlobal, INDEX owGlobal,
        uint32_t rowBaseOut);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> gradTransQue_;

    GlobalTensor<T> gradGm_;
    GlobalTensor<T> dxGm_;

    uint32_t blockIdx_ = 0;

    // 语义：
    // dInput/hInput/wInput   -> grad 空间（小）
    // dOutput/hOutput/wOutput-> x_grad 空间（大）
    int64_t dInput_ = 1;
    int64_t hInput_ = 1;
    int64_t wInput_ = 1;

    int64_t dOutput_ = 1;
    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;

    int64_t highAxisInner_ = 1;
    int64_t highAxisTail_ = 1;
    int64_t highAxisOuter_ = 1;
    int64_t highAxisActual_ = 1;
    int64_t highAxisStart_ = 0;

    int64_t dOutputInner_ = 1;
    int64_t dOutputTail_ = 1;
    int64_t dOutputOuter_ = 1;
    int64_t dOutputActual_ = 1;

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

    int64_t outputBufferSize_ = 1;    // x_grad tile, float
    int64_t gradBufferSize_ = 1;      // grad tile, T
    int64_t avgValueBufferSize_ = 1;  // grad trans tile, T

    int64_t highAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    int64_t dInputStart_ = 0;
    int64_t hInputStart_ = 0;
    int64_t wInputStart_ = 0;

    int64_t dInputEnd_ = 0;
    int64_t hInputEnd_ = 0;
    int64_t wInputEnd_ = 0;

    int64_t dInputActual_ = 0;
    int64_t hInputActual_ = 0;
    int64_t wInputActual_ = 0;
    int64_t wInputAligned_ = 0;

    int64_t dOutputStart_ = 0;
    int64_t hOutputStart_ = 0;
    int64_t wOutputStart_ = 0;

    int64_t gradPlaneSizeAligned_ = 0;
    int64_t outPlaneSizeAligned_ = 0;

    uint32_t vlNum_ = 0;
    uint32_t ubBlockSize_ = 0;
    uint32_t ubAlignNum_ = 0;
};

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ParseTilingData(
    const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    dInput_ = tilingData.dInput;
    hInput_ = tilingData.hInput;
    wInput_ = tilingData.wInput;

    dOutput_ = tilingData.dOutput;
    hOutput_ = tilingData.hOutput;
    wOutput_ = tilingData.wOutput;

    highAxisInner_ = tilingData.highAxisInner;
    highAxisTail_ = tilingData.highAxisTail;
    highAxisOuter_ = tilingData.highAxisOuter;

    dOutputInner_ = tilingData.dOutputInner;
    dOutputTail_ = tilingData.dOutputTail;
    dOutputOuter_ = tilingData.dOutputOuter;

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
    avgValueBufferSize_ = tilingData.avgValueBufferSize;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Init(
    GM_ADDR grad, GM_ADDR dx, TPipe& pipeIn,
    const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    if (GetBlockIdx() >= usedCoreNum_) {
        return;
    }

    blockIdx_ = GetBlockIdx();
    vlNum_ = platform::GetVRegSize() / sizeof(T);
    ubBlockSize_ = platform::GetUbBlockSize();
    ubAlignNum_ = ubBlockSize_ / sizeof(T);

    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradGm_.SetGlobalBuffer((__gm__ T*)grad);
    dxGm_.SetGlobalBuffer((__gm__ T*)dx);

    pipe_ = pipeIn;
    pipe_.InitBuffer(gradQue_, BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(gradTransQue_, BUFFER_NUM, avgValueBufferSize_);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;

    highAxisIndex_ = baseBlockIdx / (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = (highAxisIndex_ == (highAxisOuter_ - 1)) ? highAxisTail_ : highAxisInner_;
    highAxisStart_ = highAxisIndex_ * highAxisInner_;

    int64_t tempTail = baseBlockIdx % (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    dAxisIndex_ = tempTail / (hOutputOuter_ * wOutputOuter_);
    dOutputActual_ = (dAxisIndex_ == (dOutputOuter_ - 1)) ? dOutputTail_ : dOutputInner_;

    int64_t tempTail2 = tempTail % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempTail2 / wOutputOuter_;
    hOutputActual_ = (hAxisIndex_ == (hOutputOuter_ - 1)) ? hOutputTail_ : hOutputInner_;

    wAxisIndex_ = tempTail2 % wOutputOuter_;
    wOutputActual_ = (wAxisIndex_ == (wOutputOuter_ - 1)) ? wOutputTail_ : wOutputInner_;

    dOutputStart_ = dAxisIndex_ * dOutputInner_;
    hOutputStart_ = hAxisIndex_ * hOutputInner_;
    wOutputStart_ = wAxisIndex_ * wOutputInner_;

    dInputStart_ = GetStartFromOutputInputSize<int64_t>(dOutputStart_, dInput_, dOutput_);
    hInputStart_ = GetStartFromOutputInputSize<int64_t>(hOutputStart_, hInput_, hOutput_);
    wInputStart_ = GetStartFromOutputInputSize<int64_t>(wOutputStart_, wInput_, wOutput_);

    dInputEnd_ = GetEndFromOutputInputSize<int64_t>(dOutputStart_ + dOutputActual_ - 1, dInput_, dOutput_);
    hInputEnd_ = GetEndFromOutputInputSize<int64_t>(hOutputStart_ + hOutputActual_ - 1, hInput_, hOutput_);
    wInputEnd_ = GetEndFromOutputInputSize<int64_t>(wOutputStart_ + wOutputActual_ - 1, wInput_, wOutput_);

    dInputActual_ = dInputEnd_ - dInputStart_;
    hInputActual_ = hInputEnd_ - hInputStart_;
    wInputActual_ = wInputEnd_ - wInputStart_;

    wInputAligned_ = CeilAlign(static_cast<uint64_t>(wInputActual_), static_cast<uint64_t>(ubAlignNum_));
    wOutputAligned_ = CeilAlign(static_cast<uint64_t>(wOutputActual_), static_cast<uint64_t>(ubAlignNum_));

    gradPlaneSizeAligned_ = dInputActual_ * hInputActual_ * wInputAligned_;
    outPlaneSizeAligned_ = dOutputActual_ * hOutputActual_ * wOutputAligned_;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyIn()
{
    LocalTensor<T> gradLocal = gradQue_.AllocTensor<T>();

    // 整个 grad buffer 全清零，tail lane / pad 区全部保持 0
    Duplicate(gradLocal, static_cast<T>(0), gradBufferSize_ / sizeof(T));

    int64_t gradPlaneSize = dInput_ * hInput_ * wInput_;
    int64_t gradGmOffset =
        highAxisStart_ * gradPlaneSize +
        dInputStart_ * hInput_ * wInput_ +
        hInputStart_ * wInput_ +
        wInputStart_;

    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hInputActual_),
        static_cast<uint32_t>(wInputActual_ * sizeof(T)),
        static_cast<uint32_t>((wInput_ - wInputActual_) * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dInputActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = hInput_ * wInput_ * sizeof(T);
    loopModeParams.loop2SrcStride = dInput_ * hInput_ * wInput_ * sizeof(T);
    loopModeParams.loop1DstStride = hInputActual_ * wInputAligned_ * sizeof(T);
    loopModeParams.loop2DstStride = dInputActual_ * hInputActual_ * wInputAligned_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(gradLocal, gradGm_[gradGmOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    gradQue_.EnQue(gradLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::InitOutputLocal(
    LocalTensor<COMPUTE_TYPE>& outputLocal)
{
    // 整个 output buffer 全清零，更稳
    Duplicate(outputLocal, COMPUTE_TYPE(0), outputBufferSize_ / sizeof(COMPUTE_TYPE));
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB16(
    LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = ubAlignNum_;
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;
        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(xLocalTrans[i * rowNum].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < static_cast<int32_t>(rowNum / TRANS_ADDR_LEN); rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] =
                    static_cast<uint64_t>(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
template <typename I>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB32(
    LocalTensor<I> xLocalTrans, LocalTensor<I> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    uint64_t transPoseAlign = ubBlockSize_ / sizeof(I);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(I) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(xLocalTrans[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(xLocalTrans[i * rowNum + transPoseAlign].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<I>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < static_cast<int32_t>(rowNum / TRANS_ADDR_LEN); rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
                dstList[i * 2] =
                    static_cast<uint64_t>(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<I>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransInput()
{
    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();
    LocalTensor<T> gradTransLocal = gradTransQue_.AllocTensor<T>();

    // 先清零整个 trans buffer，避免 tail 之外残留
    Duplicate(gradTransLocal, static_cast<T>(0), avgValueBufferSize_ / sizeof(T));

    // transpose 仍按 highAxisInner_ 做，tail lane 在 CopyIn 阶段已被 zero-pad
    if constexpr (IsSameType<T, float>::value) {
        TransposeB32<T>(gradTransLocal, gradLocal, highAxisInner_, gradPlaneSizeAligned_);
    } else {
        TransposeB16(gradTransLocal, gradLocal, highAxisInner_, gradPlaneSizeAligned_);
    }

    gradQue_.FreeTensor(gradLocal);
    gradTransQue_.EnQue(gradTransLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::BuildOutputLocalIndex(
    AscendC::MicroAPI::RegTensor<int32_t>& localIdx,
    uint32_t baseOffset,
    uint32_t planeStride,
    AscendC::MicroAPI::MaskReg& pregU32)
{
    AscendC::MicroAPI::Arange(localIdx, int32_t(0));
    AscendC::MicroAPI::RegTensor<int32_t> strideReg;
    AscendC::MicroAPI::Duplicate(strideReg, static_cast<int32_t>(planeStride));
    AscendC::MicroAPI::Mul(localIdx, localIdx, strideReg, pregU32);
    AscendC::MicroAPI::Adds(localIdx, localIdx, static_cast<int32_t>(baseOffset), pregU32);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScatterCopyLocalReg2Ub(
    AscendC::MicroAPI::RegTensor<int32_t>& localIdx,
    AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& valueReg,
    __local_mem__ COMPUTE_TYPE* localAddr,
    AscendC::MicroAPI::MaskReg& pregU32)
{
    AscendC::MicroAPI::DataCopyScatter(
        localAddr,
        valueReg,
        (AscendC::MicroAPI::RegTensor<uint32_t>&)localIdx,
        pregU32);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::LoadGradRowToReg(
    __local_mem__ T* gradTransAddr,
    AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradRowValue,
    uint32_t rowBase,
    AscendC::MicroAPI::MaskReg& pregU32,
    AscendC::MicroAPI::MaskReg& pregIndex)
{
    uint32_t srcOffset = rowBase * highAxisInner_;

    if constexpr (std::is_same<T, bfloat16_t>::value || std::is_same<T, half>::value) {
        AscendC::MicroAPI::RegTensor<T> gradRowRegT;
        AscendC::MicroAPI::DataCopy(gradRowRegT, gradTransAddr + srcOffset, pregIndex);
        AscendC::MicroAPI::Cast<COMPUTE_TYPE, T, castTraitTF32>(gradRowValue, gradRowRegT, pregU32);
    } else {
        AscendC::MicroAPI::DataCopy(
            gradRowValue,
            reinterpret_cast<__local_mem__ COMPUTE_TYPE*>(gradTransAddr) + srcOffset,
            pregU32);
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScaleGradRow(
    AscendC::MicroAPI::RegTensor<COMPUTE_TYPE>& gradRowValue,
    INDEX kernelSizeValue,
    AscendC::MicroAPI::MaskReg& pregU32,
    AscendC::MicroAPI::MaskReg& pregIndex)
{
    if constexpr (std::is_same<INDEX, int64_t>::value) {
        AscendC::MicroAPI::RegTensor<INDEX> kernelSize;
        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> kernelSizeF32;
        AscendC::MicroAPI::Duplicate(kernelSize, kernelSizeValue);
        AscendC::MicroAPI::Cast<COMPUTE_TYPE, INDEX, castTraitI64TF32>(kernelSizeF32, kernelSize, pregIndex);
        AscendC::MicroAPI::Div(gradRowValue, gradRowValue, kernelSizeF32, pregU32);
    } else {
        AscendC::MicroAPI::RegTensor<INDEX> kernelSize;
        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> kernelSizeF32;
        AscendC::MicroAPI::Duplicate(kernelSize, kernelSizeValue);
        AscendC::MicroAPI::Cast<COMPUTE_TYPE, INDEX, castTraitI32TF32>(kernelSizeF32, kernelSize, pregIndex);
        AscendC::MicroAPI::Div(gradRowValue, gradRowValue, kernelSizeF32, pregU32);
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ComputeOneOutputValue(
    __local_mem__ T* gradTransAddr,
    __local_mem__ COMPUTE_TYPE* outAddr,
    INDEX odGlobal, INDEX ohGlobal, INDEX owGlobal,
    uint32_t rowBaseOut)
{
    __VEC_SCOPE__ {
        // 这里继续使用 full mask。
        // tail lane 在 CopyIn + TransInput 阶段已保证为 0，
        // 所以结果正确且更稳，不依赖不同平台上的动态 mask API。
        AscendC::MicroAPI::MaskReg pregU32 =
            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
        AscendC::MicroAPI::MaskReg pregIndex =
            AscendC::MicroAPI::CreateMask<INDEX, AscendC::MicroAPI::MaskPattern::ALL>();

        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> sumValue;
        AscendC::MicroAPI::Duplicate(sumValue, COMPUTE_TYPE(0));

        for (INDEX gd = 0; gd < static_cast<INDEX>(dInputActual_); ++gd) {
            INDEX gdGlobal = static_cast<INDEX>(dInputStart_) + gd;
            INDEX xdSt = GetStartFromOutputInputSize<INDEX>(
                gdGlobal, static_cast<INDEX>(dOutput_), static_cast<INDEX>(dInput_));
            INDEX xdEd = GetEndFromOutputInputSize<INDEX>(
                gdGlobal, static_cast<INDEX>(dOutput_), static_cast<INDEX>(dInput_));
            if (!(odGlobal >= xdSt && odGlobal < xdEd)) {
                continue;
            }

            for (INDEX gh = 0; gh < static_cast<INDEX>(hInputActual_); ++gh) {
                INDEX ghGlobal = static_cast<INDEX>(hInputStart_) + gh;
                INDEX xhSt = GetStartFromOutputInputSize<INDEX>(
                    ghGlobal, static_cast<INDEX>(hOutput_), static_cast<INDEX>(hInput_));
                INDEX xhEd = GetEndFromOutputInputSize<INDEX>(
                    ghGlobal, static_cast<INDEX>(hOutput_), static_cast<INDEX>(hInput_));
                if (!(ohGlobal >= xhSt && ohGlobal < xhEd)) {
                    continue;
                }

                for (INDEX gw = 0; gw < static_cast<INDEX>(wInputActual_); ++gw) {
                    INDEX gwGlobal = static_cast<INDEX>(wInputStart_) + gw;
                    INDEX xwSt = GetStartFromOutputInputSize<INDEX>(
                        gwGlobal, static_cast<INDEX>(wOutput_), static_cast<INDEX>(wInput_));
                    INDEX xwEd = GetEndFromOutputInputSize<INDEX>(
                        gwGlobal, static_cast<INDEX>(wOutput_), static_cast<INDEX>(wInput_));
                    if (!(owGlobal >= xwSt && owGlobal < xwEd)) {
                        continue;
                    }

                    INDEX kernelSizeValue = (xdEd - xdSt) * (xhEd - xhSt) * (xwEd - xwSt);
                    uint32_t rowBaseGrad = static_cast<uint32_t>(
                        (gd * hInputActual_ + gh) * wInputAligned_ + gw);

                    AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> gradRowValue;
                    LoadGradRowToReg(gradTransAddr, gradRowValue, rowBaseGrad, pregU32, pregIndex);
                    ScaleGradRow(gradRowValue, kernelSizeValue, pregU32, pregIndex);
                    AscendC::MicroAPI::Add(sumValue, sumValue, gradRowValue, pregU32);
                }
            }
        }

        uint32_t baseOffset = rowBaseOut;
        uint32_t planeStride = static_cast<uint32_t>(outPlaneSizeAligned_);
        AscendC::MicroAPI::RegTensor<int32_t> localIdx;
        BuildOutputLocalIndex(localIdx, baseOffset, planeStride, pregU32);
        ScatterCopyLocalReg2Ub(localIdx, sumValue, outAddr, pregU32);
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ComputePerOutput(
    __local_mem__ T* gradTransAddr,
    __local_mem__ COMPUTE_TYPE* outAddr)
{
    for (int64_t od = 0; od < dOutputActual_; ++od) {
        INDEX odGlobal = static_cast<INDEX>(dOutputStart_ + od);
        for (int64_t oh = 0; oh < hOutputActual_; ++oh) {
            INDEX ohGlobal = static_cast<INDEX>(hOutputStart_ + oh);
            for (int64_t ow = 0; ow < wOutputActual_; ++ow) {
                INDEX owGlobal = static_cast<INDEX>(wOutputStart_ + ow);
                uint32_t rowBaseOut = static_cast<uint32_t>(
                    (od * hOutputActual_ + oh) * wOutputAligned_ + ow);
                ComputeOneOutputValue(gradTransAddr, outAddr, odGlobal, ohGlobal, owGlobal, rowBaseOut);
            }
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Compute()
{
    LocalTensor<COMPUTE_TYPE> outputLocal = outputQue_.AllocTensor<COMPUTE_TYPE>();
    InitOutputLocal(outputLocal);

    TransInput();
    LocalTensor<T> gradTransLocal = gradTransQue_.DeQue<T>();

    __local_mem__ COMPUTE_TYPE* outAddr = (__local_mem__ COMPUTE_TYPE*)outputLocal.GetPhyAddr();
    __local_mem__ T* gradTransAddr = (__local_mem__ T*)gradTransLocal.GetPhyAddr();

    ComputePerOutput(gradTransAddr, outAddr);

    // 整个 output buffer 按 fp32 元素数 cast，避免 tail 之外残留未定义
    int64_t outCount = outputBufferSize_ / sizeof(COMPUTE_TYPE);
    if constexpr (std::negation<std::is_same<T, COMPUTE_TYPE>>::value) {
        Cast(outputLocal.ReinterpretCast<T>(), outputLocal, RoundMode::CAST_RINT, outCount);
    }

    outputQue_.EnQue(outputLocal);
    gradTransQue_.FreeTensor(gradTransLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyOut()
{
    LocalTensor<T> dxLocal = outputQue_.DeQue<T>();

    int64_t outputPlaneSize = dOutput_ * hOutput_ * wOutput_;
    int64_t dxGmOffset =
        highAxisStart_ * outputPlaneSize +
        dOutputStart_ * hOutput_ * wOutput_ +
        hOutputStart_ * wOutput_ +
        wOutputStart_;

    DataCopyExtParams copyOutParamT = {
        static_cast<uint16_t>(hOutputActual_),
        static_cast<uint32_t>(wOutputActual_ * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T)),
        static_cast<uint32_t>(0)
    };

    LoopModeParams loopModeParamsT;
    loopModeParamsT.loop1Size = dOutputActual_;
    loopModeParamsT.loop2Size = highAxisActual_;
    loopModeParamsT.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParamsT.loop2SrcStride = dOutputActual_ * hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParamsT.loop1DstStride = hOutput_ * wOutput_ * sizeof(T);
    loopModeParamsT.loop2DstStride = dOutput_ * hOutput_ * wOutput_ * sizeof(T);

    SetLoopModePara(loopModeParamsT, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(dxGm_[dxGmOffset], dxLocal, copyOutParamT);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    outputQue_.FreeTensor(dxLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ProcessPerLoop()
{
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Process()
{
    if (GetBlockIdx() >= usedCoreNum_) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}

}  // namespace AdaptiveAvgPool3dGradOp
#endif