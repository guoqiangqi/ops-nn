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
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "adaptive_avg_pool3d_grad_struct.h"

namespace AdaptiveAvgPool3dGradOp {
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t TRANS_ADDR_LEN = 16;
constexpr uint32_t TRANS_LEN_B32 = 8;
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

template <typename T, typename INDEX>
class AdaptiveAvgPool3dGradNCDHWSmallKernel
{
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() = default;
    __aicore__ inline void Init(
        GM_ADDR gradInput, GM_ADDR y, TPipe& pipeIn,
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);
    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);
    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);

    __aicore__ inline void CopyIn();
    __aicore__ inline void TransInput(LocalTensor<T>& inputTransLocal);
    __aicore__ inline void Compute(LocalTensor<T>& inputTransLocal);
    __aicore__ inline void TransOut(LocalTensor<T>& outputLocal, LocalTensor<T>& outputNcFirstLocal);
    __aicore__ inline void CopyOut();

    __aicore__ inline void TransposeB16(
        LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum);
    template <typename I>
    __aicore__ inline void TransposeB32(
        LocalTensor<I> dst, LocalTensor<I> src, uint32_t rowNum, uint32_t colNum);

    __aicore__ inline void CalcOneInputPointWindow(
        int64_t inD, int64_t inH, int64_t inW,
        int64_t& outDSt, int64_t& outDEd,
        int64_t& outHSt, int64_t& outHEd,
        int64_t& outWSt, int64_t& outWEd,
        int64_t& kernelSize);

    __aicore__ inline void VectorLoadAndDiv(
        __local_mem__ T* srcAddr, __local_mem__ COMPUTE_TYPE* dstAddr,
        int32_t ncReal, int32_t ncAligned, int64_t kernelSize);

    __aicore__ inline void VectorAddToOutput(
        __local_mem__ COMPUTE_TYPE* outAddr, __local_mem__ COMPUTE_TYPE* gradVecAddr,
        int32_t ncReal);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> inputTransBuf_;
    TBuf<QuePosition::VECCALC> outputTransBuf_;

    GlobalTensor<T> gradInputGm_;
    GlobalTensor<T> yGm_;

    uint32_t blockIdx_ = 0;

    int64_t dOutput_ = 1;
    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;

    int64_t dGradInput_ = 1;
    int64_t hGradInput_ = 1;
    int64_t wGradInput_ = 1;

    int64_t highAxisInner_ = 1;
    int64_t highAxisTail_ = 1;
    int64_t highAxisOuter_ = 1;
    int64_t highAxisActual_ = 1;
    int64_t highAxisAligned_ = 1;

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

    int64_t dInputInner_ = 1;
    int64_t hInputInner_ = 1;
    int64_t wInputInner_ = 1;
    int64_t wInputAligned_ = 1;

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t curCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;

    int64_t inputBufferSize_ = 1;
    int64_t inputTransBufferSize_ = 1;
    int64_t outputBufferSize_ = 1;
    int64_t outputTransBufferSize_ = 1;

    int64_t highAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;

    int64_t dStLeftCornerIdx_ = 0;
    int64_t hStLeftCornerIdx_ = 0;
    int64_t wStLeftCornerIdx_ = 0;
    int64_t dEndRightCornerIdx_ = 0;
    int64_t hEndRightCornerIdx_ = 0;
    int64_t wEndRightCornerIdx_ = 0;

    int64_t dGradInputActual_ = 0;
    int64_t hGradInputActual_ = 0;
    int64_t wGradInputActual_ = 0;

    int64_t gradInputPlaneSize_ = 0;

    int64_t highAxisGradInputOffset_ = 0;
    int64_t dAxisGradInputOffset_ = 0;
    int64_t hAxisGradInputOffset_ = 0;
    int64_t wAxisGradInputOffset_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();

    uint32_t ubBlockSize_ = BLOCK_SIZE;
    uint32_t ubAlignNum_ = BLOCK_SIZE / sizeof(T);
    uint32_t vlNum_ = V_REG_SIZE / sizeof(T);
    uint32_t vlNumF32_ = V_REG_SIZE / sizeof(COMPUTE_TYPE);
};

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ParseTilingData(
    const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    dGradInput_ = tilingData.dInput;
    hGradInput_ = tilingData.hInput;
    wGradInput_ = tilingData.wInput;

    dOutput_ = tilingData.dOutput;
    hOutput_ = tilingData.hOutput;
    wOutput_ = tilingData.wOutput;

    highAxisInner_ = tilingData.highAxisInner;
    highAxisTail_ = tilingData.highAxisTail;
    highAxisOuter_ = tilingData.highAxisOuter;
    highAxisAligned_ = tilingData.highAxisAligned;

    dOutputInner_ = tilingData.dOutputInner;
    dOutputTail_ = tilingData.dOutputTail;
    dOutputOuter_ = tilingData.dOutputOuter;

    hOutputInner_ = tilingData.hOutputInner;
    hOutputTail_ = tilingData.hOutputTail;
    hOutputOuter_ = tilingData.hOutputOuter;

    wOutputInner_ = tilingData.wOutputInner;
    wOutputTail_ = tilingData.wOutputTail;
    wOutputOuter_ = tilingData.wOutputOuter;
    wOutputAligned_ = tilingData.wOutputAligned;

    dInputInner_ = tilingData.dInputInner;
    hInputInner_ = tilingData.hInputInner;
    wInputInner_ = tilingData.wInputInner;
    wInputAligned_ = tilingData.wInputAligned;

    normalCoreProcessNum_ = tilingData.normalCoreProcessNum;
    tailCoreProcessNum_ = tilingData.tailCoreProcessNum;
    usedCoreNum_ = tilingData.usedCoreNum;

    inputBufferSize_ = tilingData.inputBufferSize;
    inputTransBufferSize_ = tilingData.inputTransBufferSize;
    outputBufferSize_ = tilingData.outputBufferSize;
    outputTransBufferSize_ = tilingData.outputTransBufferSize;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Init(
    GM_ADDR gradInput, GM_ADDR y, TPipe& pipeIn,
    const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    gradInputPlaneSize_ = dGradInput_ * hGradInput_ * wGradInput_;
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradInputGm_.SetGlobalBuffer((__gm__ T*)gradInput);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    pipe_ = pipeIn;
    pipe_.InitBuffer(inputQue_, BUFFER_NUM, inputBufferSize_);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputTransBufferSize_);
    pipe_.InitBuffer(inputTransBuf_, inputTransBufferSize_);
    pipe_.InitBuffer(outputTransBuf_, outputBufferSize_);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;
    highAxisIndex_ = baseBlockIdx / (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = highAxisIndex_ == (highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_;

    int64_t tempTail = baseBlockIdx % (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    dAxisIndex_ = tempTail / (hOutputOuter_ * wOutputOuter_);
    dOutputActual_ = dAxisIndex_ == (dOutputOuter_ - 1) ? dOutputTail_ : dOutputInner_;

    int64_t tempTail2 = tempTail % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempTail2 / wOutputOuter_;
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;

    wAxisIndex_ = tempTail2 % wOutputOuter_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;

    dStLeftCornerIdx_ = GetStartFromOutputInputSize(dAxisIndex_ * dOutputInner_, dGradInput_, dOutput_);
    hStLeftCornerIdx_ = GetStartFromOutputInputSize(hAxisIndex_ * hOutputInner_, hGradInput_, hOutput_);
    wStLeftCornerIdx_ = GetStartFromOutputInputSize(wAxisIndex_ * wOutputInner_, wGradInput_, wOutput_);

    dEndRightCornerIdx_ =
        GetEndFromOutputInputSize(dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    hEndRightCornerIdx_ =
        GetEndFromOutputInputSize(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    wEndRightCornerIdx_ =
        GetEndFromOutputInputSize(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    dGradInputActual_ = dEndRightCornerIdx_ - dStLeftCornerIdx_;
    hGradInputActual_ = hEndRightCornerIdx_ - hStLeftCornerIdx_;
    wGradInputActual_ = wEndRightCornerIdx_ - wStLeftCornerIdx_;

    highAxisGradInputOffset_ = highAxisIndex_ * highAxisInner_ * gradInputPlaneSize_;
    dAxisGradInputOffset_ = dStLeftCornerIdx_ * hGradInput_ * wGradInput_;
    hAxisGradInputOffset_ = hStLeftCornerIdx_ * wGradInput_;
    wAxisGradInputOffset_ = wStLeftCornerIdx_;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyIn()
{
    LocalTensor<T> gradInputLocal = inputQue_.AllocTensor<T>();
    int64_t gradInputGmOffset =
        highAxisGradInputOffset_ + dAxisGradInputOffset_ + hAxisGradInputOffset_ + wAxisGradInputOffset_;

    MultiCopyLoopInfo<4> loopInfo;
    loopInfo.loopSize[0] = wGradInputActual_;
    loopInfo.loopSize[1] = hGradInputActual_;
    loopInfo.loopSize[2] = dGradInputActual_;
    loopInfo.loopSize[3] = highAxisActual_;

    loopInfo.loopSrcStride[0] = 1;
    loopInfo.loopSrcStride[1] = wGradInput_;
    loopInfo.loopSrcStride[2] = wGradInput_ * hGradInput_;
    loopInfo.loopSrcStride[3] = wGradInput_ * hGradInput_ * dGradInput_;

    loopInfo.loopDstStride[0] = 1;
    loopInfo.loopDstStride[1] = wInputAligned_;
    loopInfo.loopDstStride[2] = hGradInputActual_ * wInputAligned_;
    loopInfo.loopDstStride[3] = dGradInputActual_ * hGradInputActual_ * wInputAligned_;

    static constexpr MultiCopyConfig config = {false};
    MultiCopyParams<T, 4> paramsMain = {loopInfo};
    DataCopy<T, 4, config>(gradInputLocal, gradInputGm_[gradInputGmOffset], paramsMain);
    inputQue_.EnQue(gradInputLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB16(
    LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum)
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
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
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
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(src[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] =
                    static_cast<uint64_t>(dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
template <typename I>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB32(
    LocalTensor<I> dst, LocalTensor<I> src, uint32_t rowNum, uint32_t colNum)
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
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dst[i * rowNum + transPoseAlign].GetPhyAddr());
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
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(src[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
                dstList[i * 2] =
                    static_cast<uint64_t>(dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] =
                    static_cast<uint64_t>(dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<I>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransInput(LocalTensor<T>& inputTransLocal)
{
    LocalTensor<T> gradInputLocal = inputQue_.DeQue<T>();

    int64_t rowNum = Ops::Base::CeilAlign(
        dGradInputActual_ * hGradInputActual_ * wInputAligned_, static_cast<int64_t>(TRANS_ADDR_LEN));
    int64_t colNum = Ops::Base::CeilAlign(
        highAxisActual_, static_cast<int64_t>(ubBlockSize_ / sizeof(T)));

    if constexpr (std::is_same<T, float>::value) {
        TransposeB32<T>(inputTransLocal, gradInputLocal, rowNum, colNum);
    } else {
        TransposeB16(inputTransLocal, gradInputLocal, rowNum, colNum);
    }
    inputQue_.FreeTensor(gradInputLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CalcOneInputPointWindow(
    int64_t inD, int64_t inH, int64_t inW,
    int64_t& outDSt, int64_t& outDEd,
    int64_t& outHSt, int64_t& outHEd,
    int64_t& outWSt, int64_t& outWEd,
    int64_t& kernelSize)
{
    outDSt = (inD * dOutput_) / dGradInput_;
    outDEd = ((inD + 1) * dOutput_ + dGradInput_ - 1) / dGradInput_;
    outHSt = (inH * hOutput_) / hGradInput_;
    outHEd = ((inH + 1) * hOutput_ + hGradInput_ - 1) / hGradInput_;
    outWSt = (inW * wOutput_) / wGradInput_;
    outWEd = ((inW + 1) * wOutput_ + wGradInput_ - 1) / wGradInput_;

    int64_t dBase = dAxisIndex_ * dOutputInner_;
    int64_t hBase = hAxisIndex_ * hOutputInner_;
    int64_t wBase = wAxisIndex_ * wOutputInner_;

    outDSt = Max<int64_t>(outDSt, dBase);
    outDEd = Min<int64_t>(outDEd, dBase + dOutputActual_);
    outHSt = Max<int64_t>(outHSt, hBase);
    outHEd = Min<int64_t>(outHEd, hBase + hOutputActual_);
    outWSt = Max<int64_t>(outWSt, wBase);
    outWEd = Min<int64_t>(outWEd, wBase + wOutputActual_);

    kernelSize = (outDEd - outDSt) * (outHEd - outHSt) * (outWEd - outWSt);

    outDSt -= dBase;
    outDEd -= dBase;
    outHSt -= hBase;
    outHEd -= hBase;
    outWSt -= wBase;
    outWEd -= wBase;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::VectorLoadAndDiv(
    __local_mem__ T* srcAddr, __local_mem__ COMPUTE_TYPE* dstAddr,
    int32_t ncReal, int32_t ncAligned, int64_t kernelSize)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg maskT = MicroAPI::UpdateMask<T>(static_cast<uint32_t>(ncReal));
        MicroAPI::MaskReg maskF = MicroAPI::UpdateMask<COMPUTE_TYPE>(static_cast<uint32_t>(ncReal));

        if constexpr (std::is_same<T, COMPUTE_TYPE>::value) {
            MicroAPI::RegTensor<COMPUTE_TYPE> gradReg;
            MicroAPI::DataCopy(gradReg, srcAddr, maskF);
            MicroAPI::Divs(gradReg, gradReg, static_cast<COMPUTE_TYPE>(kernelSize), maskF);
            MicroAPI::DataCopy(dstAddr, gradReg, maskF);
        } else {
            MicroAPI::RegTensor<T> gradRegT;
            MicroAPI::RegTensor<COMPUTE_TYPE> gradRegF;
            MicroAPI::DataCopy(gradRegT, srcAddr, maskT);
            MicroAPI::Cast<COMPUTE_TYPE, T>(
                gradRegF, gradRegT,
                {MicroAPI::RegLayout::ZERO, MicroAPI::SatMode::UNKNOWN, MicroAPI::MaskMergeMode::ZEROING, RoundMode::UNKNOWN},
                maskF);
            MicroAPI::Divs(gradRegF, gradRegF, static_cast<COMPUTE_TYPE>(kernelSize), maskF);
            MicroAPI::DataCopy(dstAddr, gradRegF, maskF);
        }

        if (ncAligned > ncReal) {
            uint32_t tailCount = static_cast<uint32_t>(ncAligned - ncReal);
            Duplicate(LocalTensor<COMPUTE_TYPE>((__ubuf__ COMPUTE_TYPE*)(dstAddr + ncReal), tailCount),
                      COMPUTE_TYPE(0), tailCount);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::VectorAddToOutput(
    __local_mem__ COMPUTE_TYPE* outAddr, __local_mem__ COMPUTE_TYPE* gradVecAddr,
    int32_t ncReal)
{
    __VEC_SCOPE__ {
        MicroAPI::MaskReg maskF = MicroAPI::UpdateMask<COMPUTE_TYPE>(static_cast<uint32_t>(ncReal));
        MicroAPI::RegTensor<COMPUTE_TYPE> outReg;
        MicroAPI::RegTensor<COMPUTE_TYPE> gradReg;
        MicroAPI::DataCopy(outReg, outAddr, maskF);
        MicroAPI::DataCopy(gradReg, gradVecAddr, maskF);
        MicroAPI::Add(outReg, outReg, gradReg, maskF);
        MicroAPI::DataCopy(outAddr, outReg, maskF);
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Compute(LocalTensor<T>& inputTransLocal)
{
    LocalTensor<COMPUTE_TYPE> outputTransLocal = outputTransBuf_.Get<COMPUTE_TYPE>();
    Duplicate(outputTransLocal, COMPUTE_TYPE(0), outputBufferSize_ / sizeof(COMPUTE_TYPE));

    LocalTensor<T> outputLocal = outputQue_.AllocTensor<T>();
    LocalTensor<COMPUTE_TYPE> gradVecLocal = outputLocal.ReinterpretCast<COMPUTE_TYPE>();

    __local_mem__ T* inputTransAddr = (__local_mem__ T*)inputTransLocal.GetPhyAddr();
    __local_mem__ COMPUTE_TYPE* outputTransAddr = (__local_mem__ COMPUTE_TYPE*)outputTransLocal.GetPhyAddr();
    __local_mem__ COMPUTE_TYPE* gradVecAddr = (__local_mem__ COMPUTE_TYPE*)gradVecLocal.GetPhyAddr();

    int64_t ncAligned = highAxisAligned_;
    int64_t outputPlaneStride = hOutputActual_ * wOutputAligned_ * ncAligned;
    int64_t outputRowStride = wOutputAligned_ * ncAligned;
    int64_t outputColStride = ncAligned;

    int64_t inputPlaneStride = hGradInputActual_ * wInputAligned_ * ncAligned;
    int64_t inputRowStride = wInputAligned_ * ncAligned;
    int64_t inputColStride = ncAligned;

    for (int64_t dIdx = 0; dIdx < dGradInputActual_; ++dIdx) {
        for (int64_t hIdx = 0; hIdx < hGradInputActual_; ++hIdx) {
            for (int64_t wIdx = 0; wIdx < wGradInputActual_; ++wIdx) {
                int64_t inD = dStLeftCornerIdx_ + dIdx;
                int64_t inH = hStLeftCornerIdx_ + hIdx;
                int64_t inW = wStLeftCornerIdx_ + wIdx;

                int64_t outDSt, outDEd, outHSt, outHEd, outWSt, outWEd, kernelSize;
                CalcOneInputPointWindow(inD, inH, inW,
                                        outDSt, outDEd, outHSt, outHEd, outWSt, outWEd, kernelSize);

                __local_mem__ T* inputPointAddr =
                    inputTransAddr + dIdx * inputPlaneStride + hIdx * inputRowStride + wIdx * inputColStride;

                VectorLoadAndDiv(inputPointAddr, gradVecAddr,
                                 static_cast<int32_t>(highAxisActual_),
                                 static_cast<int32_t>(highAxisAligned_),
                                 kernelSize);

                for (int64_t od = outDSt; od < outDEd; ++od) {
                    for (int64_t oh = outHSt; oh < outHEd; ++oh) {
                        for (int64_t ow = outWSt; ow < outWEd; ++ow) {
                            __local_mem__ COMPUTE_TYPE* outPointAddr =
                                outputTransAddr + od * outputPlaneStride + oh * outputRowStride + ow * outputColStride;
                            VectorAddToOutput(outPointAddr, gradVecAddr,
                                              static_cast<int32_t>(highAxisActual_));
                        }
                    }
                }
            }
        }
    }

    if constexpr (!std::is_same<T, COMPUTE_TYPE>::value) {
        Cast(outputLocal.ReinterpretCast<T>(), outputTransLocal, RoundMode::CAST_RINT,
             outputBufferSize_ / sizeof(COMPUTE_TYPE));
    } else {
        DataCopy(outputLocal, outputTransLocal.ReinterpretCast<T>(), outputBufferSize_ / sizeof(T));
    }

    outputQue_.EnQue(outputLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransOut(
    LocalTensor<T>& outputLocal, LocalTensor<T>& outputNcFirstLocal)
{
    int64_t rowNum = Ops::Base::CeilAlign(
        dOutputActual_ * hOutputActual_ * wOutputAligned_, static_cast<int64_t>(TRANS_ADDR_LEN));
    int64_t colNum = Ops::Base::CeilAlign(
        highAxisActual_, static_cast<int64_t>(ubBlockSize_ / sizeof(T)));

    if constexpr (std::is_same<T, float>::value) {
        TransposeB32<T>(outputNcFirstLocal, outputLocal, rowNum, colNum);
    } else {
        TransposeB16(outputNcFirstLocal, outputLocal, rowNum, colNum);
    }

    int64_t transCount = highAxisActual_ * dOutputActual_ * hOutputActual_ * wOutputAligned_;
    DataCopy(outputLocal, outputNcFirstLocal, transCount);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyOut()
{
    LocalTensor<T> yLocal = outputQue_.DeQue<T>();

    LocalTensor<T> outputNcFirstLocal = inputTransBuf_.Get<T>();
    TransOut(yLocal, outputNcFirstLocal);

    int64_t outputPlaneSize = hOutput_ * wOutput_;
    int64_t outputPlaneDHW = dOutput_ * outputPlaneSize;
    int64_t ncBase = highAxisIndex_ * highAxisInner_ * outputPlaneDHW;
    int64_t dBase = dAxisIndex_ * dOutputInner_ * outputPlaneSize;
    int64_t hBase = hAxisIndex_ * hOutputInner_ * wOutput_;
    int64_t wBase = wAxisIndex_ * wOutputInner_;
    int64_t outputGmOffset = ncBase + dBase + hBase + wBase;

    LoopModeParams loopModeParamsT;
    loopModeParamsT.loop1Size = dOutputActual_;
    loopModeParamsT.loop2Size = highAxisActual_;
    loopModeParamsT.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParamsT.loop2SrcStride = dOutputActual_ * hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParamsT.loop1DstStride = outputPlaneSize * sizeof(T);
    loopModeParamsT.loop2DstStride = outputPlaneDHW * sizeof(T);

    SetLoopModePara(loopModeParamsT, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT = {
        static_cast<uint16_t>(hOutputActual_),
        static_cast<uint32_t>(wOutputActual_ * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T)),
        static_cast<uint32_t>(0)
    };

    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }
    if (curCoreProcessNum_ <= 0) {
        return;
    }

    // 预取第 0 个 loop
    ScalarCompute(0);
    CopyIn();

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_ - 1; ++loopNum) {
        // 先保存当前 loop 的 metadata
        int64_t curHighAxisIndex = highAxisIndex_;
        int64_t curHAxisIndex = hAxisIndex_;
        int64_t curWAxisIndex = wAxisIndex_;
        int64_t curDAxisIndex = dAxisIndex_;

        int64_t curHighAxisActual = highAxisActual_;
        int64_t curDOutputActual = dOutputActual_;
        int64_t curHOutputActual = hOutputActual_;
        int64_t curWOutputActual = wOutputActual_;

        int64_t curDStLeftCornerIdx = dStLeftCornerIdx_;
        int64_t curHStLeftCornerIdx = hStLeftCornerIdx_;
        int64_t curWStLeftCornerIdx = wStLeftCornerIdx_;

        int64_t curDGradInputActual = dGradInputActual_;
        int64_t curHGradInputActual = hGradInputActual_;
        int64_t curWGradInputActual = wGradInputActual_;

        int64_t curHighAxisGradInputOffset = highAxisGradInputOffset_;
        int64_t curDAxisGradInputOffset = dAxisGradInputOffset_;
        int64_t curHAxisGradInputOffset = hAxisGradInputOffset_;
        int64_t curWAxisGradInputOffset = wAxisGradInputOffset_;

        // 预取下一块
        ScalarCompute(loopNum + 1);
        CopyIn();

        // 恢复当前块 metadata，处理当前块
        highAxisIndex_ = curHighAxisIndex;
        hAxisIndex_ = curHAxisIndex;
        wAxisIndex_ = curWAxisIndex;
        dAxisIndex_ = curDAxisIndex;

        highAxisActual_ = curHighAxisActual;
        dOutputActual_ = curDOutputActual;
        hOutputActual_ = curHOutputActual;
        wOutputActual_ = curWOutputActual;

        dStLeftCornerIdx_ = curDStLeftCornerIdx;
        hStLeftCornerIdx_ = curHStLeftCornerIdx;
        wStLeftCornerIdx_ = curWStLeftCornerIdx;

        dGradInputActual_ = curDGradInputActual;
        hGradInputActual_ = curHGradInputActual;
        wGradInputActual_ = curWGradInputActual;

        highAxisGradInputOffset_ = curHighAxisGradInputOffset;
        dAxisGradInputOffset_ = curDAxisGradInputOffset;
        hAxisGradInputOffset_ = curHAxisGradInputOffset;
        wAxisGradInputOffset_ = curWAxisGradInputOffset;

        LocalTensor<T> inputTransLocal = inputTransBuf_.Get<T>();
        TransInput(inputTransLocal);
        Compute(inputTransLocal);
        CopyOut();
    }

    // drain 最后一块
    LocalTensor<T> inputTransLocal = inputTransBuf_.Get<T>();
    TransInput(inputTransLocal);
    Compute(inputTransLocal);
    CopyOut();
}

} // namespace AdaptiveAvgPool3dGradOp

#endif // ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_