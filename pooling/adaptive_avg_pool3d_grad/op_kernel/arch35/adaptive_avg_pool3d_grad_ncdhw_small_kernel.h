/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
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

constexpr uint32_t SMALL_BUFFER_NUM = 2;
constexpr uint32_t SMALL_TRANS_ADDR_LEN = 16;
constexpr uint32_t SMALL_TRANS_LEN_B32 = 8;
using SMALL_COMPUTE_TYPE = float;

template<typename T>
__aicore__ inline T SmallGetStartFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return (idx * sizeA) / sizeB;
}

template<typename T>
__aicore__ inline T SmallGetEndFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return ((idx + 1) * sizeA + sizeB - 1) / sizeB;
}

template <typename T, typename INDEX>
class AdaptiveAvgPool3dGradNCDHWSmallKernel
{
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR gradInput, GM_ADDR yGrad, TPipe& pipeIn,
        const AdaptiveAvgPool3dNCDHWGradSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dNCDHWGradSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void Process();
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void ScalarCompute(int64_t loopNum);

    __aicore__ inline void CopyIn();
    __aicore__ inline void TransInput();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();

    __aicore__ inline void TransposeB16(
        LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum);
    template <typename I>
    __aicore__ inline void TransposeB32(
        LocalTensor<I> dst, LocalTensor<I> src, uint32_t rowNum, uint32_t colNum);

    __aicore__ inline int64_t GetGradTileOffset(int64_t ncIdx, int64_t odIdx, int64_t ohIdx, int64_t owIdx) const;
    __aicore__ inline int64_t GetGradInputTileOffset(
        int64_t ncIdx, int64_t idLocal, int64_t ihLocal, int64_t iwLocal) const;

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, SMALL_BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, SMALL_BUFFER_NUM> outQue_;
    TQue<QuePosition::VECCALC, SMALL_BUFFER_NUM> transQue_;

    GlobalTensor<T> gradInputGm_;
    GlobalTensor<T> yGradGm_;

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

    int64_t dOutputInner_ = 1;
    int64_t dOutputTail_ = 1;
    int64_t dOutputOuter_ = 1;

    int64_t hOutputInner_ = 1;
    int64_t hOutputTail_ = 1;
    int64_t hOutputOuter_ = 1;

    int64_t wOutputInner_ = 1;
    int64_t wOutputTail_ = 1;
    int64_t wOutputOuter_ = 1;

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t curCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;

    int64_t gradBufferSize_ = 1;
    int64_t outputBufferSize_ = 1;
    int64_t transBufferSize_ = 1;
    int64_t scratchBufferSize_ = 1;

    int64_t ncInner_ = 1;
    int64_t ncTail_ = 1;
    int64_t ncAligned_ = 1;
    int64_t rowNum_ = 1;
    int64_t rowAligned_ = 1;
    int64_t maxKernelSize_ = 1;

    int64_t highAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    int64_t highAxisActual_ = 1;
    int64_t dOutputActual_ = 1;
    int64_t hOutputActual_ = 1;
    int64_t wOutputActual_ = 1;
    int64_t wOutputAligned_ = 1;

    int64_t dStLeftCornerIdx_ = 0;
    int64_t hStLeftCornerIdx_ = 0;
    int64_t wStLeftCornerIdx_ = 0;
    int64_t dEndRightCornerIdx_ = 0;
    int64_t hEndRightCornerIdx_ = 0;
    int64_t wEndRightCornerIdx_ = 0;

    int64_t dGradInputActual_ = 1;
    int64_t hGradInputActual_ = 1;
    int64_t wGradInputActual_ = 1;
    int64_t wGradInputAligned_ = 1;

    int64_t gradInputPlaneSize_ = 1;
    int64_t outputPlaneSize_ = 1;
    int64_t outputDhwSize_ = 1;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static int32_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T);
};

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ParseTilingData(
    const AdaptiveAvgPool3dNCDHWGradSmallKernelTilingDataV35& tilingData)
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

    gradBufferSize_ = tilingData.gradBufferSize;
    outputBufferSize_ = tilingData.outputBufferSize;
    transBufferSize_ = tilingData.transBufferSize;
    scratchBufferSize_ = tilingData.scratchBufferSize;

    ncInner_ = tilingData.ncInner;
    ncTail_ = tilingData.ncTail;
    ncAligned_ = tilingData.ncAligned;
    rowNum_ = tilingData.rowNum;
    rowAligned_ = tilingData.rowAligned;
    maxKernelSize_ = tilingData.maxKernelSize;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Init(
    GM_ADDR gradInput, GM_ADDR yGrad, TPipe& pipeIn,
    const AdaptiveAvgPool3dNCDHWGradSmallKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    gradInputPlaneSize_ = dGradInput_ * hGradInput_ * wGradInput_;
    outputPlaneSize_ = hOutput_ * wOutput_;
    outputDhwSize_ = dOutput_ * outputPlaneSize_;

    curCoreProcessNum_ =
        (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradInputGm_.SetGlobalBuffer((__gm__ T*)gradInput);
    yGradGm_.SetGlobalBuffer((__gm__ T*)yGrad);

    pipe_ = pipeIn;
    pipe_.InitBuffer(gradQue_, SMALL_BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(outQue_, SMALL_BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(transQue_, SMALL_BUFFER_NUM, transBufferSize_);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScalarCompute(int64_t loopNum)
{
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;

    highAxisIndex_ = baseBlockIdx / (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = (highAxisIndex_ == highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_;

    int64_t tempTail = baseBlockIdx % (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    dAxisIndex_ = tempTail / (hOutputOuter_ * wOutputOuter_);
    dOutputActual_ = (dAxisIndex_ == dOutputOuter_ - 1) ? dOutputTail_ : dOutputInner_;

    int64_t tempTail2 = tempTail % (hOutputOuter_ * wOutputOuter_);
    hAxisIndex_ = tempTail2 / wOutputOuter_;
    hOutputActual_ = (hAxisIndex_ == hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;

    wAxisIndex_ = tempTail2 % wOutputOuter_;
    wOutputActual_ = (wAxisIndex_ == wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;

    dStLeftCornerIdx_ = SmallGetStartFromOutputInputSize(
        dAxisIndex_ * dOutputInner_, dGradInput_, dOutput_);
    hStLeftCornerIdx_ = SmallGetStartFromOutputInputSize(
        hAxisIndex_ * hOutputInner_, hGradInput_, hOutput_);
    wStLeftCornerIdx_ = SmallGetStartFromOutputInputSize(
        wAxisIndex_ * wOutputInner_, wGradInput_, wOutput_);

    dEndRightCornerIdx_ = SmallGetEndFromOutputInputSize(
        dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    hEndRightCornerIdx_ = SmallGetEndFromOutputInputSize(
        hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    wEndRightCornerIdx_ = SmallGetEndFromOutputInputSize(
        wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    dGradInputActual_ = dEndRightCornerIdx_ - dStLeftCornerIdx_;
    hGradInputActual_ = hEndRightCornerIdx_ - hStLeftCornerIdx_;
    wGradInputActual_ = wEndRightCornerIdx_ - wStLeftCornerIdx_;
    wGradInputAligned_ = (wGradInputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    wOutputAligned_ = (wOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
}

template <typename T, typename INDEX>
__aicore__ inline int64_t AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::GetGradTileOffset(
    int64_t ncIdx, int64_t odIdx, int64_t ohIdx, int64_t owIdx) const
{
    return ncIdx * (dOutputActual_ * hOutputActual_ * wOutputAligned_) +
           odIdx * (hOutputActual_ * wOutputAligned_) +
           ohIdx * wOutputAligned_ + owIdx;
}

template <typename T, typename INDEX>
__aicore__ inline int64_t AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::GetGradInputTileOffset(
    int64_t ncIdx, int64_t idLocal, int64_t ihLocal, int64_t iwLocal) const
{
    return ncIdx * (dGradInputActual_ * hGradInputActual_ * wGradInputAligned_) +
           idLocal * (hGradInputActual_ * wGradInputAligned_) +
           ihLocal * wGradInputAligned_ + iwLocal;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyIn()
{
    LocalTensor<T> gradLocal = gradQue_.AllocTensor<T>();

    int64_t outputGmOffset =
        highAxisIndex_ * highAxisInner_ * outputDhwSize_ +
        dAxisIndex_ * dOutputInner_ * outputPlaneSize_ +
        hAxisIndex_ * hOutputInner_ * wOutput_ +
        wAxisIndex_ * wOutputInner_;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dOutputActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = outputPlaneSize_ * sizeof(T);
    loopModeParams.loop2SrcStride = outputDhwSize_ * sizeof(T);
    loopModeParams.loop1DstStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParams.loop2DstStride = dOutputActual_ * hOutputActual_ * wOutputAligned_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyInParams = {
        static_cast<uint16_t>(hOutputActual_),
        static_cast<uint32_t>(wOutputActual_ * sizeof(T)),
        static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};
    DataCopyPad(gradLocal, yGradGm_[outputGmOffset], copyInParams, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    gradQue_.EnQue(gradLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB16(
    LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[SMALL_TRANS_ADDR_LEN];
    uint64_t srcList[SMALL_TRANS_ADDR_LEN];
    TransDataTo5HDParams params;
    params.dstHighHalf = false;
    params.srcHighHalf = false;

    uint64_t transAlign = BLOCK_SIZE / sizeof(T);
    if (colNum == transAlign) {
        params.repeatTimes = rowNum / SMALL_TRANS_ADDR_LEN;
        params.dstRepStride = SMALL_TRANS_ADDR_LEN * sizeof(T) / BLOCK_SIZE;
        params.srcRepStride = SMALL_TRANS_ADDR_LEN;

        for (int32_t i = 0; i < SMALL_TRANS_ADDR_LEN; ++i) {
            srcList[i] = static_cast<uint64_t>(src[i * transAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
        }
        if (params.repeatTimes == 1) {
            params.dstRepStride = 0;
            params.srcRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, params);
    } else {
        params.repeatTimes = colNum / transAlign;
        params.dstRepStride = rowNum;
        params.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / SMALL_TRANS_ADDR_LEN; ++rowLoopIdx) {
            for (int32_t i = 0; i < SMALL_TRANS_ADDR_LEN; ++i) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * SMALL_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(
                    dst[rowLoopIdx * SMALL_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, params);
        }
    }
}

template <typename T, typename INDEX>
template <typename I>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB32(
    LocalTensor<I> dst, LocalTensor<I> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[SMALL_TRANS_ADDR_LEN];
    uint64_t srcList[SMALL_TRANS_ADDR_LEN];
    TransDataTo5HDParams params;
    params.dstHighHalf = false;
    params.srcHighHalf = false;

    uint64_t transAlign = BLOCK_SIZE / sizeof(I);
    if (colNum == transAlign) {
        params.repeatTimes = rowNum / SMALL_TRANS_ADDR_LEN;
        params.dstRepStride = SMALL_TRANS_ADDR_LEN * sizeof(I) / BLOCK_SIZE;
        params.srcRepStride = SMALL_TRANS_ADDR_LEN;
        for (int32_t i = 0; i < SMALL_TRANS_ADDR_LEN; ++i) {
            srcList[i] = static_cast<uint64_t>(src[i * transAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < SMALL_TRANS_LEN_B32; ++i) {
            dstList[i * 2] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dst[i * rowNum + transAlign].GetPhyAddr());
        }
        if (params.repeatTimes == 1) {
            params.dstRepStride = 0;
            params.srcRepStride = 0;
        }
        TransDataTo5HD<I>(dstList, srcList, params);
    } else {
        params.repeatTimes = colNum / transAlign;
        params.dstRepStride = rowNum;
        params.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / SMALL_TRANS_ADDR_LEN; ++rowLoopIdx) {
            for (int32_t i = 0; i < SMALL_TRANS_ADDR_LEN; ++i) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * SMALL_TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < SMALL_TRANS_LEN_B32; ++i) {
                dstList[i * 2] = static_cast<uint64_t>(
                    dst[rowLoopIdx * SMALL_TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    dst[rowLoopIdx * SMALL_TRANS_ADDR_LEN + i * rowNum + transAlign].GetPhyAddr());
            }
            TransDataTo5HD<I>(dstList, srcList, params);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransInput()
{
    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();
    LocalTensor<T> transLocal = transQue_.AllocTensor<T>();

    // 原 layout: [NC, DO, HO, WO_ALIGN]
    // 转置后 layout: [ROW_ALIGN, NC_ALIGNED], row = od * ho * wo + ...
    uint32_t rowNum = static_cast<uint32_t>(dOutputActual_ * hOutputActual_ * wOutputAligned_);
    uint32_t rowAlign = static_cast<uint32_t>((rowNum + 15) / 16 * 16);
    uint32_t colNum = static_cast<uint32_t>(highAxisActual_);

    if constexpr (std::is_same<T, float>::value) {
        TransposeB32<T>(transLocal, gradLocal, rowAlign, colNum);
    } else {
        TransposeB16(transLocal, gradLocal, rowAlign, colNum);
    }

    gradQue_.FreeTensor(gradLocal);
    transQue_.EnQue(transLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Compute()
{
    LocalTensor<T> transLocal = transQue_.DeQue<T>();
    LocalTensor<SMALL_COMPUTE_TYPE> outLocal = outQue_.AllocTensor<SMALL_COMPUTE_TYPE>();

    int64_t outElemCount =
        highAxisActual_ * dGradInputActual_ * hGradInputActual_ * wGradInputAligned_;
    Duplicate(outLocal, SMALL_COMPUTE_TYPE(0), outElemCount);

    __local_mem__ T* transAddr = (__local_mem__ T*)transLocal.GetPhyAddr();
    __local_mem__ SMALL_COMPUTE_TYPE* outAddr = (__local_mem__ SMALL_COMPUTE_TYPE*)outLocal.GetPhyAddr();

    // output-driven:
    // 对 tile 内每个 output 点，算其对应 input box，
    // 然后把这一行 NC 的 grad 值 / kernelSize 累加到输出 gradInput tile。
    for (int64_t od = 0; od < dOutputActual_; ++od) {
        int64_t odGlobal = dAxisIndex_ * dOutputInner_ + od;
        int64_t dStart = SmallGetStartFromOutputInputSize(odGlobal, dGradInput_, dOutput_);
        int64_t dEnd   = SmallGetEndFromOutputInputSize(odGlobal, dGradInput_, dOutput_);
        int64_t dStartLocal = dStart - dStLeftCornerIdx_;
        int64_t dEndLocal   = dEnd - dStLeftCornerIdx_;

        for (int64_t oh = 0; oh < hOutputActual_; ++oh) {
            int64_t ohGlobal = hAxisIndex_ * hOutputInner_ + oh;
            int64_t hStart = SmallGetStartFromOutputInputSize(ohGlobal, hGradInput_, hOutput_);
            int64_t hEnd   = SmallGetEndFromOutputInputSize(ohGlobal, hGradInput_, hOutput_);
            int64_t hStartLocal = hStart - hStLeftCornerIdx_;
            int64_t hEndLocal   = hEnd - hStLeftCornerIdx_;

            for (int64_t ow = 0; ow < wOutputActual_; ++ow) {
                int64_t owGlobal = wAxisIndex_ * wOutputInner_ + ow;
                int64_t wStart = SmallGetStartFromOutputInputSize(owGlobal, wGradInput_, wOutput_);
                int64_t wEnd   = SmallGetEndFromOutputInputSize(owGlobal, wGradInput_, wOutput_);
                int64_t wStartLocal = wStart - wStLeftCornerIdx_;
                int64_t wEndLocal   = wEnd - wStLeftCornerIdx_;

                int64_t kernelSize = (dEnd - dStart) * (hEnd - hStart) * (wEnd - wStart);
                SMALL_COMPUTE_TYPE scale = SMALL_COMPUTE_TYPE(1.0f) / static_cast<SMALL_COMPUTE_TYPE>(kernelSize);

                int64_t rowIdx = od * (hOutputActual_ * wOutputAligned_) + oh * wOutputAligned_ + ow;

                // 一整条 NC 向量
                for (int64_t nc = 0; nc < highAxisActual_; ++nc) {
                    int64_t transOffset = rowIdx * highAxisActual_ + nc;
                    SMALL_COMPUTE_TYPE gradVal = static_cast<SMALL_COMPUTE_TYPE>(transAddr[transOffset]) * scale;

                    for (int64_t id = dStartLocal; id < dEndLocal; ++id) {
                        for (int64_t ih = hStartLocal; ih < hEndLocal; ++ih) {
                            for (int64_t iw = wStartLocal; iw < wEndLocal; ++iw) {
                                int64_t outOffset = GetGradInputTileOffset(nc, id, ih, iw);
                                outAddr[outOffset] += gradVal;
                            }
                        }
                    }
                }
            }
        }
    }

    transQue_.FreeTensor(transLocal);

    if constexpr (!std::is_same<T, SMALL_COMPUTE_TYPE>::value) {
        Cast(outLocal.ReinterpretCast<T>(), outLocal, RoundMode::CAST_RINT, outElemCount);
    }
    outQue_.EnQue(outLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyOut()
{
    LocalTensor<SMALL_COMPUTE_TYPE> outLocal = outQue_.DeQue<SMALL_COMPUTE_TYPE>();

    int64_t gradInputGmOffset =
        highAxisIndex_ * highAxisInner_ * gradInputPlaneSize_ +
        dStLeftCornerIdx_ * (hGradInput_ * wGradInput_) +
        hStLeftCornerIdx_ * wGradInput_ +
        wStLeftCornerIdx_;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dGradInputActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = hGradInputActual_ * wGradInputAligned_ * sizeof(T);
    loopModeParams.loop2SrcStride = dGradInputActual_ * hGradInputActual_ * wGradInputAligned_ * sizeof(T);
    loopModeParams.loop1DstStride = hGradInput_ * wGradInput_ * sizeof(T);
    loopModeParams.loop2DstStride = gradInputPlaneSize_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParam = {
        static_cast<uint16_t>(hGradInputActual_),
        static_cast<uint32_t>(wGradInputActual_ * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>((wGradInput_ - wGradInputActual_) * sizeof(T)),
        static_cast<uint32_t>(0)
    };
    DataCopyPad(gradInputGm_[gradInputGmOffset], outLocal.ReinterpretCast<T>(), copyOutParam);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    outQue_.FreeTensor(outLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ProcessPerLoop()
{
    CopyIn();
    TransInput();
    Compute();
    CopyOut();
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}

} // namespace AdaptiveAvgPool3dGradOp

#endif // ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_