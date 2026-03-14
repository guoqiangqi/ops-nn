/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * the CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 */

/*!
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel.h
 * \brief
 */
#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H_

#include <type_traits>

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool3d_grad_struct.h"

namespace AdaptiveAvgPool3dGradOp {
using namespace AscendC;
using namespace ops;

constexpr uint32_t BUFFER_NUM = 1;
constexpr uint64_t TRANS_ADDR_LEN = 16;
using computeType = float;

__aicore__ inline int64_t GetStartIndex(int64_t oIndex, int64_t iLen, int64_t oLen)
{
    return (oIndex * iLen) / oLen;
}

__aicore__ inline int64_t GetEndIndex(int64_t oIndex, int64_t iLen, int64_t oLen)
{
    return ((oIndex + 1) * iLen + oLen - 1) / oLen;
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
class AdaptiveAvgPool3dGradNCDHWSmallKernel {
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR y_grad,
        GM_ADDR x_grad,
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessPerLoop();

    __aicore__ inline void CopyIn();
    __aicore__ inline void TransInput();
    __aicore__ inline void ScaleInput();
    __aicore__ inline void Compute();
    __aicore__ inline void TransOut(int64_t dGradNum, int64_t hGradNum, int64_t wGradNum);
    __aicore__ inline void CopyOut();

private:
    __aicore__ inline bool NeedDebug() const
    {
        return blockIdx_ == 0 && curLoopIdx_ < 2;
    }

    __aicore__ inline void PrintLocalFloat(LocalTensor<float> t, int32_t num, int32_t perLine = 16)
    {
        int32_t cols = perLine > 0 ? perLine : 16;
        for (int32_t i = 0; i < num; ++i) {
            if (i % cols == 0) {
                PRINTF("[%d]: ", i);
            }
            PRINTF("%f ", t.GetValue(i));
            if (i % cols == cols - 1 || i == num - 1) {
                PRINTF("\n");
            }
        }
        PRINTF("----\n");
    }

    template <typename TT>
    __aicore__ inline void PrintLocalT(LocalTensor<TT> t, int32_t num, int32_t perLine = 16)
    {
        int32_t cols = perLine > 0 ? perLine : 16;
        for (int32_t i = 0; i < num; ++i) {
            if (i % cols == 0) {
                PRINTF("[%d]: ", i);
            }
            PRINTF("%f ", static_cast<float>(t.GetValue(i)));
            if (i % cols == cols - 1 || i == num - 1) {
                PRINTF("\n");
            }
        }
        PRINTF("----\n");
    }

    template <typename TT>
    __aicore__ inline void PrintNcRowMajor(
        LocalTensor<TT> t,
        int32_t ncRows,
        int32_t cols,
        int32_t maxRows,
        int32_t maxCols)
    {
        int32_t realRows = (ncRows < maxRows) ? ncRows : maxRows;
        int32_t realCols = (cols < maxCols) ? cols : maxCols;
        for (int32_t r = 0; r < realRows; ++r) {
            PRINTF("row(nc)=%d: ", r);
            for (int32_t c = 0; c < realCols; ++c) {
                int64_t idx = static_cast<int64_t>(r) * cols + c;
                PRINTF("%f ", static_cast<float>(t.GetValue(idx)));
            }
            PRINTF("\n");
        }
        PRINTF("----\n");
    }

    __aicore__ inline void PrintColNcMajor(
        LocalTensor<float> t,
        int32_t rows,
        int32_t ncCols,
        int32_t maxRows,
        int32_t maxNcCols)
    {
        int32_t realRows = (rows < maxRows) ? rows : maxRows;
        int32_t realNcCols = (ncCols < maxNcCols) ? ncCols : maxNcCols;
        for (int32_t r = 0; r < realRows; ++r) {
            PRINTF("row=%d: ", r);
            for (int32_t nc = 0; nc < realNcCols; ++nc) {
                int64_t idx = static_cast<int64_t>(r) * vlNum_ + nc;
                PRINTF("%f ", t.GetValue(idx));
            }
            PRINTF("\n");
        }
        PRINTF("----\n");
    }

private:
    TPipe pipe_;

    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;

    TBuf<> tempBuf0_;  // gradTrans: [row][NC]
    TBuf<> tempBuf1_;  // xGradLocal: [row][NC]
    TBuf<> tempBuf2_;  // cast scratch

    GlobalTensor<T> gradYGm_;
    GlobalTensor<T> gradXGm_;

    uint32_t blockIdx_ = 0;
    int64_t curLoopIdx_ = -1;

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

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;
    int64_t curCoreProcessNum_ = 1;

    int64_t outputBufferSize_ = 1;
    int64_t gradBufferSize_ = 1;
    int64_t avgValueBufferSize_ = 1;

    int64_t gradPlaneSize_ = 1;
    int64_t outPlaneSize_ = 1;

    int64_t inHW_ = 1;
    int64_t outHW_ = 1;

    uint32_t vRegSize_ = 256;
    uint32_t ubBlockSize_ = 32;
    uint32_t vlNum_ = 64;

    uint32_t ubAlignNumT_ = 1;
    uint32_t ubAlignNumF_ = 8;

    int64_t highAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    int64_t dOutputStart_ = 0;
    int64_t hOutputStart_ = 0;
    int64_t wOutputStart_ = 0;

    int64_t dGradStart_ = 0;
    int64_t hGradStart_ = 0;
    int64_t wGradStart_ = 0;

    int64_t dGradActual_ = 1;
    int64_t hGradActual_ = 1;
    int64_t wGradActual_ = 1;

    int64_t wOutputAlignT_ = 1;
    int64_t wOutputAlignF_ = 1;
    int64_t wGradAlignF_ = 1;

    int64_t gradOffset_ = 0;
    int64_t outOffset_ = 0;
};

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::ParseTilingData(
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

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::Init(
    GM_ADDR y_grad,
    GM_ADDR x_grad,
    const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= static_cast<uint32_t>(usedCoreNum_)) {
        return;
    }

    gradPlaneSize_ = dOutput_ * hOutput_ * wOutput_;
    outPlaneSize_ = dInput_ * hInput_ * wInput_;

    inHW_ = hOutput_ * wOutput_;
    outHW_ = hInput_ * wInput_;

    vRegSize_ = platform::GetVRegSize();
    ubBlockSize_ = platform::GetUbBlockSize();
    vlNum_ = vRegSize_ / sizeof(computeType);

    ubAlignNumT_ = ubBlockSize_ / sizeof(T);
    ubAlignNumF_ = ubBlockSize_ / sizeof(computeType);

    curCoreProcessNum_ =
        (blockIdx_ + 1 == static_cast<uint32_t>(usedCoreNum_)) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradYGm_.SetGlobalBuffer((__gm__ T*)y_grad);
    gradXGm_.SetGlobalBuffer((__gm__ T*)x_grad);

    pipe_.InitBuffer(gradQue_, BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(tempBuf0_, avgValueBufferSize_);
    pipe_.InitBuffer(tempBuf1_, avgValueBufferSize_);
    pipe_.InitBuffer(tempBuf2_, avgValueBufferSize_);

    if (NeedDebug()) {
        PRINTF("[Init] blockIdx=%u usedCoreNum=%ld curCoreProcessNum=%ld\n",
            blockIdx_, usedCoreNum_, curCoreProcessNum_);
        PRINTF("[Init] x_grad D/H/W=(%ld,%ld,%ld)\n", dInput_, hInput_, wInput_);
        PRINTF("[Init] y_grad D/H/W=(%ld,%ld,%ld)\n", dOutput_, hOutput_, wOutput_);
        PRINTF("[Init] highAxis inner/tail/outer=(%ld,%ld,%ld)\n",
            highAxisInner_, highAxisTail_, highAxisOuter_);
        PRINTF("[Init] dOutput inner/tail/outer=(%ld,%ld,%ld)\n",
            dOutputInner_, dOutputTail_, dOutputOuter_);
        PRINTF("[Init] hOutput inner/tail/outer=(%ld,%ld,%ld)\n",
            hOutputInner_, hOutputTail_, hOutputOuter_);
        PRINTF("[Init] wOutput inner/tail/outer=(%ld,%ld,%ld)\n",
            wOutputInner_, wOutputTail_, wOutputOuter_);
        PRINTF("[Init] gradPlaneSize=%ld outPlaneSize=%ld inHW=%ld outHW=%ld vlNum=%u\n",
            gradPlaneSize_, outPlaneSize_, inHW_, outHW_, vlNum_);
        PRINTF("[Init] outputBufferSize=%ld gradBufferSize=%ld avgValueBufferSize=%ld ubAlignNumT=%u ubAlignNumF=%u\n",
            outputBufferSize_, gradBufferSize_, avgValueBufferSize_, ubAlignNumT_, ubAlignNumF_);
    }
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::ScalarCompute(int64_t loopNum)
{
    curLoopIdx_ = loopNum;
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;

    highAxisIndex_ = baseBlockIdx / (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);
    highAxisActual_ = (highAxisIndex_ == (highAxisOuter_ - 1)) ? highAxisTail_ : highAxisInner_;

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

    int64_t dGradEnd = GetEndIndex(dOutputStart_ + dOutputActual_ - 1, dInput_, dOutput_);
    int64_t hGradEnd = GetEndIndex(hOutputStart_ + hOutputActual_ - 1, hInput_, hOutput_);
    int64_t wGradEnd = GetEndIndex(wOutputStart_ + wOutputActual_ - 1, wInput_, wOutput_);

    dGradStart_ = GetStartIndex(dOutputStart_, dInput_, dOutput_);
    hGradStart_ = GetStartIndex(hOutputStart_, hInput_, hOutput_);
    wGradStart_ = GetStartIndex(wOutputStart_, wInput_, wOutput_);

    dGradActual_ = dGradEnd - dGradStart_;
    hGradActual_ = hGradEnd - hGradStart_;
    wGradActual_ = wGradEnd - wGradStart_;

    wOutputAlignT_ = ops::CeilAlign(static_cast<uint64_t>(wOutputActual_), static_cast<uint64_t>(ubAlignNumT_));
    wOutputAlignF_ = ops::CeilAlign(static_cast<uint64_t>(wOutputActual_), static_cast<uint64_t>(ubAlignNumF_));
    wGradAlignF_ = ops::CeilAlign(static_cast<uint64_t>(wGradActual_), static_cast<uint64_t>(ubAlignNumF_));

    gradOffset_ = highAxisIndex_ * highAxisInner_ * gradPlaneSize_ +
                  dOutputStart_ * inHW_ + hOutputStart_ * wOutput_ + wOutputStart_;

    outOffset_ = highAxisIndex_ * highAxisInner_ * outPlaneSize_ +
                 dGradStart_ * outHW_ + hGradStart_ * wInput_ + wGradStart_;

    if (NeedDebug()) {
        PRINTF("\n[Scalar] ===== loop=%ld =====\n", loopNum);
        PRINTF("[Scalar] baseBlockIdx=%ld highAxisIndex=%ld highAxisActual=%ld\n",
            baseBlockIdx, highAxisIndex_, highAxisActual_);
        PRINTF("[Scalar] dAxisIndex=%ld dOutputStart=%ld dOutputActual=%ld\n",
            dAxisIndex_, dOutputStart_, dOutputActual_);
        PRINTF("[Scalar] hAxisIndex=%ld hOutputStart=%ld hOutputActual=%ld\n",
            hAxisIndex_, hOutputStart_, hOutputActual_);
        PRINTF("[Scalar] wAxisIndex=%ld wOutputStart=%ld wOutputActual=%ld\n",
            wAxisIndex_, wOutputStart_, wOutputActual_);
        PRINTF("[Scalar] dGradStart=%ld hGradStart=%ld wGradStart=%ld\n",
            dGradStart_, hGradStart_, wGradStart_);
        PRINTF("[Scalar] dGradActual=%ld hGradActual=%ld wGradActual=%ld\n",
            dGradActual_, hGradActual_, wGradActual_);
        PRINTF("[Scalar] wOutputAlignT=%ld wOutputAlignF=%ld wGradAlignF=%ld\n",
            wOutputAlignT_, wOutputAlignF_, wGradAlignF_);
        PRINTF("[Scalar] gradOffset=%ld outOffset=%ld\n", gradOffset_, outOffset_);
    }
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::CopyIn()
{
    LocalTensor<T> gradLocal = gradQue_.AllocTensor<T>();
    Duplicate<T>(gradLocal, static_cast<T>(0), gradBufferSize_ / sizeof(T));

    MultiCopyLoopInfo<4> loopInfo;
    loopInfo.loopSize[0] = wOutputActual_;
    loopInfo.loopSize[1] = hOutputActual_;
    loopInfo.loopSize[2] = dOutputActual_;
    loopInfo.loopSize[3] = highAxisActual_;

    loopInfo.loopSrcStride[0] = 1;
    loopInfo.loopSrcStride[1] = wOutput_;
    loopInfo.loopSrcStride[2] = inHW_;
    loopInfo.loopSrcStride[3] = gradPlaneSize_;

    loopInfo.loopDstStride[0] = 1;
    loopInfo.loopDstStride[1] = wOutputAlignT_;
    loopInfo.loopDstStride[2] = hOutputActual_ * wOutputAlignT_;
    loopInfo.loopDstStride[3] = dOutputActual_ * hOutputActual_ * wOutputAlignT_;

    static constexpr MultiCopyConfig config = {false};
    MultiCopyParams<T, 4> paramsMain = {loopInfo};
    DataCopy<T, 4, config>(gradLocal, gradYGm_[gradOffset_], paramsMain);

    if (NeedDebug()) {
        int32_t logicalColsT = static_cast<int32_t>(dOutputActual_ * hOutputActual_ * wOutputAlignT_);
        PRINTF("[CopyIn] ncRows=%d cols=%d gradOffset=%ld\n",
            static_cast<int32_t>(highAxisActual_), logicalColsT, gradOffset_);
        PrintNcRowMajor<T>(gradLocal, static_cast<int32_t>(highAxisActual_), logicalColsT, 4, 24);

        for (int64_t nc = 0; nc < ((highAxisActual_ < 2) ? highAxisActual_ : 2); ++nc) {
            int64_t gmNcBase = gradOffset_ + nc * gradPlaneSize_;
            int64_t showNum = dOutputActual_ * hOutputActual_ * wOutputActual_;
            if (showNum > 12) {
                showNum = 12;
            }
            PRINTF("[CopyIn GM sample] nc=%ld gmNcBase=%ld: ", nc, gmNcBase);
            for (int64_t i = 0; i < showNum; ++i) {
                PRINTF("%f ", static_cast<float>(gradYGm_.GetValue(gmNcBase + i)));
            }
            PRINTF("\n");
        }
    }

    gradQue_.EnQue(gradLocal);
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::TransInput()
{
    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();

    LocalTensor<float> gradTrans = tempBuf0_.Get<float>();
    LocalTensor<float> gradCast = tempBuf2_.Get<float>();

    Duplicate<float>(gradTrans, 0.0f, avgValueBufferSize_ / sizeof(float));
    Duplicate<float>(gradCast, 0.0f, avgValueBufferSize_ / sizeof(float));

    const int32_t srcColsT = static_cast<int32_t>(dOutputActual_ * hOutputActual_ * wOutputAlignT_);
    const int32_t srcColsF = static_cast<int32_t>(dOutputActual_ * hOutputActual_ * wOutputAlignF_);

    if constexpr (!std::is_same<T, float>::value) {
        Cast(gradCast, gradLocal, RoundMode::CAST_NONE, gradBufferSize_ / sizeof(T));
        PipeBarrier<PIPE_V>();
    }

    if constexpr (std::is_same<T, float>::value) {
        LocalTensor<float> src = gradLocal.template ReinterpretCast<float>();
        for (int64_t nc = 0; nc < highAxisActual_; ++nc) {
            for (int64_t col = 0; col < srcColsF; ++col) {
                float v = src.GetValue(nc * srcColsT + col);
                gradTrans.SetValue(col * vlNum_ + nc, v);
            }
        }
    } else {
        for (int64_t nc = 0; nc < highAxisActual_; ++nc) {
            for (int64_t col = 0; col < srcColsF; ++col) {
                float v = gradCast.GetValue(nc * srcColsT + col);
                gradTrans.SetValue(col * vlNum_ + nc, v);
            }
        }
    }

    PipeBarrier<PIPE_V>();

    if (NeedDebug()) {
        PRINTF("[TransInput] rows=%d ncCols=%u\n", srcColsF, vlNum_);
        PrintColNcMajor(gradTrans, srcColsF, static_cast<int32_t>(vlNum_), 16, 8);
    }

    gradQue_.FreeTensor(gradLocal);
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::ScaleInput()
{
    LocalTensor<float> gradTrans = tempBuf0_.Get<float>();

    for (uint32_t od = 0; od < static_cast<uint32_t>(dOutputActual_); ++od) {
        int64_t odGlobal = dOutputStart_ + od;
        int64_t dStart = GetStartIndex(odGlobal, dInput_, dOutput_);
        int64_t dEnd = GetEndIndex(odGlobal, dInput_, dOutput_);
        int64_t kd = dEnd - dStart;

        for (uint32_t oh = 0; oh < static_cast<uint32_t>(hOutputActual_); ++oh) {
            int64_t ohGlobal = hOutputStart_ + oh;
            int64_t hStart = GetStartIndex(ohGlobal, hInput_, hOutput_);
            int64_t hEnd = GetEndIndex(ohGlobal, hInput_, hOutput_);
            int64_t kh = hEnd - hStart;

            for (uint32_t ow = 0; ow < static_cast<uint32_t>(wOutputActual_); ++ow) {
                int64_t owGlobal = wOutputStart_ + ow;
                int64_t wStart = GetStartIndex(owGlobal, wInput_, wOutput_);
                int64_t wEnd = GetEndIndex(owGlobal, wInput_, wOutput_);
                int64_t kw = wEnd - wStart;

                int64_t kernelSize = kd * kh * kw;
                float scale = 1.0f / static_cast<float>(kernelSize);

                int64_t ubOffset = ((od * hOutputActual_ + oh) * wOutputAlignF_ + ow) * vlNum_;
                Muls(gradTrans[ubOffset], gradTrans[ubOffset], scale, vlNum_);

                if (NeedDebug() && od < 2 && oh < 2 && ow < 4) {
                    PRINTF("[ScaleInput] od=%u oh=%u ow=%u | global=(%ld,%ld,%ld) "
                           "k=(%ld,%ld,%ld) kernelSize=%ld scale=%f ubOffset=%ld firstNc=%f\n",
                        od, oh, ow, odGlobal, ohGlobal, owGlobal,
                        kd, kh, kw, kernelSize, scale, ubOffset, gradTrans.GetValue(ubOffset));
                }
            }
        }
    }

    PipeBarrier<PIPE_V>();

    if (NeedDebug()) {
        PRINTF("[ScaleInput after scale]\n");
        PrintColNcMajor(gradTrans,
            static_cast<int32_t>(dOutputActual_ * hOutputActual_ * wOutputAlignF_),
            static_cast<int32_t>(vlNum_), 16, 8);
    }
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::Compute()
{
    LocalTensor<float> gradTrans = tempBuf0_.Get<float>();
    LocalTensor<float> xGradLocal = tempBuf1_.Get<float>();

    Duplicate<float>(xGradLocal, 0.0f, avgValueBufferSize_ / sizeof(float));

    for (uint32_t od = 0; od < static_cast<uint32_t>(dOutputActual_); ++od) {
        int64_t odGlobal = dOutputStart_ + od;
        int64_t idStart = GetStartIndex(odGlobal, dInput_, dOutput_);
        int64_t idEnd = GetEndIndex(odGlobal, dInput_, dOutput_);

        for (uint32_t oh = 0; oh < static_cast<uint32_t>(hOutputActual_); ++oh) {
            int64_t ohGlobal = hOutputStart_ + oh;
            int64_t ihStart = GetStartIndex(ohGlobal, hInput_, hOutput_);
            int64_t ihEnd = GetEndIndex(ohGlobal, hInput_, hOutput_);

            for (uint32_t ow = 0; ow < static_cast<uint32_t>(wOutputActual_); ++ow) {
                int64_t owGlobal = wOutputStart_ + ow;
                int64_t iwStart = GetStartIndex(owGlobal, wInput_, wOutput_);
                int64_t iwEnd = GetEndIndex(owGlobal, wInput_, wOutput_);

                int64_t srcBase =
                    ((static_cast<int64_t>(od) * hOutputActual_ + oh) * wOutputAlignF_ + ow) * vlNum_;

                if (NeedDebug() && od < 2 && oh < 2 && ow < 4) {
                    PRINTF("[Compute scatter] od=%u oh=%u ow=%u srcBase=%ld => "
                           "id[%ld,%ld) ih[%ld,%ld) iw[%ld,%ld) firstNc=%f\n",
                        od, oh, ow, srcBase, idStart, idEnd, ihStart, ihEnd, iwStart, iwEnd,
                        gradTrans.GetValue(srcBase));
                }

                for (int64_t id = idStart; id < idEnd; ++id) {
                    int64_t localD = id - dGradStart_;
                    for (int64_t ih = ihStart; ih < ihEnd; ++ih) {
                        int64_t localH = ih - hGradStart_;
                        for (int64_t iw = iwStart; iw < iwEnd; ++iw) {
                            int64_t localW = iw - wGradStart_;
                            int64_t dstBase =
                                ((localD * hGradActual_ + localH) * wGradAlignF_ + localW) * vlNum_;

                            for (uint32_t nc = 0; nc < static_cast<uint32_t>(highAxisActual_); ++nc) {
                                float oldVal = xGradLocal.GetValue(dstBase + nc);
                                float addVal = gradTrans.GetValue(srcBase + nc);
                                xGradLocal.SetValue(dstBase + nc, oldVal + addVal);
                            }

                            if (NeedDebug() && od < 1 && oh < 1 && ow < 2 &&
                                localD < 2 && localH < 2 && localW < 4) {
                                PRINTF("[Compute write] local(d,h,w)=(%ld,%ld,%ld) dstBase=%ld firstNcNow=%f\n",
                                    localD, localH, localW, dstBase, xGradLocal.GetValue(dstBase));
                            }
                        }
                    }
                }
            }
        }
    }

    if (NeedDebug()) {
        PRINTF("[Compute xGradLocal structured]\n");
        PrintColNcMajor(xGradLocal,
            static_cast<int32_t>(dGradActual_ * hGradActual_ * wGradAlignF_),
            static_cast<int32_t>(vlNum_), 32, 8);
    }
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::TransOut(
    int64_t dGradNum,
    int64_t hGradNum,
    int64_t wGradNum)
{
    LocalTensor<float> xGradLocal = tempBuf1_.Get<float>();
    LocalTensor<T> outLocal = outputQue_.AllocTensor<T>();

    uint32_t wGradAlignF = ops::CeilAlign(
        static_cast<uint64_t>(wGradNum),
        static_cast<uint64_t>(ubAlignNumF_));

    int64_t rowNum = dGradNum * hGradNum * wGradAlignF;
    int64_t rowNumAlign = ops::CeilAlign(
        static_cast<uint64_t>(rowNum),
        static_cast<uint64_t>(TRANS_ADDR_LEN));

    Duplicate<T>(outLocal, static_cast<T>(0), outputBufferSize_ / sizeof(T));

    for (uint32_t nc = 0; nc < static_cast<uint32_t>(highAxisActual_); ++nc) {
        for (int64_t row = 0; row < rowNum; ++row) {
            float val = xGradLocal.GetValue(row * vlNum_ + nc);
            outLocal.SetValue(static_cast<int64_t>(nc) * rowNumAlign + row, static_cast<T>(val));
        }
    }

    if (NeedDebug()) {
        PRINTF("[TransOut] dGradNum=%ld hGradNum=%ld wGradNum=%ld wGradAlignF=%u rowNum=%ld rowNumAlign=%ld\n",
            dGradNum, hGradNum, wGradNum, wGradAlignF, rowNum, rowNumAlign);
        PrintNcRowMajor<T>(outLocal,
            static_cast<int32_t>(highAxisActual_),
            static_cast<int32_t>(rowNumAlign), 8, 32);
    }

    outputQue_.EnQue(outLocal);
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::CopyOut()
{
    LocalTensor<T> outLocal = outputQue_.DeQue<T>();

    int64_t rowNum = dGradActual_ * hGradActual_ * wGradAlignF_;
    int64_t rowNumAlign = ops::CeilAlign(
        static_cast<uint64_t>(rowNum),
        static_cast<uint64_t>(TRANS_ADDR_LEN));

    if (NeedDebug()) {
        PRINTF("[CopyOut] outOffset=%ld highAxisActual=%ld dGradActual=%ld hGradActual=%ld "
               "wGradActual=%ld wGradAlignF=%ld rowNum=%ld rowNumAlign=%ld\n",
            outOffset_, highAxisActual_, dGradActual_, hGradActual_, wGradActual_,
            wGradAlignF_, rowNum, rowNumAlign);
        PRINTF("[CopyOut] outHW=%ld outPlaneSize=%ld wInput_=%ld\n",
            outHW_, outPlaneSize_, wInput_);
    }

    LoopModeParams loopModeParamsT;
    loopModeParamsT.loop1Size = dGradActual_;
    loopModeParamsT.loop2Size = highAxisActual_;
    loopModeParamsT.loop1SrcStride = hGradActual_ * wGradAlignF_ * sizeof(T);
    loopModeParamsT.loop2SrcStride = rowNumAlign * sizeof(T);
    loopModeParamsT.loop1DstStride = outHW_ * sizeof(T);
    loopModeParamsT.loop2DstStride = outPlaneSize_ * sizeof(T);

    SetLoopModePara(loopModeParamsT, DataCopyMVType::UB_TO_OUT);

    DataCopyExtParams copyOutParamT = {
        static_cast<uint16_t>(hGradActual_),
        static_cast<uint32_t>(wGradActual_ * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>((wInput_ - wGradActual_) * sizeof(T)),
        static_cast<uint32_t>(0)
    };

    DataCopyPad(gradXGm_[outOffset_], outLocal, copyOutParamT);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    if (NeedDebug()) {
        for (int64_t nc = 0; nc < ((highAxisActual_ < 2) ? highAxisActual_ : 2); ++nc) {
            int64_t gmNcBase = outOffset_ + nc * outPlaneSize_;
            int64_t showNum = dGradActual_ * hGradActual_ * wGradActual_;
            if (showNum > 16) {
                showNum = 16;
            }
            PRINTF("[CopyOut GM after write] nc=%ld gmNcBase=%ld: ", nc, gmNcBase);
            for (int64_t i = 0; i < showNum; ++i) {
                PRINTF("%f ", static_cast<float>(gradXGm_.GetValue(gmNcBase + i)));
            }
            PRINTF("\n");
        }
    }

    outputQue_.FreeTensor(outLocal);
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::ProcessPerLoop()
{
    CopyIn();
    TransInput();
    ScaleInput();
    Compute();
    TransOut(dGradActual_, hGradActual_, wGradActual_);
    CopyOut();
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::Process()
{
    if (blockIdx_ >= static_cast<uint32_t>(usedCoreNum_)) {
        return;
    }

    for (int64_t loopIdx = 0; loopIdx < curCoreProcessNum_; ++loopIdx) {
        ScalarCompute(loopIdx);
        ProcessPerLoop();
    }
}

}  // namespace AdaptiveAvgPool3dGradOp

#endif  // ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H_