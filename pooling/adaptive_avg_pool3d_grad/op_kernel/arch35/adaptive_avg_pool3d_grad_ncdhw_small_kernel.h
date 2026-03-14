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
using COMPUTE_TYPE = float;

template <typename T>
__aicore__ inline T GetStartFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return (idx * sizeA) / sizeB;
}

template <typename T>
__aicore__ inline T GetEndFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return ((idx + 1) * sizeA + sizeB - 1) / sizeB;
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
class AdaptiveAvgPool3dGradNCDHWSmallKernel {
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() = default;

    __aicore__ inline void Init(
        GM_ADDR gradInput,   // 实际上传进来的是 y_grad
        GM_ADDR y,           // 实际上传进来的是 x_grad_out
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessPerLoop();

    __aicore__ inline void CopyIn();
    __aicore__ inline void TransInput();
    __aicore__ inline void Compute();
    __aicore__ inline void TransOut();
    __aicore__ inline void CopyOut();

private:
    __aicore__ inline bool NeedDebug() const
    {
        return blockIdx_ == 0 && curLoopIdx_ < 2;
    }

    __aicore__ inline void PrintColNcMajor(
        LocalTensor<COMPUTE_TYPE> t,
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

    TQue<QuePosition::VECIN, BUFFER_NUM> gradInputQue_; // 覆盖读入的 y_grad
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;   // 最终写回的 x_grad tile

    TBuf<> tempBuf0_; // y_grad trans [row][NC]
    TBuf<> tempBuf1_; // x_grad local [row][NC]
    TBuf<> tempBuf2_; // cast scratch

    GlobalTensor<T> gradInputGm_; // y_grad
    GlobalTensor<T> yGm_;         // x_grad_out

    uint32_t blockIdx_ = 0;
    int64_t curLoopIdx_ = -1;

    // 与 big-kernel 语义保持一致
    int64_t dOutput_ = 1;     // x_grad D
    int64_t hOutput_ = 1;     // x_grad H
    int64_t wOutput_ = 1;     // x_grad W

    int64_t dGradInput_ = 1;  // y_grad D
    int64_t hGradInput_ = 1;  // y_grad H
    int64_t wGradInput_ = 1;  // y_grad W

    int64_t highAxisInner_ = 1;
    int64_t highAxisTail_ = 1;
    int64_t highAxisOuter_ = 1;
    int64_t highAxisActual_ = 1;

    // 注意：这里 inner 语义与 big-kernel 一样，表示 x_grad owner tile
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

    int64_t outputBufferSize_ = 1;
    int64_t gradBufferSize_ = 1;
    int64_t avgValueBufferSize_ = 1;

    int64_t gradInputPlaneSize_ = 0; // y_grad plane size
    int64_t outputPlaneSize_ = 0;    // x_grad plane size

    int64_t highAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;

    // cover 到的 y_grad 区
    int64_t hGradInputActual_ = 0;
    int64_t dGradInputActual_ = 0;
    int64_t wGradInputActual_ = 0;

    int64_t highAxisGradInputOffset_ = 0;
    int64_t hAxisGradInputOffset_ = 0;
    int64_t dAxisGradInputOffset_ = 0;
    int64_t wAxisGradInputOffset_ = 0;

    int64_t dStLeftCornerIdx_ = 0;
    int64_t hStLeftCornerIdx_ = 0;
    int64_t wStLeftCornerIdx_ = 0;
    int64_t dEndRightCornerIdx_ = 0;
    int64_t hEndRightCornerIdx_ = 0;
    int64_t wEndRightCornerIdx_ = 0;

    // UB 中的对齐信息
    int64_t wGradInputAlignT_ = 1;
    int64_t wGradInputAlignF_ = 1;
    int64_t wOutputAlignF_ = 1;
};

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::ParseTilingData(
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
    GM_ADDR gradInput,
    GM_ADDR y,
    const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= static_cast<uint32_t>(usedCoreNum_)) {
        return;
    }

    gradInputPlaneSize_ = dGradInput_ * hGradInput_ * wGradInput_; // y_grad plane
    outputPlaneSize_ = dOutput_ * hOutput_ * wOutput_;             // x_grad plane

    curCoreProcessNum_ = (blockIdx_ + 1 == static_cast<uint32_t>(usedCoreNum_))
        ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradInputGm_.SetGlobalBuffer((__gm__ T*)gradInput); // y_grad
    yGm_.SetGlobalBuffer((__gm__ T*)y);                 // x_grad_out

    pipe_.InitBuffer(gradInputQue_, BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(tempBuf0_, avgValueBufferSize_);
    pipe_.InitBuffer(tempBuf1_, avgValueBufferSize_);
    pipe_.InitBuffer(tempBuf2_, avgValueBufferSize_);

    if (NeedDebug()) {
        PRINTF("[Init] blockIdx=%u usedCoreNum=%ld curCoreProcessNum=%ld\n",
            blockIdx_, usedCoreNum_, curCoreProcessNum_);
        PRINTF("[Init] y_grad D/H/W=(%ld,%ld,%ld)\n", dGradInput_, hGradInput_, wGradInput_);
        PRINTF("[Init] x_grad D/H/W=(%ld,%ld,%ld)\n", dOutput_, hOutput_, wOutput_);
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

    // 这里与 big-kernel 完全一致：
    // 从 x_grad owner tile 反推覆盖的 y_grad 读域
    dStLeftCornerIdx_ = GetStartFromOutputInputSize<int64_t>(
        dAxisIndex_ * dOutputInner_, dGradInput_, dOutput_);
    hStLeftCornerIdx_ = GetStartFromOutputInputSize<int64_t>(
        hAxisIndex_ * hOutputInner_, hGradInput_, hOutput_);
    wStLeftCornerIdx_ = GetStartFromOutputInputSize<int64_t>(
        wAxisIndex_ * wOutputInner_, wGradInput_, wOutput_);

    dEndRightCornerIdx_ = GetEndFromOutputInputSize<int64_t>(
        dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    hEndRightCornerIdx_ = GetEndFromOutputInputSize<int64_t>(
        hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    wEndRightCornerIdx_ = GetEndFromOutputInputSize<int64_t>(
        wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    dGradInputActual_ = dEndRightCornerIdx_ - dStLeftCornerIdx_;
    hGradInputActual_ = hEndRightCornerIdx_ - hStLeftCornerIdx_;
    wGradInputActual_ = wEndRightCornerIdx_ - wStLeftCornerIdx_;

    highAxisGradInputOffset_ = highAxisIndex_ * highAxisInner_ * gradInputPlaneSize_;
    dAxisGradInputOffset_ = dStLeftCornerIdx_ * hGradInput_ * wGradInput_;
    hAxisGradInputOffset_ = hStLeftCornerIdx_ * wGradInput_;
    wAxisGradInputOffset_ = wStLeftCornerIdx_;

    wGradInputAlignT_ = Ops::Base::CeilAlign(wGradInputActual_, static_cast<int64_t>(platform::GetUbBlockSize() / sizeof(T)));
    wGradInputAlignF_ = Ops::Base::CeilAlign(wGradInputActual_, static_cast<int64_t>(platform::GetUbBlockSize() / sizeof(COMPUTE_TYPE)));
    wOutputAlignF_ = Ops::Base::CeilAlign(wOutputActual_, static_cast<int64_t>(platform::GetUbBlockSize() / sizeof(COMPUTE_TYPE)));

    if (NeedDebug()) {
        PRINTF("[Scalar] loop=%ld highAxisIndex=%ld highAxisActual=%ld\n",
            loopNum, highAxisIndex_, highAxisActual_);
        PRINTF("[Scalar] x_grad tile start=(%ld,%ld,%ld) actual=(%ld,%ld,%ld)\n",
            dAxisIndex_ * dOutputInner_,
            hAxisIndex_ * hOutputInner_,
            wAxisIndex_ * wOutputInner_,
            dOutputActual_, hOutputActual_, wOutputActual_);
        PRINTF("[Scalar] y_grad cover start=(%ld,%ld,%ld) actual=(%ld,%ld,%ld)\n",
            dStLeftCornerIdx_, hStLeftCornerIdx_, wStLeftCornerIdx_,
            dGradInputActual_, hGradInputActual_, wGradInputActual_);
    }
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::CopyIn()
{
    LocalTensor<T> gradLocal = gradInputQue_.AllocTensor<T>();
    Duplicate<T>(gradLocal, static_cast<T>(0), gradBufferSize_ / sizeof(T));

    int64_t gradInputGmOffset =
        highAxisGradInputOffset_ + dAxisGradInputOffset_ + hAxisGradInputOffset_ + wAxisGradInputOffset_;

    // 读覆盖到的 y_grad 区，UB 布局：[NC][d][h][wAlignT]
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
    loopInfo.loopDstStride[1] = wGradInputAlignT_;
    loopInfo.loopDstStride[2] = wGradInputAlignT_ * hGradInputActual_;
    loopInfo.loopDstStride[3] = wGradInputAlignT_ * hGradInputActual_ * dGradInputActual_;

    static constexpr MultiCopyConfig config = {false};
    MultiCopyParams<T, 4> paramsMain = {loopInfo};
    DataCopy<T, 4, config>(gradLocal, gradInputGm_[gradInputGmOffset], paramsMain);

    gradInputQue_.EnQue(gradLocal);
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::TransInput()
{
    LocalTensor<T> gradLocal = gradInputQue_.DeQue<T>();

    LocalTensor<COMPUTE_TYPE> gradTrans = tempBuf0_.Get<COMPUTE_TYPE>();
    LocalTensor<COMPUTE_TYPE> gradCast = tempBuf2_.Get<COMPUTE_TYPE>();

    Duplicate<COMPUTE_TYPE>(gradTrans, 0.0f, avgValueBufferSize_ / sizeof(COMPUTE_TYPE));
    Duplicate<COMPUTE_TYPE>(gradCast, 0.0f, avgValueBufferSize_ / sizeof(COMPUTE_TYPE));

    const int64_t srcColsT = dGradInputActual_ * hGradInputActual_ * wGradInputAlignT_;
    const int64_t srcColsF = dGradInputActual_ * hGradInputActual_ * wGradInputAlignF_;
    const int64_t ncNum = highAxisActual_;
    const int64_t vlNum = platform::GetVRegSize() / sizeof(COMPUTE_TYPE);

    if constexpr (!std::is_same<T, COMPUTE_TYPE>::value) {
        Cast(gradCast, gradLocal, RoundMode::CAST_NONE, gradBufferSize_ / sizeof(T));
        PipeBarrier<PIPE_V>();
    }

    if constexpr (std::is_same<T, COMPUTE_TYPE>::value) {
        LocalTensor<COMPUTE_TYPE> src = gradLocal.template ReinterpretCast<COMPUTE_TYPE>();
        for (int64_t nc = 0; nc < ncNum; ++nc) {
            for (int64_t col = 0; col < srcColsF; ++col) {
                gradTrans.SetValue(col * vlNum + nc, src.GetValue(nc * srcColsT + col));
            }
        }
    } else {
        for (int64_t nc = 0; nc < ncNum; ++nc) {
            for (int64_t col = 0; col < srcColsF; ++col) {
                gradTrans.SetValue(col * vlNum + nc, gradCast.GetValue(nc * srcColsT + col));
            }
        }
    }

    PipeBarrier<PIPE_V>();
    gradInputQue_.FreeTensor(gradLocal);

    if (NeedDebug()) {
        PRINTF("[TransInput]\n");
        PrintColNcMajor(gradTrans, static_cast<int32_t>(srcColsF), static_cast<int32_t>(vlNum), 16, 8);
    }
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::Compute()
{
    const int64_t vlNum = platform::GetVRegSize() / sizeof(COMPUTE_TYPE);

    LocalTensor<COMPUTE_TYPE> gradTrans = tempBuf0_.Get<COMPUTE_TYPE>();
    LocalTensor<COMPUTE_TYPE> outLocal = tempBuf1_.Get<COMPUTE_TYPE>();

    Duplicate<COMPUTE_TYPE>(outLocal, 0.0f, avgValueBufferSize_ / sizeof(COMPUTE_TYPE));

    // 这里按 x_grad owner tile 遍历，每个 x_grad 点反查哪些 y_grad 覆盖它
    for (int64_t odLocal = 0; odLocal < dOutputActual_; ++odLocal) {
        int64_t odGlobal = dAxisIndex_ * dOutputInner_ + odLocal;

        int64_t odSt = (odGlobal * dGradInput_) / dOutput_;
        int64_t odEd = ((odGlobal + 1) * dGradInput_ + dOutput_ - 1) / dOutput_;

        int64_t odReadSt = std::max<int64_t>(odSt, dStLeftCornerIdx_);
        int64_t odReadEd = std::min<int64_t>(odEd, dEndRightCornerIdx_);

        for (int64_t ohLocal = 0; ohLocal < hOutputActual_; ++ohLocal) {
            int64_t ohGlobal = hAxisIndex_ * hOutputInner_ + ohLocal;

            int64_t ohSt = (ohGlobal * hGradInput_) / hOutput_;
            int64_t ohEd = ((ohGlobal + 1) * hGradInput_ + hOutput_ - 1) / hOutput_;

            int64_t ohReadSt = std::max<int64_t>(ohSt, hStLeftCornerIdx_);
            int64_t ohReadEd = std::min<int64_t>(ohEd, hEndRightCornerIdx_);

            for (int64_t owLocal = 0; owLocal < wOutputActual_; ++owLocal) {
                int64_t owGlobal = wAxisIndex_ * wOutputInner_ + owLocal;

                int64_t owSt = (owGlobal * wGradInput_) / wOutput_;
                int64_t owEd = ((owGlobal + 1) * wGradInput_ + wOutput_ - 1) / wOutput_;

                int64_t owReadSt = std::max<int64_t>(owSt, wStLeftCornerIdx_);
                int64_t owReadEd = std::min<int64_t>(owEd, wEndRightCornerIdx_);

                int64_t kernelSize =
                    (odEd - odSt) * (ohEd - ohSt) * (owEd - owSt);

                COMPUTE_TYPE scale = static_cast<COMPUTE_TYPE>(1.0f / static_cast<float>(kernelSize));

                int64_t dstBase =
                    ((odLocal * hOutputActual_ + ohLocal) * wOutputAlignF_ + owLocal) * vlNum;

                for (int64_t id = odReadSt; id < odReadEd; ++id) {
                    int64_t idReadLocal = id - dStLeftCornerIdx_;
                    for (int64_t ih = ohReadSt; ih < ohReadEd; ++ih) {
                        int64_t ihReadLocal = ih - hStLeftCornerIdx_;
                        for (int64_t iw = owReadSt; iw < owReadEd; ++iw) {
                            int64_t iwReadLocal = iw - wStLeftCornerIdx_;

                            int64_t srcBase =
                                ((idReadLocal * hGradInputActual_ + ihReadLocal) * wGradInputAlignF_ + iwReadLocal) * vlNum;

                            for (int64_t nc = 0; nc < highAxisActual_; ++nc) {
                                COMPUTE_TYPE oldVal = outLocal.GetValue(dstBase + nc);
                                COMPUTE_TYPE addVal = gradTrans.GetValue(srcBase + nc) * scale;
                                outLocal.SetValue(dstBase + nc, oldVal + addVal);
                            }
                        }
                    }
                }
            }
        }
    }

    if (NeedDebug()) {
        PRINTF("[Compute x_grad local structured]\n");
        PrintColNcMajor(outLocal,
            static_cast<int32_t>(dOutputActual_ * hOutputActual_ * wOutputAlignF_),
            static_cast<int32_t>(vlNum), 32, 8);
    }
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::TransOut()
{
    LocalTensor<COMPUTE_TYPE> srcLocal = tempBuf1_.Get<COMPUTE_TYPE>();
    LocalTensor<T> outLocal = outputQue_.AllocTensor<T>();

    const int64_t vlNum = platform::GetVRegSize() / sizeof(COMPUTE_TYPE);
    const int64_t rowNum = dOutputActual_ * hOutputActual_ * wOutputAlignF_;
    const int64_t rowNumAlign = Ops::Base::CeilAlign(rowNum, TRANS_ADDR_LEN);

    Duplicate<T>(outLocal, static_cast<T>(0), outputBufferSize_ / sizeof(T));

    for (int64_t nc = 0; nc < highAxisActual_; ++nc) {
        for (int64_t row = 0; row < rowNum; ++row) {
            COMPUTE_TYPE v = srcLocal.GetValue(row * vlNum + nc);
            outLocal.SetValue(nc * rowNumAlign + row, static_cast<T>(v));
        }
    }

    outputQue_.EnQue(outLocal);
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::CopyOut()
{
    LocalTensor<T> yLocal = outputQue_.DeQue<T>();

    int64_t outputPlaneHW = hOutput_ * wOutput_;
    int64_t outputPlaneDHW = dOutput_ * outputPlaneHW;

    int64_t ncBase = highAxisIndex_ * highAxisInner_ * outputPlaneDHW;
    int64_t dBase = dAxisIndex_ * dOutputInner_ * outputPlaneHW;
    int64_t hBase = hAxisIndex_ * hOutputInner_ * wOutput_;
    int64_t wBase = wAxisIndex_ * wOutputInner_;
    int64_t outputGmOffset = ncBase + dBase + hBase + wBase;

    const int64_t rowNumAlign =
        Ops::Base::CeilAlign(dOutputActual_ * hOutputActual_ * wOutputAlignF_, TRANS_ADDR_LEN);

    // 这里 direct write 是安全的，因为 owner tile 与 big-kernel 一致
    for (int64_t nc = 0; nc < highAxisActual_; ++nc) {
        int64_t ubNcBase = nc * rowNumAlign;
        int64_t gmNcBase = outputGmOffset + nc * outputPlaneDHW;

        for (int64_t d = 0; d < dOutputActual_; ++d) {
            for (int64_t h = 0; h < hOutputActual_; ++h) {
                int64_t ubRowBase = (d * hOutputActual_ + h) * wOutputAlignF_;
                int64_t gmBase = gmNcBase + d * outputPlaneHW + h * wOutput_;
                for (int64_t w = 0; w < wOutputActual_; ++w) {
                    yGm_.SetValue(gmBase + w, yLocal.GetValue(ubNcBase + ubRowBase + w));
                }
            }
        }
    }

    outputQue_.FreeTensor(yLocal);
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::ProcessPerLoop()
{
    CopyIn();
    TransInput();
    Compute();
    TransOut();
    CopyOut();
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::Process()
{
    if (blockIdx_ >= static_cast<uint32_t>(usedCoreNum_)) {
        return;
    }

    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; ++loopNum) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}

}  // namespace AdaptiveAvgPool3dGradOp

#endif  // ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H_