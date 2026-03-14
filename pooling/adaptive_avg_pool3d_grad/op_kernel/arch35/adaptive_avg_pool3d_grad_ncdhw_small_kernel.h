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
 * \brief AdaptiveAvgPool3dGrad NCDHW small-kernel impl
 *
 * 说明：
 * 1. tiling 完全复用 big-kernel 的 tilingData / tiling 语义
 * 2. 只在 kernel 侧实现 small-kernel 的 NC 转置并行
 * 3. 当前 tile 的 y_grad: [NC, DO, HO, WO_ALIGN]
 * 4. 转置后布局: [ROW_ALIGN, NC_ALIGN]，其中 ROW = DO * HO * WO_ALIGN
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

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t DOUBLE = 2;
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
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() {}

    __aicore__ inline void Init(
        GM_ADDR gradInput, GM_ADDR y, TPipe& pipeIn,
        const AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35& tilingData);

    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35& tilingData);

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

    __aicore__ inline int64_t GetGradInputOffset(
        int64_t ncIdx, int64_t idLocal, int64_t ihLocal, int64_t iwLocal) const;

    __aicore__ inline int64_t GetGradRowOffset(
        int64_t rowIdx, int64_t ncIdx) const;

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TQue<QuePosition::VECCALC, BUFFER_NUM> transQue_;

    GlobalTensor<T> gradInputGm_;  // 输入 y_grad
    GlobalTensor<T> yGm_;          // 输出 gradInput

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
    int64_t gradInputBufferSize_ = 1;

    int64_t highAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;

    int64_t hGradInputActual_ = 0;
    int64_t dGradInputActual_ = 0;
    int64_t wGradInputActual_ = 0;
    int64_t wGradInputAligned_ = 0;

    int64_t gradInputPlaneSize_ = 0;
    int64_t outputPlaneSize_ = 0;
    int64_t outputDhwSize_ = 0;

    int64_t dStLeftCornerIdx_ = 0;
    int64_t hStLeftCornerIdx_ = 0;
    int64_t wStLeftCornerIdx_ = 0;
    int64_t dEndRightCornerIdx_ = 0;
    int64_t hEndRightCornerIdx_ = 0;
    int64_t wEndRightCornerIdx_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T);
};

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ParseTilingData(
    const AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35& tilingData)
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
    gradInputBufferSize_ = tilingData.gradInputBufferSize;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Init(
    GM_ADDR gradInput, GM_ADDR y, TPipe& pipeIn,
    const AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    gradInputPlaneSize_ = dGradInput_ * hGradInput_ * wGradInput_;
    outputPlaneSize_ = hOutput_ * wOutput_;
    outputDhwSize_ = dOutput_ * outputPlaneSize_;

    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradInputGm_.SetGlobalBuffer((__gm__ T*)gradInput); // y_grad
    yGm_.SetGlobalBuffer((__gm__ T*)y);                 // gradInput output

    pipe_ = pipeIn;
    pipe_.InitBuffer(gradQue_, BUFFER_NUM, gradInputBufferSize_);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(transQue_, BUFFER_NUM, gradInputBufferSize_); // 复用同大小 buffer 存转置结果
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScalarCompute(int64_t loopNum)
{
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

    dStLeftCornerIdx_ = GetStartFromOutputInputSize(dAxisIndex_ * dOutputInner_, dGradInput_, dOutput_);
    hStLeftCornerIdx_ = GetStartFromOutputInputSize(hAxisIndex_ * hOutputInner_, hGradInput_, hOutput_);
    wStLeftCornerIdx_ = GetStartFromOutputInputSize(wAxisIndex_ * wOutputInner_, wGradInput_, wOutput_);

    dEndRightCornerIdx_ = GetEndFromOutputInputSize(
        dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    hEndRightCornerIdx_ = GetEndFromOutputInputSize(
        hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    wEndRightCornerIdx_ = GetEndFromOutputInputSize(
        wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    dGradInputActual_ = dEndRightCornerIdx_ - dStLeftCornerIdx_;
    hGradInputActual_ = hEndRightCornerIdx_ - hStLeftCornerIdx_;
    wGradInputActual_ = wEndRightCornerIdx_ - wStLeftCornerIdx_;

    wOutputAligned_ =
        (wOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    wGradInputAligned_ =
        (wGradInputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
}

template <typename T, typename INDEX>
__aicore__ inline int64_t AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::GetGradInputOffset(
    int64_t ncIdx, int64_t idLocal, int64_t ihLocal, int64_t iwLocal) const
{
    return ncIdx * (dGradInputActual_ * hGradInputActual_ * wGradInputAligned_) +
           idLocal * (hGradInputActual_ * wGradInputAligned_) +
           ihLocal * wGradInputAligned_ +
           iwLocal;
}

template <typename T, typename INDEX>
__aicore__ inline int64_t AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::GetGradRowOffset(
    int64_t rowIdx, int64_t ncIdx) const
{
    // 转置后 layout: [row, nc]
    return rowIdx * highAxisActual_ + ncIdx;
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

    DataCopyPad(gradLocal, gradInputGm_[outputGmOffset], copyInParams, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    gradQue_.EnQue(gradLocal);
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

    uint64_t transPoseAlign = BLOCK_SIZE / sizeof(T);
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / BLOCK_SIZE;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;
        for (int32_t i = 0; i < TRANS_ADDR_LEN; ++i) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.dstRepStride = 0;
            transDataParams.srcRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; ++rowLoopIdx) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; ++i) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(
                    dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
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

    uint64_t transPoseAlign = BLOCK_SIZE / sizeof(I);
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(I) / BLOCK_SIZE;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; ++i) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TRANS_LEN_B32; ++i) {
            dstList[i * 2] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dst[i * rowNum + transPoseAlign].GetPhyAddr());
        }

        if (transDataParams.repeatTimes == 1) {
            transDataParams.dstRepStride = 0;
            transDataParams.srcRepStride = 0;
        }
        TransDataTo5HD<I>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; ++rowLoopIdx) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; ++i) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < TRANS_LEN_B32; ++i) {
                dstList[i * 2] = static_cast<uint64_t>(
                    dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<I>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransInput()
{
    // src: [NC, DO, HO, WO_ALIGN]
    // dst: [ROW_ALIGN, NC]
    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();
    LocalTensor<T> transLocal = transQue_.AllocTensor<T>();

    uint32_t rowNum = static_cast<uint32_t>(dOutputActual_ * hOutputActual_ * wOutputAligned_);
    uint32_t rowNumAlign = (rowNum + TRANS_ADDR_LEN - 1) / TRANS_ADDR_LEN * TRANS_ADDR_LEN;
    uint32_t colNum = static_cast<uint32_t>(highAxisActual_);

    if constexpr (std::is_same<T, float>::value) {
        TransposeB32<T>(transLocal, gradLocal, rowNumAlign, colNum);
    } else {
        TransposeB16(transLocal, gradLocal, rowNumAlign, colNum);
    }

    gradQue_.FreeTensor(gradLocal);
    transQue_.EnQue(transLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Compute()
{
    LocalTensor<T> transLocal = transQue_.DeQue<T>();
    LocalTensor<COMPUTE_TYPE> outLocal = outputQue_.AllocTensor<COMPUTE_TYPE>();

    int64_t outElemCount =
        highAxisActual_ * dGradInputActual_ * hGradInputActual_ * wGradInputAligned_;
    Duplicate(outLocal, COMPUTE_TYPE(0), outElemCount);

    __local_mem__ T* transAddr = (__local_mem__ T*)transLocal.GetPhyAddr();
    __local_mem__ COMPUTE_TYPE* outAddr = (__local_mem__ COMPUTE_TYPE*)outLocal.GetPhyAddr();

    // 小 kernel 路径：
    // 对 output tile 中每个 (od,oh,ow)，同一个 kernelSize 对所有 NC 都相同，
    // 因此先从转置后的 [row, nc] 中取一整条 NC，再 scatter 到 gradInput tile。
    for (int64_t od = 0; od < dOutputActual_; ++od) {
        int64_t odGlobal = dAxisIndex_ * dOutputInner_ + od;
        int64_t dStart = GetStartFromOutputInputSize(odGlobal, dGradInput_, dOutput_);
        int64_t dEnd   = GetEndFromOutputInputSize(odGlobal, dGradInput_, dOutput_);
        int64_t dStartLocal = dStart - dStLeftCornerIdx_;
        int64_t dEndLocal   = dEnd - dStLeftCornerIdx_;

        for (int64_t oh = 0; oh < hOutputActual_; ++oh) {
            int64_t ohGlobal = hAxisIndex_ * hOutputInner_ + oh;
            int64_t hStart = GetStartFromOutputInputSize(ohGlobal, hGradInput_, hOutput_);
            int64_t hEnd   = GetEndFromOutputInputSize(ohGlobal, hGradInput_, hOutput_);
            int64_t hStartLocal = hStart - hStLeftCornerIdx_;
            int64_t hEndLocal   = hEnd - hStLeftCornerIdx_;

            for (int64_t ow = 0; ow < wOutputActual_; ++ow) {
                int64_t owGlobal = wAxisIndex_ * wOutputInner_ + ow;
                int64_t wStart = GetStartFromOutputInputSize(owGlobal, wGradInput_, wOutput_);
                int64_t wEnd   = GetEndFromOutputInputSize(owGlobal, wGradInput_, wOutput_);
                int64_t wStartLocal = wStart - wStLeftCornerIdx_;
                int64_t wEndLocal   = wEnd - wStLeftCornerIdx_;

                int64_t kernelSize = (dEnd - dStart) * (hEnd - hStart) * (wEnd - wStart);
                COMPUTE_TYPE scale = COMPUTE_TYPE(1.0f) / static_cast<COMPUTE_TYPE>(kernelSize);

                int64_t rowIdx = od * (hOutputActual_ * wOutputAligned_) + oh * wOutputAligned_ + ow;

                // NC 向量一起处理：同一 row 的 kernelSize 相同
                for (int64_t nc = 0; nc < highAxisActual_; ++nc) {
                    COMPUTE_TYPE gradVal =
                        static_cast<COMPUTE_TYPE>(transAddr[GetGradRowOffset(rowIdx, nc)]) * scale;

                    for (int64_t id = dStartLocal; id < dEndLocal; ++id) {
                        for (int64_t ih = hStartLocal; ih < hEndLocal; ++ih) {
                            int64_t baseOffset = GetGradInputOffset(nc, id, ih, 0);
                            for (int64_t iw = wStartLocal; iw < wEndLocal; ++iw) {
                                outAddr[baseOffset + iw] += gradVal;
                            }
                        }
                    }
                }
            }
        }
    }

    transQue_.FreeTensor(transLocal);

    // 输出 buffer 仍然保持 float，CopyOut 前再按 T 回写
    outputQue_.EnQue(outLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyOut()
{
    LocalTensor<COMPUTE_TYPE> outLocal = outputQue_.DeQue<COMPUTE_TYPE>();

    // 如果 T 不是 float，需要先 cast
    LocalTensor<T> castLocal = outLocal.ReinterpretCast<T>();
    if constexpr (!std::is_same<T, COMPUTE_TYPE>::value) {
        int64_t count = highAxisActual_ * dGradInputActual_ * hGradInputActual_ * wGradInputAligned_;
        Cast(castLocal, outLocal, RoundMode::CAST_RINT, count);
    }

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

    DataCopyPad(yGm_[gradInputGmOffset], castLocal, copyOutParam);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    outputQue_.FreeTensor(outLocal);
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