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
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel.H
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "adaptive_avg_pool3d_grad_struct.h"



namespace AdaptiveAvgPool3dGradOp
{
using namespace AscendC;
using namespace AdaptiveAvgPool3dGradOp;

constexpr uint32_t BUFFER_NUM = 2;
constexpr int64_t DOUBLE = 2;

using computeType = float;
//根据输出窗口的索引反推输入窗口的起始索引和终止索引  把iLen均匀地切分成oLen份
__aicore__ inline int64_t GetStartIndex(int64_t oIndex, int64_t iLen, int64_t oLen)
{   
    return (oIndex * iLen) / oLen;
};
__aicore__ inline int64_t GetEndIndex(int64_t oIndex, int64_t iLen, int64_t oLen)
{
    return ((oIndex + 1) * iLen + oLen - 1) / oLen;
};

template <typename T, typename INDEX>
class AdaptiveAvgPool3dGradNCDHWSmallKernel
{
public:
    __aicore__ inline MaxPool3DGradWithNCDHWKernel(void){};
    __aicore__ inline void Init(GM_ADDR y_grad, GM_ADDR x_grad, TPipe& pipeIn,
                                const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);
    __aicore__ inline void ParseTilingData(const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);
    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void ProcessNoBlock();
    __aicore__ inline void CopyOut();

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradInputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;

    GlobalTensor<T1> gradInputGm_;
    GlobalTensor<T1> yGm_;

    uint32_t blockIdx_ = 0;

    int64_t dInput = 1; //grad
    int64_t hInput = 1;
    int64_t wInput = 1;
    int64_t dOutput = 1; //x&&output
    int64_t hOutput = 1;
    int64_t wOutput = 1;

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
    int64_t gradBufferSize_ = 1;
    int64_t highAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;

    int64_t hActual_ = 0;
    int64_t dActual_ = 0;
    int64_t wActual_ = 0;
    int64_t wAligned_ = 0;

    int64_t highAxisOffset_ = 0;
    int64_t hAxisOffset_ = 0;
    int64_t dAxisOffset_ = 0;
    int64_t wAxisOffset_ = 0;

    int64_t PlaneSize_ = 1;

    int64_t dProBatchSize_ = 1;
    int64_t hProBatchSize_ = 1;
    int64_t wProBatchSize_ = 1;
    int64_t curDProBatchSize_ = 1;
    int64_t curHProBatchSize_ = 1;
    int64_t curWProBatchSize_ = 1;
    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();

    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK =
        BLOCK_SIZE / sizeof(T1) >= BLOCK_SIZE / sizeof(T2) ? BLOCK_SIZE / sizeof(T1) : BLOCK_SIZE / sizeof(T2);
    constexpr static int64_t VREG_LENGTH_DATA_NUM_T2 = platform::GetVRegSize() / sizeof(T2);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ParseTilingData(
                                    const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    dInput = tilingData.dInput;
    hInput = tilingData.hInput;
    wInput = tilingData.wInput;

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
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Init(GM_ADDR y_grad, GM_ADDR x_grad, TPipe& pipeIn,
                                const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);
    //整核还是尾核
    curCoreProcessNum_ = (blockIdx + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;
    gradInputGm_.SetGlobalBuffer((__gm__ T*) y_grad);
    yGm_.SetGlobalBuffer((__gm__ T*) x_grad);

    pipe_ = pipeIn;
    pipe_.InitBuffer(gradInputQue_, BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(helpBuf_, BUFFER_NUM, HELP_BUFFER);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Init::ScalarCompute(int64_t loopNum)
{   
    //dOutputInner:切后地长度
    //dOutputOuter_:切后地块数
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

    wOutputAligned_ =
        (wOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    //
    int64_t dActualStart = GetStartIndex(dAxisIndex_ * dOutputInner_, dInput_, dOutput_); 
    int64_t dActualEnd = GetEndIndex(dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dInput_, dOutput_);
    int64_t hActualStart = GetStartIndex(hAxisIndex_ * hOutputInner_, hInput_, hOutput_);
    int64_t hActualEnd = GetEndIndex(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hInput_, hOutput_);
    int64_t wActualStart = GetStartIndex(wAxisIndex_ * wOutputInner_, wInput_, wOutput_);
    int64_t wActualEnd = GetEndIndex(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wInput_, wOutput_);
    wActual_ = wActualEnd - wActualStart; 
    wAligned_ =
        (wActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    hActual_ = hActualEnd - hActualStart; 
    dActual_ = dActualEnd - dActualStart; 
    
    highAxisOffset_ = highAxisIndex_ * highAxisInner_ * PlaneSize_;
    dAxisOffset_ = dActualStart * h_ * w_;
    hAxisOffset_ = hActualStart * w_;
    wAxisOffset_ = wActualStart;
}

template <typename T, typename INDEX>
__aicore__ inline void CopyIn()
{
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();
    LocalTensor<T2> Local = Que_.AllocTensor<T2>();
    int64_t planeHW = h_ * w_;
    int64_t GmOffset = highAxisOffset_ + dAxisOffset_ + hAxisOffset_ + wAxisOffset_; 
    DataCopyPadExtParams<T1> paramsT1 = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT1;
    loopModeParamsT1.loop1Size = dActual_;
    loopModeParamsT1.loop2Size = highAxisActual_;
    loopModeParamsT1.loop1SrcStride = planeHW * sizeof(T1); 
    loopModeParamsT1.loop2SrcStride = PlaneSize_ * sizeof(T1);     
    loopModeParamsT1.loop1DstStride = hActual_ * wAligned_ * sizeof(T1);
    loopModeParamsT1.loop2DstStride = dActual_ * hActual_ * wAligned_ * sizeof(T1);

    SetLoopModePara(loopModeParamsT1, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyOutParamT1 = {
        static_cast<uint16_t>(hActual_), 
        static_cast<uint32_t>(wActual_ * sizeof(T1)), 
        static_cast<uint32_t>((w_ - wActual_) * sizeof(T1)), 
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};

    DataCopyPad(gradLocal, gradGm_[GmOffset], copyOutParamT1, paramsT1);
    
    DataCopyPadExtParams<T2> paramsT2 = {false, 0, 0, 0};                 
    LoopModeParams loopModeParamsT2;
    loopModeParamsT2.loop1Size = dActual_;
    loopModeParamsT2.loop2Size = highAxisActual_;
    loopModeParamsT2.loop1SrcStride = planeHW * sizeof(T2);
    loopModeParamsT2.loop2SrcStride = PlaneSize_ * sizeof(T2);
    loopModeParamsT2.loop1DstStride = hActual_ * wAligned_ * sizeof(T2);
    loopModeParamsT2.loop2DstStride = dActual_ * hActual_ * wAligned_ * sizeof(T2);

    uint32_t dstStrideT2 = (wAligned_ - wActual_) * sizeof(T2) / BLOCK_SIZE;
    SetLoopModePara(loopModeParamsT2, DataCopyMVType::OUT_TO_UB);
    DataCopyExtParams copyOutParamT2 = {
        static_cast<uint16_t>(hActual_),
        static_cast<uint32_t>(wActual_ * sizeof(T2)),
        static_cast<uint32_t>((w_ - wActual_) * sizeof(T2)),
        static_cast<uint32_t>(dstStrideT2), static_cast<uint32_t>(0)};

    DataCopyPad(Local, Gm_[GmOffset], copyOutParamT2, paramsT2);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradQue_.EnQue(gradLocal);
    Que_.EnQue(Local);
}


}
#endif