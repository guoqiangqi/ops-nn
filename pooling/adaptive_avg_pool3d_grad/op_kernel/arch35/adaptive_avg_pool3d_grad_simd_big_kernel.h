/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool_grad_with_argmax_simd_impl.h
 * \brief
 */

#ifndef ADAPTIVE_POOL3D_GRAD_SIMD_BIG_KERNEL_IMPL_H_
#define ADAPTIVE_POOL3D_GRAD_SIMD_BIG_KERNEL_IMPL_H_

#include <cstdio>
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "adaptive_avg_pool3d_grad_tiling_data.h"

namespace AdaptiveAvgPool3dGrad
{
using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t HELP_BUFFER = 2048;

template<typename T>
__aicore__ inline T GetStartFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return (idx * sizeA) / sizeB;
}

template<typename T>
__aicore__ inline T GetEndFromOutputInputSize(T idx, T sizeA, T sizeB)
{
    return ((idx + 1) * sizeA) / sizeB;
}

template <typename T, typename INDEX>
class AdaptiveAvgPool3dGradNCDHWBigKernel
{
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWBigKernel(void){};
    __aicore__ inline void Init(GM_ADDR gradInput, GM_ADDR y, TPipe& pipeIn,
                                const AdaptiveAvgPool3dGradBigKernelTilingData& tilingData);
    __aicore__ inline void ParseTilingData(const AdaptiveAvgPool3dGradBigKernelTilingData& tilingData);
    __aicore__ inline void Process();
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradInputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;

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

    int64_t highAxisGradInputOffset_ = 0;
    int64_t hAxisGradInputOffset_ = 0;
    int64_t dAxisGradInputOffset_ = 0;
    int64_t wAxisGradInputOffset_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();

    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T);
    constexpr static int64_t VREG_LENGTH_DATA_NUM_T2 = platform::GetVRegSize() / sizeof(T);
};


template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::ParseTilingData(
    const AdaptiveAvgPool3dGradBigKernelTilingData& tilingData)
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
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::Init(
    GM_ADDR gradInput, GM_ADDR y, TPipe& pipeIn,
    const AdaptiveAvgPool3dGradBigKernelTilingData& tilingData)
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
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(gradInputQue_, BUFFER_NUM, gradInputBufferSize_);
    pipe_.InitBuffer(helpBuf_, HELP_BUFFER);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::ScalarCompute(int64_t loopNum)
{   
    // idx * proNum + 当前loopNum ?TODO: 不需要考虑尾核吗
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;  
    // nc轴切分的索引
    highAxisIndex_ = baseBlockIdx / (dOutputOuter_ * hOutputOuter_ * wOutputOuter_); 
    // 理论上只会有一个走Tail?
    highAxisActual_ = highAxisIndex_ == (highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_; 
    // 算 d h w
    int64_t tempTail = baseBlockIdx % (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);  
    // 算d
    dAxisIndex_ = tempTail / (hOutputOuter_ * wOutputOuter_); 
    // d是否尾轴
    dOutputActual_ = dAxisIndex_ == (dOutputOuter_ - 1) ? dOutputTail_ : dOutputInner_; 
    int64_t tempTail2 = tempTail % (hOutputOuter_ * wOutputOuter_);  
    hAxisIndex_ = tempTail2 / wOutputOuter_;  
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_; 
    wAxisIndex_ = tempTail2 % wOutputOuter_;
    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;

    printf("dAxisIndex_:%ld", dAxisIndex_);
    printf("dOutputActual_:%ld", dOutputActual_);
    printf("hAxisIndex_:%ld", hAxisIndex_);
    printf("hOutputActual_:%ld", hOutputActual_);
    printf("wAxisIndex_:%ld", wAxisIndex_);
    printf("wOutputActual_:%ld", wOutputActual_);

    // 以上计算得到 本ub在gm上的所有偏移
    // 计算 左上角的 std sth stw
    // 计算 右下角的 edd edh edw
    // 乘以小的 除以大的 算的是小的
    int64_t dStLeftCornerIdx = GetStartFromOutputInputSize(dAxisIndex_, dGradInput_, dOutput_);
    int64_t hStLeftCornerIdx = GetStartFromOutputInputSize(hAxisIndex_, hGradInput_, hOutput_);
    int64_t wStLeftCornerIdx = GetStartFromOutputInputSize(wAxisIndex_, wGradInput_, wOutput_);
    int64_t dEndRightCornerIdx = GetEndFromOutputInputSize(dAxisIndex_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    int64_t hEndRightCornerIdx = GetEndFromOutputInputSize(hAxisIndex_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    int64_t wEndRightCornerIdx = GetEndFromOutputInputSize(wAxisIndex_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    printf("dStLeftCornerIdx:%ld", dStLeftCornerIdx);
    printf("hStLeftCornerIdx:%ld", hStLeftCornerIdx);
    printf("wStLeftCornerIdx:%ld", wStLeftCornerIdx);
    printf("dEndRightCornerIdx:%ld", dEndRightCornerIdx);
    printf("hEndRightCornerIdx:%ld", hEndRightCornerIdx);
    printf("wEndRightCornerIdx:%ld", wEndRightCornerIdx);

    // 32B对齐 CeilAlign
    wOutputAligned_ =
        (wOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    // // 根据input反算argmax需要的范围
    // // Adamaxpool 直接左上角右下角一算就可以得到grad的范围了
    // int64_t dArgmaxActualStart = PStart(dAxisIndex_ * dOutputInner_, padD_, kernelD_, dilationD_, strideD_);
    // int64_t dArgmaxActualEnd = PEnd(dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, padD_, strideD_, dArgmax_);
    // int64_t hArgmaxActualStart = PStart(hAxisIndex_ * hOutputInner_, padH_, kernelH_, dilationH_, strideH_);
    // int64_t hArgmaxActualEnd = PEnd(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, padH_, strideH_, hArgmax_);
    // int64_t wArgmaxActualStart = PStart(wAxisIndex_ * wOutputInner_, padW_, kernelW_, dilationW_, strideW_);
    // int64_t wArgmaxActualEnd = PEnd(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, padW_, strideW_, wArgmax_);

    // 算一下 要把argmax也搬进来
    wGradInputActual_ = wEndRightCornerIdx - wStLeftCornerIdx;
    wGradInputAligned_ =
        (wGradInputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;

    hGradInputActual_ = hEndRightCornerIdx - hStLeftCornerIdx;
    dGradInputActual_ = dEndRightCornerIdx - dStLeftCornerIdx;

    // nc轴切分索引* 每个切分内nc数量* argmax单个大小
    highAxisGradInputOffset_ = highAxisIndex_ * highAxisInner_ * gradInputPlaneSize_;
    dAxisGradInputOffset_ = dStLeftCornerIdx * hGradInput_ * wGradInput_;
    hAxisGradInputOffset_ = hStLeftCornerIdx * wGradInput_;
    wAxisGradInputOffset_ = wStLeftCornerIdx;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::CopyIn()
{
    LocalTensor<T> gradInputLocal = gradInputQue_.AllocTensor<T>();
    int64_t planeHW = hGradInput_ * wGradInput_;
    // gm上偏移
    int64_t gradInputGmOffset = highAxisGradInputOffset_ + dAxisGradInputOffset_ + hAxisGradInputOffset_ + wAxisGradInputOffset_;
    DataCopyPadExtParams<T> paramsT = {false, 0, 0, 0};
    LoopModeParams loopModeParamsT;
    // 两个循环 nc轴 d轴
    loopModeParamsT.loop1Size = dGradInput_;
    loopModeParamsT.loop2Size = highAxisActual_;
    // h轴src stride HW的大小*数据量
    // w轴就是dhw
    loopModeParamsT.loop1SrcStride = planeHW * sizeof(T); 
    loopModeParamsT.loop2SrcStride = gradInputPlaneSize_ * sizeof(T);     
    loopModeParamsT.loop1DstStride = hGradInputActual_ * wGradInputAligned_ * sizeof(T);
    loopModeParamsT.loop2DstStride = dGradInputActual_ * hGradInputActual_ * wGradInputAligned_ * sizeof(T);

    SetLoopModePara(loopModeParamsT, DataCopyMVType::OUT_TO_UB);
    // block Count  block Len srcstride
    DataCopyExtParams copyOutParamT = {
        static_cast<uint16_t>(hGradInputActual_), 
        static_cast<uint32_t>(wGradInputActual_ * sizeof(T)), 
        static_cast<uint32_t>((wGradInput_ - wGradInputActual_) * sizeof(T)), 
        static_cast<uint32_t>(0), static_cast<uint32_t>(0)};

    DataCopyPad(gradInputLocal, gradInputGm_[gradInputGmOffset], copyOutParamT, paramsT);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
    gradInputQue_.EnQue(gradInputLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::CopyOut()
{
    // LocalTensor<T> yLocal = outputQue_.DeQue<T>();
    int64_t outputPlaneSize = hOutput_ * wOutput_;
    int64_t outputPlaneDHW = dOutput_ * outputPlaneSize; 
    int64_t ncBase = highAxisIndex_ * highAxisInner_ * outputPlaneDHW; 
    int64_t dBase = dAxisIndex_ * dOutputInner_ * outputPlaneSize;
    int64_t hBase = hAxisIndex_ * hOutputInner_ * wOutput_;
    int64_t wBase = wAxisIndex_ * wOutputInner_;
    int64_t outputGmOffset = ncBase + dBase + hBase + wBase;

    // LoopModeParams loopModeParamsT;
    // loopModeParamsT.loop1Size = dOutputActual_;
    // loopModeParamsT.loop2Size = highAxisActual_;
    // loopModeParamsT.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
    // loopModeParamsT.loop2SrcStride = dOutputActual_ * hOutputActual_ * wOutputAligned_ * sizeof(T);
    // loopModeParamsT.loop1DstStride = outputPlaneSize * sizeof(T);
    // loopModeParamsT.loop2DstStride = outputPlaneDHW * sizeof(T); 

    // SetLoopModePara(loopModeParamsT, DataCopyMVType::UB_TO_OUT);
    // DataCopyExtParams copyOutParamT = {static_cast<uint16_t>(hOutputActual_),
    //                                     static_cast<uint32_t>(wOutputActual_ * sizeof(T)), static_cast<uint32_t>(0),
    //                                     static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T)),
    //                                     static_cast<uint32_t>(0)};
    
    // DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT);
    // ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    // outputQue_.FreeTensor(yLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        ProcessPerLoop();
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::ProcessPerLoop()
{
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::Compute()
{
    // // 要算的output数量 computeType就float32
    // LocalTensor<T> gradInputLocal = gradInputQue_.DeQue<T>();
    // //UB
    // __local_mem__ T* gradAddr = (__local_mem__ T*)gradInputLocal.GetPhyAddr();

    // printf("gradAddr[0]:%f",gradAddr[0]);
    // printf("gradAddr[1]:%f",gradAddr[1]);
    // // 要算的output数量 computeType就float32
    // uint32_t calCount = outputBufferSize_ / sizeof(computeType);
    // LocalTensor<computeType> yLocal = outputQue_.AllocTensor<computeType>();
    // Duplicate(yLocal, computeType(0), calCount);
    // LocalTensor<T1> gradLocal = gradQue_.DeQue<T1>();
    // LocalTensor<T2> argmaxLocal = argmaxQue_.DeQue<T2>();

    // // 每批处理256B / int32(int64) 个gradInput
    // // 计算KernelSize 还要算h w 反算 kh kw要用到的
    // // for GetValue 直接从ub上取gradInput
    // // 根据kw kh kd决定走什么模板
    // // kw > VL/2(256/2) 只能单个w去搞
    // // VL/2 > kw  kw*kh > VL/2  kw并发
    // // VL/2 > kw*kh  kw*kh*kd > VL/2 khkw并发
    // // VL/2 > kw*kh*kd  kdkhkw并发
    // // 内部要算相对索引 根据相对索引计算mask 这样能保证值填入自己的gm

    // outputQue_.EnQue(yLocal);
    // gradInputQue_.FreeTensor(gradInputLocal);
    // argmaxQue_.FreeTensor(argmaxLocal);

}

}

#endif