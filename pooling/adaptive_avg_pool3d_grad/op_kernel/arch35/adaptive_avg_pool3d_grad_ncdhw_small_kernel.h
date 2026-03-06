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
//根据输出窗口的索引反推输入窗口的起始索引和终止索引 举例子画图说明这个函数的作用，以及
__aicore__ inline int64_t GetStartIndex(int64_t oIndex, int64_t iLen, int64_t oLen)
{   
    return (oIndex * iLen) / oLen;
};
__aicore__ inline int64_t GetEndIndex(int64_t oIndex, int64_t iLen, int64_t oLen)
{
    return ((oIndex + 1) * iLen + oLen - 1) / oLen;
};
__aicore__ inline int64_t CeilAligned(int64_t val, int64_t align)
{
    return ((val + align - 1) / align) * align;
};
template <typename T, typename INDEX>
class AdaptiveAvgPool3dGradNCDHWSmallKernel
{
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel(void){};
    __aicore__ inline void Init(GM_ADDR y_grad, GM_ADDR x_grad, TPipe& pipeIn,
                                const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);
    __aicore__ inline void ParseTilingData(const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);
    __aicore__ inline void Process();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    TBuf<> inputTransBuffer_;
    TBuf<> tempWBuffer_;
    TBuf<> tempHBuffer_;

    GlobalTensor<T1> gradYGm_;
    GlobalTensor<T1> gradXGm_;

    uint32_t blockIdx_ = 0;

    int64_t dInput_ = 1; //grad
    int64_t hInput_ = 1;
    int64_t wInput_ = 1;
    int64_t dOutput_ = 1; //x&&output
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
    int64_t wOutputAligned_ = 1;

    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t curCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;

    int64_t outputBufferSize_ = 1;
    int64_t gradBufferSize_ = 1;
    int64_t avgValueBufferSize_ = 1;
    //当前tile索引
    int64_t highAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    //当前tile在x_grad（out）上的位置
    int64_t dOutputStart_ = 0;
    int64_t hOutputStart_ = 0;
    int64_t wOutputStart_ = 0;
    //当前tile覆盖在y_grad（intput）的范围
    int64_t dGradStart_ = 0;
    int64_t hGradStart_ = 0;
    int64_t wGradStart_ = 0;
    //反推到y_grad上的实际长度
    int64_t dGradActual_ = 0;
    int64_t hGradActual_ = 0;
    int64_t wGradActual_ = 0;
    //对齐
    int64_t highAxisAlign_ = 1;
    int64_t wGradAligned8_ = 1;
    int64_t wGradAlignedT_ = 1;
    int64_t wOutputAligned8_ = 1;
    int64_t wOutputAlignedT_ = 1;

    int64_t GradPlaneSize_ = 1;
    int64_t OutputPlaneSize_ = 1;
    //获取硬件参数
    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static int32_t VL_NUM = V_REG_SIZE / sizeof(float);
    constexpr static int64_t ALIGN_ELE_T = 32 / sizeof(float);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ParseTilingData(
                                    const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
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
__aicore__ inline INDEX AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::GetGradGmOffset(int64_t ncLocalIdx, int64_t gd, int64_t gh, int64_t gw)
{
    int64_t highAxisGlobal = highAxisActual_ * highAxisInner_ + ncLocalIdx;
    int64_t offset = highAxisGlobal * GradPlaneSize_ + gd * hInput_ * wInput_ + gh * wInput_ + gw;
    return static_cast<INDEX>(offset);
}
template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Init(GM_ADDR y_grad, GM_ADDR x_grad, TPipe& pipeIn,
                                const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);
    blockIdx_ = GetBlockIdx();
    GradPlaneSize_ = dInput_ * hInput_ * wInput_;
    OutputPlaneSize_ = dOutput_ * hOutput_ * wOutput_;
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }
    //整核还是尾核
    curCoreProcessNum_ = (blockIdx + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;
    gradYGm_.SetGlobalBuffer((__gm__ T*) y_grad);
    gradXGm_.SetGlobalBuffer((__gm__ T*) x_grad);

    pipe_ = pipeIn;
    pipe_.InitBuffer(gradQue_, BUFFER_NUM, gradBufferSize_);
    pipe_.InitBuffer(outQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(helpBuf_, BUFFER_NUM, HELP_BUFFER);
    //创建三块临时buffer 
    //inputTransBuffer_ : [dGrad hGrad wGradALigned8 VL]以及[dOut hOut wOutALigned8 VL]
    pipe_.InitBuffer(inputTransBuffer_, avgValueBufferSize_);
    //tempWBuffer : W阶段的输出
    pipe_.InitBuffer(tempWBuffer_, avgValueBufferSize_);
    //tempHBuffer : H阶段的输出
    pipe_.InitBuffer(tempHBuffer_, avgValueBufferSize_);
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

    wOutputAligned_ =
        (wOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    //根据x -> grad 的索引，搬入的是grad
    dGradStart_ = GetStartIndex(dAxisIndex_ * dOutputInner_, dInput_, dOutput_);
    int64_t dGradEnd = GetEndIndex(dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dInput_, dOutput_);
    hGradStart_ = GetStartIndex(hAxisIndex_ * hOutputInner_, hInput_, hOutput_);
    int64_t hGradlEnd = GetEndIndex(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hInput_, hOutput_);
    wGradStart_ = GetStartIndex(wAxisIndex_ * wOutputInner_, wInput_, wOutput_);
    int64_t wGradEnd = GetEndIndex(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wInput_, wOutput_);
    wGradActual_ = wGradEnd - wGradStart_; 
    wGradAligned_ =
        (wGradActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;
    hGradActual_ = hGradEnd - hGradStart_; 
    dGradActual_ = dGradEnd - dGradStart_; 
    
    highAxisAlign_ = VL_NUMS;
    wGradAligned8_ = CeilAligned(wGradActual_, 8);
    wGradAlignedT_ = CeilAligned(wGradActual_, ALIGN_ELE_T);
    wOutputAligned8_ = CeilAligned(wOutputActual_, 8);
    wOutputAlignedT_ = CeilAligned(wOutputActual_, ALIGN_ELE_T);
}

template <typename T, typename INDEX>
__aicore__ inline void void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyIn()
{
    LocalTensor<T1> gradLocal = gradQue_.AllocTensor<T1>();
    Duplicate<T>(gradLocal, (T)0, gradBufferSize_ / sizeof(T));
    //搬运的是当前x tile所依赖的所有的y_grad tile
    DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
    DataCopyExtParams paramsIn;
    paramsIn.blockCount = hGradActual_;
    paramsIn.blockLen = wGradActual_ * sizeof(T);
    paramsIn.srcStride = (wInput_ - wGradActual_) * sizeof(T);
    paramsIn.dstStride = 0;
    for (int64_t nc = 0; nc < highAxisActual_; nc++) {
        for (int64_t d = 0; d < dGradActual_; d++) {
            INDEX gmOffset = GetGradGmOffset(nc, dGradStart_ + d, hGradStart_, wGradStart_);//全局索引
            int64_t ubOffset = (nc * dGradActual_ + d) * hGradActual_ * wGradAlignedT_; //NC D 0 0
            DataCopyPad(gradLocal[ubOffset], gradYGm_[gmOffset], paramsIn, padParams); //w32z对齐搬运到UB
        }
    }
    
    gradQue_.EnQue(gradLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Process()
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
__aicore__ inline void void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ProcessPerLoop()
{
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Compute()
{
    uint32_t calCount = outputBufferSize_ / sizeof(computeType);
    LocalTensor<computeType> yLocal = outQue_.AllocTensor<computeType>();
    Duplicate(yLocal, computeType(0), calCount);
    LocalTensor<T1> gradLocal = gradQue_.DeQue<T1>();
    //UB
    __local_mem__ computeType* yAddr = (__local_mem__ computeType*)yLocal.GetPhyAddr();
    __local_mem__ T1* gradAddr = (__local_mem__ T1*)gradLocal.GetPhyAddr();
    //todo:进入模板

    //cast回原来的类型 
    if constexpr (std::negation<std::is_same<T1, float>>::value) {
        Cast(yLocal.ReinterpretCast<T1>(), yLocal, RoundMode::CAST_RINT, calCount);
    }

    outQue_.EnQue(yLocal);
    gradQue_.FreeTensor(gradLocal);
}

//转置函数
template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::OutTranspose(
    LocalTensor<float> dstLocal, LocalTensor<float> srcLocal, int32_t rowNum, int32_t colNum)
{
    LocalTensor<float> dstList[16];
    LocalTensor<float> srcList[16];

    event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    event_t eventSV = static_case<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    if(colNum == 8) {
        transDataParams.repeatTimes = rowNum /16;
        transDataParams.dstRepStride = 2;
        transDataParams.srcRepStride = 16;

        for(int32_t i = 0;i <16;i++){
            srcList[i]=srcLocal[i*8];
        }
        for(int32_t i=0;i<8;i++){
            dstList[i*2]=dstLocal[i*rowNum];
            dstList[i*2+1]=dstLocal[i*rowNum+8];
        }

        SetFlag<HardEvent::S_V>(eventSV);
        WaitFlag<HardEvent::S_V>(eventSV);
        TransDataTo5HD<float>(dstList, srcList, transDataParams);
        SetFlag<HardEvent::V_S>(eventVS);
        WaitFlag<HardEvent::V_S>(eventVS);
    } else {
        transDataParams.repeatTimes = colNum / 8;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;
        
    }

}
}
#endif