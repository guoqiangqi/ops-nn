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
constexpr uint32_t DOUBLE = 2;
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

__aicore__ inline void PIPE_S_V() {
    event_t eventIDSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIDSToV);
    WaitFlag<HardEvent::S_V>(eventIDSToV);
}

__aicore__ inline void PIPE_V_S() {
    event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);
}

constexpr AscendC::MicroAPI::CastTrait castTraitTF32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::MicroAPI::CastTrait castTraitI64I32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_ROUND,
};

constexpr AscendC::MicroAPI::CastTrait castTraitU32U16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::MicroAPI::CastTrait castTraitInt32Int64 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};
 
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
    __aicore__ inline void CalGradInputGMDHW(
            AscendC::MicroAPI::RegTensor<INDEX>& gradInputUbIdx,
            AscendC::MicroAPI::RegTensor<INDEX>& gradInputHigh,
            AscendC::MicroAPI::RegTensor<INDEX>& gradInputD,
            AscendC::MicroAPI::RegTensor<INDEX>& gradInputH,
            AscendC::MicroAPI::RegTensor<INDEX>& gradInputW,
            AscendC::MicroAPI::RegTensor<INDEX>& gradInputDHWValueConstReg,
            AscendC::MicroAPI::RegTensor<INDEX>& gradInputHWValueConstReg,
            AscendC::MicroAPI::RegTensor<INDEX>& gradInputWValueConstReg,
            AscendC::MicroAPI::MaskReg& allMaskIndex);
    __aicore__ inline void CalAndCopyGradInputStAndEdSingle(

        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelRegConstBig,
        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelRegConstSmall,
        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelStIdx,
        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelEdIdx,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputIdxValue,
        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelMulTemp,
        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelSize,
        __local_mem__ INDEX* gmStAddr,
        __local_mem__ INDEX* gmEdAddr,
        INDEX idxOutput_,
        INDEX idxGradInput_,
        INDEX idxAxisIndex_,
        INDEX idxOutputActual_,
        AscendC::MicroAPI::MaskReg& allMaskIndex
    );
    __aicore__ inline void CalAndCopyGradInputStAndEdDHW(

        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelRegConstBig,
        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelRegConstSmall,
        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelStIdx,
        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelEdIdx,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputD,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputH,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputW,
        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelMulTemp,
        AscendC::MicroAPI::RegTensor<INDEX>& gradKernelSize,
        __local_mem__ INDEX* gmStDAddr,
        __local_mem__ INDEX* gmEdDAddr,
        __local_mem__ INDEX* gmStHAddr,
        __local_mem__ INDEX* gmEdHAddr,
        __local_mem__ INDEX* gmStWAddr,
        __local_mem__ INDEX* gmEdWAddr,
        __local_mem__ INDEX* gmKernelSizeAddr,
        AscendC::MicroAPI::MaskReg& allMaskIndex
    );

    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradInputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;
    TBuf<QuePosition::VECCALC> helpBuf_;
    
    // 256B * 6 = 1536 其实还好
    TBuf<QuePosition::VECCALC> gmKernelSize;
    TBuf<QuePosition::VECCALC> gmhighIdx;
    TBuf<QuePosition::VECCALC> gmStD;
    TBuf<QuePosition::VECCALC> gmEdD;
    TBuf<QuePosition::VECCALC> gmStH;
    TBuf<QuePosition::VECCALC> gmEdH;
    TBuf<QuePosition::VECCALC> gmStW;
    TBuf<QuePosition::VECCALC> gmEdW;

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

    int64_t dStLeftCornerIdx = 0;
    int64_t hStLeftCornerIdx = 0;
    int64_t wStLeftCornerIdx = 0;
    int64_t dEndRightCornerIdx = 0;
    int64_t hEndRightCornerIdx = 0;
    int64_t wEndRightCornerIdx = 0;

    int64_t gradInputLoopCount = 0;
    int64_t gradInputLoopTail = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();

    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T);
    constexpr static int64_t VREG_LENGTH_DATA_NUM_T2 = platform::GetVRegSize() / sizeof(T);

    // 因为本质是在算索引 所以要用INDEX作为一次可处理长度
    constexpr static int64_t GRADINPUT_ONE_VL = platform::GetVRegSize() / sizeof(INDEX);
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

    pipe_.InitBuffer(gmhighIdx, platform::GetVRegSize());
    pipe_.InitBuffer(gmKernelSize, platform::GetVRegSize());
    pipe_.InitBuffer(gmStD, platform::GetVRegSize());
    pipe_.InitBuffer(gmEdD, platform::GetVRegSize());
    pipe_.InitBuffer(gmStH, platform::GetVRegSize());
    pipe_.InitBuffer(gmEdH, platform::GetVRegSize());
    pipe_.InitBuffer(gmStW, platform::GetVRegSize());
    pipe_.InitBuffer(gmEdW, platform::GetVRegSize());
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

    // printf("dAxisIndex_:%ld", dAxisIndex_);
    // printf("dOutputActual_:%ld", dOutputActual_);
    // printf("hAxisIndex_:%ld", hAxisIndex_);
    // printf("hOutputActual_:%ld", hOutputActual_);
    // printf("wAxisIndex_:%ld", wAxisIndex_);
    // printf("wOutputActual_:%ld", wOutputActual_);

    // 以上计算得到 本ub在gm上的所有偏移
    // 计算 左上角的 std sth stw
    // 计算 右下角的 edd edh edw
    // 乘以小的 除以大的 算的是小的
    dStLeftCornerIdx = GetStartFromOutputInputSize(dAxisIndex_, dGradInput_, dOutput_);
    hStLeftCornerIdx = GetStartFromOutputInputSize(hAxisIndex_, hGradInput_, hOutput_);
    wStLeftCornerIdx = GetStartFromOutputInputSize(wAxisIndex_, wGradInput_, wOutput_);
    dEndRightCornerIdx = GetEndFromOutputInputSize(dAxisIndex_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    hEndRightCornerIdx = GetEndFromOutputInputSize(hAxisIndex_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    wEndRightCornerIdx = GetEndFromOutputInputSize(wAxisIndex_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    // printf("dStLeftCornerIdx:%ld", dStLeftCornerIdx);
    // printf("hStLeftCornerIdx:%ld", hStLeftCornerIdx);
    // printf("wStLeftCornerIdx:%ld", wStLeftCornerIdx);
    // printf("dEndRightCornerIdx:%ld", dEndRightCornerIdx);
    // printf("hEndRightCornerIdx:%ld", hEndRightCornerIdx);
    // printf("wEndRightCornerIdx:%ld", wEndRightCornerIdx);

    // 32B对齐 Ceil 也不需要?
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
    // 不需要对齐
    // wGradInputAligned_ =
    //     (wGradInputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;

    hGradInputActual_ = hEndRightCornerIdx - hStLeftCornerIdx;
    dGradInputActual_ = dEndRightCornerIdx - dStLeftCornerIdx;

    // nc轴切分索引* 每个切分内nc数量* argmax单个大小
    highAxisGradInputOffset_ = highAxisIndex_ * highAxisInner_ * gradInputPlaneSize_;
    dAxisGradInputOffset_ = dStLeftCornerIdx * hGradInput_ * wGradInput_;
    hAxisGradInputOffset_ = hStLeftCornerIdx * wGradInput_;
    wAxisGradInputOffset_ = wStLeftCornerIdx;

    //计算gradInputLoop
    int64_t gradInputTotalCount = dGradInputActual_ * hGradInputActual_ * wGradInputActual_ * highAxisActual_;
    gradInputLoopCount = gradInputTotalCount / GRADINPUT_ONE_VL;
    gradInputLoopTail = gradInputTotalCount - gradInputLoopCount * GRADINPUT_ONE_VL;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::CopyIn()
{
    // 将GM上离散的gradInput 搬成连续的ub上的
    LocalTensor<T> gradInputLocal = gradInputQue_.AllocTensor<T>();
    int64_t gradInputGmOffset = highAxisGradInputOffset_ + dAxisGradInputOffset_ + hAxisGradInputOffset_ + wAxisGradInputOffset_;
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
    loopInfo.loopDstStride[1] = wGradInputActual_;
    loopInfo.loopDstStride[2] = wGradInputActual_ * hGradInputActual_;
    loopInfo.loopDstStride[3] = wGradInputActual_ * hGradInputActual_ * dGradInputActual_;

    static constexpr MultiCopyConfig config = {false};
    MultiCopyParams<T, 4> paramsMain = {loopInfo};
    DataCopy<T, 4, config>(gradInputLocal, gradInputGm_[gradInputGmOffset], paramsMain);
    gradInputQue_.EnQue(gradInputLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::CopyOut()
{
    LocalTensor<T> yLocal = outputQue_.DeQue<T>();
    int64_t outputPlaneSize = hOutput_ * wOutput_;
    int64_t outputPlaneDHW = dOutput_ * outputPlaneSize; 
    int64_t ncBase = highAxisIndex_ * highAxisInner_ * outputPlaneDHW; 
    int64_t dBase = dAxisIndex_ * dOutputInner_ * outputPlaneSize;
    int64_t hBase = hAxisIndex_ * hOutputInner_ * wOutput_;
    int64_t wBase = wAxisIndex_ * wOutputInner_;
    int64_t outputGmOffset = ncBase + dBase + hBase + wBase;

    if (blockIdx_ == 0) {
        printf("outputGmOffset: %ld", outputGmOffset);
    }

    LoopModeParams loopModeParamsT;
    loopModeParamsT.loop1Size = dOutputActual_;
    loopModeParamsT.loop2Size = highAxisActual_;
    loopModeParamsT.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParamsT.loop2SrcStride = dOutputActual_ * hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParamsT.loop1DstStride = outputPlaneSize * sizeof(T);
    loopModeParamsT.loop2DstStride = outputPlaneDHW * sizeof(T); 

    SetLoopModePara(loopModeParamsT, DataCopyMVType::UB_TO_OUT);
    DataCopyExtParams copyOutParamT = {static_cast<uint16_t>(hOutputActual_),
                                        static_cast<uint32_t>(wOutputActual_ * sizeof(T)), static_cast<uint32_t>(0),
                                        static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T)),
                                        static_cast<uint32_t>(0)};
    
    DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    outputQue_.FreeTensor(yLocal);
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
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::CalGradInputGMDHW(
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputUbIdx,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputHigh,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputD,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputH,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputW,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputDHWValueConstReg,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputHWValueConstReg,
        AscendC::MicroAPI::RegTensor<INDEX>& gradInputWValueConstReg,
        AscendC::MicroAPI::MaskReg& allMaskIndex
)
{
    AscendC::MicroAPI::RegTensor<INDEX> gradInputUbCalTemp;

    // 算ub
    // 算外抛High
    AscendC::MicroAPI::Div(gradInputHigh, gradInputUbIdx, gradInputDHWValueConstReg, allMaskIndex);
    AscendC::MicroAPI::Mul(gradInputUbCalTemp, gradInputHigh, gradInputDHWValueConstReg, allMaskIndex);
    // 算d
    // idx / (ubh * ubw) = ubd
    AscendC::MicroAPI::Sub(gradInputUbIdx, gradInputUbIdx, gradInputUbCalTemp, allMaskIndex);
    AscendC::MicroAPI::Div(gradInputD, gradInputUbIdx, gradInputHWValueConstReg, allMaskIndex);
    // 算h
    // ubd * (ubh * ubw)
    AscendC::MicroAPI::Mul(gradInputUbCalTemp, gradInputD, gradInputHWValueConstReg, allMaskIndex);
    // idx - ubd * (ubh * ubw)
    AscendC::MicroAPI::Sub(gradInputUbIdx, gradInputUbIdx, gradInputUbCalTemp, allMaskIndex);
    // (idx - ubd * (ubh * ubw)) / ubw = ubh
    AscendC::MicroAPI::Div(gradInputH, gradInputUbIdx, gradInputWValueConstReg, allMaskIndex);
    // 算w
    AscendC::MicroAPI::Mul(gradInputUbCalTemp, gradInputH, gradInputWValueConstReg, allMaskIndex);
    AscendC::MicroAPI::Sub(gradInputW, gradInputUbIdx, gradInputUbCalTemp, allMaskIndex);

    // 算gm
    // 算d
    AscendC::MicroAPI::Adds(gradInputD, gradInputD, INDEX(dStLeftCornerIdx), allMaskIndex);
    // 算h
    AscendC::MicroAPI::Adds(gradInputH, gradInputH, INDEX(hStLeftCornerIdx), allMaskIndex);
    // 算w
    AscendC::MicroAPI::Adds(gradInputW, gradInputW, INDEX(wStLeftCornerIdx), allMaskIndex);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::CalAndCopyGradInputStAndEdSingle(

    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelRegConstBig,
    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelRegConstSmall,
    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelStIdx,
    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelEdIdx,
    AscendC::MicroAPI::RegTensor<INDEX>& gradInputIdxValue,
    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelMulTemp,
    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelSize,
    __local_mem__ INDEX* gmStAddr,
    __local_mem__ INDEX* gmEdAddr,
    INDEX idxOutput_,
    INDEX idxGradInput_,
    INDEX idxAxisIndex_,
    INDEX idxOutputActual_,
    AscendC::MicroAPI::MaskReg& allMaskIndex
)
{
    // 计算std edd
    AscendC::MicroAPI::Duplicate(gradKernelRegConstBig, idxOutput_);
    AscendC::MicroAPI::Duplicate(gradKernelRegConstSmall, idxGradInput_);
    // 乘以大的除以小的反算 分别算st和ed
    AscendC::MicroAPI::Mul(gradKernelKernelStIdx, gradInputIdxValue, gradKernelRegConstBig, allMaskIndex);
    AscendC::MicroAPI::Div(gradKernelKernelStIdx, gradKernelKernelStIdx, gradKernelRegConstSmall, allMaskIndex);
    AscendC::MicroAPI::Adds(gradKernelKernelEdIdx, gradInputIdxValue, INDEX(1), allMaskIndex);
    AscendC::MicroAPI::Mul(gradKernelKernelEdIdx, gradKernelKernelEdIdx, gradKernelRegConstBig, allMaskIndex);
    AscendC::MicroAPI::Add(gradKernelKernelEdIdx, gradKernelKernelEdIdx, gradKernelRegConstSmall, allMaskIndex);
    AscendC::MicroAPI::Adds(gradKernelKernelEdIdx, gradKernelKernelEdIdx, INDEX(-1), allMaskIndex);
    AscendC::MicroAPI::Div(gradKernelKernelEdIdx, gradKernelKernelEdIdx, gradKernelRegConstSmall, allMaskIndex);
    // 把窗口乘回去
    AscendC::MicroAPI::Sub(gradKernelKernelMulTemp, gradKernelKernelEdIdx, gradKernelKernelStIdx, allMaskIndex);
    AscendC::MicroAPI::Mul(gradKernelSize, gradKernelSize, gradKernelKernelMulTemp, allMaskIndex);

    // 根据gm output 大小再计算 gmRealStd gmRealEdd
    AscendC::MicroAPI::Maxs(gradKernelKernelStIdx, gradKernelKernelStIdx, idxAxisIndex_, allMaskIndex);
    AscendC::MicroAPI::Mins(gradKernelKernelEdIdx, gradKernelKernelEdIdx, idxAxisIndex_ + idxOutputActual_, allMaskIndex);
    AscendC::MicroAPI::DataCopy(gmStAddr, gradKernelKernelStIdx, allMaskIndex);
    AscendC::MicroAPI::DataCopy(gmEdAddr, gradKernelKernelEdIdx, allMaskIndex);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWBigKernel<T, INDEX>::CalAndCopyGradInputStAndEdDHW(

    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelRegConstBig,
    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelRegConstSmall,
    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelStIdx,
    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelEdIdx,
    AscendC::MicroAPI::RegTensor<INDEX>& gradInputD,
    AscendC::MicroAPI::RegTensor<INDEX>& gradInputH,
    AscendC::MicroAPI::RegTensor<INDEX>& gradInputW,
    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelKernelMulTemp,
    AscendC::MicroAPI::RegTensor<INDEX>& gradKernelSize,
    __local_mem__ INDEX* gmStDAddr,
    __local_mem__ INDEX* gmEdDAddr,
    __local_mem__ INDEX* gmStHAddr,
    __local_mem__ INDEX* gmEdHAddr,
    __local_mem__ INDEX* gmStWAddr,
    __local_mem__ INDEX* gmEdWAddr,
    __local_mem__ INDEX* gmKernelSizeAddr,
    AscendC::MicroAPI::MaskReg& allMaskIndex
)
{
    CalAndCopyGradInputStAndEdSingle(
        gradKernelRegConstBig, gradKernelRegConstSmall, gradKernelKernelStIdx,
        gradKernelKernelEdIdx, gradInputD, gradKernelKernelMulTemp, gradKernelSize,
        gmStDAddr, gmEdDAddr, INDEX(dOutput_), INDEX(dGradInput_),
        INDEX(dAxisIndex_), INDEX(dOutputActual_),
        allMaskIndex
    );
    CalAndCopyGradInputStAndEdSingle(
        gradKernelRegConstBig, gradKernelRegConstSmall, gradKernelKernelStIdx,
        gradKernelKernelEdIdx, gradInputH, gradKernelKernelMulTemp, gradKernelSize,
        gmStHAddr, gmEdHAddr, INDEX(hOutput_), INDEX(hGradInput_),
        INDEX(hAxisIndex_), INDEX(hOutputActual_),
        allMaskIndex
    );
    CalAndCopyGradInputStAndEdSingle(
        gradKernelRegConstBig, gradKernelRegConstSmall, gradKernelKernelStIdx,
        gradKernelKernelEdIdx, gradInputW, gradKernelKernelMulTemp, gradKernelSize,
        gmStWAddr, gmEdWAddr, INDEX(wOutput_), INDEX(wGradInput_),
        INDEX(wAxisIndex_), INDEX(wOutputActual_),
        allMaskIndex
    );
    AscendC::MicroAPI::DataCopy(gmKernelSizeAddr, gradKernelSize, allMaskIndex);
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

    LocalTensor<float> yLocal = outputQue_.AllocTensor<float>();
    uint32_t calCount = outputBufferSize_ / sizeof(float);
    Duplicate(yLocal, float(0), calCount);
    LocalTensor<T> gradLocal = gradInputQue_.DeQue<T>();

    LocalTensor<INDEX> gmhighIdxLocal = gmhighIdx.DeQue<INDEX>();
    LocalTensor<INDEX> gmKernelSizeLocal = gmKernelSize.DeQue<INDEX>();
    LocalTensor<INDEX> gmStDLocal = gmStD.DeQue<INDEX>();
    LocalTensor<INDEX> gmEdDLocal = gmEdD.DeQue<INDEX>();
    LocalTensor<INDEX> gmStHLocal = gmStH.DeQue<INDEX>();
    LocalTensor<INDEX> gmEdHLocal = gmEdH.DeQue<INDEX>();
    LocalTensor<INDEX> gmStWLocal = gmStW.DeQue<INDEX>();
    LocalTensor<INDEX> gmEdWLocal = gmEdW.DeQue<INDEX>();
    //UB
    __local_mem__ float* yAddr = (__local_mem__ float*)yLocal.GetPhyAddr();
    __local_mem__ T* gradAddr = (__local_mem__ T*)gradLocal.GetPhyAddr();
    __local_mem__ INDEX* gmHighIdxAddr = (__local_mem__ INDEX*)gmhighIdxLocal.GetPhyAddr();
    __local_mem__ INDEX* gmKernelSizeAddr = (__local_mem__ INDEX*)gmKernelSizeLocal.GetPhyAddr();
    __local_mem__ INDEX* gmStDAddr = (__local_mem__ INDEX*)gmStDLocal.GetPhyAddr();
    __local_mem__ INDEX* gmEdDAddr = (__local_mem__ INDEX*)gmEdDLocal.GetPhyAddr();
    __local_mem__ INDEX* gmStHAddr = (__local_mem__ INDEX*)gmStHLocal.GetPhyAddr();
    __local_mem__ INDEX* gmEdHAddr = (__local_mem__ INDEX*)gmEdHLocal.GetPhyAddr();
    __local_mem__ INDEX* gmStWAddr = (__local_mem__ INDEX*)gmStWLocal.GetPhyAddr();
    __local_mem__ INDEX* gmEdWAddr = (__local_mem__ INDEX*)gmEdWLocal.GetPhyAddr();

    // for debug
    // for (int32_t i = 0;i < 20;i++) {
    //     printf("gradAddr[%d]:%f", i, gradAddr[i]);
    // }

    int64_t gradInputUbIdx = 0;
    // 每批处理256B / int32(int64) 个gradInput Nonono 这里也得w 合w 合hw 合dhw TODO:当gradInput离散搬进来后 可以for循环一把搞
    for (int32_t i = 0; i < gradInputLoopCount; ++i) {
        // 计算所有索引之类的东西
        // 根据idx 计算 ub上的 ubd ubh ubw
        // 根据offset 计算 gm上的 gmd gmh gmw
        // 根据gm d h w 计算 sth edh stw edw
        // 计算窗口大小
        // 
        __VEC_SCOPE__
        {
            // 将gradInput搬入reg
            // grad float 4
            // d h w 32 8

            AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            // gather索引
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            // 等差数列
            AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<int32_t>& )initialRegIndex, 0);
            // 加上offset
            AscendC::MicroAPI::Adds(initialRegIndex, initialRegIndex, uint32_t(gradInputUbIdx), allMaskU32);

            AscendC::MicroAPI::RegTensor<T> gradInput;

            // 搬运多少 处理多少
            uint32_t maskT = GRADINPUT_ONE_VL;
            AscendC::MicroAPI::MaskReg pregT = AscendC::MicroAPI::UpdateMask<T>(maskT);

            // 数据搬运 TODO 删掉 实际不需要搬这里
            if constexpr (std::negation<std::is_same<T, float>>::value) {
                AscendC::MicroAPI::RegTensor<T> gradInputTempRegTensor;
                AscendC::MicroAPI::RegTensor<uint16_t> parallelRegIndexU16;
                // 32 到 16
                AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(parallelRegIndexU16, initialRegIndex, allMaskU32);
                // 将它视为32位数据 取低16位放入前者
                AscendC::MicroAPI::Pack(parallelRegIndexU16, (AscendC::MicroAPI::RegTensor<int32_t>&)parallelRegIndexU16);
                AscendC::MicroAPI::DataCopyGather(gradInputTempRegTensor, gradAddr, parallelRegIndexU16, pregT);
                // 将它视为16位数据 以高16位填充符号位的形式放入前者
                AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradInputTempRegTensor,
                                        (AscendC::MicroAPI::RegTensor<uint16_t>&)gradInputTempRegTensor);
                AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradInput, gradInputTempRegTensor, allMaskU32);
            } else {
                // 我说为啥u32呢 这条指令的index仅支持u32
                AscendC::MicroAPI::DataCopyGather(gradInput, gradAddr, initialRegIndex, pregT);
            }

            AscendC::MicroAPI::MaskReg allMaskIndex =
                        AscendC::MicroAPI::CreateMask<INDEX, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::RegTensor<INDEX> gradInputUbIdx;
            AscendC::MicroAPI::Arange(gradInputUbIdx, 0);
            AscendC::MicroAPI::RegTensor<INDEX> gradInputHigh;
            AscendC::MicroAPI::RegTensor<INDEX> gradInputD;
            AscendC::MicroAPI::RegTensor<INDEX> gradInputH;
            AscendC::MicroAPI::RegTensor<INDEX> gradInputW;

            AscendC::MicroAPI::RegTensor<INDEX> gradInputDHWValueConstReg;
            AscendC::MicroAPI::Duplicate(gradInputDHWValueConstReg, INDEX(dGradInputActual_ * hGradInputActual_ * wGradInputActual_));
            AscendC::MicroAPI::RegTensor<INDEX> gradInputHWValueConstReg;
            AscendC::MicroAPI::Duplicate(gradInputHWValueConstReg, INDEX(hGradInputActual_ * wGradInputActual_));
            AscendC::MicroAPI::RegTensor<INDEX> gradInputWValueConstReg;
            AscendC::MicroAPI::Duplicate(gradInputWValueConstReg, INDEX(wGradInputActual_));
            CalGradInputGMDHW(gradInputUbIdx, gradInputHigh, gradInputD,
                            gradInputH, gradInputW, gradInputDHWValueConstReg,
                            gradInputHWValueConstReg, gradInputWValueConstReg,
                            allMaskIndex);

            // 计算std edd sth edh stw edw
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelSize;
            AscendC::MicroAPI::Duplicate(gradKernelSize, INDEX(1));
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelKernelStIdx;
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelKernelEdIdx;
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelRegConstBig;
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelRegConstSmall;
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelKernelMulTemp;

            CalAndCopyGradInputStAndEdDHW(
                gradKernelRegConstBig, gradKernelRegConstSmall, gradKernelKernelStIdx,
                gradKernelKernelEdIdx, gradInputD, gradInputH, gradInputW,
                gradKernelKernelMulTemp, gradKernelSize,
                gmStDAddr, gmEdDAddr,
                gmStHAddr, gmEdHAddr,
                gmStWAddr, gmEdWAddr,
                gmKernelSizeAddr, allMaskU32
            );
            // 保存std edd sth edh stw edw kernelsize(这东西是不能直接除回去?) high这个也要保存
            // 这里两种思路了 一种我直接搞一波min max 直接限制到ub的窗口 我认为这个好一些 也有保存的意义了
        }
        gradInputUbIdx += GRADINPUT_ONE_VL;
    }

    // 尾块 这个是指的gradInput的尾块
    {
        __VEC_SCOPE__
        {
            // 将gradInput搬入reg
            // grad float 4
            // d h w 32 8

            AscendC::MicroAPI::MaskReg allMaskU32 =
                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            // gather索引
            AscendC::MicroAPI::RegTensor<uint32_t> initialRegIndex;
            // 等差数列
            AscendC::MicroAPI::Arange((AscendC::MicroAPI::RegTensor<int32_t>& )initialRegIndex, 0);
            // 加上offset
            AscendC::MicroAPI::Adds(initialRegIndex, initialRegIndex, uint32_t(gradInputUbIdx), allMaskU32);

            // 搬运多少 处理多少
            uint32_t maskT = gradInputLoopTail;
            AscendC::MicroAPI::MaskReg pregT = AscendC::MicroAPI::UpdateMask<T>(maskT);

            AscendC::MicroAPI::MaskReg allMaskIndex =
                        AscendC::MicroAPI::CreateMask<INDEX, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::RegTensor<INDEX> gradInputUbIdx;
            AscendC::MicroAPI::Arange(gradInputUbIdx, 0);
            AscendC::MicroAPI::RegTensor<INDEX> gradInputHigh;
            AscendC::MicroAPI::RegTensor<INDEX> gradInputD;
            AscendC::MicroAPI::RegTensor<INDEX> gradInputH;
            AscendC::MicroAPI::RegTensor<INDEX> gradInputW;

            AscendC::MicroAPI::RegTensor<INDEX> gradInputDHWValueConstReg;
            AscendC::MicroAPI::Duplicate(gradInputDHWValueConstReg, INDEX(dGradInputActual_ * hGradInputActual_ * wGradInputActual_));
            AscendC::MicroAPI::RegTensor<INDEX> gradInputHWValueConstReg;
            AscendC::MicroAPI::Duplicate(gradInputHWValueConstReg, INDEX(hGradInputActual_ * wGradInputActual_));
            AscendC::MicroAPI::RegTensor<INDEX> gradInputWValueConstReg;
            AscendC::MicroAPI::Duplicate(gradInputWValueConstReg, INDEX(wGradInputActual_));
            CalGradInputGMDHW(gradInputUbIdx, gradInputHigh, gradInputD,
                            gradInputH, gradInputW, gradInputDHWValueConstReg,
                            gradInputHWValueConstReg, gradInputWValueConstReg,
                            allMaskIndex);
            AscendC::MicroAPI::DataCopy(gmHighIdxAddr, gradInputHigh, allMaskU32);

            // 计算std edd sth edh stw edw
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelSize;
            AscendC::MicroAPI::Duplicate(gradKernelSize, INDEX(1));
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelKernelStIdx;
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelKernelEdIdx;
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelRegConstBig;
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelRegConstSmall;
            AscendC::MicroAPI::RegTensor<INDEX> gradKernelKernelMulTemp;

            CalAndCopyGradInputStAndEdDHW(
                gradKernelRegConstBig, gradKernelRegConstSmall, gradKernelKernelStIdx,
                gradKernelKernelEdIdx, gradInputD, gradInputH, gradInputW,
                gradKernelKernelMulTemp, gradKernelSize,
                gmStDAddr, gmEdDAddr,
                gmStHAddr, gmEdHAddr,
                gmStWAddr, gmEdWAddr,
                gmKernelSizeAddr, allMaskU32
            );

            // AscendC::MicroAPI::DataCopy(yAddr, gradKernelKernelStIdx, allMaskU32);
            // AscendC::MicroAPI::DataCopy(yAddr + 16, gradKernelKernelEdIdx, allMaskU32);
            // AscendC::MicroAPI::DataCopy(yAddr + 32, gradKernelSize, allMaskU32);
            // 保存std edd sth edh stw edw kernelsize(这东西是不能直接除回去?) high这个也要保存
            // 这里两种思路了 一种我直接搞一波min max 直接限制到ub的窗口 我认为这个好一些 也有保存的意义了
        }
        // S等V
        PIPE_V_S();

        // 至此准备工作完成 开始真正的反填循环
        // 计算KernelSize 还要算h w 反算 kh kw要用到的
        // for GetValue 直接从ub上取gradInput
        for (uint32_t loopGradInputIdx = 0; loopGradInputIdx < gradInputLoopTail; ++loopGradInputIdx) {
            // 从UB上取这个loopGradInputUbRealIdx 从Buf上取loopGradInputIdx
            uint32_t loopGradInputUbRealIdx = loopGradInputIdx + gradInputUbIdx;

            // GetValue
            // 计算或 直接得到(选这个) 这个点在ub上需要填充的窗口 std edd ...
            float gradInputValue = static_cast<float>(gradAddr[loopGradInputUbRealIdx]);
            float kernelSizeDivisor = static_cast<float>(gmKernelSizeAddr[loopGradInputIdx]);
            gradInputValue = gradInputValue / kernelSizeDivisor;
            INDEX gradHightIdx = gmHighIdxAddr[loopGradInputIdx];
            INDEX gradStDIdx = gmStDAddr[loopGradInputIdx];
            INDEX gradEdDIdx = gmEdDAddr[loopGradInputIdx];
            INDEX gradStHIdx = gmStHAddr[loopGradInputIdx];
            INDEX gradEdHIdx = gmEdHAddr[loopGradInputIdx];
            INDEX gradStWIdx = gmStWAddr[loopGradInputIdx];
            INDEX gradEdWIdx = gmEdWAddr[loopGradInputIdx];

            if (blockIdx_ == 0) {
                printf("gradInputValue[%d]:%f", loopGradInputIdx, gradInputValue);
                printf("gradHightIdx[%d]:%d", loopGradInputIdx, gradHightIdx);
                printf("gradStDIdx[%d]:%d", loopGradInputIdx, gradStDIdx);
                printf("gradEdDIdx[%d]:%d", loopGradInputIdx, gradEdDIdx);
                printf("gradStHIdx[%d]:%d", loopGradInputIdx, gradStHIdx);
                printf("gradEdHIdx[%d]:%d", loopGradInputIdx, gradEdHIdx);
                printf("gradStWIdx[%d]:%d", loopGradInputIdx, gradStWIdx);
                printf("gradEdWIdx[%d]:%d", loopGradInputIdx, gradEdWIdx);
            }

            INDEX gradKernelD = gradEdDIdx - gradStDIdx;
            INDEX gradKernelH = gradEdHIdx - gradStHIdx;
            INDEX gradKernelW = gradEdWIdx - gradStWIdx;
            // PIPE_S_V();
            // PipeBarrier<PIPE_ALL>();
            // 根据W进行循环
            // 根据kw kh kd决定走什么模板
            // kw > VL/2(256/2) 只能单个w去搞
            // VL/2 > kw  kw*kh > VL/2  kw并发
            // VL/2 > kw*kh  kw*kh*kd > VL/2 khkw并发
            // VL/2 > kw*kh*kd  kdkhkw并发
            // 内部要算相对索引 根据相对索引计算mask 这样能保证值填入自己的gm 前面已经算了(gm上的真实相对索引范围) 这里应该不需要算了
            // 其实应该不用INDEX? gather和load的逻辑不一样 load不需要index 其实可以不用索引? 但是先统一吧 都用INDEX 其实大部分情况INDEX没问题
            // 我好想只需要三种场景 w循环 合w循环 合hw循环 没有合dhw循环?(或者说合dhw就没有循环了)
            if (gradKernelW * DOUBLE * sizeof(INDEX) > V_REG_SIZE) {
            // if (true) { // debug开
                // 我不需要high轴的for循环 因为最多填一个dhw
                
                uint32_t vlFullSize = GRADINPUT_ONE_VL;
                uint16_t wloopCount = gradKernelW / vlFullSize;
                uint32_t wloopCountTail = gradKernelW % vlFullSize;
                if (blockIdx_ == 0) {
                    printf("wloopCount[%d]:%d", loopGradInputIdx, wloopCount);
                    printf("wloopCountTail[%d]:%d", loopGradInputIdx, wloopCountTail);
                }
                for (uint32_t dloopIdx = gradStDIdx; dloopIdx < gradEdDIdx; ++dloopIdx) {
                    for (uint32_t hloopIdx = gradStHIdx; hloopIdx < gradEdHIdx; ++hloopIdx) {
                        // 这里计算一次Offset就行了呀 想啥呢 外抛两层循环 直接用真实索引去循环就行
                        INDEX highDHWOffset = gradHightIdx * (dOutputActual_ * hOutputActual_ * wOutputAligned_)
                                            + dloopIdx * (hOutputActual_ * wOutputAligned_)
                                            + hloopIdx * (wOutputAligned_) + gradStWIdx;
                        // 计算头部
                        __VEC_SCOPE__
                        {
                            // 根据真实索引把值Copy出去
                            // 先搬入再搬出 唉我去
                            AscendC::MicroAPI::RegTensor<float> gradOutputUbValue;
                            // 搬运多少 处理多少 mask只能用u32
                            AscendC::MicroAPI::MaskReg pregT = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
                            AscendC::MicroAPI::MaskReg pregU32 = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

                            AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdx;
                            // 硬件循环只能是U16
                            for (uint16_t wloopIdx = 0; wloopIdx < wloopCount; ++wloopIdx) {
                                // 生成索引
                                AscendC::MicroAPI::Arange(gradOutputUBIdx, INDEX(highDHWOffset + wloopIdx * GRADINPUT_ONE_VL));

                                // 数据搬运
                                // 唉还以为这么简单呢 还是得DataCopyGather 没招了
                                if constexpr (std::negation<std::is_same<T, float>>::value) {
                                    // AscendC::MicroAPI::RegTensor<T> gradOutputTempRegTensor;
                                    // AscendC::MicroAPI::DataCopy(gradOutputTempRegTensor, yAddr + highDHWOffset + wloopIdx * GRADINPUT_ONE_VL);
                                    // AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradOutputTempRegTensor, pregF32);
                                    AscendC::MicroAPI::RegTensor<T> gradRegT;
                                    AscendC::MicroAPI::RegTensor<uint16_t> parallelRegIndexU16;
                                    AscendC::MicroAPI::MaskReg allMaskU32 =
                                        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                                    // 32 到 16
                                    AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(parallelRegIndexU16,
                                        (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, allMaskU32);
                                    // 将它视为32位数据 取低16位放入前者
                                    AscendC::MicroAPI::Pack(parallelRegIndexU16, (AscendC::MicroAPI::RegTensor<int32_t>&)parallelRegIndexU16);
                                    AscendC::MicroAPI::DataCopyGather(gradRegT, yAddr, parallelRegIndexU16, pregT);
                                    // 将它视为16位数据 以高16位填充符号位的形式放入前者
                                    AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT,
                                                            (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT);
                                    AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradRegT, allMaskU32);
                                } else {
                                    // 我说为啥u32呢 这条指令的index仅支持u32
                                    // AscendC::MicroAPI::DataCopy(gradOutputUbValue, yAddr + highDHWOffset + wloopIdx * GRADINPUT_ONE_VL);
                                    AscendC::MicroAPI::DataCopyGather(gradOutputUbValue, yAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                                }
                                // 加上回填的值
                                AscendC::MicroAPI::Adds(gradOutputUbValue, gradOutputUbValue, float(gradInputValue), pregU32);
                                // 我说为啥u32呢 这条指令的index仅支持u32
                                // AscendC::MicroAPI::DataCopy(yAddr + highDHWOffset + wloopIdx * GRADINPUT_ONE_VL, gradOutputUbValue, pregF32);
                                AscendC::MicroAPI::DataCopyScatter(yAddr, gradOutputUbValue, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                            }
                        }
                        highDHWOffset += wloopCount * vlFullSize;
                        if (blockIdx_ == 0) {
                            printf("highDHWOffset[%d]:%d", loopGradInputIdx, highDHWOffset);
                        }
                        // 计算尾部
                        __VEC_SCOPE__
                        {
                            // 根据真实索引把值Copy出去
                            // 先搬入再搬出 唉我去
                            AscendC::MicroAPI::RegTensor<float> gradOutputUbValue;
                            // 搬运多少 处理多少
                            uint32_t maskCount = wloopCountTail;
                            AscendC::MicroAPI::MaskReg pregT = AscendC::MicroAPI::UpdateMask<T>(maskCount);
                            AscendC::MicroAPI::MaskReg pregU32;
                            // 生成索引
                            AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdx;
                            AscendC::MicroAPI::Arange(gradOutputUBIdx, INDEX(highDHWOffset));
                            // 数据搬运
                            // 唉还以为这么简单呢 还是得DataCopyGather 没招了
                            if constexpr (std::negation<std::is_same<T, float>>::value) {
                                // AscendC::MicroAPI::RegTensor<T> gradOutputTempRegTensor;
                                // AscendC::MicroAPI::DataCopy(gradOutputTempRegTensor, yAddr + highDHWOffset);
                                // AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradOutputTempRegTensor, pregF32);
                                AscendC::MicroAPI::RegTensor<T> gradRegT;
                                AscendC::MicroAPI::RegTensor<uint16_t> parallelRegIndexU16;
                                AscendC::MicroAPI::MaskReg allMaskU32 =
                                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                                // 32 到 16
                                AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(parallelRegIndexU16,
                                    (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, allMaskU32);
                                // 将它视为32位数据 取低16位放入前者
                                AscendC::MicroAPI::Pack(parallelRegIndexU16, (AscendC::MicroAPI::RegTensor<int32_t>&)parallelRegIndexU16);
                                AscendC::MicroAPI::DataCopyGather(gradRegT, yAddr, parallelRegIndexU16, pregT);
                                // 将它视为16位数据 以高16位填充符号位的形式放入前者
                                AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT,
                                                        (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT);
                                AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradRegT, allMaskU32);
                            } else {
                                // 我说为啥u32呢 这条指令的index仅支持u32
                                // AscendC::MicroAPI::DataCopy(gradOutputUbValue, yAddr + highDHWOffset);
                                maskCount = wloopCountTail;
                                pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                                AscendC::MicroAPI::DataCopyGather(gradOutputUbValue, yAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                            }
                            // 加上回填的值
                            maskCount = wloopCountTail;
                            pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                            AscendC::MicroAPI::Adds(gradOutputUbValue, gradOutputUbValue, float(gradInputValue), pregU32);
                            // 我说为啥u32呢 这条指令的index仅支持u32
                            maskCount = wloopCountTail;
                            pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                            // AscendC::MicroAPI::DataCopy(yAddr, gradOutputUbValue, pregU32);
                            AscendC::MicroAPI::DataCopyScatter(yAddr, gradOutputUbValue, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                        }
                    }
                }
            } else if (gradKernelH * gradKernelW * DOUBLE * sizeof(INDEX) > V_REG_SIZE) {
            // } else if (true) {
                // 与上一个场景不同的是 这个场景需要在VL上合并W 没有batch的并行度 这里算offset会简单不少
                // Idx - Idx // KW * KW + Idx // KW * WActualO 得到GM上的索引 之后直接搞一波完事 错了错了
                // 重来一把 合并W
                uint32_t vlFullSize = GRADINPUT_ONE_VL;
                // 最多能并行几个W 即H量
                uint32_t maxWParaNum = vlFullSize / gradKernelW;
                // h并行几次能搞完
                uint16_t hwloopCount = gradKernelH / maxWParaNum;
                // 尾部h的数量
                uint32_t hwloopCountTail = gradKernelH % maxWParaNum;
                // 头部数量 这里一定不高于 GRADINPUT_ONE_VL
                uint32_t maskCountFull = gradKernelW * maxWParaNum;
                uint32_t maskCountTail = gradKernelW * hwloopCountTail;

                if (blockIdx_ == 0) {
                    printf("maxWParaNum[%d]:%d", loopGradInputIdx, maxWParaNum);
                    printf("hwloopCount[%d]:%d", loopGradInputIdx, hwloopCount);
                    printf("hwloopCountTail[%d]:%d", loopGradInputIdx, hwloopCountTail);
                    printf("maskCountFull[%d]:%d", loopGradInputIdx, maskCountFull);
                    printf("maskCountTail[%d]:%d", loopGradInputIdx, maskCountTail);
                }

                for (uint32_t dloopIdx = gradStDIdx; dloopIdx < gradEdDIdx; ++dloopIdx) {
                    // 这里计算一次Offset就行了呀 想啥呢 外抛两层循环 直接用真实索引去循环就行
                    INDEX highDHOffset = gradHightIdx * (dOutputActual_ * hOutputActual_ * wOutputAligned_)
                                        + dloopIdx * (hOutputActual_ * wOutputAligned_);
                    // 头部hw
                    __VEC_SCOPE__
                    {
                        // 根据真实索引把值Copy出去
                        // 先搬入再搬出 唉我去
                        AscendC::MicroAPI::RegTensor<float> gradOutputUbValue;
                        // 搬运多少 处理多少 mask只能用u32
                        AscendC::MicroAPI::MaskReg pregT = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::MaskReg pregU32MaskAll = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        uint32_t maskCount = maskCountFull;
                        AscendC::MicroAPI::MaskReg pregU32;

                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdx;
                        // 硬件循环只能是U16
                        for (uint16_t hwloopIdx = 0; hwloopIdx < hwloopCount; ++hwloopIdx) {
                            // 生成索引
                            // AscendC::MicroAPI::Arange(gradOutputUBIdx, INDEX(highDHOffset + hwloopIdx * GRADINPUT_ONE_VL));
                            AscendC::MicroAPI::Arange(gradOutputUBIdx, INDEX(0));

                            // 与单w唯一不同的地方就是这里 需要重新再反算一下索引 因为索引跨w了 错了错了 没这么简单
                            AscendC::MicroAPI::RegTensor<INDEX> regConst;
                            AscendC::MicroAPI::Duplicate(regConst, INDEX(gradKernelW));
                            AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBDivKW;
                            // a // KW
                            AscendC::MicroAPI::Div(gradOutputUBDivKW, gradOutputUBIdx, regConst, pregU32MaskAll);
                            AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBCellAlignKW;
                            AscendC::MicroAPI::Mul(gradOutputUBCellAlignKW, gradOutputUBDivKW, regConst, pregU32MaskAll);
                            AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBLineInKW;
                            AscendC::MicroAPI::Sub(gradOutputUBLineInKW, gradOutputUBIdx, gradOutputUBCellAlignKW, pregU32MaskAll);

                            // 每个并行W的 H起始量
                            AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStHIdx + hwloopIdx * maxWParaNum));
                            AscendC::MicroAPI::Add(gradOutputUBDivKW, gradOutputUBDivKW, regConst, pregU32MaskAll);
                            AscendC::MicroAPI::Duplicate(regConst, INDEX(wOutputAligned_));
                            AscendC::MicroAPI::Mul(gradOutputUBDivKW, gradOutputUBDivKW, regConst, pregU32MaskAll);

                            AscendC::MicroAPI::Add(gradOutputUBLineInKW, gradOutputUBLineInKW, gradOutputUBDivKW, pregU32MaskAll);
                            AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStWIdx));
                            AscendC::MicroAPI::Add(gradOutputUBIdx, gradOutputUBLineInKW, regConst, pregU32MaskAll);
                            AscendC::MicroAPI::Duplicate(regConst, INDEX(highDHOffset));
                            AscendC::MicroAPI::Add(gradOutputUBIdx, gradOutputUBIdx, regConst, pregU32MaskAll);
                            
                            // 数据搬运
                            // 唉还以为这么简单呢 还是得DataCopyGather 没招了
                            if constexpr (std::negation<std::is_same<T, float>>::value) {
                                // AscendC::MicroAPI::RegTensor<T> gradOutputTempRegTensor;
                                // AscendC::MicroAPI::DataCopy(gradOutputTempRegTensor, yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL);
                                // AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradOutputTempRegTensor, pregF32);
                                AscendC::MicroAPI::RegTensor<T> gradRegT;
                                AscendC::MicroAPI::RegTensor<uint16_t> parallelRegIndexU16;
                                AscendC::MicroAPI::MaskReg allMaskU32 =
                                    AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                                // 32 到 16
                                AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(parallelRegIndexU16,
                                    (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, allMaskU32);
                                // 将它视为32位数据 取低16位放入前者
                                AscendC::MicroAPI::Pack(parallelRegIndexU16, (AscendC::MicroAPI::RegTensor<int32_t>&)parallelRegIndexU16);
                                AscendC::MicroAPI::DataCopyGather(gradRegT, yAddr, parallelRegIndexU16, pregT);
                                // 将它视为16位数据 以高16位填充符号位的形式放入前者
                                AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT,
                                                        (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT);
                                AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradRegT, allMaskU32);
                            } else {
                                // 我说为啥u32呢 这条指令的index仅支持u32
                                // AscendC::MicroAPI::DataCopy(gradOutputUbValue, yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL);
                                maskCount = maskCountFull;
                                pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                                AscendC::MicroAPI::DataCopyGather(gradOutputUbValue, yAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                            }
                            // 加上回填的值
                            maskCount = maskCountFull;
                            pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                            AscendC::MicroAPI::Adds(gradOutputUbValue, gradOutputUbValue, float(gradInputValue), pregU32);
                            // 我说为啥u32呢 这条指令的index仅支持u32
                            // AscendC::MicroAPI::DataCopy(yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL, gradOutputUbValue, pregF32);
                            maskCount = maskCountFull;
                            pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                            AscendC::MicroAPI::DataCopyScatter(yAddr, gradOutputUbValue, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                        }
                    }
                    if (blockIdx_ == 0) {
                        printf("highDHOffset[%d]:%d", loopGradInputIdx, highDHOffset);
                    }
                    // 尾部hw
                    __VEC_SCOPE__
                    {
                        // 根据真实索引把值Copy出去
                        // 先搬入再搬出 唉我去
                        AscendC::MicroAPI::RegTensor<float> gradOutputUbValue;
                        // 搬运多少 处理多少 mask只能用u32
                        AscendC::MicroAPI::MaskReg pregT = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
                        AscendC::MicroAPI::MaskReg pregU32MaskAll = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        uint32_t maskCount = maskCountTail;
                        AscendC::MicroAPI::MaskReg pregU32;

                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdx;

                        // 生成索引
                        // AscendC::MicroAPI::Arange(gradOutputUBIdx, INDEX(highDHOffset + hwloopIdx * GRADINPUT_ONE_VL));
                        AscendC::MicroAPI::Arange(gradOutputUBIdx, INDEX(0));

                        // 与单w唯一不同的地方就是这里 需要重新再反算一下索引 因为索引跨w了 错了错了 没这么简单
                        AscendC::MicroAPI::RegTensor<INDEX> regConst;
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(gradKernelW));
                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBDivKW;
                        // a // KW
                        AscendC::MicroAPI::Div(gradOutputUBDivKW, gradOutputUBIdx, regConst, pregU32MaskAll);
                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBCellAlignKW;
                        AscendC::MicroAPI::Mul(gradOutputUBCellAlignKW, gradOutputUBDivKW, regConst, pregU32MaskAll);
                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBLineInKW;
                        AscendC::MicroAPI::Sub(gradOutputUBLineInKW, gradOutputUBIdx, gradOutputUBCellAlignKW, pregU32MaskAll);

                        // 每个并行W的 H起始量
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStHIdx + hwloopCount * maxWParaNum));
                        AscendC::MicroAPI::Add(gradOutputUBDivKW, gradOutputUBDivKW, regConst, pregU32MaskAll);
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(wOutputAligned_));
                        AscendC::MicroAPI::Mul(gradOutputUBDivKW, gradOutputUBDivKW, regConst, pregU32MaskAll);

                        AscendC::MicroAPI::Add(gradOutputUBLineInKW, gradOutputUBLineInKW, gradOutputUBDivKW, pregU32MaskAll);
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStWIdx));
                        AscendC::MicroAPI::Add(gradOutputUBIdx, gradOutputUBLineInKW, regConst, pregU32MaskAll);
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(highDHOffset));
                        AscendC::MicroAPI::Add(gradOutputUBIdx, gradOutputUBIdx, regConst, pregU32MaskAll);

                        // 数据搬运
                        // 唉还以为这么简单呢 还是得DataCopyGather 没招了
                        if constexpr (std::negation<std::is_same<T, float>>::value) {
                            // AscendC::MicroAPI::RegTensor<T> gradOutputTempRegTensor;
                            // AscendC::MicroAPI::DataCopy(gradOutputTempRegTensor, yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL);
                            // AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradOutputTempRegTensor, pregF32);
                            AscendC::MicroAPI::RegTensor<T> gradRegT;
                            AscendC::MicroAPI::RegTensor<uint16_t> parallelRegIndexU16;
                            AscendC::MicroAPI::MaskReg allMaskU32 =
                                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                            // 32 到 16
                            AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(parallelRegIndexU16,
                                (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, allMaskU32);
                            // 将它视为32位数据 取低16位放入前者
                            AscendC::MicroAPI::Pack(parallelRegIndexU16, (AscendC::MicroAPI::RegTensor<int32_t>&)parallelRegIndexU16);
                            AscendC::MicroAPI::DataCopyGather(gradRegT, yAddr, parallelRegIndexU16, pregT);
                            // 将它视为16位数据 以高16位填充符号位的形式放入前者
                            AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT,
                                                    (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT);
                            AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradRegT, allMaskU32);
                        } else {
                            // 我说为啥u32呢 这条指令的index仅支持u32
                            // AscendC::MicroAPI::DataCopy(gradOutputUbValue, yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL);
                            maskCount = maskCountTail;
                            pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                            AscendC::MicroAPI::DataCopyGather(gradOutputUbValue, yAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                        }
                        // 加上回填的值
                        maskCount = maskCountTail;
                        pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                        AscendC::MicroAPI::Adds(gradOutputUbValue, gradOutputUbValue, float(gradInputValue), pregU32);
                        // 我说为啥u32呢 这条指令的index仅支持u32
                        // AscendC::MicroAPI::DataCopy(yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL, gradOutputUbValue, pregF32);
                        maskCount = maskCountTail;
                        pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                        AscendC::MicroAPI::DataCopyScatter(yAddr, gradOutputUbValue, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                    }
                }
            } else if (gradKernelD * gradKernelH * gradKernelW * DOUBLE * sizeof(INDEX) > V_REG_SIZE) {
            // } else if (true) {
                // 合并 HW
                // 来一把 合并HW
                uint32_t vlFullSize = GRADINPUT_ONE_VL;
                uint32_t gradKernelHW = gradKernelH * gradKernelW;
                // 最多能并行几个HW 即D量
                uint32_t maxHWParaNum = vlFullSize / gradKernelHW;
                // h并行几次能搞完
                uint16_t dhwloopCount = gradKernelD / maxHWParaNum;
                // 尾部h的数量
                uint32_t dhwloopCountTail = gradKernelD % maxHWParaNum;
                // 头部数量 这里一定不高于 GRADINPUT_ONE_VL
                uint32_t maskCountFull = gradKernelHW * maxHWParaNum;
                uint32_t maskCountTail = gradKernelHW * dhwloopCountTail;
                uint32_t hOutputActualU32 = hOutputActual_;
                uint32_t wOutputAlignedU32 = wOutputAligned_;
                uint32_t outputHWAlign = hOutputActualU32 * wOutputAlignedU32;

                if (blockIdx_ == 0) {
                    printf("maxHWParaNum[%d]:%d", loopGradInputIdx, maxHWParaNum);
                    printf("dhwloopCount[%d]:%d", loopGradInputIdx, dhwloopCount);
                    printf("dhwloopCountTail[%d]:%d", loopGradInputIdx, dhwloopCountTail);
                    printf("maskCountFull[%d]:%d", loopGradInputIdx, maskCountFull);
                    printf("maskCountTail[%d]:%d", loopGradInputIdx, maskCountTail);
                }

                // 不需要外抛的D循环了
                // 这里计算一次Offset就行了呀 想啥呢 外抛两层循环 直接用真实索引去循环就行
                INDEX highOffset = gradHightIdx * (dOutputActual_ * hOutputActual_ * wOutputAligned_);
                // 头部dhw
                __VEC_SCOPE__
                {
                    // 根据真实索引把值Copy出去
                    // 先搬入再搬出 唉我去
                    AscendC::MicroAPI::RegTensor<float> gradOutputUbValue;
                    // 搬运多少 处理多少 mask只能用u32
                    AscendC::MicroAPI::MaskReg pregT = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::MaskReg pregU32MaskAll = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    uint32_t maskCount = maskCountFull;
                    AscendC::MicroAPI::MaskReg pregU32;

                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdx;
                    // 硬件循环只能是U16
                    for (uint16_t dhwloopIdx = 0; dhwloopIdx < dhwloopCount; ++dhwloopIdx) {
                        // 生成索引
                        // AscendC::MicroAPI::Arange(gradOutputUBIdx, INDEX(highDHOffset + hwloopIdx * GRADINPUT_ONE_VL));
                        AscendC::MicroAPI::Arange(gradOutputUBIdx, INDEX(0));

                        // 与单w唯一不同的地方就是这里 需要重新再反算一下索引 因为索引跨w了 错了错了 没这么简单
                        AscendC::MicroAPI::RegTensor<INDEX> regConst;
                        // 算D
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(gradKernelHW));
                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxDivKHW;
                        AscendC::MicroAPI::Div(gradOutputUBIdxDivKHW, gradOutputUBIdx, regConst, pregU32MaskAll);
                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxCeilAlignKHW;
                        AscendC::MicroAPI::Mul(gradOutputUBIdxCeilAlignKHW, gradOutputUBIdxDivKHW, regConst, pregU32MaskAll);
                        // 算H 先减去D
                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxLineInHW;
                        AscendC::MicroAPI::Sub(gradOutputUBIdxLineInHW, gradOutputUBIdx, gradOutputUBIdxCeilAlignKHW, pregU32MaskAll);
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(gradKernelW));
                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxDivKW;
                        AscendC::MicroAPI::Div(gradOutputUBIdxDivKW, gradOutputUBIdxLineInHW, regConst, pregU32MaskAll);
                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxCeilAlignKW;
                        AscendC::MicroAPI::Mul(gradOutputUBIdxCeilAlignKW, gradOutputUBIdxDivKW, regConst, pregU32MaskAll);
                        // 算W
                        AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxLineInW;
                        AscendC::MicroAPI::Sub(gradOutputUBIdxLineInW, gradOutputUBIdxLineInHW, gradOutputUBIdxCeilAlignKW, pregU32MaskAll);

                        // 反加D
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStDIdx + dhwloopIdx * maxHWParaNum));
                        AscendC::MicroAPI::Add(gradOutputUBIdxDivKHW, gradOutputUBIdxDivKHW, regConst, pregU32MaskAll);
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(outputHWAlign));
                        AscendC::MicroAPI::Mul(gradOutputUBIdxDivKHW, gradOutputUBIdxDivKHW, regConst, pregU32MaskAll);
                        AscendC::MicroAPI::Add(gradOutputUBIdxLineInW, gradOutputUBIdxLineInW, gradOutputUBIdxDivKHW, pregU32MaskAll);
                        // 反加H
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStHIdx));
                        AscendC::MicroAPI::Add(gradOutputUBIdxDivKW, gradOutputUBIdxDivKW, regConst, pregU32MaskAll);
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(wOutputAligned_));
                        AscendC::MicroAPI::Mul(gradOutputUBIdxDivKW, gradOutputUBIdxDivKW, regConst, pregU32MaskAll);
                        AscendC::MicroAPI::Add(gradOutputUBIdxLineInW, gradOutputUBIdxLineInW, gradOutputUBIdxDivKW, pregU32MaskAll);
                        // 反加W
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStWIdx));
                        AscendC::MicroAPI::Add(gradOutputUBIdx, gradOutputUBIdxLineInW, regConst, pregU32MaskAll);
                        // 反加High
                        AscendC::MicroAPI::Duplicate(regConst, INDEX(highOffset));
                        AscendC::MicroAPI::Add(gradOutputUBIdx, gradOutputUBIdx, regConst, pregU32MaskAll);

                        // 数据搬运
                        // 唉还以为这么简单呢 还是得DataCopyGather 没招了
                        if constexpr (std::negation<std::is_same<T, float>>::value) {
                            // AscendC::MicroAPI::RegTensor<T> gradOutputTempRegTensor;
                            // AscendC::MicroAPI::DataCopy(gradOutputTempRegTensor, yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL);
                            // AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradOutputTempRegTensor, pregF32);
                            AscendC::MicroAPI::RegTensor<T> gradRegT;
                            AscendC::MicroAPI::RegTensor<uint16_t> parallelRegIndexU16;
                            AscendC::MicroAPI::MaskReg allMaskU32 =
                                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                            // 32 到 16
                            AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(parallelRegIndexU16,
                                (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, allMaskU32);
                            // 将它视为32位数据 取低16位放入前者
                            AscendC::MicroAPI::Pack(parallelRegIndexU16, (AscendC::MicroAPI::RegTensor<int32_t>&)parallelRegIndexU16);
                            AscendC::MicroAPI::DataCopyGather(gradRegT, yAddr, parallelRegIndexU16, pregT);
                            // 将它视为16位数据 以高16位填充符号位的形式放入前者
                            AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT,
                                                    (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT);
                            AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradRegT, allMaskU32);
                        } else {
                            // 我说为啥u32呢 这条指令的index仅支持u32
                            // AscendC::MicroAPI::DataCopy(gradOutputUbValue, yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL);
                            maskCount = maskCountFull;
                            pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                            AscendC::MicroAPI::DataCopyGather(gradOutputUbValue, yAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                        }
                        // 加上回填的值
                        maskCount = maskCountFull;
                        pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                        AscendC::MicroAPI::Adds(gradOutputUbValue, gradOutputUbValue, float(gradInputValue), pregU32);
                        // 我说为啥u32呢 这条指令的index仅支持u32
                        // AscendC::MicroAPI::DataCopy(yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL, gradOutputUbValue, pregF32);
                        maskCount = maskCountFull;
                        pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                        AscendC::MicroAPI::DataCopyScatter(yAddr, gradOutputUbValue, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                    }
                }
                if (blockIdx_ == 0) {
                    printf("highOffset[%d]:%d", loopGradInputIdx, highOffset);
                }
                // 尾部dhw
                __VEC_SCOPE__
                {
                    // 根据真实索引把值Copy出去
                    // 先搬入再搬出 唉我去
                    AscendC::MicroAPI::RegTensor<float> gradOutputUbValue;
                    // 搬运多少 处理多少 mask只能用u32
                    AscendC::MicroAPI::MaskReg pregT = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::MaskReg pregU32MaskAll = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    uint32_t maskCount = maskCountTail;
                    AscendC::MicroAPI::MaskReg pregU32;

                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdx;

                    // 生成索引
                    AscendC::MicroAPI::Arange(gradOutputUBIdx, INDEX(0));

                    // 与单w唯一不同的地方就是这里 需要重新再反算一下索引 因为索引跨w了 错了错了 没这么简单
                    AscendC::MicroAPI::RegTensor<INDEX> regConst;
                    // 算D
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(gradKernelHW));
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxDivKHW;
                    AscendC::MicroAPI::Div(gradOutputUBIdxDivKHW, gradOutputUBIdx, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxCeilAlignKHW;
                    AscendC::MicroAPI::Mul(gradOutputUBIdxCeilAlignKHW, gradOutputUBIdxDivKHW, regConst, pregU32MaskAll);
                    // 算H 先减去D
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxLineInHW;
                    AscendC::MicroAPI::Sub(gradOutputUBIdxLineInHW, gradOutputUBIdx, gradOutputUBIdxCeilAlignKHW, pregU32MaskAll);
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(gradKernelW));
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxDivKW;
                    AscendC::MicroAPI::Div(gradOutputUBIdxDivKW, gradOutputUBIdxLineInHW, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxCeilAlignKW;
                    AscendC::MicroAPI::Mul(gradOutputUBIdxCeilAlignKW, gradOutputUBIdxDivKW, regConst, pregU32MaskAll);
                    // 算W
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxLineInW;
                    AscendC::MicroAPI::Sub(gradOutputUBIdxLineInW, gradOutputUBIdxLineInHW, gradOutputUBIdxCeilAlignKW, pregU32MaskAll);

                    // 反加D
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStDIdx + dhwloopCount * maxHWParaNum));
                    AscendC::MicroAPI::Add(gradOutputUBIdxDivKHW, gradOutputUBIdxDivKHW, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(outputHWAlign));
                    AscendC::MicroAPI::Mul(gradOutputUBIdxDivKHW, gradOutputUBIdxDivKHW, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::Add(gradOutputUBIdxLineInW, gradOutputUBIdxLineInW, gradOutputUBIdxDivKHW, pregU32MaskAll);
                    // 反加H
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStHIdx));
                    AscendC::MicroAPI::Add(gradOutputUBIdxDivKW, gradOutputUBIdxDivKW, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(wOutputAligned_));
                    AscendC::MicroAPI::Mul(gradOutputUBIdxDivKW, gradOutputUBIdxDivKW, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::Add(gradOutputUBIdxLineInW, gradOutputUBIdxLineInW, gradOutputUBIdxDivKW, pregU32MaskAll);
                    // 反加W
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStWIdx));
                    AscendC::MicroAPI::Add(gradOutputUBIdx, gradOutputUBIdxLineInW, regConst, pregU32MaskAll);
                    // 反加High
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(highOffset));
                    AscendC::MicroAPI::Add(gradOutputUBIdx, gradOutputUBIdx, regConst, pregU32MaskAll);

                    // 数据搬运
                    // 唉还以为这么简单呢 还是得DataCopyGather 没招了
                    if constexpr (std::negation<std::is_same<T, float>>::value) {
                        // AscendC::MicroAPI::RegTensor<T> gradOutputTempRegTensor;
                        // AscendC::MicroAPI::DataCopy(gradOutputTempRegTensor, yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL);
                        // AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradOutputTempRegTensor, pregF32);
                        AscendC::MicroAPI::RegTensor<T> gradRegT;
                        AscendC::MicroAPI::RegTensor<uint16_t> parallelRegIndexU16;
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        // 32 到 16
                        AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(parallelRegIndexU16,
                            (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, allMaskU32);
                        // 将它视为32位数据 取低16位放入前者
                        AscendC::MicroAPI::Pack(parallelRegIndexU16, (AscendC::MicroAPI::RegTensor<int32_t>&)parallelRegIndexU16);
                        AscendC::MicroAPI::DataCopyGather(gradRegT, yAddr, parallelRegIndexU16, pregT);
                        // 将它视为16位数据 以高16位填充符号位的形式放入前者
                        AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT,
                                                (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT);
                        AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradRegT, allMaskU32);
                    } else {
                        // 我说为啥u32呢 这条指令的index仅支持u32
                        // AscendC::MicroAPI::DataCopy(gradOutputUbValue, yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL);
                        maskCount = maskCountTail;
                        pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                        AscendC::MicroAPI::DataCopyGather(gradOutputUbValue, yAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                    }
                    // 加上回填的值
                    maskCount = maskCountTail;
                    pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                    AscendC::MicroAPI::Adds(gradOutputUbValue, gradOutputUbValue, float(gradInputValue), pregU32);
                    // 我说为啥u32呢 这条指令的index仅支持u32
                    // AscendC::MicroAPI::DataCopy(yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL, gradOutputUbValue, pregF32);
                    maskCount = maskCountTail;
                    pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                    AscendC::MicroAPI::DataCopyScatter(yAddr, gradOutputUbValue, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                }
            } else {
                // DHW一把加载 啥循环都没了
                INDEX highOffset = gradHightIdx * (dOutputActual_ * hOutputActual_ * wOutputAligned_);
                uint32_t maskCountFull = gradKernelD * gradKernelH * gradKernelW;
                uint32_t gradKernelHW = gradKernelH * gradKernelW;
                uint32_t hOutputActualU32 = hOutputActual_;
                uint32_t wOutputAlignedU32 = wOutputAligned_;
                uint32_t outputHWAlign = hOutputActualU32 * wOutputAlignedU32;
                // 全部的dhw 一把搞完
                __VEC_SCOPE__
                {
                    // 根据真实索引把值Copy出去
                    // 先搬入再搬出 唉我去
                    AscendC::MicroAPI::RegTensor<float> gradOutputUbValue;
                    // 搬运多少 处理多少 mask只能用u32
                    AscendC::MicroAPI::MaskReg pregT = AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();
                    AscendC::MicroAPI::MaskReg pregU32MaskAll = AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                    uint32_t maskCount = maskCountFull;
                    AscendC::MicroAPI::MaskReg pregU32;

                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdx;

                    // 生成索引
                    AscendC::MicroAPI::Arange(gradOutputUBIdx, INDEX(0));

                    // 与单w唯一不同的地方就是这里 需要重新再反算一下索引 因为索引跨w了 错了错了 没这么简单
                    AscendC::MicroAPI::RegTensor<INDEX> regConst;
                    // 算D
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(gradKernelHW));
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxDivKHW;
                    AscendC::MicroAPI::Div(gradOutputUBIdxDivKHW, gradOutputUBIdx, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxCeilAlignKHW;
                    AscendC::MicroAPI::Mul(gradOutputUBIdxCeilAlignKHW, gradOutputUBIdxDivKHW, regConst, pregU32MaskAll);
                    // 算H 先减去D
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxLineInHW;
                    AscendC::MicroAPI::Sub(gradOutputUBIdxLineInHW, gradOutputUBIdx, gradOutputUBIdxCeilAlignKHW, pregU32MaskAll);
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(gradKernelW));
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxDivKW;
                    AscendC::MicroAPI::Div(gradOutputUBIdxDivKW, gradOutputUBIdxLineInHW, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxCeilAlignKW;
                    AscendC::MicroAPI::Mul(gradOutputUBIdxCeilAlignKW, gradOutputUBIdxDivKW, regConst, pregU32MaskAll);
                    // 算W
                    AscendC::MicroAPI::RegTensor<INDEX> gradOutputUBIdxLineInW;
                    AscendC::MicroAPI::Sub(gradOutputUBIdxLineInW, gradOutputUBIdxLineInHW, gradOutputUBIdxCeilAlignKW, pregU32MaskAll);

                    // 反加D
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStDIdx));
                    AscendC::MicroAPI::Add(gradOutputUBIdxDivKHW, gradOutputUBIdxDivKHW, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(outputHWAlign));
                    AscendC::MicroAPI::Mul(gradOutputUBIdxDivKHW, gradOutputUBIdxDivKHW, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::Add(gradOutputUBIdxLineInW, gradOutputUBIdxLineInW, gradOutputUBIdxDivKHW, pregU32MaskAll);
                    // 反加H
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStHIdx));
                    AscendC::MicroAPI::Add(gradOutputUBIdxDivKW, gradOutputUBIdxDivKW, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(wOutputAligned_));
                    AscendC::MicroAPI::Mul(gradOutputUBIdxDivKW, gradOutputUBIdxDivKW, regConst, pregU32MaskAll);
                    AscendC::MicroAPI::Add(gradOutputUBIdxLineInW, gradOutputUBIdxLineInW, gradOutputUBIdxDivKW, pregU32MaskAll);
                    // 反加W
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(gradStWIdx));
                    AscendC::MicroAPI::Add(gradOutputUBIdx, gradOutputUBIdxLineInW, regConst, pregU32MaskAll);
                    // 反加High
                    AscendC::MicroAPI::Duplicate(regConst, INDEX(highOffset));
                    AscendC::MicroAPI::Add(gradOutputUBIdx, gradOutputUBIdx, regConst, pregU32MaskAll);

                    // 数据搬运
                    // 唉还以为这么简单呢 还是得DataCopyGather 没招了
                    if constexpr (std::negation<std::is_same<T, float>>::value) {
                        // AscendC::MicroAPI::RegTensor<T> gradOutputTempRegTensor;
                        // AscendC::MicroAPI::DataCopy(gradOutputTempRegTensor, yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL);
                        // AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradOutputTempRegTensor, pregF32);
                        AscendC::MicroAPI::RegTensor<T> gradRegT;
                        AscendC::MicroAPI::RegTensor<uint16_t> parallelRegIndexU16;
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
                        // 32 到 16
                        AscendC::MicroAPI::Cast<uint16_t, uint32_t, castTraitU32U16>(parallelRegIndexU16,
                            (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, allMaskU32);
                        // 将它视为32位数据 取低16位放入前者
                        AscendC::MicroAPI::Pack(parallelRegIndexU16, (AscendC::MicroAPI::RegTensor<int32_t>&)parallelRegIndexU16);
                        AscendC::MicroAPI::DataCopyGather(gradRegT, yAddr, parallelRegIndexU16, pregT);
                        // 将它视为16位数据 以高16位填充符号位的形式放入前者
                        AscendC::MicroAPI::UnPack((AscendC::MicroAPI::RegTensor<uint32_t>&)gradRegT,
                                                (AscendC::MicroAPI::RegTensor<uint16_t>&)gradRegT);
                        AscendC::MicroAPI::Cast<float, T, castTraitTF32>(gradOutputUbValue, gradRegT, allMaskU32);
                    } else {
                        // 我说为啥u32呢 这条指令的index仅支持u32
                        // AscendC::MicroAPI::DataCopy(gradOutputUbValue, yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL);
                        maskCount = maskCountFull;
                        pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                        AscendC::MicroAPI::DataCopyGather(gradOutputUbValue, yAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                    }
                    // 加上回填的值
                    maskCount = maskCountFull;
                    pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                    AscendC::MicroAPI::Adds(gradOutputUbValue, gradOutputUbValue, float(gradInputValue), pregU32);
                    // 我说为啥u32呢 这条指令的index仅支持u32
                    // AscendC::MicroAPI::DataCopy(yAddr + highDHOffset + wloopIdx * GRADINPUT_ONE_VL, gradOutputUbValue, pregF32);
                    maskCount = maskCountFull;
                    pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
                    AscendC::MicroAPI::DataCopyScatter(yAddr, gradOutputUbValue, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradOutputUBIdx, pregU32);
                }
            }
        }
    }
    if (blockIdx_ == 0) {
        for (int32_t i = 0;i < 16;i++) {
            printf("yAddr[%d]:%f", i, yAddr[i]);
        }
    }
    // 回填的时候cast回去 所以中间都不用考虑了
    if constexpr (std::negation<std::is_same<T, float>>::value) {
        Cast(yLocal.ReinterpretCast<T>(), yLocal, RoundMode::CAST_RINT, calCount);
    }
    outputQue_.EnQue(yLocal);
    gradInputQue_.FreeTensor(gradLocal);
    // argmaxQue_.FreeTensor(argmaxLocal);

}

}

#endif