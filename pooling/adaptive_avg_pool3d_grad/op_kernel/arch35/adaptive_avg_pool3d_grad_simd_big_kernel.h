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
    dStLeftCornerIdx = GetStartFromOutputInputSize(dAxisIndex_, dGradInput_, dOutput_);
    hStLeftCornerIdx = GetStartFromOutputInputSize(hAxisIndex_, hGradInput_, hOutput_);
    wStLeftCornerIdx = GetStartFromOutputInputSize(wAxisIndex_, wGradInput_, wOutput_);
    dEndRightCornerIdx = GetEndFromOutputInputSize(dAxisIndex_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    hEndRightCornerIdx = GetEndFromOutputInputSize(hAxisIndex_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    wEndRightCornerIdx = GetEndFromOutputInputSize(wAxisIndex_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    printf("dStLeftCornerIdx:%ld", dStLeftCornerIdx);
    printf("hStLeftCornerIdx:%ld", hStLeftCornerIdx);
    printf("wStLeftCornerIdx:%ld", wStLeftCornerIdx);
    printf("dEndRightCornerIdx:%ld", dEndRightCornerIdx);
    printf("hEndRightCornerIdx:%ld", hEndRightCornerIdx);
    printf("wEndRightCornerIdx:%ld", wEndRightCornerIdx);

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
        gradKernelKernelEdIdx, gradInputD, gradKernelKernelMulTemp, gradKernelSize,
        gmStHAddr, gmEdHAddr, INDEX(hOutput_), INDEX(hGradInput_),
        INDEX(hAxisIndex_), INDEX(hOutputActual_),
        allMaskIndex
    );
    CalAndCopyGradInputStAndEdSingle(
        gradKernelRegConstBig, gradKernelRegConstSmall, gradKernelKernelStIdx,
        gradKernelKernelEdIdx, gradInputD, gradKernelKernelMulTemp, gradKernelSize,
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

    LocalTensor<T> yLocal = outputQue_.AllocTensor<T>();
    uint32_t calCount = outputBufferSize_ / sizeof(T);
    Duplicate(yLocal, T(0), calCount);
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
    // __local_mem__ T* yAddr = (__local_mem__ T*)yLocal.GetPhyAddr();
    __local_mem__ int32_t* yAddr = (__local_mem__ int32_t*)yLocal.GetPhyAddr();

    __local_mem__ T* gradAddr = (__local_mem__ T*)gradLocal.GetPhyAddr();

    __local_mem__ INDEX* gmhighIdxAddr = (__local_mem__ INDEX*)gmhighIdxLocal.GetPhyAddr();
    __local_mem__ INDEX* gmKernelSizeAddr = (__local_mem__ INDEX*)gmKernelSizeLocal.GetPhyAddr();
    __local_mem__ INDEX* gmStDAddr = (__local_mem__ INDEX*)gmStDLocal.GetPhyAddr();
    __local_mem__ INDEX* gmEdDAddr = (__local_mem__ INDEX*)gmEdDLocal.GetPhyAddr();
    __local_mem__ INDEX* gmStHAddr = (__local_mem__ INDEX*)gmStHLocal.GetPhyAddr();
    __local_mem__ INDEX* gmEdHAddr = (__local_mem__ INDEX*)gmEdHLocal.GetPhyAddr();
    __local_mem__ INDEX* gmStWAddr = (__local_mem__ INDEX*)gmStWLocal.GetPhyAddr();
    __local_mem__ INDEX* gmEdWAddr = (__local_mem__ INDEX*)gmEdWLocal.GetPhyAddr();

    // for debug
    for (int32_t i = 0;i < 20;i++) {
        printf("gradAddr[%d]:%f", i, gradAddr[i]);
    }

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

            // 数据搬运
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
        // for debug
        for (int32_t i = 0;i < 20;i++) {
            printf("yAddr[%d]:%d", i, yAddr[i]);
        }
        
        // 计算KernelSize 还要算h w 反算 kh kw要用到的
        // for GetValue 直接从ub上取gradInput
        // 根据kw kh kd决定走什么模板
        // kw > VL/2(256/2) 只能单个w去搞
        // VL/2 > kw  kw*kh > VL/2  kw并发
        // VL/2 > kw*kh  kw*kh*kd > VL/2 khkw并发
        // VL/2 > kw*kh*kd  kdkhkw并发
        // 内部要算相对索引 根据相对索引计算mask 这样能保证值填入自己的gm

        // for (int32_t j = 0; j < GRADINPUT_ONE_VL; ++j) {
        //     // GetValue
        //     // 计算或直接得到 这个点在ub上需要填充的窗口 std edd ...
        //     // 

        //     //这里为啥是INDEX 因为要用索引反填回去的
        //     if (kernelW * DOUBLE * sizeof(INDEX) > V_REG_SIZE) {
        //         // 计算1d 索引 算w
        //         for (high) {
        //             for (d) {
        //                 for (h) {
        //                     // 头部w
        //                     _VEC_SCOPE__
        //                     {
        //                     }
        //                     // 尾部w
        //                 }
        //             }
        //         }
        //     } else if (kernelH * kernelW * DOUBLE * sizeof(INDEX) > V_REG_SIZE) {
        //         // 计算2d 索引 算w 算h
        //         for (high) {
        //             for (d) {
        //                 // 头部hw
        //                 _VEC_SCOPE__
        //                 {
        //                 }
        //                 // 尾部h,w
        //                 _VEC_SCOPE__
        //                 {
        //                 }
        //                 _VEC_SCOPE__
        //                 {
        //                 }
        //             }
        //         }
        //     } else if (kernelD * kernelH * kernelW * DOUBLE * sizeof(INDEX) > V_REG_SIZE) {
        //         // 计算3d 索引 算w 算h 算d
        //         for (high) {
        //             // 头部dhw
        //             _VEC_SCOPE__
        //             {
        //             }
        //             // 尾部d,h,w
        //             _VEC_SCOPE__
        //             {
        //             }
        //             _VEC_SCOPE__
        //             {
        //             }
        //             _VEC_SCOPE__
        //             {
        //             }
        //         }
        //     } else {
        //         // 计算4d 索引 算w 算h 算d 算外抛索引

        //     }
        // }
        
        gradInputUbIdx += GRADINPUT_ONE_VL;
    }

    // 尾块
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

            AscendC::MicroAPI::RegTensor<T> gradInput;

            // 搬运多少 处理多少
            uint32_t maskT = gradInputLoopTail;
            AscendC::MicroAPI::MaskReg pregT = AscendC::MicroAPI::UpdateMask<T>(maskT);

            // 数据搬运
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
            AscendC::MicroAPI::DataCopy(gmhighIdxAddr, gradInputHigh, allMaskU32);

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
        // for debug
        for (int32_t i = 0;i < 48;i++) {
            printf("yAddr[%d]:%d", i, yAddr[i]);
        }
        for (int32_t i = 0;i < 16;i++) {
            printf("gmhighIdxAddr[%d]:%d", i, gmhighIdxAddr[i]);
        }
        for (int32_t i = 0;i < 16;i++) {
            printf("gmKernelSizeAddr[%d]:%d", i, gmKernelSizeAddr[i]);
        }
        for (int32_t i = 0;i < 48;i++) {
            printf("gmStDAddr[%d]:%d", i, gmStDAddr[i]);
        }
        for (int32_t i = 0;i < 48;i++) {
            printf("gmEdDAddr[%d]:%d", i, gmEdDAddr[i]);
        }
        for (int32_t i = 0;i < 48;i++) {
            printf("gmStHAddr[%d]:%d", i, gmStHAddr[i]);
        }
        for (int32_t i = 0;i < 48;i++) {
            printf("gmEdHAddr[%d]:%d", i, gmEdHAddr[i]);
        }
        for (int32_t i = 0;i < 48;i++) {
            printf("gmStWAddr[%d]:%d", i, gmStWAddr[i]);
        }
        for (int32_t i = 0;i < 48;i++) {
            printf("gmEdDAddr[%d]:%d", i, gmEdDAddr[i]);
        }
    }
    outputQue_.EnQue(yLocal);
    // gradInputQue_.FreeTensor(gradInputLocal);
    // argmaxQue_.FreeTensor(argmaxLocal);

}

}

#endif