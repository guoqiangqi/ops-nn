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

constexpr uint32_t BUFFER_NUM = 2;

// 硬件限制：最多 16 个地址参与一次转置
constexpr uint64_t TRANS_ADDR_LEN = 16;
// 32B / sizeof(float) = 8，一个 block 中有 8 个 float
constexpr uint64_t TRANS_LEN_B32 = 8;

using computeType = float;

/*
 * 给定输出坐标 oIndex，映射回输入区间的起点
 */
__aicore__ inline int64_t GetStartIndex(int64_t oIndex, int64_t iLen, int64_t oLen)
{
    return (oIndex * iLen) / oLen;
}

/*
 * 给定输出坐标 oIndex，映射回输入区间的终点（开区间）
 */
__aicore__ inline int64_t GetEndIndex(int64_t oIndex, int64_t iLen, int64_t oLen)
{
    return ((oIndex + 1) * iLen + oLen - 1) / oLen;
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
class AdaptiveAvgPool3dGradNCDHWSmallKernel {
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() {}
    __aicore__ inline void Init(
        GM_ADDR y_grad,
        GM_ADDR x_grad,
        const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void Process();

    __aicore__ inline void ScalarCompute(int64_t loopNum);

    __aicore__ inline void ProcessPerLoop();

    __aicore__ inline void CopyIn();

    __aicore__ inline void TransInput();

    __aicore__ inline void ScaleInput();

    __aicore__ inline void Compute();

    __aicore__ inline void TransOut(
        int64_t dOutputNum,
        int64_t hOutputNum,
        int64_t wOutputNum);

    __aicore__ inline void CopyOut();

    template <typename I>
    __aicore__ inline void TransposeB32(
        LocalTensor<I> dstLocal,
        LocalTensor<I> srcLocal,
        uint32_t rowNum,
        uint32_t colNum);

    __aicore__ inline void VfReduceSum(
        LocalTensor<float> inputLocal,
        LocalTensor<float> outLocal,
        uint16_t repeatTimes,
        uint16_t kernelSize,
        uint16_t srcStride);

    __aicore__ inline void VfReduceSumOnW(
        LocalTensor<float> inputLocal,
        LocalTensor<float> outLocal,
        uint16_t dGradLen,
        uint16_t hGradLen,
        uint16_t kernelSize,
        uint16_t srcStride);

private:
    // AscendC pipeline
    TPipe pipe_;

    TQue<QuePosition::VECIN, BUFFER_NUM> gradQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;

    TBuf<> tempBuf0_;
    TBuf<> tempBuf1_;
    TBuf<> tempBuf2_;

    GlobalTensor<T> gradYGm_;
    GlobalTensor<T> gradXGm_;

    uint32_t blockIdx_ = 0;

    // y_grad 的空间尺寸
    int64_t dInput_ = 1;
    int64_t hInput_ = 1;
    int64_t wInput_ = 1;

    // x_grad 的空间尺寸
    int64_t dOutput_ = 1;
    int64_t hOutput_ = 1;
    int64_t wOutput_ = 1;

    // highAxis 对应 NC 方向切分
    int64_t highAxisInner_ = 1;
    int64_t highAxisTail_ = 1;
    int64_t highAxisOuter_ = 1;
    int64_t highAxisActual_ = 1;

    // D/H/W 方向 tiling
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

    // core workload
    int64_t normalCoreProcessNum_ = 1;
    int64_t tailCoreProcessNum_ = 1;
    int64_t usedCoreNum_ = 1;
    int64_t curCoreProcessNum_ = 1;

    // UB buffer size
    int64_t outputBufferSize_ = 1;
    int64_t gradBufferSize_ = 1;
    int64_t avgValueBufferSize_ = 1;

    // 整个 plane 的大小
    int64_t gradPlaneSize_ = 1;
    int64_t outPlaneSize_ = 1;
    int64_t inHW_ = 1;
    int64_t outHW_ = 1;

    // 平台参数
    uint32_t vRegSize_ = 256;
    uint32_t ubBlockSize_ = 32;
    uint32_t vlNum_ = 64;

    // 对齐参数
    uint32_t ubAlignNumT_ = 1;
    uint32_t ubAlignNumF_ = 8;

    // 当前 loop 的 tile 坐标
    int64_t highAxisIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    // 当前输出 tile 的起始坐标
    int64_t dOutputStart_ = 0;
    int64_t hOutputStart_ = 0;
    int64_t wOutputStart_ = 0;

    // 当前 grad 覆盖区域的起始坐标
    int64_t dGradStart_ = 0;
    int64_t hGradStart_ = 0;
    int64_t wGradStart_ = 0;

    // 当前 grad / output 的实际长度
    int64_t dGradActual_ = 1;
    int64_t hGradActual_ = 1;
    int64_t wGradActual_ = 1;

    // 当前 tile 的 W 对齐长度
    int64_t wGradAlignT_ = 1;
    int64_t wGradAlignF_ = 1;
    int64_t wOutputAlignF_ = 1;

    // 当前 GM 偏移
    int64_t gradOffset_ = 0;
    int64_t outOffset_ = 0;
};

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::ParseTilingData(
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

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::Init(
    GM_ADDR y_grad,
    GM_ADDR x_grad,
    const AdaptiveAvgPool3dGradOp::AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
{
    ParseTilingData(tilingData);

    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= static_cast<uint32_t>(usedCoreNum_)) {
        return;
    }

    gradPlaneSize_ = dInput_ * hInput_ * wInput_;
    outPlaneSize_ = dOutput_ * hOutput_ * wOutput_;
    inHW_ = hInput_ * wInput_;
    outHW_ = hOutput_ * wOutput_;

    vRegSize_ = platform::GetVRegSize();
    ubBlockSize_ = platform::GetUbBlockSize();
    vlNum_ = vRegSize_ / sizeof(computeType); // float lane 数，通常 64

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
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::ScalarCompute(int64_t loopNum)
{
    //计算搬运的kernel所在的坐标  一维拆成4维

    //（2,3,2,4） 39->(1,1,1,3)
    int64_t baseBlockIdx = blockIdx_ * normalCoreProcessNum_ + loopNum;   //39
    highAxisIndex_ = baseBlockIdx / (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);  // 39/(3*2*4)=1
    highAxisActual_ = highAxisIndex_ == (highAxisOuter_ - 1) ? highAxisTail_ : highAxisInner_;
    int64_t tempTail = baseBlockIdx % (dOutputOuter_ * hOutputOuter_ * wOutputOuter_);  //39%(3*2*4)=15
    dAxisIndex_ = tempTail / (hOutputOuter_ * wOutputOuter_);  // 15/(2*4)=1
    dOutputActual_ = dAxisIndex_ == (dOutputOuter_ - 1) ? dOutputTail_ : dOutputInner_;
    int64_t tempTail2 = tempTail % (hOutputOuter_ * wOutputOuter_);  //15%(2*4)=7
    hAxisIndex_ = tempTail2 / wOutputOuter_;   //7/4=1
    hOutputActual_ = hAxisIndex_ == (hOutputOuter_ - 1) ? hOutputTail_ : hOutputInner_;
    wAxisIndex_ = tempTail2 % wOutputOuter_;

    wOutputActual_ = wAxisIndex_ == (wOutputOuter_ - 1) ? wOutputTail_ : wOutputInner_;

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

    //按T类型对齐
    wGradAlignT_ = ops::CeilAlign(static_cast<uint64_t>(wGradActual_), static_cast<uint64_t>(ubAlignNumT_));
    //按float类型对齐
    wGradAlignF_ = ops::CeilAlign(static_cast<uint64_t>(wGradActual_), static_cast<uint64_t>(ubAlignNumF_));
    wOutputAlignF_ = ops::CeilAlign(static_cast<uint64_t>(wOutputActual_), static_cast<uint64_t>(ubAlignNumF_));

    gradOffset_ = highAxisIndex_ * highAxisInner_ * gradPlaneSize_ +
                  dGradStart_ * inHW_ +
                  hGradStart_ * wInput_ +
                  wGradStart_;

    outOffset_ = highAxisIndex_ * highAxisInner_ * outPlaneSize_ +
                 dOutputStart_ * outHW_ +
                 hOutputStart_ * wOutput_ +
                 wOutputStart_;
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::CopyIn()
{
    LocalTensor<T> gradLocal = gradQue_.AllocTensor<T>();
    Duplicate<T>(gradLocal, static_cast<T>(0), gradBufferSize_ / sizeof(T));

    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hGradActual_),
        static_cast<uint32_t>(wGradActual_ * sizeof(T)),
        static_cast<uint32_t>((wInput_ - wGradActual_) * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dGradActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = inHW_ * sizeof(T);
    loopModeParams.loop2SrcStride = gradPlaneSize_ * sizeof(T);
    loopModeParams.loop1DstStride = hGradActual_ * wGradAlignT_ * sizeof(T);
    loopModeParams.loop2DstStride = dGradActual_ * hGradActual_ * wGradAlignT_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(gradLocal, gradYGm_[gradOffset_], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    gradQue_.EnQue(gradLocal);
}

//转置
template <typename T, typename INDEX, int64_t CHANNEL_LAST>
template <typename I>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::TransposeB32(
    LocalTensor<I> dstLocal,
    LocalTensor<I> srcLocal,
    uint32_t rowNum, //64
    uint32_t colNum) //8
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = ubBlockSize_ / sizeof(I); //32/4=8

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN; //64/16=4   //按行repeat
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(I) / ubBlockSize_; //目标要跳几个ubBlock(32) --换算成硬件的单位
        transDataParams.srcRepStride = TRANS_ADDR_LEN; //源地址跳跃的步长   0-16跨越16block个8float

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(srcLocal[i * transPoseAlign].GetPhyAddr()); //取16行的首地址
        }

        for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
            //硬件一次只能处理32B --8个float  分成2个8段进行循环 --前后半段
            dstList[i * 2] = static_cast<uint64_t>(dstLocal[i * rowNum].GetPhyAddr()); // 0 2 4 6 8 10 12 14 16
            dstList[i * 2 + 1] = static_cast<uint64_t>(dstLocal[i * rowNum + transPoseAlign].GetPhyAddr()); //1 3 5 7 9 ...
        }

        if (transDataParams.repeatTimes == 1) { //一次最多处理16行 多次循环进行转置
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        //要求一次填16个元素
        TransDataTo5HD<I>(dstList, srcList, transDataParams);
    } else {
        // 64,24
        transDataParams.repeatTimes = colNum / transPoseAlign; //3 按列repeat -8float
        transDataParams.dstRepStride = rowNum; //64
        transDataParams.srcRepStride = 1; //每次repeat只移动1个block（32B）
        //切成16*8的block进行转置
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / TRANS_ADDR_LEN; rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] = static_cast<uint64_t>(
                    srcLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());  //取16行的首地址（跨block）
            }
            for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
                dstList[i * 2] = static_cast<uint64_t>(
                    dstLocal[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    dstLocal[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<I>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::TransInput()
{
    LocalTensor<T> gradLocal = gradQue_.DeQue<T>();

    LocalTensor<float> gradCast = tempBuf2_.Get<float>();
    LocalTensor<float> gradTrans = tempBuf0_.Get<float>();

    Duplicate<float>(gradCast, 0.0f, avgValueBufferSize_ / sizeof(float));
    Duplicate<float>(gradTrans, 0.0f, avgValueBufferSize_ / sizeof(float));

    if constexpr (std::is_same<T, float>::value) {
        TransposeB32<float>(
            gradTrans,
            gradLocal.template ReinterpretCast<float>(),
            vlNum_,
            static_cast<uint32_t>(dGradActual_ * hGradActual_ * wGradAlignF_));
    } else {
        //把gradLocal的数据转成float
        Cast(gradCast, gradLocal, RoundMode::CAST_NONE, gradBufferSize_ / sizeof(T));
        //等待 Vector pipeline 上的所有操作执行完成。
        PipeBarrier<PIPE_V>();

        TransposeB32<float>(
            gradTrans,
            gradCast,
            vlNum_,
            static_cast<uint32_t>(dGradActual_ * hGradActual_ * wGradAlignF_));
    }

    PipeBarrier<PIPE_V>();
    gradQue_.FreeTensor(gradLocal);
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::ScaleInput()
{
    LocalTensor<float> gradTrans = tempBuf0_.Get<float>();

    for (uint32_t gd = 0; gd < static_cast<uint32_t>(dGradActual_); ++gd) {
        int64_t gdGlobal = dGradStart_ + gd;
        int64_t dStart = GetStartIndex(gdGlobal, dOutput_, dInput_);
        int64_t dEnd = GetEndIndex(gdGlobal, dOutput_, dInput_);
        int64_t kd = dEnd - dStart;

        for (uint32_t gh = 0; gh < static_cast<uint32_t>(hGradActual_); ++gh) {
            int64_t ghGlobal = hGradStart_ + gh;
            int64_t hStart = GetStartIndex(ghGlobal, hOutput_, hInput_);
            int64_t hEnd = GetEndIndex(ghGlobal, hOutput_, hInput_);
            int64_t kh = hEnd - hStart;

            for (uint32_t gw = 0; gw < static_cast<uint32_t>(wGradActual_); ++gw) {
                int64_t gwGlobal = wGradStart_ + gw;
                int64_t wStart = GetStartIndex(gwGlobal, wOutput_, wInput_);
                int64_t wEnd = GetEndIndex(gwGlobal, wOutput_, wInput_);
                int64_t kw = wEnd - wStart;

                int64_t kernelSize = kd * kh * kw;
                float scale = 1.0f / static_cast<float>(kernelSize);

                int64_t ubOffset = ((gd * hGradActual_ + gh) * wGradAlignF_ + gw) * vlNum_;
                Muls(gradTrans[ubOffset], gradTrans[ubOffset], scale, vlNum_);
            }
        }
    }
    PipeBarrier<PIPE_V>();
}
//
template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::VfReduceSum(
    LocalTensor<float> inputLocal,
    LocalTensor<float> outLocal,
    uint16_t repeatTimes,
    uint16_t kernelSize,
    uint16_t srcStride)
{
    __ubuf__ float* inputAddr = (__ubuf__ float*)inputLocal.GetPhyAddr();
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    int64_t vfLen = vlNum_;

    __VEC_SCOPE__ {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg fullMask = MicroAPI::CreateMask<float>();

        for (uint16_t i = 0; i < repeatTimes; i++) {
            auto srcOffset = inputAddr + i * srcStride * vfLen;
            auto dstOffset = outAddr + i * vfLen;

            MicroAPI::DataCopy(sumReg, srcOffset);
            for (uint16_t k = 1; k < kernelSize; k++) {
                MicroAPI::DataCopy(inputReg, srcOffset + k * vfLen);
                MicroAPI::Add(sumReg, sumReg, inputReg, fullMask);
            }
            MicroAPI::DataCopy(dstOffset, sumReg, fullMask);
        }
    }
}

//沿W维度进行求和
template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::VfReduceSumOnW(
    LocalTensor<float> inputLocal,
    LocalTensor<float> outLocal,
    uint16_t dGradLen,
    uint16_t hGradLen,
    uint16_t kernelSize,
    uint16_t srcStride)
{
    __ubuf__ float* inputAddr = (__ubuf__ float*)inputLocal.GetPhyAddr(); //gradTrans = y_grad/(kd*kh*kw)
    __ubuf__ float* outAddr = (__ubuf__ float*)outLocal.GetPhyAddr();

    int64_t vfLen = vlNum_;

    __VEC_SCOPE__ {
        MicroAPI::RegTensor<float> inputReg;
        MicroAPI::RegTensor<float> sumReg;
        MicroAPI::MaskReg fullMask = MicroAPI::CreateMask<float>();

        for (uint16_t dIdx = 0; dIdx < dGradLen; dIdx++) {
            auto srcBaseOnD = inputAddr + dIdx * hGradLen * srcStride * vfLen;
            auto dstBaseOnD = outAddr + dIdx * hGradLen * vfLen;

            for (uint16_t hIdx = 0; hIdx < hGradLen; hIdx++) {
                auto srcOffset = srcBaseOnD + hIdx * srcStride * vfLen;
                auto dstOffset = dstBaseOnD + hIdx * vfLen;

                MicroAPI::DataCopy(sumReg, srcOffset);
                for (uint16_t k = 1; k < kernelSize; k++) {
                    MicroAPI::DataCopy(inputReg, srcOffset + k * vfLen); //把当前 (dIdx,hIdx) 下，W 方向第 0 个位置的整段向量先读到 sumReg
                    MicroAPI::Add(sumReg, sumReg, inputReg, fullMask);  //x_grad = sum(gradTrans)
                }
                MicroAPI::DataCopy(dstOffset, sumReg, fullMask);
            }
        }
    }
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::Compute()
{
    LocalTensor<float> gradTrans = tempBuf0_.Get<float>(); //TransInput() + ScaleInput() 处理后的数据
    LocalTensor<float> wOutLocal = tempBuf1_.Get<float>();
    LocalTensor<float> hOutLocal = tempBuf2_.Get<float>();
    LocalTensor<float> dOutLocal = tempBuf0_.Get<float>();

    //输出buffer清零
    Duplicate<float>(wOutLocal, 0.0f, avgValueBufferSize_ / sizeof(float));

    //对于当前 tile 里每一个 x_grad 的 W 位置，先把所有会贡献到它的 y_grad 的 W 位置先加起来，按覆盖关系求和
    // [dGrad][hGrad][wGradAlignF][VL] -> [wOut][dGrad][hGrad][VL]
    for (uint32_t kernelIdx = 0; kernelIdx < static_cast<uint32_t>(wOutputActual_); kernelIdx++) { //循环x_grad的索引
        //当前的x_grad位置的索引会被哪些y_grad覆盖到
        int64_t kerWStartIdx = GetStartIndex(wOutputStart_ + kernelIdx, wInput_, wOutput_);
        int64_t kerWEndIdx = GetEndIndex(wOutputStart_ + kernelIdx, wInput_, wOutput_);
        //当前这个输出 W 位置，需要累加几个 gradY 的 W 元素
        uint16_t kernelSize = static_cast<uint16_t>(kerWEndIdx - kerWStartIdx);
        //把全局 gradY 的 W 下标换成当前搬进 UB 的局部 W 下标
        int64_t kerWOffset = kerWStartIdx - wGradStart_;
        //由于转置 NC在尾轴，W偏移需要乘vlNum_，标识两个点之间的间隔
        int64_t inputOffset = kerWOffset * vlNum_;
        //每一个 wOut，都对应一整块大小：dGradActual_ * hGradActual_ * vlNum_
        int64_t outOffset = kernelIdx * dGradActual_ * hGradActual_ * vlNum_;

        //对每个 (dIdx, hIdx)，沿 W 连续取 kernelSize 个向量块，加起来，写到输出。
        VfReduceSumOnW(
            gradTrans[inputOffset],
            wOutLocal[outOffset],
            static_cast<uint16_t>(dGradActual_),
            static_cast<uint16_t>(hGradActual_),
            kernelSize,
            static_cast<uint16_t>(wGradAlignF_));
    }

    Duplicate<float>(hOutLocal, 0.0f, avgValueBufferSize_ / sizeof(float));
    /*
        wOut：当前 tile 里第几个输出 W 位置
        dGrad：还没 reduce 掉的 D 方向 grad 下标
        hGrad：还没 reduce 掉的 H 方向 grad 下标
        VL：向量 lane
    */
    // [wOut][dGrad][hGrad][VL] -> [hOut][wOutAlign][dGrad][VL]
    uint32_t repeatH = static_cast<uint32_t>(wOutputAlignF_ * dGradActual_);
    for (uint32_t kernelIdx = 0; kernelIdx < static_cast<uint32_t>(hOutputActual_); kernelIdx++) {
        int64_t kerHStartIdx = GetStartIndex(hOutputStart_ + kernelIdx, hInput_, hOutput_);
        int64_t kerHEndIdx = GetEndIndex(hOutputStart_ + kernelIdx, hInput_, hOutput_);
        uint16_t kernelSize = static_cast<uint16_t>(kerHEndIdx - kerHStartIdx);

        int64_t kerHOffset = kerHStartIdx - hGradStart_;
        int64_t inputOffset = kerHOffset * vlNum_;
        int64_t outOffset = kernelIdx * wOutputAlignF_ * dGradActual_ * vlNum_;

        VfReduceSum(
            wOutLocal[inputOffset],
            hOutLocal[outOffset],
            static_cast<uint16_t>(repeatH),
            kernelSize,
            static_cast<uint16_t>(hGradActual_));
    }

    Duplicate<float>(dOutLocal, 0.0f, avgValueBufferSize_ / sizeof(float));

    // [hOut][wOutAlign][dGrad][VL] -> [dOut][hOut][wOutAlign][VL]
    uint32_t repeatD = static_cast<uint32_t>(hOutputActual_ * wOutputAlignF_);
    for (uint32_t kernelIdx = 0; kernelIdx < static_cast<uint32_t>(dOutputActual_); kernelIdx++) {
        int64_t kerDStartIdx = GetStartIndex(dOutputStart_ + kernelIdx, dInput_, dOutput_);
        int64_t kerDEndIdx = GetEndIndex(dOutputStart_ + kernelIdx, dInput_, dOutput_);
        uint16_t kernelSize = static_cast<uint16_t>(kerDEndIdx - kerDStartIdx);

        int64_t kerDOffset = kerDStartIdx - dGradStart_;
        int64_t inputOffset = kerDOffset * vlNum_;
        int64_t outOffset = kernelIdx * repeatD * vlNum_;

        VfReduceSum(
            hOutLocal[inputOffset],
            dOutLocal[outOffset],
            static_cast<uint16_t>(repeatD),
            kernelSize,
            static_cast<uint16_t>(dGradActual_));
    }
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::TransOut(
    int64_t dOutputNum,
    int64_t hOutputNum,
    int64_t wOutputNum)
{
    LocalTensor<float> dOutLocal = tempBuf0_.Get<float>();
    LocalTensor<float> transTmp = tempBuf1_.Get<float>();
    LocalTensor<T> outLocal = outputQue_.AllocTensor<T>();

    uint32_t wOutputAlignF = ops::CeilAlign(static_cast<uint64_t>(wOutputNum), static_cast<uint64_t>(ubAlignNumF_));
    int64_t rowNum = dOutputNum * hOutputNum * wOutputAlignF;
    int64_t rowNumAlign = ops::CeilAlign(static_cast<uint64_t>(rowNum), static_cast<uint64_t>(TRANS_ADDR_LEN));

    Duplicate<float>(transTmp, 0.0f, avgValueBufferSize_ / sizeof(float));
    Duplicate<T>(outLocal, static_cast<T>(0), outputBufferSize_ / sizeof(T));

    // [DHW][NC] -> [NC][DHW]
    TransposeB32<float>(transTmp, dOutLocal, static_cast<uint32_t>(rowNumAlign), vlNum_);
    PipeBarrier<PIPE_V>();

    if constexpr (std::is_same<T, float>::value) {
        Adds(outLocal.template ReinterpretCast<float>(), transTmp, 0.0f, static_cast<int32_t>(vlNum_ * rowNumAlign));
    } else {
        Cast(outLocal, transTmp, RoundMode::CAST_ROUND, static_cast<int32_t>(vlNum_ * rowNumAlign));
    }
    PipeBarrier<PIPE_V>();

    outputQue_.EnQue(outLocal);
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::CopyOut()
{
    LocalTensor<T> outLocal = outputQue_.DeQue<T>();

    int64_t dhwInStride =
        ops::CeilAlign(static_cast<uint64_t>(dOutputActual_ * hOutputActual_ * wOutputAlignF_),
                       static_cast<uint64_t>(TRANS_ADDR_LEN));

    DataCopyExtParams valueParams;
    valueParams.blockCount = hOutputActual_;
    valueParams.blockLen = wOutputActual_ * sizeof(T);
    valueParams.srcStride = 0;
    valueParams.dstStride = (wOutput_ - wOutputActual_) * sizeof(T);

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dOutputActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = hOutputActual_ * wOutputAlignF_ * sizeof(T);
    loopModeParams.loop2SrcStride = dhwInStride * sizeof(T);
    loopModeParams.loop1DstStride = outHW_ * sizeof(T);
    loopModeParams.loop2DstStride = outPlaneSize_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(gradXGm_[outOffset_], outLocal, valueParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    outputQue_.FreeTensor(outLocal);
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::ProcessPerLoop()
{
    CopyIn();
    TransInput();
    ScaleInput();
    Compute();
    TransOut(dOutputActual_, hOutputActual_, wOutputActual_);
    CopyOut();
}

template <typename T, typename INDEX, int64_t CHANNEL_LAST>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, CHANNEL_LAST>::Process()
{
    if (blockIdx_ >= static_cast<uint32_t>(usedCoreNum_)) {
        return;
    }

    for (int64_t loopIdx = 0; loopIdx < curCoreProcessNum_; loopIdx++) {
        ScalarCompute(loopIdx);
        ProcessPerLoop();
    }
}

} // namespace AdaptiveAvgPool3dGradOp

#endif // ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H_