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
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel.h
 * \brief AdaptiveAvgPool3dGrad NCDHW small-kernel impl
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "adaptive_avg_pool3d_grad_struct.h"

namespace AdaptiveAvgPool3dGradOp
{
using namespace AscendC;

constexpr uint32_t SMALL_BUFFER_NUM = 2;
constexpr uint64_t TRANS_ADDR_LEN = 16;
constexpr uint64_t TRANS_LEN_B32 = 8;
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

constexpr AscendC::MicroAPI::CastTrait kCastTraitI32TF32 = {
    AscendC::MicroAPI::RegLayout::UNKNOWN,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

constexpr AscendC::MicroAPI::CastTrait kCastTraitTF32 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::UNKNOWN,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::MicroAPI::CastTrait kCastTraitU32U16 = {
    AscendC::MicroAPI::RegLayout::ZERO,
    AscendC::MicroAPI::SatMode::NO_SAT,
    AscendC::MicroAPI::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

template <typename T, typename INDEX>
class AdaptiveAvgPool3dGradNCDHWSmallKernel
{
public:
    __aicore__ inline AdaptiveAvgPool3dGradNCDHWSmallKernel() {}

    __aicore__ inline void Init(
        GM_ADDR gradInput,
        GM_ADDR y,
        TPipe& pipeIn,
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void ParseTilingData(
        const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData);

    __aicore__ inline void Process();
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();

private:
    template <typename I>
    __aicore__ inline void TransposeB32(
        LocalTensor<I> xLocalTrans, LocalTensor<I> xLocal, uint32_t rowNum, uint32_t colNum);

    __aicore__ inline void TransposeB16(
        LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum);

    __aicore__ inline void TransInput();
    __aicore__ inline void TransOut();

    __aicore__ inline void BuildKernelInfo(
        INDEX od,
        INDEX oh,
        INDEX ow,
        INDEX& stD,
        INDEX& edD,
        INDEX& stH,
        INDEX& edH,
        INDEX& stW,
        INDEX& edW,
        SMALL_COMPUTE_TYPE& invKernel);

    __aicore__ inline void BuildContinuousNcIndex(
        AscendC::MicroAPI::RegTensor<int32_t>& regIdx,
        int32_t baseOffset);

    __aicore__ inline void GatherGradNcSegment(
        AscendC::MicroAPI::RegTensor<int32_t>& gradNcIdx,
        AscendC::MicroAPI::RegTensor<SMALL_COMPUTE_TYPE>& gradValue,
        __local_mem__ T* gradTransAddr,
        uint32_t maskCount);

    __aicore__ inline void GatherOutNcSegment(
        AscendC::MicroAPI::RegTensor<int32_t>& outNcIdx,
        AscendC::MicroAPI::RegTensor<SMALL_COMPUTE_TYPE>& outValue,
        __local_mem__ SMALL_COMPUTE_TYPE* outTransAddr,
        uint32_t maskCount);

    __aicore__ inline void ScatterOutNcSegment(
        AscendC::MicroAPI::RegTensor<int32_t>& outNcIdx,
        AscendC::MicroAPI::RegTensor<SMALL_COMPUTE_TYPE>& outValue,
        __local_mem__ SMALL_COMPUTE_TYPE* outTransAddr,
        uint32_t maskCount);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, SMALL_BUFFER_NUM> gradInputQue_;
    TQue<QuePosition::VECOUT, SMALL_BUFFER_NUM> outputQue_;

    TBuf<QuePosition::VECCALC> gradInputTransBuf_;
    TBuf<QuePosition::VECCALC> outputTransBuf_;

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
    int64_t wGradInputAlignedT_ = 0;

    int64_t gradInputPlaneSize_ = 0;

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

    int64_t gradSpatialNum_ = 0;
    int64_t gradSpatialNumAlign16_ = 0;
    int64_t outSpatialNum_ = 0;
    int64_t outSpatialNumAlign16_ = 0;

    int64_t highAxisAlignT_ = 0;
    int64_t highAxisAlignF_ = 0;

    uint32_t vlNumT_ = 0;
    uint32_t vlNumF_ = 0;
    uint32_t ubBlockSize_ = 0;
    uint32_t ubAlignNumT_ = 0;
    uint32_t ubAlignNumF_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
};

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::ParseTilingData(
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
    gradInputBufferSize_ = tilingData.gradBufferSize;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::Init(
    GM_ADDR gradInput,
    GM_ADDR y,
    TPipe& pipeIn,
    const AdaptiveAvgPool3dGradNCDHWSmallKernelTilingDataV35& tilingData)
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

    vlNumT_ = platform::GetVRegSize() / sizeof(T);
    vlNumF_ = platform::GetVRegSize() / sizeof(SMALL_COMPUTE_TYPE);
    ubBlockSize_ = platform::GetUbBlockSize();
    ubAlignNumT_ = ubBlockSize_ / sizeof(T);
    ubAlignNumF_ = ubBlockSize_ / sizeof(SMALL_COMPUTE_TYPE);

    pipe_ = pipeIn;
    pipe_.InitBuffer(gradInputQue_, SMALL_BUFFER_NUM, gradInputBufferSize_);
    pipe_.InitBuffer(outputQue_, SMALL_BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(gradInputTransBuf_, gradInputBufferSize_);
    pipe_.InitBuffer(outputTransBuf_, outputBufferSize_ * sizeof(SMALL_COMPUTE_TYPE) / sizeof(T));
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::ScalarCompute(int64_t loopNum)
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

    dStLeftCornerIdx_ = SmallGetStartFromOutputInputSize(dAxisIndex_ * dOutputInner_, dGradInput_, dOutput_);
    hStLeftCornerIdx_ = SmallGetStartFromOutputInputSize(hAxisIndex_ * hOutputInner_, hGradInput_, hOutput_);
    wStLeftCornerIdx_ = SmallGetStartFromOutputInputSize(wAxisIndex_ * wOutputInner_, wGradInput_, wOutput_);

    dEndRightCornerIdx_ =
        SmallGetEndFromOutputInputSize(dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    hEndRightCornerIdx_ =
        SmallGetEndFromOutputInputSize(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    wEndRightCornerIdx_ =
        SmallGetEndFromOutputInputSize(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    wOutputAligned_ = (wOutputActual_ + ubAlignNumT_ - 1) / ubAlignNumT_ * ubAlignNumT_;

    wGradInputActual_ = wEndRightCornerIdx_ - wStLeftCornerIdx_;
    hGradInputActual_ = hEndRightCornerIdx_ - hStLeftCornerIdx_;
    dGradInputActual_ = dEndRightCornerIdx_ - dStLeftCornerIdx_;
    wGradInputAlignedT_ = (wGradInputActual_ + ubAlignNumT_ - 1) / ubAlignNumT_ * ubAlignNumT_;

    highAxisGradInputOffset_ = highAxisIndex_ * highAxisInner_ * gradInputPlaneSize_;
    dAxisGradInputOffset_ = dStLeftCornerIdx_ * hGradInput_ * wGradInput_;
    hAxisGradInputOffset_ = hStLeftCornerIdx_ * wGradInput_;
    wAxisGradInputOffset_ = wStLeftCornerIdx_;

    gradSpatialNum_ = dGradInputActual_ * hGradInputActual_ * wGradInputAlignedT_;
    gradSpatialNumAlign16_ = ((gradSpatialNum_ + TRANS_ADDR_LEN - 1) / TRANS_ADDR_LEN) * TRANS_ADDR_LEN;

    outSpatialNum_ = dOutputActual_ * hOutputActual_ * wOutputAligned_;
    outSpatialNumAlign16_ = ((outSpatialNum_ + TRANS_ADDR_LEN - 1) / TRANS_ADDR_LEN) * TRANS_ADDR_LEN;

    highAxisAlignT_ = ((highAxisActual_ + ubAlignNumT_ - 1) / ubAlignNumT_) * ubAlignNumT_;
    highAxisAlignF_ = ((highAxisActual_ + ubAlignNumF_ - 1) / ubAlignNumF_) * ubAlignNumF_;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::CopyIn()
{
    LocalTensor<T> gradInputLocal = gradInputQue_.AllocTensor<T>();
    Duplicate(gradInputLocal, T(0), gradInputBufferSize_ / sizeof(T));

    int64_t gradInputGmOffset =
        highAxisGradInputOffset_ + dAxisGradInputOffset_ + hAxisGradInputOffset_ + wAxisGradInputOffset_;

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
    loopInfo.loopDstStride[1] = wGradInputAlignedT_;
    loopInfo.loopDstStride[2] = hGradInputActual_ * wGradInputAlignedT_;
    loopInfo.loopDstStride[3] = dGradInputActual_ * hGradInputActual_ * wGradInputAlignedT_;

    static constexpr MultiCopyConfig config = {false};
    MultiCopyParams<T, 4> paramsMain = {loopInfo};
    DataCopy<T, 4, config>(gradInputLocal, gradInputGm_[gradInputGmOffset], paramsMain);

    gradInputQue_.EnQue(gradInputLocal);
}

template <typename T, typename INDEX>
template <typename I>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::TransposeB32(
    LocalTensor<I> xLocalTrans, LocalTensor<I> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = ubBlockSize_ / sizeof(I);
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(I) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(xLocalTrans[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(xLocalTrans[i * rowNum + transPoseAlign].GetPhyAddr());
        }

        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<I>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;

        for (int32_t rowLoopIdx = 0; rowLoopIdx < static_cast<int32_t>(rowNum / TRANS_ADDR_LEN); rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
                dstList[i * 2] =
                    static_cast<uint64_t>(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<I>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::TransposeB16(
    LocalTensor<T> xLocalTrans, LocalTensor<T> xLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = ubAlignNumT_;
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / ubBlockSize_;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(xLocal[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(xLocalTrans[i * rowNum].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
        transDataParams.repeatTimes = colNum / transPoseAlign;
        transDataParams.dstRepStride = rowNum;
        transDataParams.srcRepStride = 1;

        for (int32_t rowLoopIdx = 0; rowLoopIdx < static_cast<int32_t>(rowNum / TRANS_ADDR_LEN); rowLoopIdx++) {
            for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
                srcList[i] =
                    static_cast<uint64_t>(xLocal[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(xLocalTrans[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::TransInput()
{
    LocalTensor<T> gradInputLocal = gradInputQue_.DeQue<T>();
    LocalTensor<T> gradInputTransLocal = gradInputTransBuf_.Get<T>();

    Duplicate(gradInputTransLocal, T(0), gradInputBufferSize_ / sizeof(T));

    uint32_t rowNum = static_cast<uint32_t>(((highAxisAlignT_ + TRANS_ADDR_LEN - 1) / TRANS_ADDR_LEN) * TRANS_ADDR_LEN);
    uint32_t colNum = static_cast<uint32_t>(gradSpatialNum_);

    if constexpr (sizeof(T) == 4) {
        TransposeB32<T>(gradInputTransLocal, gradInputLocal, rowNum, colNum);
    } else {
        TransposeB16(gradInputTransLocal, gradInputLocal, rowNum, colNum);
    }

    gradInputQue_.FreeTensor(gradInputLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::TransOut()
{
    LocalTensor<SMALL_COMPUTE_TYPE> outTransLocal = outputTransBuf_.Get<SMALL_COMPUTE_TYPE>();
    LocalTensor<SMALL_COMPUTE_TYPE> yLocal = outputQue_.AllocTensor<SMALL_COMPUTE_TYPE>();

    Duplicate(yLocal, SMALL_COMPUTE_TYPE(0), outputBufferSize_ / sizeof(SMALL_COMPUTE_TYPE));

    uint32_t rowNum = static_cast<uint32_t>(outSpatialNumAlign16_);
    uint32_t colNum = static_cast<uint32_t>(highAxisAlignF_);
    TransposeB32<SMALL_COMPUTE_TYPE>(yLocal, outTransLocal, rowNum, colNum);

    outputQue_.EnQue(yLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::BuildKernelInfo(
    INDEX od,
    INDEX oh,
    INDEX ow,
    INDEX& stD,
    INDEX& edD,
    INDEX& stH,
    INDEX& edH,
    INDEX& stW,
    INDEX& edW,
    SMALL_COMPUTE_TYPE& invKernel)
{
    INDEX globalOd = static_cast<INDEX>(dAxisIndex_ * dOutputInner_ + od);
    INDEX globalOh = static_cast<INDEX>(hAxisIndex_ * hOutputInner_ + oh);
    INDEX globalOw = static_cast<INDEX>(wAxisIndex_ * wOutputInner_ + ow);

    stD = SmallGetStartFromOutputInputSize(globalOd, static_cast<INDEX>(dGradInput_), static_cast<INDEX>(dOutput_));
    edD = SmallGetEndFromOutputInputSize(globalOd, static_cast<INDEX>(dGradInput_), static_cast<INDEX>(dOutput_));

    stH = SmallGetStartFromOutputInputSize(globalOh, static_cast<INDEX>(hGradInput_), static_cast<INDEX>(hOutput_));
    edH = SmallGetEndFromOutputInputSize(globalOh, static_cast<INDEX>(hGradInput_), static_cast<INDEX>(hOutput_));

    stW = SmallGetStartFromOutputInputSize(globalOw, static_cast<INDEX>(wGradInput_), static_cast<INDEX>(wOutput_));
    edW = SmallGetEndFromOutputInputSize(globalOw, static_cast<INDEX>(wGradInput_), static_cast<INDEX>(wOutput_));

    INDEX kernelSize = (edD - stD) * (edH - stH) * (edW - stW);
    invKernel = SMALL_COMPUTE_TYPE(1.0f) / static_cast<SMALL_COMPUTE_TYPE>(kernelSize);

    stD = stD - static_cast<INDEX>(dStLeftCornerIdx_);
    edD = edD - static_cast<INDEX>(dStLeftCornerIdx_);
    stH = stH - static_cast<INDEX>(hStLeftCornerIdx_);
    edH = edH - static_cast<INDEX>(hStLeftCornerIdx_);
    stW = stW - static_cast<INDEX>(wStLeftCornerIdx_);
    edW = edW - static_cast<INDEX>(wStLeftCornerIdx_);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::BuildContinuousNcIndex(
    AscendC::MicroAPI::RegTensor<int32_t>& regIdx,
    int32_t baseOffset)
{
    AscendC::MicroAPI::MaskReg allMaskU32 =
        AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
    AscendC::MicroAPI::Arange(regIdx, int32_t(0));
    AscendC::MicroAPI::Adds(regIdx, regIdx, baseOffset, allMaskU32);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::GatherGradNcSegment(
    AscendC::MicroAPI::RegTensor<int32_t>& gradNcIdx,
    AscendC::MicroAPI::RegTensor<SMALL_COMPUTE_TYPE>& gradValue,
    __local_mem__ T* gradTransAddr,
    uint32_t maskCount)
{
    if constexpr (std::is_same<T, SMALL_COMPUTE_TYPE>::value) {
        AscendC::MicroAPI::MaskReg pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
        AscendC::MicroAPI::DataCopyGather(
            gradValue,
            (__local_mem__ SMALL_COMPUTE_TYPE*)gradTransAddr,
            (AscendC::MicroAPI::RegTensor<uint32_t>&)gradNcIdx,
            pregU32);
    } else {
        __VEC_SCOPE__
        {
            AscendC::MicroAPI::RegTensor<T> gradValueT;
            AscendC::MicroAPI::RegTensor<uint16_t> idxU16;
            AscendC::MicroAPI::MaskReg allMaskU32 =
                AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();
            AscendC::MicroAPI::MaskReg allMaskT =
                AscendC::MicroAPI::CreateMask<T, AscendC::MicroAPI::MaskPattern::ALL>();

            AscendC::MicroAPI::Cast<uint16_t, uint32_t, kCastTraitU32U16>(
                idxU16, (AscendC::MicroAPI::RegTensor<uint32_t>&)gradNcIdx, allMaskU32);
            AscendC::MicroAPI::Pack(idxU16, (AscendC::MicroAPI::RegTensor<int32_t>&)idxU16);
            AscendC::MicroAPI::DataCopyGather(gradValueT, gradTransAddr, idxU16, allMaskT);

            AscendC::MicroAPI::UnPack(
                (AscendC::MicroAPI::RegTensor<uint32_t>&)gradValueT,
                (AscendC::MicroAPI::RegTensor<uint16_t>&)gradValueT);
            AscendC::MicroAPI::Cast<SMALL_COMPUTE_TYPE, T, kCastTraitTF32>(gradValue, gradValueT, allMaskU32);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::GatherOutNcSegment(
    AscendC::MicroAPI::RegTensor<int32_t>& outNcIdx,
    AscendC::MicroAPI::RegTensor<SMALL_COMPUTE_TYPE>& outValue,
    __local_mem__ SMALL_COMPUTE_TYPE* outTransAddr,
    uint32_t maskCount)
{
    AscendC::MicroAPI::MaskReg pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
    AscendC::MicroAPI::DataCopyGather(
        outValue, outTransAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)outNcIdx, pregU32);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::ScatterOutNcSegment(
    AscendC::MicroAPI::RegTensor<int32_t>& outNcIdx,
    AscendC::MicroAPI::RegTensor<SMALL_COMPUTE_TYPE>& outValue,
    __local_mem__ SMALL_COMPUTE_TYPE* outTransAddr,
    uint32_t maskCount)
{
    AscendC::MicroAPI::MaskReg pregU32 = AscendC::MicroAPI::UpdateMask<uint32_t>(maskCount);
    AscendC::MicroAPI::DataCopyScatter(
        outTransAddr, outValue, (AscendC::MicroAPI::RegTensor<uint32_t>&)outNcIdx, pregU32);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::Compute()
{
    TransInput();

    LocalTensor<T> gradInputTransLocal = gradInputTransBuf_.Get<T>();
    LocalTensor<SMALL_COMPUTE_TYPE> outTransLocal = outputTransBuf_.Get<SMALL_COMPUTE_TYPE>();

    __local_mem__ T* gradTransAddr = (__local_mem__ T*)gradInputTransLocal.GetPhyAddr();
    __local_mem__ SMALL_COMPUTE_TYPE* outTransAddr = (__local_mem__ SMALL_COMPUTE_TYPE*)outTransLocal.GetPhyAddr();

    Duplicate(outTransLocal, SMALL_COMPUTE_TYPE(0), outputBufferSize_ / sizeof(SMALL_COMPUTE_TYPE));

    for (uint16_t od = 0; od < static_cast<uint16_t>(dOutputActual_); ++od) {
        for (uint16_t oh = 0; oh < static_cast<uint16_t>(hOutputActual_); ++oh) {
            for (uint16_t ow = 0; ow < static_cast<uint16_t>(wOutputActual_); ++ow) {
                INDEX stD, edD, stH, edH, stW, edW;
                SMALL_COMPUTE_TYPE invKernel;
                BuildKernelInfo(
                    static_cast<INDEX>(od),
                    static_cast<INDEX>(oh),
                    static_cast<INDEX>(ow),
                    stD, edD, stH, edH, stW, edW, invKernel);

                uint16_t kernelD = static_cast<uint16_t>(edD - stD);
                uint16_t kernelH = static_cast<uint16_t>(edH - stH);
                uint16_t kernelW = static_cast<uint16_t>(edW - stW);

                int32_t outBase =
                    static_cast<int32_t>(
                        (static_cast<int64_t>(od) * hOutputActual_ * wOutputAligned_ +
                         static_cast<int64_t>(oh) * wOutputAligned_ +
                         static_cast<int64_t>(ow)) * highAxisAlignF_);

                uint32_t ncRemain = static_cast<uint32_t>(highAxisActual_);
                uint32_t ncProcessed = 0;

                while (ncRemain > 0) {
                    uint32_t maskCount = ncRemain > vlNumF_ ? vlNumF_ : ncRemain;

                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::MaskReg allMaskU32 =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

                        AscendC::MicroAPI::RegTensor<int32_t> outNcIdx;
                        AscendC::MicroAPI::RegTensor<SMALL_COMPUTE_TYPE> outValue;

                        BuildContinuousNcIndex(outNcIdx, outBase + static_cast<int32_t>(ncProcessed));
                        GatherOutNcSegment(outNcIdx, outValue, outTransAddr, maskCount);

                        for (uint16_t kd = 0; kd < kernelD; ++kd) {
                            for (uint16_t kh = 0; kh < kernelH; ++kh) {
                                for (uint16_t kw = 0; kw < kernelW; ++kw) {
                                    INDEX kdIdx = stD + static_cast<INDEX>(kd);
                                    INDEX khIdx = stH + static_cast<INDEX>(kh);
                                    INDEX kwIdx = stW + static_cast<INDEX>(kw);

                                    int32_t gradBase =
                                        static_cast<int32_t>(
                                            (static_cast<int64_t>(kdIdx) * hGradInputActual_ * wGradInputAlignedT_ +
                                             static_cast<int64_t>(khIdx) * wGradInputAlignedT_ +
                                             static_cast<int64_t>(kwIdx)) * highAxisAlignT_) +
                                        static_cast<int32_t>(ncProcessed);

                                    AscendC::MicroAPI::RegTensor<int32_t> gradNcIdx;
                                    AscendC::MicroAPI::RegTensor<SMALL_COMPUTE_TYPE> gradValue;

                                    BuildContinuousNcIndex(gradNcIdx, gradBase);
                                    GatherGradNcSegment(gradNcIdx, gradValue, gradTransAddr, maskCount);

                                    AscendC::MicroAPI::Muls(gradValue, gradValue, invKernel, allMaskU32);
                                    AscendC::MicroAPI::Add(outValue, outValue, gradValue, allMaskU32);
                                }
                            }
                        }

                        ScatterOutNcSegment(outNcIdx, outValue, outTransAddr, maskCount);
                    }

                    ncRemain -= maskCount;
                    ncProcessed += maskCount;
                }
            }
        }
    }

    for (int64_t d = 0; d < dOutputActual_; ++d) {
        for (int64_t h = 0; h < hOutputActual_; ++h) {
            for (int64_t w = wOutputActual_; w < wOutputAligned_; ++w) {
                int64_t base = (d * hOutputActual_ * wOutputAligned_ + h * wOutputAligned_ + w) * highAxisAlignF_;
                for (int64_t n = 0; n < highAxisAlignF_; ++n) {
                    outTransAddr[base + n] = SMALL_COMPUTE_TYPE(0);
                }
            }
        }
    }

    TransOut();
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::CopyOut()
{
    LocalTensor<SMALL_COMPUTE_TYPE> yLocalF = outputQue_.DeQue<SMALL_COMPUTE_TYPE>();

    int64_t outputPlaneSize = hOutput_ * wOutput_;
    int64_t outputPlaneDHW = dOutput_ * outputPlaneSize;
    int64_t ncBase = highAxisIndex_ * highAxisInner_ * outputPlaneDHW;
    int64_t dBase = dAxisIndex_ * dOutputInner_ * outputPlaneSize;
    int64_t hBase = hAxisIndex_ * hOutputInner_ * wOutput_;
    int64_t wBase = wAxisIndex_ * wOutputInner_;
    int64_t outputGmOffset = ncBase + dBase + hBase + wBase;

    if constexpr (!std::is_same<T, SMALL_COMPUTE_TYPE>::value) {
        LocalTensor<T> yLocal = gradInputQue_.AllocTensor<T>();
        Duplicate(yLocal, T(0), outputBufferSize_ / sizeof(T));
        Cast(yLocal, yLocalF, RoundMode::CAST_RINT, outputBufferSize_ / sizeof(SMALL_COMPUTE_TYPE));

        LoopModeParams loopModeParamsT;
        loopModeParamsT.loop1Size = dOutputActual_;
        loopModeParamsT.loop2Size = highAxisActual_;
        loopModeParamsT.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
        loopModeParamsT.loop2SrcStride = outSpatialNumAlign16_ * sizeof(T);
        loopModeParamsT.loop1DstStride = outputPlaneSize * sizeof(T);
        loopModeParamsT.loop2DstStride = outputPlaneDHW * sizeof(T);

        SetLoopModePara(loopModeParamsT, DataCopyMVType::UB_TO_OUT);
        DataCopyExtParams copyOutParamT = {
            static_cast<uint16_t>(hOutputActual_),
            static_cast<uint32_t>(wOutputActual_ * sizeof(T)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T)),
            static_cast<uint32_t>(0)
        };
        DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

        gradInputQue_.FreeTensor(yLocal);
    } else {
        LocalTensor<T> yLocal = yLocalF.template ReinterpretCast<T>();

        LoopModeParams loopModeParamsT;
        loopModeParamsT.loop1Size = dOutputActual_;
        loopModeParamsT.loop2Size = highAxisActual_;
        loopModeParamsT.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
        loopModeParamsT.loop2SrcStride = outSpatialNumAlign16_ * sizeof(T);
        loopModeParamsT.loop1DstStride = outputPlaneSize * sizeof(T);
        loopModeParamsT.loop2DstStride = outputPlaneDHW * sizeof(T);

        SetLoopModePara(loopModeParamsT, DataCopyMVType::UB_TO_OUT);
        DataCopyExtParams copyOutParamT = {
            static_cast<uint16_t>(hOutputActual_),
            static_cast<uint32_t>(wOutputActual_ * sizeof(T)),
            static_cast<uint32_t>(0),
            static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T)),
            static_cast<uint32_t>(0)
        };
        DataCopyPad(yGm_[outputGmOffset], yLocal, copyOutParamT);
        ResetLoopModePara(DataCopyMVType::UB_TO_OUT);
    }

    outputQue_.FreeTensor(yLocalF);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::ProcessPerLoop()
{
    CopyIn();
    Compute();
    CopyOut();
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX, IS_SPLIT_INDEX>::Process()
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

#endif