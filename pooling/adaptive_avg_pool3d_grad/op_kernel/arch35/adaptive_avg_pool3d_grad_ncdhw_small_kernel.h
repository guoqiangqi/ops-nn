/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel_impl.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_

#include "kernel_operator.h"
#include "../inc/kernel_utils.h"
#include "../inc/platform.h"
#include "kernel_tiling/kernel_tiling.h"
#include "adaptive_avg_pool3d_grad_struct.h"

namespace AdaptiveAvgPool3dGradOp
{
using namespace AscendC;
using namespace ops;

constexpr uint32_t BUFFER_NUM = 2;
constexpr uint64_t TRANS_ADDR_LEN = 16;
constexpr uint64_t TRANS_LEN_B32 = 8;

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

__aicore__ inline void PIPE_S_V()
{
    event_t eventIDSToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
    SetFlag<HardEvent::S_V>(eventIDSToV);
    WaitFlag<HardEvent::S_V>(eventIDSToV);
}

__aicore__ inline void PIPE_V_S()
{
    event_t eventIDVToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventIDVToS);
    WaitFlag<HardEvent::V_S>(eventIDVToS);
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
    __aicore__ inline void TransInput(uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void Compute();
    __aicore__ inline void TransOut();
    __aicore__ inline void CopyOut();

    __aicore__ inline void TransposeB16(LocalTensor<T> dst, LocalTensor<T> src, uint32_t rowNum, uint32_t colNum);

    template <typename I>
    __aicore__ inline void TransposeB32(LocalTensor<I> dst, LocalTensor<I> src, uint32_t rowNum, uint32_t colNum);

private:
    __aicore__ inline void VecAccumulate(
        LocalTensor<T> srcLocal, LocalTensor<T> dstLocal,
        int64_t srcOffset, int64_t dstOffset, T scale);

private:
    TPipe pipe_;

    TQue<QuePosition::VECIN, BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> maxQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> maxTransQue_;

    GlobalTensor<T> gradInputGm_;
    GlobalTensor<T> yGm_;

    uint32_t blockIdx_ = 0;
    int64_t curLoopNum_ = 0;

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

    int64_t gradInputPlaneSize_ = 0;
    int64_t outputPlaneSize_ = 0;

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

    int64_t highAxisAligned_ = 1;
    int64_t wGradInputAligned_ = 1;
    int64_t inputColNum_ = 1;

    int64_t wOutputAligned_ = 1;
    int64_t outputRowNum_ = 1;
    int64_t outputRowNumAligned_ = 1;

    uint32_t vfLen_ = 1;
    uint32_t ubBlockSize_ = 1;
    uint32_t ubAlignNum_ = 1;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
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
    outputPlaneSize_ = dOutput_ * hOutput_ * wOutput_;
    vfLen_ = platform::GetVRegSize() / sizeof(T);
    ubBlockSize_ = platform::GetUbBlockSize();
    ubAlignNum_ = ubBlockSize_ / sizeof(T);

    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradInputGm_.SetGlobalBuffer((__gm__ T*)gradInput);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    pipe_ = pipeIn;
    pipe_.InitBuffer(inputQue_, BUFFER_NUM, gradInputBufferSize_);
    pipe_.InitBuffer(maxQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(maxTransQue_, BUFFER_NUM, outputBufferSize_);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScalarCompute(int64_t loopNum)
{
    curLoopNum_ = loopNum;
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

    dEndRightCornerIdx_ =
        GetEndFromOutputInputSize(dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    hEndRightCornerIdx_ =
        GetEndFromOutputInputSize(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    wEndRightCornerIdx_ =
        GetEndFromOutputInputSize(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    dGradInputActual_ = dEndRightCornerIdx_ - dStLeftCornerIdx_;
    hGradInputActual_ = hEndRightCornerIdx_ - hStLeftCornerIdx_;
    wGradInputActual_ = wEndRightCornerIdx_ - wStLeftCornerIdx_;

    // 和 adaptive_max_pool3d 一样：固定 full-lane 行数
    highAxisAligned_ = highAxisInner_;
    wGradInputAligned_ = CeilAlign(wGradInputActual_, static_cast<int64_t>(MAX_DATA_NUM_IN_ONE_BLOCK));

    inputColNum_ = dGradInputActual_ * hGradInputActual_ * wGradInputAligned_;

    wOutputAligned_ = CeilAlign(wOutputActual_, static_cast<int64_t>(MAX_DATA_NUM_IN_ONE_BLOCK));
    outputRowNum_ = dOutputActual_ * hOutputActual_ * wOutputAligned_;
    outputRowNumAligned_ = CeilAlign(outputRowNum_, static_cast<int64_t>(TRANS_ADDR_LEN));

    highAxisGradInputOffset_ = highAxisIndex_ * highAxisInner_ * gradInputPlaneSize_;
    dAxisGradInputOffset_ = dStLeftCornerIdx_ * hGradInput_ * wGradInput_;
    hAxisGradInputOffset_ = hStLeftCornerIdx_ * wGradInput_;
    wAxisGradInputOffset_ = wStLeftCornerIdx_;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyIn()
{
    LocalTensor<T> gradInputLocal = inputQue_.AllocTensor<T>();
    Duplicate(gradInputLocal, (T)0, gradInputBufferSize_ / sizeof(T));

    const int64_t gradInputGmOffset =
        highAxisGradInputOffset_ + dAxisGradInputOffset_ + hAxisGradInputOffset_ + wAxisGradInputOffset_;

    DataCopyExtParams paramsIn = {
        static_cast<uint16_t>(hGradInputActual_),
        static_cast<uint32_t>(wGradInputActual_ * sizeof(T)),
        static_cast<uint32_t>((wGradInput_ - wGradInputActual_) * sizeof(T)),
        static_cast<uint32_t>(0),
        static_cast<uint32_t>(0)
    };
    DataCopyPadExtParams<T> padParams = {false, 0, 0, 0};

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = dGradInputActual_;
    // 只搬有效 highAxisActual_，tail 剩余部分靠 Duplicate(0) 保持为 0
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = hGradInput_ * wGradInput_ * sizeof(T);
    loopModeParams.loop2SrcStride = dGradInput_ * hGradInput_ * wGradInput_ * sizeof(T);
    loopModeParams.loop1DstStride = hGradInputActual_ * wGradInputAligned_ * sizeof(T);
    loopModeParams.loop2DstStride = dGradInputActual_ * hGradInputActual_ * wGradInputAligned_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPad(gradInputLocal, gradInputGm_[gradInputGmOffset], paramsIn, padParams);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);

    inputQue_.EnQue(gradInputLocal);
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

    const uint32_t transPoseAlign = BLOCK_SIZE / sizeof(T);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / BLOCK_SIZE;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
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
                    static_cast<uint64_t>(src[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
                dstList[i] =
                    static_cast<uint64_t>(dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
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

    const uint32_t transPoseAlign = BLOCK_SIZE / sizeof(I);

    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(I) / BLOCK_SIZE;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dst[i * rowNum + transPoseAlign].GetPhyAddr());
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
                    static_cast<uint64_t>(src[rowLoopIdx * TRANS_ADDR_LEN * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
                dstList[i * 2] =
                    static_cast<uint64_t>(dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] =
                    static_cast<uint64_t>(dst[rowLoopIdx * TRANS_ADDR_LEN + i * rowNum + transPoseAlign].GetPhyAddr());
            }
            TransDataTo5HD<I>(dstList, srcList, transDataParams);
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransInput(uint32_t rowNum, uint32_t colNum)
{
    LocalTensor<T> srcLocal = inputQue_.DeQue<T>();
    LocalTensor<T> dstLocal = maxQue_.AllocTensor<T>();

    // 为了和 maxpool 语义一致，目标缓冲区先清零，tail 行保持 0
    Duplicate(dstLocal, (T)0, outputBufferSize_ / sizeof(T));

    // 标量阶段进入向量转置阶段前做一次 S->V 同步
    PIPE_S_V();

    if constexpr (IsSameType<T, float>::value) {
        this->template TransposeB32<T>(dstLocal, srcLocal, rowNum, colNum);
    } else {
        this->TransposeB16(dstLocal, srcLocal, rowNum, colNum);
    }

    // 转置结果后面马上会被 DeQue 并参与后续读，先保证 V 写对后续阶段可见
    PIPE_V_S();

    inputQue_.FreeTensor(srcLocal);
    maxQue_.EnQue(dstLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::VecAccumulate(
    LocalTensor<T> srcLocal, LocalTensor<T> dstLocal,
    int64_t srcOffset, int64_t dstOffset, T scale)
{
    uint32_t processed = 0;
    while (processed < static_cast<uint32_t>(highAxisActual_)) {
        uint32_t remain = static_cast<uint32_t>(highAxisActual_) - processed;
        uint32_t curCount = remain > vfLen_ ? vfLen_ : remain;

        __local_mem__ T* srcAddr =
            (__local_mem__ T*)srcLocal[srcOffset + processed].GetPhyAddr();
        __local_mem__ T* dstAddr =
            (__local_mem__ T*)dstLocal[dstOffset + processed].GetPhyAddr();

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<T> srcReg;
            MicroAPI::RegTensor<T> dstReg;
            MicroAPI::RegTensor<T> tmpReg;
            MicroAPI::MaskReg computeMask = MicroAPI::UpdateMask<T>(curCount);

            MicroAPI::DataCopy(dstReg, dstAddr);
            MicroAPI::DataCopy(srcReg, srcAddr);
            MicroAPI::Muls(tmpReg, srcReg, scale, computeMask);
            MicroAPI::Add(dstReg, dstReg, tmpReg, computeMask);
            MicroAPI::DataCopy(dstAddr, dstReg, computeMask);

            // 关键同步：当前这次 V store 写回 dstAddr 后，
            // 下一轮很可能立刻再次从同一 dstAddr 做 V load，必须保证写后读可见
            MicroAPI::LocalMemBar<MicroAPI::MemType::VEC_STORE, MicroAPI::MemType::VEC_LOAD>();
        }

        processed += vfLen_;
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Compute()
{
    // 固定 full-lane 行数进行转置
    TransInput(static_cast<uint32_t>(highAxisAligned_), static_cast<uint32_t>(inputColNum_));

    LocalTensor<T> srcLocal = maxQue_.DeQue<T>();
    LocalTensor<T> dstLocal = maxTransQue_.AllocTensor<T>();

    Duplicate(dstLocal, (T)0, outputBufferSize_ / sizeof(T));

    // 进入后续大量向量累加前，做一次 S->V 同步
    PIPE_S_V();

    for (int64_t od = 0; od < dOutputActual_; ++od) {
        const int64_t odGlobal = dAxisIndex_ * dOutputInner_ + od;

        const int64_t sdCandStart = GetStartFromOutputInputSize(odGlobal, dGradInput_, dOutput_);
        const int64_t sdCandEnd   = GetEndFromOutputInputSize(odGlobal, dGradInput_, dOutput_);

        for (int64_t oh = 0; oh < hOutputActual_; ++oh) {
            const int64_t ohGlobal = hAxisIndex_ * hOutputInner_ + oh;

            const int64_t shCandStart = GetStartFromOutputInputSize(ohGlobal, hGradInput_, hOutput_);
            const int64_t shCandEnd   = GetEndFromOutputInputSize(ohGlobal, hGradInput_, hOutput_);

            for (int64_t ow = 0; ow < wOutputActual_; ++ow) {
                const int64_t owGlobal = wAxisIndex_ * wOutputInner_ + ow;

                const int64_t swCandStart = GetStartFromOutputInputSize(owGlobal, wGradInput_, wOutput_);
                const int64_t swCandEnd   = GetEndFromOutputInputSize(owGlobal, wGradInput_, wOutput_);

                const int64_t outBase =
                    ((od * hOutputActual_ + oh) * wOutputAligned_ + ow) * highAxisAligned_;

                for (int64_t sdGlobal = sdCandStart; sdGlobal < sdCandEnd; ++sdGlobal) {
                    const int64_t sdLocal = sdGlobal - dStLeftCornerIdx_;
                    if (sdLocal < 0 || sdLocal >= dGradInputActual_) {
                        continue;
                    }

                    const int64_t dBinStart = GetStartFromOutputInputSize(sdGlobal, dOutput_, dGradInput_);
                    const int64_t dBinEnd   = GetEndFromOutputInputSize(sdGlobal, dOutput_, dGradInput_);
                    if (!(odGlobal >= dBinStart && odGlobal < dBinEnd)) {
                        continue;
                    }

                    for (int64_t shGlobal = shCandStart; shGlobal < shCandEnd; ++shGlobal) {
                        const int64_t shLocal = shGlobal - hStLeftCornerIdx_;
                        if (shLocal < 0 || shLocal >= hGradInputActual_) {
                            continue;
                        }

                        const int64_t hBinStart = GetStartFromOutputInputSize(shGlobal, hOutput_, hGradInput_);
                        const int64_t hBinEnd   = GetEndFromOutputInputSize(shGlobal, hOutput_, hGradInput_);
                        if (!(ohGlobal >= hBinStart && ohGlobal < hBinEnd)) {
                            continue;
                        }

                        for (int64_t swGlobal = swCandStart; swGlobal < swCandEnd; ++swGlobal) {
                            const int64_t swLocal = swGlobal - wStLeftCornerIdx_;
                            if (swLocal < 0 || swLocal >= wGradInputActual_) {
                                continue;
                            }

                            const int64_t wBinStart = GetStartFromOutputInputSize(swGlobal, wOutput_, wGradInput_);
                            const int64_t wBinEnd   = GetEndFromOutputInputSize(swGlobal, wOutput_, wGradInput_);
                            if (!(owGlobal >= wBinStart && owGlobal < wBinEnd)) {
                                continue;
                            }

                            const int64_t kernelSize =
                                (dBinEnd - dBinStart) * (hBinEnd - hBinStart) * (wBinEnd - wBinStart);

                            const int64_t inRow =
                                (sdLocal * hGradInputActual_ + shLocal) * wGradInputAligned_ + swLocal;
                            const int64_t inBase = inRow * highAxisAligned_;

                            VecAccumulate(
                                srcLocal,
                                dstLocal,
                                inBase,
                                outBase,
                                static_cast<T>(1.0f / static_cast<float>(kernelSize)));
                        }
                    }
                }
            }
        }
    }

    // 关键同步：所有 VecAccumulate 的写回结果后面马上要进入下一阶段转置读取
    PIPE_V_S();

    maxQue_.FreeTensor(srcLocal);
    maxTransQue_.EnQue(dstLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransOut()
{
    const uint32_t rowNum = static_cast<uint32_t>(outputRowNumAligned_);
    const uint32_t colNum = static_cast<uint32_t>(highAxisAligned_);

    LocalTensor<T> srcLocal = maxTransQue_.DeQue<T>();
    LocalTensor<T> dstLocal = maxQue_.AllocTensor<T>();

    Duplicate(dstLocal, (T)0, outputBufferSize_ / sizeof(T));

    // 标量阶段进入向量转置阶段前做一次 S->V 同步
    PIPE_S_V();

    if constexpr (IsSameType<T, float>::value) {
        this->template TransposeB32<T>(dstLocal, srcLocal, rowNum, colNum);
    } else {
        this->TransposeB16(dstLocal, srcLocal, rowNum, colNum);
    }

    // 转置完成后，后面马上 CopyOut 读该结果写 GM
    PIPE_V_S();

    maxTransQue_.FreeTensor(srcLocal);
    maxQue_.EnQue(dstLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyOut()
{
    LocalTensor<T> yLocal = maxQue_.DeQue<T>();

    DataCopyExtParams valueParams;
    valueParams.blockCount = static_cast<uint16_t>(hOutputActual_);
    valueParams.blockLen = static_cast<uint32_t>(wOutputActual_ * sizeof(T));
    valueParams.srcStride = 0;
    valueParams.dstStride = static_cast<uint32_t>((wOutput_ - wOutputActual_) * sizeof(T));
    valueParams.rsv = 0;

    const int64_t highAxisOutputOffset =
        highAxisIndex_ * highAxisInner_ * outputPlaneSize_;
    const int64_t dAxisOutputOffset =
        dAxisIndex_ * dOutputInner_ * hOutput_ * wOutput_;
    const int64_t hAxisOutputOffset =
        hAxisIndex_ * hOutputInner_ * wOutput_;
    const int64_t wAxisOutputOffset =
        wAxisIndex_ * wOutputInner_;

    const int64_t outputGmOffset =
        highAxisOutputOffset + dAxisOutputOffset + hAxisOutputOffset + wAxisOutputOffset;

    const int64_t dhwInStride = outputRowNumAligned_;

    LoopModeParams loopModeParams;
    // 只写回有效 highAxisActual_
    loopModeParams.loop1Size = dOutputActual_;
    loopModeParams.loop2Size = highAxisActual_;
    loopModeParams.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParams.loop2SrcStride = dhwInStride * sizeof(T);
    loopModeParams.loop1DstStride = hOutput_ * wOutput_ * sizeof(T);
    loopModeParams.loop2DstStride = outputPlaneSize_ * sizeof(T);

    SetLoopModePara(loopModeParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(yGm_[outputGmOffset], yLocal, valueParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    maxQue_.FreeTensor(yLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ProcessPerLoop()
{
    CopyIn();
    Compute();
    TransOut();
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

#endif