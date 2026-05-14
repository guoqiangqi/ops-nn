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
 * \file max_pool3d_with_argmax_v2_nc_transpose.h
 * \brief NC transpose kernel for arch35: optimized for large NC + small kernel scenarios.
 *        Transposes NC↔Spatial so that vector instructions process multiple NC channels simultaneously.
 */

#ifndef MAX_POOL_3D_WITH_ARGMAX_V2_NC_TRANSPOSE_H_
#define MAX_POOL_3D_WITH_ARGMAX_V2_NC_TRANSPOSE_H_

#include "max_pool3d_with_argmax_v2_tiling_struct.h"

namespace MaxPool3DWithArgmaxV2NcTransposeNameSpace {
using namespace AscendC;

constexpr uint32_t NC_TRANS_BUFFER_NUM = 1;
constexpr uint64_t NC_TRANS_ALIGN_16 = 16;
constexpr uint64_t NC_TRANS_BLOCK_SIZE = 32;
constexpr uint64_t NC_TRANS_TRANS_LEN_B32 = 8;

template <typename T1, typename T2, const uint32_t IS_PAD = 0>
class MaxPool3DWithArgmaxV2NcTransposeKernel {
public:
    __aicore__ inline MaxPool3DWithArgmaxV2NcTransposeKernel(
        TPipe& pipeIn,
        const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2NcTransposeTilingData& tilingData)
        : pipe_(pipeIn), tilingData_(tilingData) {};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR argmax);
    __aicore__ inline void Process();

private:
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void ProcessEachLoop(int64_t loopNum);
    __aicore__ inline void CopyIn();
    __aicore__ inline void TransposeInput();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut(int64_t loopNum);

    template <typename U>
    __aicore__ inline void TransposeB32(
        LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum);
    __aicore__ inline void TransposeB16(
        LocalTensor<T1> dst, LocalTensor<T1> src, uint32_t rowNum, uint32_t colNum);

    __aicore__ inline void GatherMaxArgmaxNoPad(
        __local_mem__ T1* transInputAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr,
        LocalTensor<T1> transInputLocal, LocalTensor<T1> maxValueLocal, LocalTensor<T2> argmaxLocal);

    __aicore__ inline void GatherMaxArgmaxPad(
        __local_mem__ T1* transInputAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr,
        LocalTensor<T1> transInputLocal, LocalTensor<T1> maxValueLocal, LocalTensor<T2> argmaxLocal);

    TPipe& pipe_;
    const MaxPool3DWithArgmaxV2Tiling::MaxPool3DWithArgmaxV2NcTransposeTilingData& tilingData_;

    TQue<QuePosition::VECIN, NC_TRANS_BUFFER_NUM> inputQue_;
    TQue<QuePosition::VECOUT, NC_TRANS_BUFFER_NUM> maxValueQue_;
    TQue<QuePosition::VECOUT, NC_TRANS_BUFFER_NUM> argmaxQue_;
    TBuf<TPosition::VECCALC> transInputBuf_;
    TBuf<TPosition::VECCALC> transIndexBuf_;

    GlobalTensor<T1> xGm_;
    GlobalTensor<T1> yGm_;
    GlobalTensor<T2> argmaxGm_;

    uint32_t blockIdx_ = 0;
    int64_t ncActual_ = 0;
    int64_t dOutputReal_ = 0;
    int64_t hOutputReal_ = 0;
    int64_t wOutputReal_ = 0;
    int64_t curCoreProcessNum_ = 0;

    int64_t dInputActual_ = 0;
    int64_t hInputActual_ = 0;
    int64_t wInputActual_ = 0;

    int64_t ncIndex_ = 0;
    int64_t dAxisIndex_ = 0;
    int64_t hAxisIndex_ = 0;
    int64_t wAxisIndex_ = 0;

    int64_t ncInputOffset_ = 0;
    int64_t dInputOffset_ = 0;
    int64_t hInputOffset_ = 0;
    int64_t wInputOffset_ = 0;

    // Padding offsets for IS_PAD=1
    int64_t frontPad_ = 0;
    int64_t backPad_ = 0;
    int64_t topPad_ = 0;
    int64_t downPad_ = 0;
    int64_t leftPad_ = 0;
    int64_t rightPad_ = 0;
    int64_t dInputNoPad_ = 0;
    int64_t hInputNoPad_ = 0;
    int64_t wInputNoPad_ = 0;

    constexpr static int32_t blockSize_ = platform::GetUbBlockSize();
    constexpr static uint16_t vlT1_ = platform::GetVRegSize() / sizeof(T1);
    constexpr static uint16_t vlT2_ = platform::GetVRegSize() / sizeof(T2);
    constexpr static uint64_t blockAlignT1_ = NC_TRANS_BLOCK_SIZE / sizeof(T1);
};

// ==================== Init ====================
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::Init(
    GM_ADDR x, GM_ADDR y, GM_ADDR argmax)
{
    blockIdx_ = GetBlockIdx();
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }
    curCoreProcessNum_ =
        (blockIdx_ + 1 == tilingData_.usedCoreNum) ? tilingData_.tailCoreProcessNum : tilingData_.normalCoreProcessNum;
    xGm_.SetGlobalBuffer((__gm__ T1*)x);
    yGm_.SetGlobalBuffer((__gm__ T1*)y);
    argmaxGm_.SetGlobalBuffer((__gm__ T2*)argmax);

    pipe_.InitBuffer(inputQue_, NC_TRANS_BUFFER_NUM, tilingData_.inputBufferSize);
    pipe_.InitBuffer(transInputBuf_, tilingData_.transBufferSize);
    pipe_.InitBuffer(maxValueQue_, NC_TRANS_BUFFER_NUM, tilingData_.maxValueBufferSize);
    pipe_.InitBuffer(argmaxQue_, NC_TRANS_BUFFER_NUM, tilingData_.argmaxBufferSize);
    pipe_.InitBuffer(transIndexBuf_, tilingData_.transIndexBufferSize);
}

// ==================== Process ====================
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::Process()
{
    if (blockIdx_ >= tilingData_.usedCoreNum) {
        return;
    }
    // Print tiling params once per core (blockIdx 0)
    if (blockIdx_ == 0) {
        printf("[NC_TRANS] Tiling: ncInner=%d ncOuter=%d ncTail=%d\n",
               (int)tilingData_.ncInner, (int)tilingData_.ncOuter, (int)tilingData_.ncTail);
        printf("[NC_TRANS] Tiling: dOut[%d/%d/%d] hOut[%d/%d/%d] wOut[%d/%d/%d]\n",
               (int)tilingData_.dOutputInner, (int)tilingData_.dOutputTail, (int)tilingData_.dOutputOuter,
               (int)tilingData_.hOutputInner, (int)tilingData_.hOutputTail, (int)tilingData_.hOutputOuter,
               (int)tilingData_.wOutputInner, (int)tilingData_.wOutputTail, (int)tilingData_.wOutputOuter);
        printf("[NC_TRANS] Tiling: usedCore=%d normalProc=%d tailProc=%d\n",
               (int)tilingData_.usedCoreNum, (int)tilingData_.normalCoreProcessNum, (int)tilingData_.tailCoreProcessNum);
        printf("[NC_TRANS] Buffer: input=%d trans=%d max=%d argmax=%d index=%d\n",
               (int)tilingData_.inputBufferSize, (int)tilingData_.transBufferSize,
               (int)tilingData_.maxValueBufferSize, (int)tilingData_.argmaxBufferSize,
               (int)tilingData_.transIndexBufferSize);
        printf("[NC_TRANS] isPad=%d\n", (int)tilingData_.isPad);
    }
    for (int64_t loopNum = 0; loopNum < curCoreProcessNum_; loopNum++) {
        ScalarCompute(loopNum);
        ProcessEachLoop(loopNum);
    }
}

// ==================== ScalarCompute ====================
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::ScalarCompute(int64_t loopNum)
{
    int64_t d_h_w_outer = tilingData_.dOutputOuter * tilingData_.hOutputOuter * tilingData_.wOutputOuter;
    int64_t h_w_outer = tilingData_.hOutputOuter * tilingData_.wOutputOuter;
    int64_t w_outer = tilingData_.wOutputOuter;

    int64_t baseBlockIdx = blockIdx_ * tilingData_.normalCoreProcessNum + loopNum;

    ncIndex_ = baseBlockIdx / d_h_w_outer;
    ncActual_ = ncIndex_ == (tilingData_.ncOuter - 1) ? tilingData_.ncTail : tilingData_.ncInner;

    int64_t mod_dhw = baseBlockIdx - d_h_w_outer * ncIndex_;
    dAxisIndex_ = mod_dhw / h_w_outer;
    dOutputReal_ = dAxisIndex_ == (tilingData_.dOutputOuter - 1) ? tilingData_.dOutputTail : tilingData_.dOutputInner;

    int64_t mod_hw = mod_dhw - h_w_outer * dAxisIndex_;
    hAxisIndex_ = mod_hw / w_outer;
    hOutputReal_ = hAxisIndex_ == (tilingData_.hOutputOuter - 1) ? tilingData_.hOutputTail : tilingData_.hOutputInner;

    wAxisIndex_ = mod_hw - w_outer * hAxisIndex_;
    wOutputReal_ = wAxisIndex_ == (tilingData_.wOutputOuter - 1) ? tilingData_.wOutputTail : tilingData_.wOutputInner;

    // Input spatial dimensions for this tile
    dInputActual_ = (dOutputReal_ - 1) * tilingData_.dStride + tilingData_.dKernel;
    hInputActual_ = (hOutputReal_ - 1) * tilingData_.hStride + tilingData_.hKernel;
    wInputActual_ = (wOutputReal_ - 1) * tilingData_.wStride + tilingData_.wKernel;

    int64_t inputPlaneSize = tilingData_.dInput * tilingData_.hInput * tilingData_.wInput;
    ncInputOffset_ = ncIndex_ * tilingData_.ncInner * inputPlaneSize;
    dInputOffset_ = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride * tilingData_.hInput * tilingData_.wInput;
    hInputOffset_ = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride * tilingData_.wInput;
    wInputOffset_ = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride;

    if constexpr (IS_PAD == 1) {
        int64_t dStart = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride - tilingData_.padFront;
        int64_t dEnd = dStart + dInputActual_;
        frontPad_ = dStart < 0 ? -dStart : 0;
        backPad_ = dEnd > tilingData_.dInput ? dEnd - tilingData_.dInput : 0;

        int64_t hStart = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride - tilingData_.padTop;
        int64_t hEnd = hStart + hInputActual_;
        topPad_ = hStart < 0 ? -hStart : 0;
        downPad_ = hEnd > tilingData_.hInput ? hEnd - tilingData_.hInput : 0;

        int64_t wStart = wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride - tilingData_.padLeft;
        int64_t wEnd = wStart + wInputActual_;
        leftPad_ = wStart < 0 ? -wStart : 0;
        rightPad_ = wEnd > tilingData_.wInput ? wEnd - tilingData_.wInput : 0;

        dInputNoPad_ = dInputActual_ - frontPad_ - backPad_;
        hInputNoPad_ = hInputActual_ - topPad_ - downPad_;
        wInputNoPad_ = wInputActual_ - leftPad_ - rightPad_;

        dInputOffset_ = frontPad_ == 0 ?
            dAxisIndex_ * tilingData_.dOutputInner * tilingData_.dStride * tilingData_.hInput * tilingData_.wInput
            - tilingData_.padFront * tilingData_.hInput * tilingData_.wInput : 0;
        hInputOffset_ = topPad_ == 0 ?
            hAxisIndex_ * tilingData_.hOutputInner * tilingData_.hStride * tilingData_.wInput
            - tilingData_.padTop * tilingData_.wInput : 0;
        wInputOffset_ = leftPad_ == 0 ?
            wAxisIndex_ * tilingData_.wOutputInner * tilingData_.wStride - tilingData_.padLeft : 0;
    }
}

// ==================== ProcessEachLoop ====================
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::ProcessEachLoop(int64_t loopNum)
{
    CopyIn();
    TransposeInput();
    Compute();
    CopyOut(loopNum);
}

// ==================== CopyIn ====================
// Copy [ncActual, dInputActual/NoPad, hInputActual/NoPad, wInputActual/NoPad] from GM to UB
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::CopyIn()
{
    LocalTensor<T1> xLocal = inputQue_.AllocTensor<T1>();
    int64_t xGmOffset = ncInputOffset_ + dInputOffset_ + hInputOffset_ + wInputOffset_;

    int64_t dActual, hActual, wActual;
    if constexpr (IS_PAD == 1) {
        dActual = dInputNoPad_;
        hActual = hInputNoPad_;
        wActual = wInputNoPad_;
    } else {
        dActual = dInputActual_;
        hActual = hInputActual_;
        wActual = wInputActual_;
    }
    int64_t wActualAligned = CeilDivision(wActual, blockAlignT1_) * blockAlignT1_;

    LoopModeParams loopModeParams;
    loopModeParams.loop1Size = ncActual_;
    loopModeParams.loop2Size = dActual;
    loopModeParams.loop1SrcStride = tilingData_.dInput * tilingData_.hInput * tilingData_.wInput * sizeof(T1);
    loopModeParams.loop2SrcStride = tilingData_.hInput * tilingData_.wInput * sizeof(T1);
    loopModeParams.loop1DstStride = dActual * hActual * wActualAligned * sizeof(T1);
    loopModeParams.loop2DstStride = hActual * wActualAligned * sizeof(T1);

    SetLoopModePara(loopModeParams, DataCopyMVType::OUT_TO_UB);
    DataCopyPadExtParams<T1> padParams = {false, 0, 0, 0};
    DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(hActual);
    copyParams.blockLen = static_cast<uint32_t>(wActual * sizeof(T1));
    copyParams.srcStride = static_cast<uint32_t>((tilingData_.wInput - wActual) * sizeof(T1));
    copyParams.dstStride = 0;
    copyParams.rsv = 0;

    DataCopyPad(xLocal, xGm_[xGmOffset], copyParams, padParams);
    inputQue_.EnQue(xLocal);
    ResetLoopModePara(DataCopyMVType::OUT_TO_UB);
}

// ==================== Transpose helpers ====================
template <typename T1, typename T2, const uint32_t IS_PAD>
template <typename U>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::TransposeB32(
    LocalTensor<U> dst, LocalTensor<U> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[NC_TRANS_ALIGN_16];
    uint64_t srcList[NC_TRANS_ALIGN_16];
    TransDataTo5HDParams transParams;
    transParams.dstHighHalf = false;
    transParams.srcHighHalf = false;
    uint32_t transposeAlign = NC_TRANS_BLOCK_SIZE / sizeof(U);  // 8 for B32

    if (colNum == transposeAlign) {
        transParams.repeatTimes = rowNum / NC_TRANS_ALIGN_16;
        transParams.dstRepStride = NC_TRANS_ALIGN_16 * sizeof(U) / NC_TRANS_BLOCK_SIZE;
        transParams.srcRepStride = NC_TRANS_ALIGN_16;
        for (int32_t i = 0; i < NC_TRANS_ALIGN_16; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transposeAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < NC_TRANS_TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dst[i * rowNum + transposeAlign].GetPhyAddr());
        }
        if (transParams.repeatTimes == 1) {
            transParams.srcRepStride = 0;
            transParams.dstRepStride = 0;
        }
        TransDataTo5HD<U>(dstList, srcList, transParams);
    } else {
        transParams.repeatTimes = colNum / transposeAlign;
        transParams.dstRepStride = rowNum;
        transParams.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / NC_TRANS_ALIGN_16; rowLoopIdx++) {
            for (int32_t i = 0; i < NC_TRANS_ALIGN_16; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * NC_TRANS_ALIGN_16 * colNum + i * colNum].GetPhyAddr());
            }
            for (int32_t i = 0; i < NC_TRANS_TRANS_LEN_B32; i++) {
                dstList[i * 2] = static_cast<uint64_t>(
                    dst[rowLoopIdx * NC_TRANS_ALIGN_16 + i * rowNum].GetPhyAddr());
                dstList[i * 2 + 1] = static_cast<uint64_t>(
                    dst[rowLoopIdx * NC_TRANS_ALIGN_16 + i * rowNum + transposeAlign].GetPhyAddr());
            }
            TransDataTo5HD<U>(dstList, srcList, transParams);
        }
    }
}

template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::TransposeB16(
    LocalTensor<T1> dst, LocalTensor<T1> src, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[NC_TRANS_ALIGN_16];
    uint64_t srcList[NC_TRANS_ALIGN_16];
    TransDataTo5HDParams transParams;
    transParams.dstHighHalf = false;
    transParams.srcHighHalf = false;
    uint32_t transposeAlign = blockAlignT1_;  // 16 for B16

    if (colNum == transposeAlign) {
        transParams.repeatTimes = rowNum / NC_TRANS_ALIGN_16;
        transParams.dstRepStride = NC_TRANS_ALIGN_16 * sizeof(T1) / NC_TRANS_BLOCK_SIZE;
        transParams.srcRepStride = NC_TRANS_ALIGN_16;
        for (int32_t i = 0; i < NC_TRANS_ALIGN_16; i++) {
            srcList[i] = static_cast<uint64_t>(src[i * transposeAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dst[i * rowNum].GetPhyAddr());
        }
        if (transParams.repeatTimes == 1) {
            transParams.srcRepStride = 0;
            transParams.dstRepStride = 0;
        }
        TransDataTo5HD<T1>(dstList, srcList, transParams);
    } else {
        transParams.repeatTimes = colNum / transposeAlign;
        transParams.dstRepStride = rowNum;
        transParams.srcRepStride = 1;
        for (int32_t rowLoopIdx = 0; rowLoopIdx < rowNum / NC_TRANS_ALIGN_16; rowLoopIdx++) {
            for (int32_t i = 0; i < NC_TRANS_ALIGN_16; i++) {
                srcList[i] = static_cast<uint64_t>(
                    src[rowLoopIdx * NC_TRANS_ALIGN_16 * colNum + i * colNum].GetPhyAddr());
                dstList[i] = static_cast<uint64_t>(
                    dst[rowLoopIdx * NC_TRANS_ALIGN_16 + i * rowNum].GetPhyAddr());
            }
            TransDataTo5HD<T1>(dstList, srcList, transParams);
        }
    }
}

// ==================== TransposeInput ====================
// Transpose [ncActualAligned, spatialSize] -> [spatialSize, ncActualAligned]
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::TransposeInput()
{
    LocalTensor<T1> xLocal = inputQue_.DeQue<T1>();
    LocalTensor<T1> transLocal = transInputBuf_.Get<T1>();

    int64_t ncAligned = CeilDivision(ncActual_, (int64_t)NC_TRANS_ALIGN_16) * NC_TRANS_ALIGN_16;
    int64_t wAligned;
    int64_t dActual, hActual;
    if constexpr (IS_PAD == 1) {
        dActual = dInputNoPad_;
        hActual = hInputNoPad_;
        wAligned = CeilDivision(wInputNoPad_, (int64_t)blockAlignT1_) * blockAlignT1_;
    } else {
        dActual = dInputActual_;
        hActual = hInputActual_;
        wAligned = CeilDivision(wInputActual_, (int64_t)blockAlignT1_) * blockAlignT1_;
    }
    int64_t spatialSize = dActual * hActual * wAligned;

    // rowNum = ncAligned (must be multiple of 16)
    // colNum = spatialSize (must be multiple of blockAlignT1_)
    if constexpr (std::is_same<T1, float>::value) {
        TransposeB32<T1>(transLocal, xLocal, ncAligned, spatialSize);
    } else {
        TransposeB16(transLocal, xLocal, ncAligned, spatialSize);
    }

    inputQue_.FreeTensor(xLocal);
}


// ==================== GatherMaxArgmaxNoPad ====================
// IS_PAD=0 optimized path: single VEC_SCOPE for all output positions.
// Pre-compute delta values once (kernel bounds are constant).
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::GatherMaxArgmaxNoPad(
    __local_mem__ T1* transInputAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr,
    LocalTensor<T1> transInputLocal, LocalTensor<T1> maxValueLocal, LocalTensor<T2> argmaxLocal)
{
    int64_t ncAligned = CeilDivision(ncActual_, (int64_t)NC_TRANS_ALIGN_16) * NC_TRANS_ALIGN_16;
    int64_t wAligned = CeilDivision(wInputActual_, (int64_t)blockAlignT1_) * blockAlignT1_;
    int64_t dActual = dInputActual_;
    int64_t hActual = hInputActual_;

    int64_t dKernel = tilingData_.dKernel;
    int64_t hKernel = tilingData_.hKernel;
    int64_t wKernel = tilingData_.wKernel;
    int64_t dStride = tilingData_.dStride;
    int64_t hStride = tilingData_.hStride;
    int64_t wStride = tilingData_.wStride;

    constexpr uint16_t ncStep = vlT1_;
    int64_t ncLoop = CeilDivision(ncActual_, (int64_t)ncStep);
    int64_t ncTail = (ncActual_ % ncStep) == 0 ? ncStep : (ncActual_ % ncStep);

    int64_t globalDBase = dAxisIndex_ * tilingData_.dOutputInner * dStride - tilingData_.padFront;
    int64_t globalHBase = hAxisIndex_ * tilingData_.hOutputInner * hStride - tilingData_.padTop;
    int64_t globalWBase = wAxisIndex_ * tilingData_.wOutputInner * wStride - tilingData_.padLeft;

    int64_t hInputWInput = tilingData_.hInput * tilingData_.wInput;
    int64_t wInput = tilingData_.wInput;

    // Pre-compute delta values for full kernel (no-pad case)
    LocalTensor<T1> deltaUb = transIndexBuf_.template Get<T1>();
    int32_t maxDeltaCount = 0;
    for (int64_t kd = 0; kd < dKernel; kd++) {
        for (int64_t kh = 0; kh < hKernel; kh++) {
            for (int64_t kw = 0; kw < wKernel; kw++) {
                if (kd == 0 && kh == 0 && kw == 0) {
                    continue;
                }
                T1 delta = static_cast<T1>(kd * hInputWInput + kh * wInput + kw);
                Duplicate(deltaUb[maxDeltaCount * vlT1_], delta, vlT1_);
                maxDeltaCount++;
            }
        }
    }
    PipeBarrier<PIPE_V>();
    __local_mem__ T1* deltaUbAddr = (__local_mem__ T1*)deltaUb.GetPhyAddr();

    int64_t dSpatialStride = hActual * wAligned;
    int64_t hSpatialStride = wAligned;
    int64_t wSpatialStride = 1;
    uint16_t correctDK = static_cast<uint16_t>(dKernel);
    uint16_t correctHK = static_cast<uint16_t>(hKernel);
    uint16_t correctWK = static_cast<uint16_t>(wKernel);

    for (int64_t ncChunk = 0; ncChunk < ncLoop; ncChunk++) {
        uint32_t computeVL = (ncChunk == ncLoop - 1) ? ncTail : ncStep;
        uint32_t ncOffset = ncChunk * ncStep;

        __VEC_SCOPE__
        {
            MicroAPI::RegTensor<T1> vreg0;
            MicroAPI::RegTensor<T1> vreg1;
            MicroAPI::RegTensor<T1> argDeltaVreg;
            MicroAPI::RegTensor<T1> argUpdateVreg;
            MicroAPI::MaskReg gtMask;
            MicroAPI::MaskReg neMask;
            MicroAPI::MaskReg computeMaskT1 = MicroAPI::UpdateMask<T1>(computeVL);

            for (uint16_t wOut = 0; wOut < static_cast<uint16_t>(wOutputReal_); wOut++) {
                int64_t localWStart = wOut * wStride;
                int64_t baseSpatialIdx = localWStart * wSpatialStride;

                MicroAPI::DataCopy(vreg0,
                    transInputAddr + baseSpatialIdx * ncAligned + ncOffset);
                MicroAPI::Duplicate(argDeltaVreg, static_cast<T1>(0));

                int32_t dIdx = 0;
                for (uint16_t kd = 0; kd < correctDK; kd++) {
                    for (uint16_t kh = 0; kh < correctHK; kh++) {
                        for (uint16_t kw = 0; kw < correctWK; kw++) {
                            if (kd == 0 && kh == 0 && kw == 0) {
                                continue;
                            }
                            int64_t spatialIdx = baseSpatialIdx +
                                                 kd * dSpatialStride +
                                                 kh * hSpatialStride +
                                                 kw * wSpatialStride;
                            MicroAPI::DataCopy(vreg1,
                                transInputAddr + spatialIdx * ncAligned + ncOffset);

                            MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, vreg1, vreg0, computeMaskT1);
                            MicroAPI::Compare<T1, CMPMODE::NE>(neMask, vreg1, vreg1, computeMaskT1);
                            MicroAPI::MaskOr(gtMask, gtMask, neMask, computeMaskT1);

                            MicroAPI::DataCopy(argUpdateVreg, deltaUbAddr + dIdx * vlT1_);
                            MicroAPI::Select(argDeltaVreg, argUpdateVreg, argDeltaVreg, gtMask);
                            MicroAPI::Max(vreg0, vreg0, vreg1, computeMaskT1);
                            dIdx++;
                        }
                    }
                }

                int64_t outputOffset = wOut * ncAligned + ncOffset;
                MicroAPI::DataCopy(maxValueAddr + outputOffset, vreg0, computeMaskT1);
                MicroAPI::DataCopy((__local_mem__ T1*)(argmaxAddr) + wOut * ncAligned + ncOffset,
                    argDeltaVreg, computeMaskT1);
            }
        }
    }  // end ncLoop

    PipeBarrier<PIPE_V>();

    // Batch convert all fp16 deltas to int32 argmax
    {
        LocalTensor<T1> deltaAll = argmaxLocal.template ReinterpretCast<T1>();
        int64_t totalOut = dOutputReal_ * hOutputReal_ * wOutputReal_;

        LocalTensor<float> fp32Scratch = transInputLocal.template ReinterpretCast<float>();
        LocalTensor<int32_t> int32Scratch = fp32Scratch.template ReinterpretCast<int32_t>();

        for (int64_t ncChunkR = ncLoop - 1; ncChunkR >= 0; ncChunkR--) {
            uint32_t curVL = (ncChunkR == ncLoop - 1) ? ncTail : ncStep;
            uint32_t curNcOffset = ncChunkR * ncStep;
            int64_t totalElements = totalOut * static_cast<int64_t>(curVL);

            if (static_cast<int64_t>(curVL) == ncAligned) {
                Cast(fp32Scratch, deltaAll[curNcOffset], RoundMode::CAST_NONE, totalElements);
                Cast(int32Scratch, fp32Scratch, RoundMode::CAST_ROUND, totalElements);
                int64_t outIdx = 0;
                for (uint16_t dOut = 0; dOut < static_cast<uint16_t>(dOutputReal_); dOut++) {
                    for (uint16_t hOut = 0; hOut < static_cast<uint16_t>(hOutputReal_); hOut++) {
                        for (uint16_t wOut = 0; wOut < static_cast<uint16_t>(wOutputReal_); wOut++) {
                            int64_t gd = globalDBase + dOut * dStride;
                            int64_t gh = globalHBase + hOut * hStride;
                            int64_t gw = globalWBase + wOut * wStride;
                            int32_t startIdx = static_cast<int32_t>(
                                gd * hInputWInput + gh * wInput + gw);
                            LocalTensor<int32_t> argSlice =
                                argmaxLocal.template ReinterpretCast<int32_t>()[outIdx * ncAligned + curNcOffset];
                            Adds(argSlice, int32Scratch[outIdx * curVL], startIdx, curVL);
                            outIdx++;
                        }
                    }
                }
            } else {
                int64_t revIdx = totalOut - 1;
                LocalTensor<float> fp32Temp = fp32Scratch;
                LocalTensor<int32_t> int32Temp = int32Scratch;
                for (int64_t dOut = dOutputReal_ - 1; dOut >= 0; dOut--) {
                    for (int64_t hOut = hOutputReal_ - 1; hOut >= 0; hOut--) {
                        for (int64_t wOut = wOutputReal_ - 1; wOut >= 0; wOut--) {
                            int64_t gd = globalDBase + dOut * dStride;
                            int64_t gh = globalHBase + hOut * hStride;
                            int64_t gw = globalWBase + wOut * wStride;
                            int32_t startIdx = static_cast<int32_t>(
                                gd * hInputWInput + gh * wInput + gw);
                            int64_t offset = revIdx * ncAligned + curNcOffset;
                            LocalTensor<T1> deltaSlice = deltaAll[offset];
                            LocalTensor<int32_t> argSlice =
                                argmaxLocal.template ReinterpretCast<int32_t>()[offset];
                            Cast(fp32Temp, deltaSlice, RoundMode::CAST_NONE, curVL);
                            Cast(int32Temp, fp32Temp, RoundMode::CAST_ROUND, curVL);
                            Adds(argSlice, int32Temp, startIdx, curVL);
                            revIdx--;
                        }
                    }
                }
            }
        }
    }
}

// ==================== GatherMaxArgmaxPad ====================
// IS_PAD=1 path: per-position VEC_SCOPE (kernel bounds vary per output position).
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::GatherMaxArgmaxPad(
    __local_mem__ T1* transInputAddr, __local_mem__ T1* maxValueAddr, __local_mem__ T2* argmaxAddr,
    LocalTensor<T1> transInputLocal, LocalTensor<T1> maxValueLocal, LocalTensor<T2> argmaxLocal)
{
    int64_t ncAligned = CeilDivision(ncActual_, (int64_t)NC_TRANS_ALIGN_16) * NC_TRANS_ALIGN_16;
    int64_t wAligned = CeilDivision(wInputNoPad_, (int64_t)blockAlignT1_) * blockAlignT1_;
    int64_t dActual = dInputNoPad_;
    int64_t hActual = hInputNoPad_;

    int64_t dKernel = tilingData_.dKernel;
    int64_t hKernel = tilingData_.hKernel;
    int64_t wKernel = tilingData_.wKernel;
    int64_t dStride = tilingData_.dStride;
    int64_t hStride = tilingData_.hStride;
    int64_t wStride = tilingData_.wStride;

    constexpr uint16_t ncStep = vlT1_;
    int64_t ncLoop = CeilDivision(ncActual_, (int64_t)ncStep);
    int64_t ncTail = (ncActual_ % ncStep) == 0 ? ncStep : (ncActual_ % ncStep);

    int64_t globalDBase = dAxisIndex_ * tilingData_.dOutputInner * dStride - tilingData_.padFront;
    int64_t globalHBase = hAxisIndex_ * tilingData_.hOutputInner * hStride - tilingData_.padTop;
    int64_t globalWBase = wAxisIndex_ * tilingData_.wOutputInner * wStride - tilingData_.padLeft;

    int64_t hInputWInput = tilingData_.hInput * tilingData_.wInput;
    int64_t wInput = tilingData_.wInput;

    LocalTensor<T1> deltaUb = transIndexBuf_.template Get<T1>();
    __local_mem__ T1* deltaUbAddr = (__local_mem__ T1*)deltaUb.GetPhyAddr();

    for (int64_t ncChunk = 0; ncChunk < ncLoop; ncChunk++) {
        uint32_t computeVL = (ncChunk == ncLoop - 1) ? ncTail : ncStep;
        uint32_t ncOffset = ncChunk * ncStep;

        int64_t outIdx = 0;
        for (uint16_t dOut = 0; dOut < static_cast<uint16_t>(dOutputReal_); dOut++) {
            for (uint16_t hOut = 0; hOut < static_cast<uint16_t>(hOutputReal_); hOut++) {
                for (uint16_t wOut = 0; wOut < static_cast<uint16_t>(wOutputReal_); wOut++) {
                    int64_t gd = globalDBase + dOut * dStride;
                    int64_t gh = globalHBase + hOut * hStride;
                    int64_t gw = globalWBase + wOut * wStride;

                    int64_t correctDKernel = dKernel;
                    int64_t correctHKernel = hKernel;
                    int64_t correctWKernel = wKernel;
                    int64_t dKernelStart = 0;
                    int64_t hKernelStart = 0;
                    int64_t wKernelStart = 0;

                    if (gd < 0) { dKernelStart = -gd; correctDKernel -= dKernelStart; }
                    int64_t dEnd = gd + dKernel - tilingData_.dInput;
                    if (dEnd > 0) { correctDKernel -= dEnd; }
                    if (gh < 0) { hKernelStart = -gh; correctHKernel -= hKernelStart; }
                    int64_t hEnd = gh + hKernel - tilingData_.hInput;
                    if (hEnd > 0) { correctHKernel -= hEnd; }
                    if (gw < 0) { wKernelStart = -gw; correctWKernel -= wKernelStart; }
                    int64_t wEnd = gw + wKernel - tilingData_.wInput;
                    if (wEnd > 0) { correctWKernel -= wEnd; }

                    int64_t localDStart = dOut * dStride + dKernelStart - frontPad_;
                    int64_t localHStart = hOut * hStride + hKernelStart - topPad_;
                    int64_t localWStart = wOut * wStride + wKernelStart - leftPad_;
                    int64_t baseSpatialIdx = localDStart * hActual * wAligned +
                                             localHStart * wAligned + localWStart;

                    // Per-position delta computation for pad case
                    int32_t deltaCount = 0;
                    for (int64_t kd = 0; kd < correctDKernel; kd++) {
                        for (int64_t kh = 0; kh < correctHKernel; kh++) {
                            for (int64_t kw = 0; kw < correctWKernel; kw++) {
                                if (kd == 0 && kh == 0 && kw == 0) {
                                    continue;
                                }
                                T1 delta = static_cast<T1>(
                                    kd * hInputWInput + kh * wInput + kw);
                                Duplicate(deltaUb[deltaCount * vlT1_], delta, vlT1_);
                                deltaCount++;
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();

                    __VEC_SCOPE__
                    {
                        MicroAPI::RegTensor<T1> vreg0;
                        MicroAPI::RegTensor<T1> vreg1;
                        MicroAPI::RegTensor<T1> argDeltaVreg;
                        MicroAPI::RegTensor<T1> argUpdateVreg;
                        MicroAPI::MaskReg gtMask;
                        MicroAPI::MaskReg neMask;
                        MicroAPI::MaskReg computeMaskT1 = MicroAPI::UpdateMask<T1>(computeVL);

                        MicroAPI::DataCopy(vreg0,
                            transInputAddr + baseSpatialIdx * ncAligned + ncOffset);
                        MicroAPI::Duplicate(argDeltaVreg, static_cast<T1>(0));

                        int32_t dIdx = 0;
                        uint16_t correctDK = static_cast<uint16_t>(correctDKernel);
                        uint16_t correctHK = static_cast<uint16_t>(correctHKernel);
                        uint16_t correctWK = static_cast<uint16_t>(correctWKernel);
                        for (uint16_t kd = 0; kd < correctDK; kd++) {
                            for (uint16_t kh = 0; kh < correctHK; kh++) {
                                for (uint16_t kw = 0; kw < correctWK; kw++) {
                                    if (kd == 0 && kh == 0 && kw == 0) {
                                        continue;
                                    }
                                    int64_t dIn = localDStart + kd;
                                    int64_t hIn = localHStart + kh;
                                    int64_t wIn = localWStart + kw;
                                    int64_t spatialIdx = dIn * hActual * wAligned +
                                                         hIn * wAligned + wIn;
                                    MicroAPI::DataCopy(vreg1,
                                        transInputAddr + spatialIdx * ncAligned + ncOffset);

                                    MicroAPI::Compare<T1, CMPMODE::GT>(gtMask, vreg1, vreg0, computeMaskT1);
                                    MicroAPI::Compare<T1, CMPMODE::NE>(neMask, vreg1, vreg1, computeMaskT1);
                                    MicroAPI::MaskOr(gtMask, gtMask, neMask, computeMaskT1);

                                    MicroAPI::DataCopy(argUpdateVreg, deltaUbAddr + dIdx * vlT1_);
                                    MicroAPI::Select(argDeltaVreg, argUpdateVreg, argDeltaVreg, gtMask);
                                    MicroAPI::Max(vreg0, vreg0, vreg1, computeMaskT1);
                                    dIdx++;
                                }
                            }
                        }

                        int64_t outputOffset = outIdx * ncAligned + ncOffset;
                        MicroAPI::DataCopy(maxValueAddr + outputOffset, vreg0, computeMaskT1);
                        MicroAPI::DataCopy((__local_mem__ T1*)(argmaxAddr) + outIdx * ncAligned + ncOffset,
                            argDeltaVreg, computeMaskT1);
                    }
                    outIdx++;
                }
            }
        }
    }  // end ncLoop

    PipeBarrier<PIPE_V>();

    // Batch convert all fp16 deltas to int32 argmax
    {
        LocalTensor<T1> deltaAll = argmaxLocal.template ReinterpretCast<T1>();
        int64_t totalOut = dOutputReal_ * hOutputReal_ * wOutputReal_;

        LocalTensor<float> fp32Scratch = transInputLocal.template ReinterpretCast<float>();
        LocalTensor<int32_t> int32Scratch = fp32Scratch.template ReinterpretCast<int32_t>();

        for (int64_t ncChunkR = ncLoop - 1; ncChunkR >= 0; ncChunkR--) {
            uint32_t curVL = (ncChunkR == ncLoop - 1) ? ncTail : ncStep;
            uint32_t curNcOffset = ncChunkR * ncStep;
            int64_t totalElements = totalOut * static_cast<int64_t>(curVL);

            if (static_cast<int64_t>(curVL) == ncAligned) {
                Cast(fp32Scratch, deltaAll[curNcOffset], RoundMode::CAST_NONE, totalElements);
                Cast(int32Scratch, fp32Scratch, RoundMode::CAST_ROUND, totalElements);
                int64_t outIdx = 0;
                for (uint16_t dOut = 0; dOut < static_cast<uint16_t>(dOutputReal_); dOut++) {
                    for (uint16_t hOut = 0; hOut < static_cast<uint16_t>(hOutputReal_); hOut++) {
                        for (uint16_t wOut = 0; wOut < static_cast<uint16_t>(wOutputReal_); wOut++) {
                            int64_t gd = globalDBase + dOut * dStride;
                            int64_t gh = globalHBase + hOut * hStride;
                            int64_t gw = globalWBase + wOut * wStride;
                            int64_t dKernelStart2 = 0, hKernelStart2 = 0, wKernelStart2 = 0;
                            if (gd < 0) { dKernelStart2 = -gd; }
                            if (gh < 0) { hKernelStart2 = -gh; }
                            if (gw < 0) { wKernelStart2 = -gw; }
                            int32_t startIdx = static_cast<int32_t>(
                                (gd + dKernelStart2) * hInputWInput +
                                (gh + hKernelStart2) * wInput + (gw + wKernelStart2));
                            LocalTensor<int32_t> argSlice =
                                argmaxLocal.template ReinterpretCast<int32_t>()[outIdx * ncAligned + curNcOffset];
                            Adds(argSlice, int32Scratch[outIdx * curVL], startIdx, curVL);
                            outIdx++;
                        }
                    }
                }
            } else {
                int64_t revIdx = totalOut - 1;
                LocalTensor<float> fp32Temp = fp32Scratch;
                LocalTensor<int32_t> int32Temp = int32Scratch;
                for (int64_t dOut = dOutputReal_ - 1; dOut >= 0; dOut--) {
                    for (int64_t hOut = hOutputReal_ - 1; hOut >= 0; hOut--) {
                        for (int64_t wOut = wOutputReal_ - 1; wOut >= 0; wOut--) {
                            int64_t gd = globalDBase + dOut * dStride;
                            int64_t gh = globalHBase + hOut * hStride;
                            int64_t gw = globalWBase + wOut * wStride;
                            int64_t dKernelStart2 = 0, hKernelStart2 = 0, wKernelStart2 = 0;
                            if (gd < 0) { dKernelStart2 = -gd; }
                            if (gh < 0) { hKernelStart2 = -gh; }
                            if (gw < 0) { wKernelStart2 = -gw; }
                            int32_t startIdx = static_cast<int32_t>(
                                (gd + dKernelStart2) * hInputWInput +
                                (gh + hKernelStart2) * wInput + (gw + wKernelStart2));
                            int64_t offset = revIdx * ncAligned + curNcOffset;
                            LocalTensor<T1> deltaSlice = deltaAll[offset];
                            LocalTensor<int32_t> argSlice =
                                argmaxLocal.template ReinterpretCast<int32_t>()[offset];
                            Cast(fp32Temp, deltaSlice, RoundMode::CAST_NONE, curVL);
                            Cast(int32Temp, fp32Temp, RoundMode::CAST_ROUND, curVL);
                            Adds(argSlice, int32Temp, startIdx, curVL);
                            revIdx--;
                        }
                    }
                }
            }
        }
    }
}

// ==================== Compute ====================
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::Compute()
{
    LocalTensor<T1> transLocal = transInputBuf_.Get<T1>();
    LocalTensor<T1> maxValueLocal = maxValueQue_.AllocTensor<T1>();
    LocalTensor<T2> argmaxLocal = argmaxQue_.AllocTensor<T2>();

    __local_mem__ T1* transInputAddr = (__local_mem__ T1*)transLocal.GetPhyAddr();
    __local_mem__ T1* maxValueAddr = (__local_mem__ T1*)maxValueLocal.GetPhyAddr();
    __local_mem__ T2* argmaxAddr = (__local_mem__ T2*)argmaxLocal.GetPhyAddr();

    if constexpr (IS_PAD == 0) {
        GatherMaxArgmaxNoPad(transInputAddr, maxValueAddr, argmaxAddr, transLocal, maxValueLocal, argmaxLocal);
    } else {
        GatherMaxArgmaxPad(transInputAddr, maxValueAddr, argmaxAddr, transLocal, maxValueLocal, argmaxLocal);
    }

    maxValueQue_.EnQue(maxValueLocal);
    argmaxQue_.EnQue(argmaxLocal);
}

// ==================== CopyOut ====================
// Transpose output data from [outSpatialAligned, ncAligned] back to [ncAligned, outSpatialAligned],
// then use LoopMode to scatter per-NC spatial data to GM in [NC, D, H, W] layout.
// Optimization: transpose both max and argmax into transLocal before writing, reducing sync points.
template <typename T1, typename T2, const uint32_t IS_PAD>
__aicore__ inline void MaxPool3DWithArgmaxV2NcTransposeKernel<T1, T2, IS_PAD>::CopyOut(int64_t loopNum)
{
    LocalTensor<T1> maxValueLocal = maxValueQue_.DeQue<T1>();
    LocalTensor<T2> argmaxLocal = argmaxQue_.DeQue<T2>();
    LocalTensor<T1> transLocal = transInputBuf_.Get<T1>();

    int64_t ncAligned = CeilDivision(ncActual_, (int64_t)NC_TRANS_ALIGN_16) * NC_TRANS_ALIGN_16;
    int64_t outSpatialSize = dOutputReal_ * hOutputReal_ * wOutputReal_;
    int64_t outSpatialAligned = CeilDivision(outSpatialSize, (int64_t)NC_TRANS_ALIGN_16) * NC_TRANS_ALIGN_16;
    int64_t outPlaneSize = tilingData_.dOutput * tilingData_.hOutput * tilingData_.wOutput;

    // GM offset for this tile
    int64_t ncOutOffset = ncIndex_ * tilingData_.ncInner * outPlaneSize;
    int64_t dOutputOffset = dAxisIndex_ * tilingData_.dOutputInner * tilingData_.hOutput * tilingData_.wOutput;
    int64_t hOutputOffset = hAxisIndex_ * tilingData_.hOutputInner * tilingData_.wOutput;
    int64_t wOutputOffset = wAxisIndex_ * tilingData_.wOutputInner;
    int64_t outGmOffset = ncOutOffset + dOutputOffset + hOutputOffset + wOutputOffset;

    // Transpose max into first region of transLocal
    // Max transposed size: ncAligned * outSpatialAligned * sizeof(T1)
    if constexpr (std::is_same<T1, float>::value) {
        TransposeB32<T1>(transLocal, maxValueLocal, outSpatialAligned, ncAligned);
    } else {
        TransposeB16(transLocal, maxValueLocal, outSpatialAligned, ncAligned);
    }

    // Transpose argmax into second region of transLocal
    // Offset in T1 elements: ncAligned * outSpatialAligned
    int64_t argTransOffsetT1 = ncAligned * outSpatialAligned;
    LocalTensor<int32_t> transLocalI32ForArg =
        transLocal[argTransOffsetT1].template ReinterpretCast<int32_t>();
    LocalTensor<int32_t> argmaxLocalI32 = argmaxLocal.template ReinterpretCast<int32_t>();
    constexpr int64_t t2Scale = sizeof(T2) / sizeof(int32_t);
    TransposeB32<int32_t>(transLocalI32ForArg, argmaxLocalI32, outSpatialAligned, ncAligned * t2Scale);

    // Single V->MTE3 sync for both transposes
    event_t eventVMte3 = static_cast<event_t>(pipe_.FetchEventID(HardEvent::V_MTE3));
    SetFlag<HardEvent::V_MTE3>(eventVMte3);
    WaitFlag<HardEvent::V_MTE3>(eventVMte3);

    // ---- CopyOut max values using LoopMode ----
    DataCopyExtParams maxCopyParams;
    maxCopyParams.blockCount = static_cast<uint16_t>(dOutputReal_ * hOutputReal_);
    maxCopyParams.blockLen = static_cast<uint32_t>(wOutputReal_ * sizeof(T1));
    maxCopyParams.srcStride = 0;
    maxCopyParams.dstStride = static_cast<uint32_t>((tilingData_.wOutput - wOutputReal_) * sizeof(T1));
    maxCopyParams.rsv = 0;

    LoopModeParams maxLoopParams;
    maxLoopParams.loop1Size = ncActual_;
    maxLoopParams.loop2Size = 1;
    maxLoopParams.loop1SrcStride = outSpatialAligned * sizeof(T1);
    maxLoopParams.loop2SrcStride = 0;
    maxLoopParams.loop1DstStride = outPlaneSize * sizeof(T1);
    maxLoopParams.loop2DstStride = 0;

    SetLoopModePara(maxLoopParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(yGm_[outGmOffset], transLocal, maxCopyParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    // ---- CopyOut argmax using LoopMode (from second region of transLocal) ----
    LocalTensor<T2> transLocalT2ForArg = transLocalI32ForArg.template ReinterpretCast<T2>();
    DataCopyExtParams argCopyParams;
    argCopyParams.blockCount = static_cast<uint16_t>(dOutputReal_ * hOutputReal_);
    argCopyParams.blockLen = static_cast<uint32_t>(wOutputReal_ * sizeof(T2));
    argCopyParams.srcStride = 0;
    argCopyParams.dstStride = static_cast<uint32_t>((tilingData_.wOutput - wOutputReal_) * sizeof(T2));
    argCopyParams.rsv = 0;

    LoopModeParams argLoopParams;
    argLoopParams.loop1Size = ncActual_;
    argLoopParams.loop2Size = 1;
    argLoopParams.loop1SrcStride = outSpatialAligned * sizeof(T2);
    argLoopParams.loop2SrcStride = 0;
    argLoopParams.loop1DstStride = outPlaneSize * sizeof(T2);
    argLoopParams.loop2DstStride = 0;

    SetLoopModePara(argLoopParams, DataCopyMVType::UB_TO_OUT);
    DataCopyPad(argmaxGm_[outGmOffset], transLocalT2ForArg, argCopyParams);
    ResetLoopModePara(DataCopyMVType::UB_TO_OUT);

    maxValueQue_.FreeTensor(maxValueLocal);
    argmaxQue_.FreeTensor(argmaxLocal);

    // Single MTE3->V sync: ensure all LoopMode reads complete before next iteration
    event_t eventMte3V = static_cast<event_t>(pipe_.FetchEventID(HardEvent::MTE3_V));
    SetFlag<HardEvent::MTE3_V>(eventMte3V);
    WaitFlag<HardEvent::MTE3_V>(eventMte3V);
}

}  // namespace MaxPool3DWithArgmaxV2NcTransposeNameSpace
#endif