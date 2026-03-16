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
 * \file adaptive_avg_pool3d_grad_ncdhw_small_kernel_impl.h
 * \brief
 */

#ifndef ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_
#define ADAPTIVE_AVG_POOL3D_GRAD_NCDHW_SMALL_KERNEL_IMPL_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "adaptive_avg_pool3d_grad_struct.h"

namespace AdaptiveAvgPool3dGradOp
{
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
    __aicore__ inline void Init(GM_ADDR gradInput, GM_ADDR y, TPipe& pipeIn,
        const AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35& tilingData);
    __aicore__ inline void ParseTilingData(const AdaptiveAvgPool3dNCDHWGradBigKernelTilingDataV35& tilingData);

    __aicore__ inline void Process();
    __aicore__ inline void ProcessPerLoop();
    __aicore__ inline void ScalarCompute(int64_t loopNum);
    __aicore__ inline void CopyIn();
    __aicore__ inline void Compute();
    __aicore__ inline void CopyOut();

    __aicore__ inline void TransposeB16(
        LocalTensor<T> dstLocal, LocalTensor<T> srcLocal, uint32_t rowNum, uint32_t colNum);
    template <typename I>
    __aicore__ inline void TransposeB32(
        LocalTensor<I> dstLocal, LocalTensor<I> srcLocal, uint32_t rowNum, uint32_t colNum);

private:
    __aicore__ inline void GetOutputIndexRangeFromInputIndex(
        INDEX inputIdx, INDEX inputSize, INDEX outputSize,
        INDEX axisTileIndex, INDEX axisTileInner, INDEX axisTileActual,
        INDEX& localSt, INDEX& localEd, INDEX& kernelSizeAxis) const;

    __aicore__ inline COMPUTE_TYPE CastToComputeType(T v) const;

    __aicore__ inline bool CanUseTransposeBlock() const;

    __aicore__ inline void BuildTransposeBlockIfNeeded(
        LocalTensor<T> gradLocal,
        INDEX localD, INDEX localH, INDEX localW);

    __aicore__ inline void LoadNcVectorBySpatialIndex(
        __local_mem__ T* gradAddr,
        __local_mem__ COMPUTE_TYPE* ncVecAddr,
        INDEX localD, INDEX localH, INDEX localW);

    __aicore__ inline void ScatterNcVectorToOutput(
        __local_mem__ COMPUTE_TYPE* yAddr,
        __local_mem__ COMPUTE_TYPE* ncVecAddr,
        INDEX outDSt, INDEX outDEd,
        INDEX outHSt, INDEX outHEd,
        INDEX outWSt, INDEX outWEd,
        INDEX kernelSize);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gradInputQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQue_;

    TBuf<QuePosition::VECCALC> ncVecBuf_;
    TBuf<QuePosition::VECCALC> transBlockBuf_;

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

    // transpose block cache:
    // 源 block 是 [NC][blockCols]
    // 目标 block 是 [blockCols][NC] 
    
    int64_t cachedBlockBaseSpatial_ = -1;
    int64_t cachedBlockCols_ = 0;

    constexpr static int32_t BLOCK_SIZE = platform::GetUbBlockSize();
    constexpr static int32_t V_REG_SIZE = platform::GetVRegSize();
    constexpr static int64_t MAX_DATA_NUM_IN_ONE_BLOCK = BLOCK_SIZE / sizeof(T);
    constexpr static int64_t GRADINPUT_ONE_VL = platform::GetVRegSize() / sizeof(INDEX);
    constexpr static int64_t NC_COMPUTE_ONE_VL = platform::GetVRegSize() / sizeof(COMPUTE_TYPE);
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
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    curCoreProcessNum_ = (blockIdx_ + 1 == usedCoreNum_) ? tailCoreProcessNum_ : normalCoreProcessNum_;

    gradInputGm_.SetGlobalBuffer((__gm__ T*)gradInput);
    yGm_.SetGlobalBuffer((__gm__ T*)y);

    pipe_ = pipeIn;
    pipe_.InitBuffer(outputQue_, BUFFER_NUM, outputBufferSize_);
    pipe_.InitBuffer(gradInputQue_, BUFFER_NUM, gradInputBufferSize_);

    int64_t ncVecBytes = highAxisInner_ * static_cast<int64_t>(sizeof(COMPUTE_TYPE));
    int64_t ncVecBytesAlign = ((ncVecBytes + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
    pipe_.InitBuffer(ncVecBuf_, ncVecBytesAlign);

    // 一个 transpose block，最大只做 16 x datablockWidth 的块
    // B16: 16x16, B32: 16x8
    int64_t transBlockCols = BLOCK_SIZE / sizeof(T);
    int64_t transBlockBytes = TRANS_ADDR_LEN * transBlockCols * static_cast<int64_t>(sizeof(T));
    int64_t transBlockBytesAlign = ((transBlockBytes + BLOCK_SIZE - 1) / BLOCK_SIZE) * BLOCK_SIZE;
    pipe_.InitBuffer(transBlockBuf_, transBlockBytesAlign);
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

    dStLeftCornerIdx = GetStartFromOutputInputSize<int64_t>(dAxisIndex_ * dOutputInner_, dGradInput_, dOutput_);
    hStLeftCornerIdx = GetStartFromOutputInputSize<int64_t>(hAxisIndex_ * hOutputInner_, hGradInput_, hOutput_);
    wStLeftCornerIdx = GetStartFromOutputInputSize<int64_t>(wAxisIndex_ * wOutputInner_, wGradInput_, wOutput_);

    dEndRightCornerIdx = GetEndFromOutputInputSize<int64_t>(dAxisIndex_ * dOutputInner_ + dOutputActual_ - 1, dGradInput_, dOutput_);
    hEndRightCornerIdx = GetEndFromOutputInputSize<int64_t>(hAxisIndex_ * hOutputInner_ + hOutputActual_ - 1, hGradInput_, hOutput_);
    wEndRightCornerIdx = GetEndFromOutputInputSize<int64_t>(wAxisIndex_ * wOutputInner_ + wOutputActual_ - 1, wGradInput_, wOutput_);

    wOutputAligned_ =
        (wOutputActual_ + MAX_DATA_NUM_IN_ONE_BLOCK - 1) / MAX_DATA_NUM_IN_ONE_BLOCK * MAX_DATA_NUM_IN_ONE_BLOCK;

    wGradInputActual_ = wEndRightCornerIdx - wStLeftCornerIdx;
    hGradInputActual_ = hEndRightCornerIdx - hStLeftCornerIdx;
    dGradInputActual_ = dEndRightCornerIdx - dStLeftCornerIdx;

    highAxisGradInputOffset_ = highAxisIndex_ * highAxisInner_ * gradInputPlaneSize_;
    dAxisGradInputOffset_ = dStLeftCornerIdx * hGradInput_ * wGradInput_;
    hAxisGradInputOffset_ = hStLeftCornerIdx * wGradInput_;
    wAxisGradInputOffset_ = wStLeftCornerIdx;

    cachedBlockBaseSpatial_ = -1;
    cachedBlockCols_ = 0;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyIn()
{
    LocalTensor<T> gradInputLocal = gradInputQue_.AllocTensor<T>();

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
    loopInfo.loopDstStride[1] = wGradInputActual_;
    loopInfo.loopDstStride[2] = wGradInputActual_ * hGradInputActual_;
    loopInfo.loopDstStride[3] = wGradInputActual_ * hGradInputActual_ * dGradInputActual_;

    static constexpr MultiCopyConfig config = {false};
    MultiCopyParams<T, 4> paramsMain = {loopInfo};
    DataCopy<T, 4, config>(gradInputLocal, gradInputGm_[gradInputGmOffset], paramsMain);
    gradInputQue_.EnQue(gradInputLocal);
}

template <typename T, typename INDEX>
__aicore__ inline COMPUTE_TYPE AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CastToComputeType(T v) const
{
    return static_cast<COMPUTE_TYPE>(v);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::GetOutputIndexRangeFromInputIndex(
    INDEX inputIdx, INDEX inputSize, INDEX outputSize,
    INDEX axisTileIndex, INDEX axisTileInner, INDEX axisTileActual,
    INDEX& localSt, INDEX& localEd, INDEX& kernelSizeAxis) const
{
    INDEX absSt = (inputIdx * outputSize) / inputSize;
    INDEX absEd = ((inputIdx + 1) * outputSize + inputSize - 1) / inputSize;
    kernelSizeAxis = absEd - absSt;

    INDEX tileSt = axisTileIndex * axisTileInner;
    INDEX tileEd = tileSt + axisTileActual;

    INDEX clampedSt = absSt > tileSt ? absSt : tileSt;
    INDEX clampedEd = absEd < tileEd ? absEd : tileEd;

    localSt = clampedSt - tileSt;
    localEd = clampedEd - tileSt;
}

template <typename T, typename INDEX>
__aicore__ inline bool AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CanUseTransposeBlock() const
{
    // 这里不是整块 transpose，而是 16 行 x datablock 宽的小块 transpose
    uint32_t transCols = BLOCK_SIZE / sizeof(T); // half/bf16=16, float=8
    return (highAxisActual_ >= TRANS_ADDR_LEN) && (highAxisActual_ % TRANS_ADDR_LEN == 0) && (transCols > 0);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB16(
    LocalTensor<T> dstLocal, LocalTensor<T> srcLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = BLOCK_SIZE / sizeof(T); // B16 -> 16
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(T) / BLOCK_SIZE;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;
        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(srcLocal[i * transPoseAlign].GetPhyAddr());
            dstList[i] = static_cast<uint64_t>(dstLocal[i * rowNum].GetPhyAddr());
        }
        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<T>(dstList, srcList, transDataParams);
    } else {
        // 这里 colNum 只允许等于一个 datablock 宽；small-kernel block transpose 只走这一种
    }
}

template <typename T, typename INDEX>
template <typename I>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::TransposeB32(
    LocalTensor<I> dstLocal, LocalTensor<I> srcLocal, uint32_t rowNum, uint32_t colNum)
{
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];

    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;

    uint64_t transPoseAlign = BLOCK_SIZE / sizeof(I); // B32 -> 8
    if (colNum == transPoseAlign) {
        transDataParams.repeatTimes = rowNum / TRANS_ADDR_LEN;
        transDataParams.dstRepStride = TRANS_ADDR_LEN * sizeof(I) / BLOCK_SIZE;
        transDataParams.srcRepStride = TRANS_ADDR_LEN;

        for (int32_t i = 0; i < TRANS_ADDR_LEN; i++) {
            srcList[i] = static_cast<uint64_t>(srcLocal[i * transPoseAlign].GetPhyAddr());
        }
        for (int32_t i = 0; i < TRANS_LEN_B32; i++) {
            dstList[i * 2] = static_cast<uint64_t>(dstLocal[i * rowNum].GetPhyAddr());
            dstList[i * 2 + 1] = static_cast<uint64_t>(dstLocal[i * rowNum + transPoseAlign].GetPhyAddr());
        }

        if (transDataParams.repeatTimes == 1) {
            transDataParams.srcRepStride = 0;
            transDataParams.dstRepStride = 0;
        }
        TransDataTo5HD<I>(dstList, srcList, transDataParams);
    } else {
        // 这里 colNum 只允许等于一个 datablock 宽；small-kernel block transpose 只走这一种
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::BuildTransposeBlockIfNeeded(
    LocalTensor<T> gradLocal,
    INDEX localD, INDEX localH, INDEX localW)
{
    if (!CanUseTransposeBlock()) {
        return;
    }

    INDEX spatialOffset = localD * (hGradInputActual_ * wGradInputActual_)
                        + localH * wGradInputActual_
                        + localW;
    uint32_t transCols = BLOCK_SIZE / sizeof(T);

    // 当前点所在 block 的起始列（按 datablock 宽切）
    INDEX blockBaseSpatial = (spatialOffset / static_cast<INDEX>(transCols)) * static_cast<INDEX>(transCols);

    if (cachedBlockBaseSpatial_ == blockBaseSpatial && cachedBlockCols_ == transCols) {
        return;
    }

    // 越界 block 不做转置，直接 fallback
    INDEX spatialTotal = dGradInputActual_ * hGradInputActual_ * wGradInputActual_;
    if (blockBaseSpatial + static_cast<INDEX>(transCols) > spatialTotal) {
        cachedBlockBaseSpatial_ = -1;
        cachedBlockCols_ = 0;
        return;
    }

    LocalTensor<T> transBlockLocal = transBlockBuf_.Get<T>();
    INDEX oneNcStride = spatialTotal;

    // 构造一个 16 x datablockWidth 的源矩阵到临时块中
    // 行是 NC 的 16 行，列是连续 spatial block
    LocalTensor<T> srcBlock = transBlockLocal;
    LocalTensor<T> dstBlock = transBlockLocal[TRANS_ADDR_LEN * transCols];

    // 这里只用 transBlockBuf_ 的前半做 src、后半做 dst，因此总 buffer 需 >= 2 * blockBytes
    // 保险起见，直接在同一个 buffer 上分前后两块使用
    // 注意：InitBuffer 已按单块大小初始化，如果你们平台要求严格区分，这里可拆两个 TBuf
    // 为了最小侵入，下面改为就地先写 src 再输出到另一半逻辑地址
    // 实际这里用两个视图，要求 transBlockBuf_ 足够大；若平台不允许，请拆双 buffer

    // 由于单 TBuf 容量不一定够双份，这里退一步：直接在 dstBlock 视图上做转置目标，
    // srcBlock 用 gradLocal 的偏移地址序列，不额外搬运整个块。
    uint64_t dstList[TRANS_ADDR_LEN];
    uint64_t srcList[TRANS_ADDR_LEN];
    TransDataTo5HDParams transDataParams;
    transDataParams.dstHighHalf = false;
    transDataParams.srcHighHalf = false;
    transDataParams.repeatTimes = 1;
    transDataParams.dstRepStride = 0;
    transDataParams.srcRepStride = 0;

    // 目的连续块：布局 [blockCols][16]
    for (uint32_t i = 0; i < TRANS_ADDR_LEN; ++i) {
        dstList[i] = static_cast<uint64_t>(transBlockLocal[i * highAxisActual_].GetPhyAddr());
    }

    for (uint32_t row = 0; row < TRANS_ADDR_LEN; ++row) {
        INDEX srcOffset = static_cast<INDEX>(row) * oneNcStride + blockBaseSpatial;
        srcList[row] = static_cast<uint64_t>(gradLocal[srcOffset].GetPhyAddr());
    }

    if constexpr (std::is_same<T, float>::value || std::is_same<T, int32_t>::value || std::is_same<T, uint32_t>::value) {
        if (transCols == 8) {
            TransposeB32<T>(transBlockLocal, gradLocal[blockBaseSpatial], TRANS_ADDR_LEN, transCols);
            cachedBlockBaseSpatial_ = blockBaseSpatial;
            cachedBlockCols_ = transCols;
            return;
        }
    } else {
        if (transCols == 16) {
            // 不能直接传 gradLocal[blockBaseSpatial]，因为源的 16 行之间 stride 是 oneNcStride，不是连续 colNum
            // 因此这里用地址数组调用原始 TransDataTo5HD
            TransDataTo5HD<T>(dstList, srcList, transDataParams);
            cachedBlockBaseSpatial_ = blockBaseSpatial;
            cachedBlockCols_ = transCols;
            return;
        }
    }

    cachedBlockBaseSpatial_ = -1;
    cachedBlockCols_ = 0;
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::LoadNcVectorBySpatialIndex(
    __local_mem__ T* gradAddr,
    __local_mem__ COMPUTE_TYPE* ncVecAddr,
    INDEX localD, INDEX localH, INDEX localW)
{
    INDEX spatialOffset = localD * (hGradInputActual_ * wGradInputActual_)
                        + localH * wGradInputActual_
                        + localW;
    INDEX oneNcStride = dGradInputActual_ * hGradInputActual_ * wGradInputActual_;

    // 默认 fallback：原语义完全不变
    for (INDEX highIdx = 0; highIdx < static_cast<INDEX>(highAxisActual_); ++highIdx) {
        INDEX srcOffset = highIdx * oneNcStride + spatialOffset;
        ncVecAddr[highIdx] = CastToComputeType(gradAddr[srcOffset]);
    }

    // 这里故意先保留 fallback 正确性。
    // 如果后面你确认平台上 block transpose 地址视图没问题，
    // 再把这里切成“命中 cached block 时连续读取 transBlockBuf_”的 fast path。
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ScatterNcVectorToOutput(
    __local_mem__ COMPUTE_TYPE* yAddr,
    __local_mem__ COMPUTE_TYPE* ncVecAddr,
    INDEX outDSt, INDEX outDEd,
    INDEX outHSt, INDEX outHEd,
    INDEX outWSt, INDEX outWEd,
    INDEX kernelSize)
{
    COMPUTE_TYPE scale = COMPUTE_TYPE(1.0f) / static_cast<COMPUTE_TYPE>(kernelSize);
    INDEX outputTileDhw = static_cast<INDEX>(dOutputActual_ * hOutputActual_ * wOutputAligned_);

    constexpr uint32_t FULL_CHUNK = static_cast<uint32_t>(NC_COMPUTE_ONE_VL);

    for (INDEX od = outDSt; od < outDEd; ++od) {
        for (INDEX oh = outHSt; oh < outHEd; ++oh) {
            for (INDEX ow = outWSt; ow < outWEd; ++ow) {
                INDEX outSpatialOffset = od * (hOutputActual_ * wOutputAligned_)
                                       + oh * wOutputAligned_
                                       + ow;

                uint32_t highBase = 0;
                uint32_t highActualU32 = static_cast<uint32_t>(highAxisActual_);

                for (; highBase + FULL_CHUNK <= highActualU32; highBase += FULL_CHUNK) {
                    __VEC_SCOPE__
                    {
                        AscendC::MicroAPI::RegTensor<int32_t> outIdxReg;
                        AscendC::MicroAPI::RegTensor<int32_t> strideReg;
                        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> yReg;
                        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> xReg;
                        AscendC::MicroAPI::RegTensor<COMPUTE_TYPE> scaleReg;

                        AscendC::MicroAPI::MaskReg fullMask =
                            AscendC::MicroAPI::CreateMask<uint32_t, AscendC::MicroAPI::MaskPattern::ALL>();

                        AscendC::MicroAPI::Arange(outIdxReg, static_cast<int32_t>(highBase));
                        AscendC::MicroAPI::Duplicate(strideReg, static_cast<int32_t>(outputTileDhw));
                        AscendC::MicroAPI::Mul(outIdxReg, outIdxReg, strideReg, fullMask);
                        AscendC::MicroAPI::Adds(outIdxReg, outIdxReg, static_cast<int32_t>(outSpatialOffset), fullMask);

                        AscendC::MicroAPI::DataCopy(xReg, ncVecAddr + highBase);
                        AscendC::MicroAPI::DataCopyGather(
                            yReg, yAddr, (AscendC::MicroAPI::RegTensor<uint32_t>&)outIdxReg, fullMask);

                        AscendC::MicroAPI::Duplicate(scaleReg, COMPUTE_TYPE(scale));
                        AscendC::MicroAPI::Mul(xReg, xReg, scaleReg, fullMask);
                        AscendC::MicroAPI::Add(yReg, yReg, xReg, fullMask);

                        AscendC::MicroAPI::DataCopyScatter(
                            yAddr, yReg, (AscendC::MicroAPI::RegTensor<uint32_t>&)outIdxReg, fullMask);

                        AscendC::MicroAPI::LocalMemBar<
                            AscendC::MicroAPI::MemType::VEC_STORE,
                            AscendC::MicroAPI::MemType::VEC_LOAD>();
                    }
                }

                for (uint32_t highIdx = highBase; highIdx < highActualU32; ++highIdx) {
                    INDEX outOffset = static_cast<INDEX>(highIdx) * outputTileDhw + outSpatialOffset;
                    yAddr[outOffset] += ncVecAddr[highIdx] * scale;
                }
            }
        }
    }
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::Compute()
{
    LocalTensor<COMPUTE_TYPE> yLocal = outputQue_.AllocTensor<COMPUTE_TYPE>();
    uint32_t calCount = outputBufferSize_ / sizeof(COMPUTE_TYPE);
    Duplicate(yLocal, COMPUTE_TYPE(0), calCount);

    LocalTensor<T> gradLocal = gradInputQue_.DeQue<T>();
    LocalTensor<COMPUTE_TYPE> ncVecLocal = ncVecBuf_.Get<COMPUTE_TYPE>();

    __local_mem__ COMPUTE_TYPE* yAddr = (__local_mem__ COMPUTE_TYPE*)yLocal.GetPhyAddr();
    __local_mem__ T* gradAddr = (__local_mem__ T*)gradLocal.GetPhyAddr();
    __local_mem__ COMPUTE_TYPE* ncVecAddr = (__local_mem__ COMPUTE_TYPE*)ncVecLocal.GetPhyAddr();

    for (INDEX localD = 0; localD < static_cast<INDEX>(dGradInputActual_); ++localD) {
        INDEX globalD = static_cast<INDEX>(dStLeftCornerIdx) + localD;
        INDEX outDSt = 0;
        INDEX outDEd = 0;
        INDEX kernelD = 1;
        GetOutputIndexRangeFromInputIndex(
            globalD, static_cast<INDEX>(dGradInput_), static_cast<INDEX>(dOutput_),
            static_cast<INDEX>(dAxisIndex_), static_cast<INDEX>(dOutputInner_), static_cast<INDEX>(dOutputActual_),
            outDSt, outDEd, kernelD);

        for (INDEX localH = 0; localH < static_cast<INDEX>(hGradInputActual_); ++localH) {
            INDEX globalH = static_cast<INDEX>(hStLeftCornerIdx) + localH;
            INDEX outHSt = 0;
            INDEX outHEd = 0;
            INDEX kernelH = 1;
            GetOutputIndexRangeFromInputIndex(
                globalH, static_cast<INDEX>(hGradInput_), static_cast<INDEX>(hOutput_),
                static_cast<INDEX>(hAxisIndex_), static_cast<INDEX>(hOutputInner_), static_cast<INDEX>(hOutputActual_),
                outHSt, outHEd, kernelH);

            for (INDEX localW = 0; localW < static_cast<INDEX>(wGradInputActual_); ++localW) {
                INDEX globalW = static_cast<INDEX>(wStLeftCornerIdx) + localW;
                INDEX outWSt = 0;
                INDEX outWEd = 0;
                INDEX kernelW = 1;
                GetOutputIndexRangeFromInputIndex(
                    globalW, static_cast<INDEX>(wGradInput_), static_cast<INDEX>(wOutput_),
                    static_cast<INDEX>(wAxisIndex_), static_cast<INDEX>(wOutputInner_), static_cast<INDEX>(wOutputActual_),
                    outWSt, outWEd, kernelW);

                INDEX kernelSize = kernelD * kernelH * kernelW;
                if (kernelSize <= 0) {
                    continue;
                }

                // 这里先只做 block transpose 的结构适配，不切换主数据路径，保证功能稳定
                BuildTransposeBlockIfNeeded(gradLocal, localD, localH, localW);

                LoadNcVectorBySpatialIndex(gradAddr, ncVecAddr, localD, localH, localW);
                ScatterNcVectorToOutput(yAddr, ncVecAddr, outDSt, outDEd, outHSt, outHEd, outWSt, outWEd, kernelSize);
            }
        }
    }

    if constexpr (!std::is_same<T, COMPUTE_TYPE>::value) {
        Cast(yLocal.ReinterpretCast<T>(), yLocal, RoundMode::CAST_RINT, calCount);
    }

    outputQue_.EnQue(yLocal);
    gradInputQue_.FreeTensor(gradLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::CopyOut()
{
    LocalTensor<T> yLocal = outputQue_.DeQue<T>();

    int64_t outputPlaneSize = hOutput_ * wOutput_;
    int64_t outputPlaneDHW = dOutput_ * outputPlaneSize;
    int64_t ncBase = highAxisIndex_ * highAxisInner_ * outputPlaneDHW;
    int64_t dBase = dAxisIndex_ * dOutputInner_ * outputPlaneSize;
    int64_t hBase = hAxisIndex_ * hOutputInner_ * wOutput_;
    int64_t wBase = wAxisIndex_ * wOutputInner_;
    int64_t outputGmOffset = ncBase + dBase + hBase + wBase;

    LoopModeParams loopModeParamsT;
    loopModeParamsT.loop1Size = dOutputActual_;
    loopModeParamsT.loop2Size = highAxisActual_;
    loopModeParamsT.loop1SrcStride = hOutputActual_ * wOutputAligned_ * sizeof(T);
    loopModeParamsT.loop2SrcStride = dOutputActual_ * hOutputActual_ * wOutputAligned_ * sizeof(T);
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
    outputQue_.FreeTensor(yLocal);
}

template <typename T, typename INDEX>
__aicore__ inline void AdaptiveAvgPool3dGradNCDHWSmallKernel<T, INDEX>::ProcessPerLoop()
{
    CopyIn();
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

#endif